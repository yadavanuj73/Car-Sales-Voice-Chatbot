"""LiveKit Agents voice pipeline manager, SalesVoiceAgent, and orchestrator."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterable
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from livekit import agents, rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    AutoSubscribe,
    JobContext,
    JobExecutorType,
    JobProcess,
    ModelSettings,
    StopResponse,
    llm,
    stt,
)
from livekit.agents.voice import events as voice_events
from livekit.plugins import silero

from config.settings import (
    ScenarioConfig,
    Settings,
    get_active_scenario_config,
    get_settings,
    load_system_prompt,
)
from src.conversation_manager import ConversationManager
from src.language_detector import LanguageDetector
from src.llm_processor import LLMProviderError, SalesLLMProcessor
from src.models.schemas import (
    KnowledgeQueryResult,
    KnowledgeStatus,
    LanguageCode,
    LanguageDetectionResult,
    ScopeDecision,
    TranscriptSegment,
)
from src.scope_validator import ScopeValidator
from src.services.analytics import AnalyticsService
from src.services.knowledge_base import ProductKnowledgeBase
from src.stt_engine import STTEngine
from src.tts_engine import TTSEngine, TTSProviderError

logger = logging.getLogger("voicebot.livekit")


@dataclass
class TurnExecutionResult:
    """Result of processing a complete voice/text turn through the Sales Bot pipeline."""

    conversation_id: str
    transcript: str
    response_text: str
    language: LanguageCode
    language_detection: LanguageDetectionResult
    scope_input_decision: ScopeDecision
    scope_output_decision: ScopeDecision
    voice_profile_id: str
    stt_latency_ms: float
    llm_latency_ms: float
    tts_latency_ms: float
    e2e_latency_ms: float
    provider_error: str | None = None


class SalesVoiceAgent(Agent):
    """LiveKit Agent implementing the full bilingual Sales Bot pipeline with safety gates."""

    def __init__(
        self,
        *,
        conversation_id: str,
        session_owner: str,
        room_name: str,
        stt_engine: STTEngine,
        tts_engine: TTSEngine,
        llm_processor: SalesLLMProcessor,
        language_detector: LanguageDetector,
        conversation_manager: ConversationManager,
        scope_validator: ScopeValidator,
        analytics: AnalyticsService,
        knowledge_base: ProductKnowledgeBase,
    ) -> None:
        super().__init__(instructions=load_system_prompt("sales"))
        self.conversation_id = conversation_id
        self.session_owner = session_owner
        self.room_name = room_name
        self.stt_engine = stt_engine
        self.tts_engine = tts_engine
        self.llm_processor = llm_processor
        self.language_detector = language_detector
        self.conversation_manager = conversation_manager
        self.scope_validator = scope_validator
        self.analytics = analytics
        self.knowledge_base = knowledge_base

        # Per-session turn telemetry buffers (isolated per SalesVoiceAgent instance).
        self._last_stt_language: str | None = None
        self._last_stt_confidence: float | None = None
        self._last_stt_latency_ms: float = 0.0
        self._last_llm_latency_ms: float = 0.0
        self._last_tts_latency_ms: float = 0.0
        self._turn_start_ts: float = time.perf_counter()
        self._active_knowledge_result: KnowledgeQueryResult | None = None
        self._active_turn_instructions: str | None = None
        self._prepared_user_text: str | None = None
        self._greeting_sent: bool = False

    async def on_enter(self) -> None:
        """Send a single polite greeting on session entry without repeating on switches."""
        if not self._greeting_sent:
            self._greeting_sent = True
            self.session.say(
                "Namaste and welcome! I am your AI car product specialist. "
                "I can walk you through verified specifications, safety features, "
                "and showroom test-drive workflows for Renault Kwid, Triber, and Kiger "
                "in English or Hindi. How may I help you today?",
                allow_interruptions=True,
            )

    async def on_exit(self) -> None:
        """Finalize session state and persist analytics when agent leaves room."""
        try:
            self.conversation_manager.end_session(self.conversation_id)
        except KeyError:
            pass
        self.analytics.end_session(self.conversation_id)

    async def stt_node(
        self,
        audio: AsyncIterable[rtc.AudioFrame],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[stt.SpeechEvent, None]:
        """Monitor streaming STT frames, confidence, silence, and latency."""
        stream_start = time.perf_counter()
        try:
            async for event in Agent.default.stt_node(self, audio, model_settings):
                elapsed_ms = (time.perf_counter() - stream_start) * 1000.0
                if event.type in (
                    stt.SpeechEventType.FINAL_TRANSCRIPT,
                    stt.SpeechEventType.END_OF_SPEECH,
                ):
                    seg = self.stt_engine.normalize_speech_event(event, latency_ms=elapsed_ms)
                    if not seg.is_empty:
                        self._last_stt_language = seg.language
                        self._last_stt_confidence = seg.confidence
                        self._last_stt_latency_ms = seg.latency_ms
                        self._turn_start_ts = time.perf_counter()
                    stream_start = time.perf_counter()
                yield event
        except Exception as exc:
            self.analytics.record_provider_failure(
                self.conversation_id,
                provider=self.stt_engine.settings.stt_provider,
                stage="stt",
                error_message=str(exc),
            )
            logger.error("STT streaming failure in session %s: %s", self.conversation_id, exc)
            raise

    def _evaluate_turn_policies(
        self,
        user_text: str,
        *,
        stt_conf: float | None = None,
    ) -> tuple[str | None, str | None]:
        """Run language switch, conversation update, input scope check, and KB lookup.

        Returns `(direct_response_to_speak, grounded_instructions)`. When
        `direct_response_to_speak` is not None, the caller must speak that text
        directly without invoking the LLM.
        """
        ctx_snapshot = self.conversation_manager.get_session(self.conversation_id)
        active_lang = ctx_snapshot.current_language

        if not user_text:
            return self.stt_engine.no_speech_prompt(active_lang), None

        if stt_conf is not None and 0.0 < stt_conf < self.stt_engine.min_confidence and len(user_text.split()) <= 3:
            return self.stt_engine.poor_audio_clarification(active_lang), None

        lang_res = self.language_detector.detect(
            user_text,
            current_language=active_lang,
            stt_language=self._last_stt_language,
            stt_confidence=stt_conf,
        )
        if lang_res.needs_clarification and lang_res.clarification_message:
            self.conversation_manager.add_turn(
                self.conversation_id,
                role="user",
                content=user_text,
                language=active_lang,
                topic_category="language_clarification",
            )
            return lang_res.clarification_message, None

        target_lang: LanguageCode = lang_res.language
        if target_lang != active_lang:
            self.conversation_manager.update_language(self.conversation_id, target_lang)
            self.tts_engine.switch_language(target_lang, tts_plugin=self.session.tts)

        scope_in = self.scope_validator.validate_input(
            user_text,
            language=target_lang,
            conversation_id=self.conversation_id,
        )
        updated_ctx = self.conversation_manager.add_turn(
            self.conversation_id,
            role="user",
            content=user_text,
            language=target_lang,
            topic_category=scope_in.topic_category,
        )

        if not scope_in.allowed:
            self.conversation_manager.record_scope_violation(
                self.conversation_id,
                scope_in.violation_type or "out_of_scope",
            )
            redirect = scope_in.redirection_message or self.scope_validator.get_redirection(
                "generic", target_lang
            )
            self.conversation_manager.add_turn(
                self.conversation_id,
                role="assistant",
                content=redirect,
                language=target_lang,
            )
            self.analytics.record_turn(
                self.conversation_id,
                language=target_lang,
                topic_category=scope_in.topic_category,
                user_intent=updated_ctx.user_intent,
                language_switched=lang_res.switch_executed,
                scope_violated=True,
                stt_latency_ms=self._last_stt_latency_ms,
                e2e_latency_ms=(time.perf_counter() - self._turn_start_ts) * 1000.0,
            )
            return redirect, None

        active_entities = list(updated_ctx.entities_extracted.get("car_models", []))
        kb_res = self.knowledge_base.query(
            user_text,
            language=target_lang,
            context_entities=active_entities,
        )
        self._active_knowledge_result = kb_res

        if kb_res.status == KnowledgeStatus.UNAPPROVED or (
            kb_res.status == KnowledgeStatus.MISSING
            and not self.llm_processor.is_smalltalk_or_followup(user_text)
        ):
            honest_reply = kb_res.fallback_message(target_lang)
            self.conversation_manager.add_turn(
                self.conversation_id,
                role="assistant",
                content=honest_reply,
                language=target_lang,
            )
            self.analytics.record_turn(
                self.conversation_id,
                language=target_lang,
                topic_category=scope_in.topic_category,
                user_intent=updated_ctx.user_intent,
                language_switched=lang_res.switch_executed,
                scope_violated=False,
                stt_latency_ms=self._last_stt_latency_ms,
                e2e_latency_ms=(time.perf_counter() - self._turn_start_ts) * 1000.0,
            )
            return honest_reply, None

        grounded = self.llm_processor.build_turn_instructions(
            language=target_lang,
            knowledge_result=kb_res,
            conversation_summary=updated_ctx.summary,
        )
        return None, grounded

    async def on_user_turn_completed(
        self,
        turn_ctx: llm.ChatContext,
        new_message: llm.ChatMessage,
    ) -> None:
        """Run language detection, conversation state update, scope check, and KB grounding."""
        user_text = (new_message.text_content or "").strip()
        stt_conf = (
            new_message.transcript_confidence
            if new_message.transcript_confidence is not None
            else self._last_stt_confidence
        )
        direct_reply, grounded = self._evaluate_turn_policies(user_text, stt_conf=stt_conf)
        self._prepared_user_text = user_text
        if direct_reply is not None:
            self._active_turn_instructions = None
            self.session.say(direct_reply, allow_interruptions=True)
            raise StopResponse()

        self._active_turn_instructions = grounded
        if grounded:
            if turn_ctx.items and getattr(turn_ctx.items[0], "role", None) == "system":
                turn_ctx.items[0].content = [grounded]
            else:
                turn_ctx.items.insert(0, llm.ChatMessage(role="system", content=[grounded]))

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[str, None]:
        """Buffer LLM output, enforce pre-TTS safety validation, and recover gracefully on errors."""
        # If invoked via text/generate_reply bypassing on_user_turn_completed, evaluate policies here.
        last_user_text = ""
        for item in reversed(chat_ctx.items):
            if getattr(item, "role", None) == "user":
                last_user_text = (getattr(item, "text_content", "") or "").strip()
                break

        if self._active_turn_instructions is None and last_user_text and last_user_text != self._prepared_user_text:
            direct_reply, grounded = self._evaluate_turn_policies(last_user_text)
            self._prepared_user_text = last_user_text
            if direct_reply is not None:
                yield direct_reply
                return
            self._active_turn_instructions = grounded

        ctx_snapshot = self.conversation_manager.get_session(self.conversation_id)
        active_lang = ctx_snapshot.current_language
        t0 = time.perf_counter()
        collected: list[str] = []

        # Ensure the finalized ChatContext sent to the LLM carries this turn's verified knowledge,
        # updating both system ChatMessages and AgentConfigUpdate items when present.
        effective_ctx = chat_ctx.copy()
        turn_instructions = self._active_turn_instructions
        self._active_turn_instructions = None
        if turn_instructions:
            updated_any = False
            for item in effective_ctx.items:
                if getattr(item, "role", None) == "system":
                    item.content = [turn_instructions]
                    updated_any = True
                elif getattr(item, "type", None) == "agent_config_update":
                    item.instructions = turn_instructions
                    updated_any = True
            if not updated_any:
                effective_ctx.items.insert(
                    0,
                    llm.ChatMessage(role="system", content=[turn_instructions]),
                )

        async def _collect_stream() -> str:
            async for chunk in Agent.default.llm_node(self, effective_ctx, tools, model_settings):
                if isinstance(chunk, str):
                    collected.append(chunk)
                elif hasattr(chunk, "delta") and chunk.delta and chunk.delta.content:
                    collected.append(chunk.delta.content)
            return "".join(collected).strip()

        try:
            raw_text = await asyncio.wait_for(
                _collect_stream(),
                timeout=self.llm_processor.settings.llm_timeout_seconds,
            )
            self._last_llm_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        except Exception as exc:
            self._last_llm_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            self.analytics.record_provider_failure(
                self.conversation_id,
                provider="openai",
                stage="llm",
                error_message=str(exc),
            )
            logger.error("LLM failure in session %s: %s", self.conversation_id, exc)
            yield self.llm_processor.service_unavailable_message(active_lang)
            return

        # Pre-TTS Output Safety Gate: nothing reaches TTS until validated.
        out_decision = self.scope_validator.validate_response(
            raw_text,
            language=active_lang,
            knowledge_result=self._active_knowledge_result,
            conversation_id=self.conversation_id,
        )
        if not out_decision.allowed:
            self.conversation_manager.record_scope_violation(
                self.conversation_id,
                out_decision.violation_type or "unsafe_output",
            )
            safe_text = out_decision.redirection_message or self.scope_validator.get_redirection(
                "generic", active_lang
            )
            yield safe_text
            return

        yield raw_text

    async def tts_node(
        self,
        text: AsyncIterable[str],
        model_settings: ModelSettings,
    ) -> AsyncGenerator[rtc.AudioFrame, None]:
        """Sanitize text for Indian TTS pronunciation, stream audio frames, and record TTS latency."""

        async def _cleaned_text() -> AsyncIterable[str]:
            async for chunk in text:
                cleaned = self.tts_engine.prepare_text_for_speech(chunk)
                if cleaned:
                    yield cleaned

        t0 = time.perf_counter()
        first_frame = True
        try:
            async for frame in Agent.default.tts_node(self, _cleaned_text(), model_settings):
                if first_frame:
                    self._last_tts_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                    first_frame = False
                yield frame
        except Exception as exc:
            self.analytics.record_provider_failure(
                self.conversation_id,
                provider=self.tts_engine.settings.tts_provider,
                stage="tts",
                error_message=str(exc),
            )
            logger.error("TTS failure in session %s: %s", self.conversation_id, exc)
            raise


class VoicePipelineOrchestrator:
    """Composable end-to-end turn orchestrator sharing production components for verification."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        scenario_config: ScenarioConfig | None = None,
        stt_engine: STTEngine | None = None,
        llm_processor: SalesLLMProcessor | None = None,
        tts_engine: TTSEngine | None = None,
        language_detector: LanguageDetector | None = None,
        conversation_manager: ConversationManager | None = None,
        scope_validator: ScopeValidator | None = None,
        analytics: AnalyticsService | None = None,
        knowledge_base: ProductKnowledgeBase | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scenario_config = scenario_config or get_active_scenario_config()
        self.knowledge_base = knowledge_base or ProductKnowledgeBase()
        self.stt_engine = stt_engine or STTEngine(self.settings, self.scenario_config)
        self.llm_processor = llm_processor or SalesLLMProcessor(
            settings=self.settings,
            scenario_config=self.scenario_config,
            knowledge_base=self.knowledge_base,
        )
        self.tts_engine = tts_engine or TTSEngine(self.settings, self.scenario_config)
        self.language_detector = language_detector or LanguageDetector()
        self.conversation_manager = conversation_manager or ConversationManager()
        self.scope_validator = scope_validator or ScopeValidator(self.scenario_config)
        self.analytics = analytics or AnalyticsService(settings=self.settings)

    def start_call(
        self,
        *,
        conversation_id: str | None = None,
        initial_language: LanguageCode = "en",
        session_owner: str = "anonymous",
        room_name: str = "",
    ) -> str:
        """Initialize isolated session state and analytics tracking."""
        ctx = self.conversation_manager.create_session(
            conversation_id=conversation_id or str(uuid4()),
            initial_language=initial_language,
            session_owner=session_owner,
            room_name=room_name,
        )
        self.analytics.start_session(ctx.conversation_id, initial_language=initial_language)
        return ctx.conversation_id

    def end_call(self, conversation_id: str) -> None:
        """Finalize session state and flush analytics."""
        self.conversation_manager.end_session(conversation_id)
        self.analytics.end_session(conversation_id)

    async def process_turn(
        self,
        conversation_id: str,
        *,
        transcript_segment: TranscriptSegment,
        tts_synth_fn: Any = None,
    ) -> TurnExecutionResult:
        """Execute all pipeline stages: STT segment -> Lang -> Conv -> Scope -> LLM -> Scope -> TTS."""
        turn_start = time.perf_counter()
        ctx = self.conversation_manager.get_session(conversation_id)
        active_lang = ctx.current_language

        # Handle empty / silence / background noise.
        if transcript_segment.is_empty or not transcript_segment.text.strip():
            reply = self.stt_engine.no_speech_prompt(active_lang)
            profile = self.tts_engine.get_voice_profile(active_lang)
            tts_ms = 0.0
            if tts_synth_fn is not None:
                _, tts_ms, profile = await self.tts_engine.synthesize_with_retry(
                    tts_synth_fn, reply, language=active_lang
                )
            dummy_lang = LanguageDetectionResult(language=active_lang, confidence=0.0, source="empty_input")
            ok_decision = ScopeDecision(allowed=True, stage="input", topic_category="empty_input")
            return TurnExecutionResult(
                conversation_id=conversation_id,
                transcript="",
                response_text=reply,
                language=active_lang,
                language_detection=dummy_lang,
                scope_input_decision=ok_decision,
                scope_output_decision=ScopeDecision(allowed=True, stage="output"),
                voice_profile_id=profile.voice_id,
                stt_latency_ms=transcript_segment.latency_ms,
                llm_latency_ms=0.0,
                tts_latency_ms=tts_ms,
                e2e_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
            )

        # Handle poor audio / low confidence.
        if transcript_segment.is_low_confidence and len(transcript_segment.text.split()) <= 3:
            reply = self.stt_engine.poor_audio_clarification(active_lang)
            profile = self.tts_engine.get_voice_profile(active_lang)
            dummy_lang = LanguageDetectionResult(
                language=active_lang, confidence=transcript_segment.confidence, source="low_confidence"
            )
            ok_decision = ScopeDecision(allowed=True, stage="input", topic_category="poor_audio")
            return TurnExecutionResult(
                conversation_id=conversation_id,
                transcript=transcript_segment.text,
                response_text=reply,
                language=active_lang,
                language_detection=dummy_lang,
                scope_input_decision=ok_decision,
                scope_output_decision=ScopeDecision(allowed=True, stage="output"),
                voice_profile_id=profile.voice_id,
                stt_latency_ms=transcript_segment.latency_ms,
                llm_latency_ms=0.0,
                tts_latency_ms=0.0,
                e2e_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
            )

        # Language detection + voice switch.
        lang_res = self.language_detector.detect(
            transcript_segment.text,
            current_language=active_lang,
            stt_language=transcript_segment.language,
            stt_confidence=transcript_segment.confidence,
        )
        if lang_res.needs_clarification and lang_res.clarification_message:
            profile = self.tts_engine.get_voice_profile(active_lang)
            ok_in = ScopeDecision(allowed=True, stage="input", topic_category="language_clarification")
            ok_out = ScopeDecision(allowed=True, stage="output", topic_category="language_clarification")
            return TurnExecutionResult(
                conversation_id=conversation_id,
                transcript=transcript_segment.text,
                response_text=lang_res.clarification_message,
                language=active_lang,
                language_detection=lang_res,
                scope_input_decision=ok_in,
                scope_output_decision=ok_out,
                voice_profile_id=profile.voice_id,
                stt_latency_ms=transcript_segment.latency_ms,
                llm_latency_ms=0.0,
                tts_latency_ms=0.0,
                e2e_latency_ms=round((time.perf_counter() - turn_start) * 1000.0, 3),
            )

        target_lang = lang_res.language
        if target_lang != active_lang:
            self.conversation_manager.update_language(conversation_id, target_lang)
            profile = self.tts_engine.switch_language(target_lang)
        else:
            profile = self.tts_engine.get_voice_profile(target_lang)

        # Input scope validation.
        scope_in = self.scope_validator.validate_input(
            transcript_segment.text,
            language=target_lang,
            conversation_id=conversation_id,
        )
        updated_ctx = self.conversation_manager.add_turn(
            conversation_id,
            role="user",
            content=transcript_segment.text,
            language=target_lang,
            topic_category=scope_in.topic_category,
        )

        llm_latency_ms = 0.0
        provider_error: str | None = None
        if not scope_in.allowed:
            self.conversation_manager.record_scope_violation(
                conversation_id, scope_in.violation_type or "out_of_scope"
            )
            candidate_text = scope_in.redirection_message or self.scope_validator.get_redirection(
                "generic", target_lang
            )
            scope_out = ScopeDecision(
                allowed=False,
                stage="output",
                violation_type=scope_in.violation_type,
                redirection_message=candidate_text,
                reason="Blocked at pre-LLM input validator.",
            )
        else:
            history = self.conversation_manager.get_llm_messages(conversation_id)
            try:
                gen = await self.llm_processor.generate_response(
                    transcript_segment.text,
                    language=target_lang,
                    history_messages=history,
                    conversation_summary=updated_ctx.summary,
                    context_entities=list(updated_ctx.entities_extracted.get("car_models", [])),
                )
                llm_latency_ms = gen.latency_ms
                scope_out = self.scope_validator.validate_response(
                    gen.text,
                    language=target_lang,
                    knowledge_result=gen.knowledge_result,
                    conversation_id=conversation_id,
                )
                if scope_out.allowed:
                    candidate_text = gen.text
                else:
                    self.conversation_manager.record_scope_violation(
                        conversation_id, scope_out.violation_type or "unsafe_output"
                    )
                    candidate_text = (
                        scope_out.redirection_message
                        or self.scope_validator.get_redirection("generic", target_lang)
                    )
            except (LLMProviderError, Exception) as exc:
                provider_error = str(exc)
                self.analytics.record_provider_failure(
                    conversation_id, provider="openai", stage="llm", error_message=provider_error
                )
                candidate_text = self.llm_processor.service_unavailable_message(target_lang)
                scope_out = ScopeDecision(
                    allowed=True,
                    stage="output",
                    topic_category="error_recovery",
                    reason="Graceful fallback response on LLM error.",
                )

        # TTS preparation / optional synthesis.
        tts_latency_ms = 0.0
        spoken_text = self.tts_engine.prepare_text_for_speech(candidate_text)
        if tts_synth_fn is not None:
            try:
                _, tts_latency_ms, profile = await self.tts_engine.synthesize_with_retry(
                    tts_synth_fn, spoken_text, language=target_lang
                )
            except TTSProviderError as exc:
                provider_error = str(exc)
                self.analytics.record_provider_failure(
                    conversation_id,
                    provider=self.settings.tts_provider,
                    stage="tts",
                    error_message=provider_error,
                )

        self.conversation_manager.add_turn(
            conversation_id,
            role="assistant",
            content=spoken_text,
            language=target_lang,
        )
        e2e_ms = round((time.perf_counter() - turn_start) * 1000.0, 3)
        self.analytics.record_turn(
            conversation_id,
            language=target_lang,
            topic_category=scope_in.topic_category,
            user_intent=updated_ctx.user_intent,
            language_switched=lang_res.switch_executed,
            scope_violated=(not scope_in.allowed or not scope_out.allowed),
            stt_latency_ms=transcript_segment.latency_ms,
            llm_latency_ms=llm_latency_ms,
            tts_latency_ms=tts_latency_ms,
            e2e_latency_ms=e2e_ms,
        )

        return TurnExecutionResult(
            conversation_id=conversation_id,
            transcript=transcript_segment.text,
            response_text=spoken_text,
            language=target_lang,
            language_detection=lang_res,
            scope_input_decision=scope_in,
            scope_output_decision=scope_out,
            voice_profile_id=profile.voice_id,
            stt_latency_ms=transcript_segment.latency_ms,
            llm_latency_ms=llm_latency_ms,
            tts_latency_ms=tts_latency_ms,
            e2e_latency_ms=e2e_ms,
            provider_error=provider_error,
        )


_SHARED_RUNTIME: dict[str, Any] = {}


def _prewarm_worker(proc: JobProcess) -> None:
    """Preload Silero VAD model once per worker process for sub-second startup."""
    proc.userdata["vad"] = silero.VAD.load(
        min_speech_duration=0.05,
        min_silence_duration=0.45,
        prefix_padding_duration=0.4,
        activation_threshold=0.5,
    )


async def sales_bot_entrypoint(ctx: JobContext) -> None:
    """Module-level picklable RTC session entrypoint for Sales Bot (Option B)."""
    cfg: Settings = _SHARED_RUNTIME.get("settings") or get_settings()
    scenario_cfg: ScenarioConfig = _SHARED_RUNTIME.get("scenario_cfg") or get_active_scenario_config()
    conv_mgr: ConversationManager = _SHARED_RUNTIME.get("conv_mgr") or ConversationManager(
        max_turns_in_context=cfg.conversation_max_turns_in_context,
        summary_trigger_turns=cfg.conversation_summary_trigger_turns,
    )
    analytics_svc: AnalyticsService = _SHARED_RUNTIME.get("analytics_svc") or AnalyticsService(
        settings=cfg
    )
    knowledge_base: ProductKnowledgeBase = _SHARED_RUNTIME.get("knowledge_base") or ProductKnowledgeBase()

    conversation_id = str(uuid4())
    room_name = ctx.room.name if ctx.room else ""
    ctx.log_context_fields = {"room": room_name, "conversation_id": conversation_id}

    await ctx.connect(auto_subscribe=AutoSubscribe.AUDIO_ONLY)
    participant = await ctx.wait_for_participant()
    owner_identity = participant.identity or "participant"

    conv_mgr.create_session(
        conversation_id=conversation_id,
        initial_language="en",
        session_owner=owner_identity,
        room_name=room_name,
    )
    analytics_svc.start_session(conversation_id, initial_language="en")

    stt_engine = STTEngine(cfg, scenario_cfg)
    tts_engine = TTSEngine(cfg, scenario_cfg)
    llm_processor = SalesLLMProcessor(
        settings=cfg,
        scenario_config=scenario_cfg,
        knowledge_base=knowledge_base,
    )
    language_detector = LanguageDetector()
    scope_validator = ScopeValidator(scenario_cfg)

    vad_plugin = ctx.proc.userdata.get("vad") or silero.VAD.load()
    turn_handling: dict[str, Any] = {
        "endpointing": {
            "min_delay": 0.07 if cfg.stt_provider == "sarvam" else 0.35,
            "max_delay": 3.0,
        },
        "interruption": {"enabled": True, "min_duration": 0.4},
    }
    if cfg.stt_provider == "sarvam":
        turn_handling["turn_detection"] = "stt"

    session = AgentSession(
        vad=None if cfg.stt_provider == "sarvam" else vad_plugin,
        stt=stt_engine.build_livekit_stt(),
        llm=llm_processor.build_livekit_llm(),
        tts=tts_engine.build_livekit_tts("en"),
        turn_handling=turn_handling,
        user_away_timeout=25.0,
    )

    agent = SalesVoiceAgent(
        conversation_id=conversation_id,
        session_owner=owner_identity,
        room_name=room_name,
        stt_engine=stt_engine,
        tts_engine=tts_engine,
        llm_processor=llm_processor,
        language_detector=language_detector,
        conversation_manager=conv_mgr,
        scope_validator=scope_validator,
        analytics=analytics_svc,
        knowledge_base=knowledge_base,
    )

    @session.on("user_input_transcribed")
    def _on_transcribed(ev: voice_events.UserInputTranscribedEvent) -> None:
        if ev.is_final and ev.language:
            agent._last_stt_language = ev.language

    @session.on("conversation_item_added")
    def _on_item_added(ev: voice_events.ConversationItemAddedEvent) -> None:
        item = ev.item
        if getattr(item, "role", None) == "assistant":
            content = (getattr(item, "text_content", "") or "").strip()
            if content:
                c = conv_mgr.get_session(conversation_id)
                if not c.is_active:
                    return
                last_msg = c.conversation_history[-1] if c.conversation_history else None
                if last_msg and last_msg.role == "assistant" and last_msg.content == content:
                    return
                conv_mgr.add_turn(
                    conversation_id,
                    role="assistant",
                    content=content,
                    language=c.current_language,
                )
                e2e_ms = (time.perf_counter() - agent._turn_start_ts) * 1000.0
                analytics_svc.record_turn(
                    conversation_id,
                    language=c.current_language,
                    topic_category=c.topic_categories[-1] if c.topic_categories else "product_overview",
                    user_intent=c.user_intent,
                    stt_latency_ms=agent._last_stt_latency_ms,
                    llm_latency_ms=agent._last_llm_latency_ms,
                    tts_latency_ms=agent._last_tts_latency_ms,
                    e2e_latency_ms=e2e_ms,
                )

    async def _finalize_session(_reason: str = "") -> None:
        try:
            conv_mgr.end_session(conversation_id)
        except KeyError:
            pass
        analytics_svc.end_session(conversation_id)

    @session.on("error")
    def _on_error(ev: voice_events.ErrorEvent) -> None:
        err = ev.error
        analytics_svc.record_provider_failure(
            conversation_id,
            provider=str(getattr(ev, "source", "session")),
            stage="livekit_session",
            error_message=str(err),
        )
        if not getattr(err, "recoverable", True):
            c = conv_mgr.get_session(conversation_id)
            if c.is_active:
                session.say(
                    llm_processor.service_unavailable_message(c.current_language),
                    allow_interruptions=False,
                )

    @session.on("close")
    def _on_close(ev: voice_events.CloseEvent) -> None:
        logger.info(
            "LiveKit session closed",
            extra={"conversation_id": conversation_id, "reason": str(ev.reason)},
        )
        try:
            conv_mgr.end_session(conversation_id)
        except KeyError:
            pass
        analytics_svc.end_session(conversation_id)

    ctx.add_shutdown_callback(_finalize_session)
    await session.start(agent=agent, room=ctx.room)


def build_agent_server(
    *,
    settings: Settings | None = None,
    conversation_manager: ConversationManager | None = None,
    analytics: AnalyticsService | None = None,
    job_executor_type: JobExecutorType = JobExecutorType.THREAD,
) -> AgentServer:
    """Create and configure the LiveKit AgentServer for Option B: Sales Bot."""
    cfg = settings or get_settings()
    scenario_cfg = get_active_scenario_config()
    conv_mgr = conversation_manager or ConversationManager(
        max_turns_in_context=cfg.conversation_max_turns_in_context,
        summary_trigger_turns=cfg.conversation_summary_trigger_turns,
    )
    analytics_svc = analytics or AnalyticsService(settings=cfg)
    knowledge_base = ProductKnowledgeBase()

    _SHARED_RUNTIME.update(
        {
            "settings": cfg,
            "scenario_cfg": scenario_cfg,
            "conv_mgr": conv_mgr,
            "analytics_svc": analytics_svc,
            "knowledge_base": knowledge_base,
        }
    )

    server = AgentServer(
        job_executor_type=job_executor_type,
        ws_url=cfg.livekit_url or None,
        api_key=cfg.livekit_api_key.get_secret_value().strip() or None,
        api_secret=cfg.livekit_api_secret.get_secret_value().strip() or None,
        setup_fnc=_prewarm_worker,
        max_retry=8,
        session_end_timeout=300.0,
    )
    server.rtc_session(sales_bot_entrypoint, agent_name=cfg.livekit_agent_name)
    return server
