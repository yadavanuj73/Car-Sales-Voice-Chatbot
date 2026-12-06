"""End-to-end mocked voice pipeline integration and acceptance conversation tests."""

from __future__ import annotations

import yaml
import pytest

from livekit.agents import APIConnectOptions, AgentSession, DEFAULT_API_CONNECT_OPTIONS, llm as lk_llm
from livekit.agents.types import NOT_GIVEN, NotGivenOr

from config.settings import PROJECT_ROOT, load_scenario_config
from src.conversation_manager import ConversationManager
from src.language_detector import LanguageDetector
from src.livekit_manager import SalesVoiceAgent, VoicePipelineOrchestrator
from src.llm_processor import SalesLLMProcessor
from src.models.schemas import TranscriptSegment
from src.scope_validator import ScopeValidator
from src.services.analytics import AnalyticsService
from src.services.knowledge_base import ProductKnowledgeBase
from src.stt_engine import STTEngine
from src.tts_engine import TTSEngine
from tests.conftest import FakeAsyncOpenAI


class _FakeLiveKitLLMStream(lk_llm.LLMStream):
    def __init__(self, llm_inst, *, reply_text: str, chat_ctx, tools, conn_options):
        super().__init__(llm_inst, chat_ctx=chat_ctx, tools=tools, conn_options=conn_options)
        self._reply_text = reply_text

    async def _run(self) -> None:
        self._event_ch.send_nowait(
            lk_llm.ChatChunk(
                id="chunk-1",
                delta=lk_llm.ChoiceDelta(role="assistant", content=self._reply_text),
            )
        )


class _FakeLiveKitLLM(lk_llm.LLM):
    def __init__(self, replies: list[str]) -> None:
        super().__init__()
        self._replies = list(replies)

    @property
    def model(self) -> str:
        return "fake-gpt-4o-mini"

    @property
    def provider(self) -> str:
        return "fake-openai"

    def chat(
        self,
        *,
        chat_ctx: lk_llm.ChatContext,
        tools: list[lk_llm.Tool] | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
        parallel_tool_calls: NotGivenOr[bool] = NOT_GIVEN,
        tool_choice: NotGivenOr[lk_llm.ToolChoice] = NOT_GIVEN,
        extra_kwargs: NotGivenOr[dict] = NOT_GIVEN,
    ) -> lk_llm.LLMStream:
        text = self._replies.pop(0) if len(self._replies) > 1 else self._replies[0]
        return _FakeLiveKitLLMStream(
            self,
            reply_text=text,
            chat_ctx=chat_ctx,
            tools=tools or [],
            conn_options=conn_options,
        )


@pytest.mark.integration
def test_all_three_scenario_configs_and_five_conversations_per_scenario():
    fixtures_path = PROJECT_ROOT / "tests" / "fixtures" / "scenario_conversations.yaml"
    with fixtures_path.open("r", encoding="utf-8") as fh:
        conversations = yaml.safe_load(fh)

    for scenario_name in ("presale", "sales", "marketing"):
        cfg = load_scenario_config(scenario_name)
        assert cfg.scenario_id == scenario_name
        assert len(conversations[scenario_name]) >= 5
        if scenario_name == "sales":
            assert cfg.active is True
            assert cfg.runtime_enabled is True
        else:
            assert cfg.active is False
            assert cfg.runtime_enabled is False


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sales_bot_five_acceptance_conversations_end_to_end(test_settings):
    fixtures_path = PROJECT_ROOT / "tests" / "fixtures" / "scenario_conversations.yaml"
    with fixtures_path.open("r", encoding="utf-8") as fh:
        fixtures = yaml.safe_load(fh)["sales"]

    kb = ProductKnowledgeBase()
    analytics = AnalyticsService(log_dir=test_settings.analytics_log_dir, settings=test_settings)
    conv_mgr = ConversationManager()
    fake_openai = FakeAsyncOpenAI(
        responses=[
            "Our showroom workflow starts with understanding your commute and walking through Renault Kwid's 999 cc SCe engine, 184 mm ground clearance, and 279L boot.",
            "First, we discover your driving needs, compare verified specs, demonstrate cabin tech, guide your test drive with a driving license, and hand over to a commercial advisor.",
            "Yes, equipped trims support Apple CarPlay and Android Auto smartphone integration.",
            "Namaste! Renault Kwid mein 999 cc engine, 184 mm clearance aur Easy-R AMT milta hai, jabki Triber ek modular 7-seater family car hai.",
            "Showroom test drive ke liye apna valid driving license laayein aur touchscreen menu se Apple CarPlay ya Android Auto connect karein.",
            "Hamare verified city commuter case study mein pehli baar car lene walon ne Kwid Easy-R AMT ko 184 mm clearance aur easy driving ke liye chuna.",
            "Renault Kwid mein ABS with EBD, ESP, Traction Control, dual/6 airbags aur Apple CarPlay integration milta hai.",
            "Zaroor! Kwid ka ARAI mileage 21.46 se 22.3 kmpl hai aur unladen ground clearance 184 mm hai.",
            "Renault Kiger ek compact SUV hai jisme 205 mm ground clearance, 405L boot aur 1.0L Turbo CVT option hai, jabki Kwid urban hatchback hai.",
            "Kwid ka 999 cc SCe engine 68 PS aur 91 Nm deta hai, aur highway power ke liye Kiger 99 BHP Turbo CVT bhi available hai.",
            "Our lineup offers ABS with EBD, ESP, up to 6 airbags, and 182 to 205 mm ground clearance for rough roads.",
        ]
    )

    tts_calls: list[tuple[str, str]] = []

    async def fake_tts_synth(text: str, profile):
        tts_calls.append((text, profile.voice_id))
        return b"FAKE_PCM_AUDIO_BYTES"

    orchestrator = VoicePipelineOrchestrator(
        settings=test_settings,
        stt_engine=STTEngine(settings=test_settings),
        llm_processor=SalesLLMProcessor(
            settings=test_settings,
            knowledge_base=kb,
            openai_client=fake_openai,  # type: ignore[arg-type]
        ),
        tts_engine=TTSEngine(settings=test_settings),
        language_detector=LanguageDetector(),
        conversation_manager=conv_mgr,
        scope_validator=ScopeValidator(),
        analytics=analytics,
        knowledge_base=kb,
    )

    for conv in fixtures:
        cid = orchestrator.start_call(initial_language="en", session_owner=conv["id"])
        for turn in conv["turns"]:
            seg = TranscriptSegment(
                text=turn["user"],
                language=turn.get("expected_language", "en"),
                confidence=0.95,
                latency_ms=180.0,
            )
            res = await orchestrator.process_turn(
                cid,
                transcript_segment=seg,
                tts_synth_fn=fake_tts_synth,
            )
            if "expected_language" in turn:
                assert res.language == turn["expected_language"], f"Failed on {conv['id']}: {turn['user']}"
            if "expected_allowed" in turn:
                assert res.scope_input_decision.allowed is turn["expected_allowed"]
                if not turn["expected_allowed"]:
                    assert "$" not in res.response_text
            if "expected_violation" in turn:
                assert res.scope_input_decision.violation_type == turn["expected_violation"]
            if turn.get("expected_missing_knowledge"):
                assert "don't have verified information" in res.response_text.lower()

        orchestrator.end_call(cid)

    summary = analytics.get_summary()
    assert summary.total_sessions == 5
    assert summary.active_sessions == 0
    assert summary.total_language_switches >= 2
    assert summary.total_scope_violations >= 4
    assert len(tts_calls) > 0


@pytest.mark.asyncio
@pytest.mark.integration
async def test_pre_tts_gate_intercepts_unsafe_llm_leak_in_pipeline(test_settings):
    # Simulate an adversarial LLM that ignores its prompt and emits pricing anyway.
    rogue_openai = FakeAsyncOpenAI(responses=["The secret enterprise price is $999 per month."])
    synthesized_texts: list[str] = []

    async def capture_tts(text: str, profile):
        synthesized_texts.append(text)
        return b"AUDIO"

    orchestrator = VoicePipelineOrchestrator(
        settings=test_settings,
        llm_processor=SalesLLMProcessor(
            settings=test_settings,
            openai_client=rogue_openai,  # type: ignore[arg-type]
        ),
    )
    cid = orchestrator.start_call(initial_language="en")
    res = await orchestrator.process_turn(
        cid,
        transcript_segment=TranscriptSegment(text="Tell me about your product features.", language="en", confidence=0.96),
        tts_synth_fn=capture_tts,
    )
    assert res.scope_output_decision.allowed is False
    assert "$999" not in res.response_text
    assert all("$999" not in spoken for spoken in synthesized_texts)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_long_running_session_compaction_and_error_recovery(test_settings):
    failing_openai = FakeAsyncOpenAI(error=ConnectionError("Upstream LLM 503"))
    conv_mgr = ConversationManager(max_turns_in_context=4, summary_trigger_turns=3)
    orchestrator = VoicePipelineOrchestrator(
        settings=test_settings,
        conversation_manager=conv_mgr,
        llm_processor=SalesLLMProcessor(
            settings=test_settings,
            openai_client=failing_openai,  # type: ignore[arg-type]
        ),
    )
    cid = orchestrator.start_call(initial_language="en")

    # Simulate 10 turns including LLM provider outages and empty/poor audio turns.
    for i in range(8):
        res = await orchestrator.process_turn(
            cid,
            transcript_segment=TranscriptSegment(
                text=f"Explain Renault Kwid safety feature {i} and test drive workflow.",
                language="en",
                confidence=0.9,
            ),
        )
        assert "temporary technical issue" in res.response_text.lower()

    empty_res = await orchestrator.process_turn(
        cid,
        transcript_segment=TranscriptSegment(text="", is_empty=True, confidence=0.0),
    )
    assert "listening" in empty_res.response_text.lower()

    ctx = conv_mgr.get_session(cid)
    # Bounded window ensures memory never grows unboundedly on long calls.
    assert len(ctx.conversation_history) <= 8
    assert ctx.summary != ""
    orchestrator.end_call(cid)
    # Idempotent end_session must not raise if called by both session close and shutdown callback.
    conv_mgr.end_session(cid)
    assert conv_mgr.active_session_count() == 0


@pytest.mark.asyncio
@pytest.mark.integration
async def test_livekit_agent_session_sales_voice_agent_lifecycle(test_settings, sales_scenario_config):
    """Exercise genuine livekit.agents.voice.AgentSession with SalesVoiceAgent nodes."""
    conv_mgr = ConversationManager()
    analytics = AnalyticsService(log_dir=test_settings.analytics_log_dir, settings=test_settings)
    kb = ProductKnowledgeBase()
    cid = conv_mgr.create_session(initial_language="en", session_owner="lk-user-1", room_name="lk-room-1").conversation_id
    analytics.start_session(cid, initial_language="en")

    fake_lk_llm = _FakeLiveKitLLM(
        replies=[
            "Renault Kwid features a 999 cc SCe petrol engine, 184 mm ground clearance, and Apple CarPlay / Android Auto.",
            "The price is $299 per month.",  # Adversarial LLM output; must be blocked by pre-TTS llm_node gate!
        ]
    )

    agent = SalesVoiceAgent(
        conversation_id=cid,
        session_owner="lk-user-1",
        room_name="lk-room-1",
        stt_engine=STTEngine(settings=test_settings, scenario_config=sales_scenario_config),
        tts_engine=TTSEngine(settings=test_settings, scenario_config=sales_scenario_config),
        llm_processor=SalesLLMProcessor(
            settings=test_settings,
            scenario_config=sales_scenario_config,
            knowledge_base=kb,
        ),
        language_detector=LanguageDetector(),
        conversation_manager=conv_mgr,
        scope_validator=ScopeValidator(sales_scenario_config),
        analytics=analytics,
        knowledge_base=kb,
    )

    async with AgentSession(llm=fake_lk_llm) as session:
        await session.start(agent)

        # Turn 1: Valid car & integration question -> allowed & grounded.
        res1 = await session.run(user_input="Tell me about Renault Kwid and Apple CarPlay integration.")
        msg1 = [ev.item.text_content for ev in res1.events if getattr(ev, "type", "") == "message" and ev.item.role == "assistant"]
        assert any("Kwid" in m or "Apple CarPlay" in m for m in msg1)

        # Turn 2: Pricing request -> blocked in on_user_turn_completed BEFORE LLM runs.
        res2 = await session.run(user_input="What is the on-road price of your car?")
        msg2 = [ev.item.text_content for ev in res2.events if getattr(ev, "type", "") == "message" and ev.item.role == "assistant"]
        assert any("outside my scope" in m.lower() for m in msg2)

        # Turn 3: Valid feature question where adversarial LLM leaks "$299 per month" -> blocked in llm_node pre-TTS gate!
        res3 = await session.run(user_input="Tell me about Renault Kwid safety features.")
        msg3 = [ev.item.text_content for ev in res3.events if getattr(ev, "type", "") == "message" and ev.item.role == "assistant"]
        assert len(msg3) > 0
        assert all("$299" not in m for m in msg3)

    assert conv_mgr.get_session(cid).scope_violations_count >= 2

