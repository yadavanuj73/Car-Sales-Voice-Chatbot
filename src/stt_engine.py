"""Streaming Speech-to-Text engine supporting Deepgram Nova-3 and Sarvam Saaras v4."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Awaitable, Callable

from livekit.agents import stt
from livekit.plugins import deepgram, sarvam

from config.settings import ScenarioConfig, Settings, get_active_scenario_config, get_settings
from src.models.schemas import LanguageCode, TranscriptSegment

logger = logging.getLogger("voicebot.stt")

_FILLER_ONLY_RE = re.compile(
    r"^(?:[\s.,!?]*(?:uh+|um+|hmm+|ah+|er+|mm+))+[\s.,!?]*$", re.I
)


class STTProviderError(RuntimeError):
    """Raised when an STT provider fails after bounded retries."""


class STTEngine:
    """Manages LiveKit STT plugin configuration, transcript normalization, and error handling."""

    def __init__(
        self,
        settings: Settings | None = None,
        scenario_config: ScenarioConfig | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scenario_config = scenario_config or get_active_scenario_config()
        stt_cfg = self.scenario_config.stt
        self.min_confidence: float = float(
            stt_cfg.get("deepgram", {}).get("min_confidence", 0.45)
        )

    def build_livekit_stt(self) -> stt.STT:
        """Instantiate the configured LiveKit STT plugin (with FallbackAdapter if multi-keyed)."""
        primary = self._create_provider_stt(self.settings.stt_provider)

        # Configure automatic failover when secondary STT credentials are present.
        secondary_provider = "sarvam" if self.settings.stt_provider == "deepgram" else "deepgram"
        if self._has_credentials(secondary_provider):
            try:
                secondary = self._create_provider_stt(secondary_provider)
                return stt.FallbackAdapter([primary, secondary])
            except Exception as exc:  # pragma: no cover - defensive fallback guard
                logger.warning("Could not attach secondary STT fallback (%s): %s", secondary_provider, exc)
        return primary

    def _has_credentials(self, provider: str) -> bool:
        if provider == "deepgram":
            key = self.settings.deepgram_api_key.get_secret_value().strip()
            return bool(key and not key.startswith("your_"))
        if provider == "sarvam":
            key = self.settings.sarvam_api_key.get_secret_value().strip()
            return bool(key and not key.startswith("your_"))
        return False

    def _create_provider_stt(self, provider: str) -> stt.STT:
        if provider == "sarvam":
            api_key = self.settings.sarvam_api_key.get_secret_value().strip() or None
            return sarvam.STTRealtime(
                model=self.settings.sarvam_stt_model,
                language="auto",
                mode="transcribe",
                stream_type="fast",
                api_key=api_key,
            )

        # Default: Deepgram Nova-3 multilingual streaming STT (en + hi).
        api_key = self.settings.deepgram_api_key.get_secret_value().strip() or None
        dg_kwargs: dict[str, Any] = {
            "model": self.settings.deepgram_model,
            "language": self.settings.deepgram_language,
            "interim_results": True,
            "punctuate": True,
            "smart_format": True,
            "endpointing_ms": self.settings.deepgram_endpointing_ms,
            "utterance_end_ms": self.settings.deepgram_utterance_end_ms,
            "vad_events": True,
            "filler_words": False,
        }
        if api_key:
            dg_kwargs["api_key"] = api_key
        if (
            self.settings.deepgram_language == "multi"
            and self.settings.deepgram_model in ("nova-3", "nova-3-general")
            and self.settings.deepgram_language_hints_list
        ):
            dg_kwargs["language_hint"] = self.settings.deepgram_language_hints_list
        return deepgram.STT(**dg_kwargs)

    def normalize_speech_event(
        self,
        event: stt.SpeechEvent,
        *,
        latency_ms: float = 0.0,
    ) -> TranscriptSegment:
        """Convert a LiveKit SpeechEvent into a normalized TranscriptSegment with quality checks."""
        is_final = event.type in (
            stt.SpeechEventType.FINAL_TRANSCRIPT,
            stt.SpeechEventType.END_OF_SPEECH,
        )
        if not event.alternatives:
            return TranscriptSegment(
                text="",
                language="en",
                confidence=0.0,
                is_final=is_final,
                speech_final=is_final,
                latency_ms=round(latency_ms, 3),
                provider=self.settings.stt_provider,
                is_empty=True,
                is_low_confidence=False,
                quality_warning="no_speech_alternatives",
            )

        best = event.alternatives[0]
        raw_text = (best.text or "").strip()
        lang_str = str(best.language) if best.language else "en"
        confidence = float(best.confidence) if best.confidence is not None else 0.0

        if not raw_text or _FILLER_ONLY_RE.match(raw_text):
            return TranscriptSegment(
                text="",
                language=lang_str,
                confidence=confidence,
                is_final=is_final,
                speech_final=is_final,
                latency_ms=round(latency_ms, 3),
                provider=self.settings.stt_provider,
                is_empty=True,
                is_low_confidence=False,
                quality_warning="silence_or_background_noise_only",
            )

        is_low_conf = 0.0 < confidence < self.min_confidence
        warning = "poor_audio_low_confidence" if is_low_conf else None
        return TranscriptSegment(
            text=raw_text,
            language=lang_str,
            confidence=confidence,
            is_final=is_final,
            speech_final=is_final,
            latency_ms=round(latency_ms, 3),
            provider=self.settings.stt_provider,
            is_empty=False,
            is_low_confidence=is_low_conf,
            quality_warning=warning,
        )

    @staticmethod
    def poor_audio_clarification(language: LanguageCode = "en") -> str:
        """Return polite localized prompt when audio quality is too low or unclear."""
        if language == "hi":
            return (
                "Maaf kijiye, background shor ya network ki wajah se aapki awaaz saaf sunai nahi di. "
                "Kya aap apna sawal dobara bol sakte hain?"
            )
        return (
            "I'm sorry, I couldn't hear that clearly due to background noise or audio quality. "
            "Could you please repeat your question?"
        )

    @staticmethod
    def no_speech_prompt(language: LanguageCode = "en") -> str:
        """Return polite prompt when no speech is detected on a turn."""
        if language == "hi":
            return "Main sun raha hoon—kripaya bataiye aap product ke kis feature ke baare mein jaanna chahenge."
        return "I'm listening—please let me know which product feature or workflow you would like to explore."

    async def recognize_with_retry(
        self,
        recognize_fn: Callable[[], Awaitable[stt.SpeechEvent]],
        *,
        max_retries: int = 2,
        timeout_seconds: float | None = None,
    ) -> TranscriptSegment:
        """Execute an async STT call with bounded retries, timeout, and exponential backoff."""
        timeout = timeout_seconds or self.settings.stt_timeout_seconds
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                event = await asyncio.wait_for(recognize_fn(), timeout=timeout)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return self.normalize_speech_event(event, latency_ms=latency_ms)
            except asyncio.TimeoutError as exc:
                last_exc = exc
                logger.warning("STT timeout on attempt %d/%d", attempt + 1, max_retries + 1)
            except Exception as exc:
                last_exc = exc
                logger.warning("STT provider error on attempt %d/%d: %s", attempt + 1, max_retries + 1, exc)

            if attempt < max_retries:
                await asyncio.sleep(min(0.25 * (2**attempt), 1.5))

        raise STTProviderError(
            f"STT recognition failed after {max_retries + 1} attempts: {last_exc}"
        ) from last_exc
