"""Text-to-Speech engine supporting Indian English and Hindi neural voices."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any, Awaitable, Callable

from livekit.agents import tts
from livekit.plugins import elevenlabs, sarvam

from config.settings import ScenarioConfig, Settings, get_active_scenario_config, get_settings
from src.models.schemas import LanguageCode, TTSVoiceProfile

logger = logging.getLogger("voicebot.tts")

_MARKDOWN_RE = re.compile(r"[*_`#>]+")
_MULTI_SPACE_RE = re.compile(r"\s+")


class TTSProviderError(RuntimeError):
    """Raised when TTS synthesis fails after bounded retries."""


class TTSEngine:
    """Manages Indian English and Hindi TTS voice profiles and live mid-call switching."""

    def __init__(
        self,
        settings: Settings | None = None,
        scenario_config: ScenarioConfig | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scenario_config = scenario_config or get_active_scenario_config()
        self._active_language: LanguageCode = "en"
        self._tts_instance: tts.TTS | None = None

    def get_voice_profile(self, language: LanguageCode) -> TTSVoiceProfile:
        """Resolve exact provider voice configuration for Indian English or Hindi."""
        tts_cfg = self.scenario_config.tts
        if self.settings.tts_provider == "sarvam":
            sv_cfg = tts_cfg.get("sarvam", {})
            voice_entry = sv_cfg.get("voices", {}).get(language, {})
            speaker = (
                self.settings.sarvam_voice_hi
                if language == "hi"
                else self.settings.sarvam_voice_en
            )
            return TTSVoiceProfile(
                provider="sarvam",
                language=language,
                voice_id=speaker,
                voice_name=speaker,
                model=self.settings.sarvam_tts_model,
                accent="hi-IN" if language == "hi" else "en-IN",
                language_code_bcp47="hi-IN" if language == "hi" else "en-IN",
                speech_rate=float(voice_entry.get("pace", 1.0)),
            )

        # Default: ElevenLabs Indian English & Hindi voices with eleven_flash_v2_5.
        el_cfg = tts_cfg.get("elevenlabs", {})
        voice_entry = el_cfg.get("voices", {}).get(language, {})
        voice_id = (
            self.settings.elevenlabs_voice_id_hi
            if language == "hi"
            else self.settings.elevenlabs_voice_id_en
        )
        return TTSVoiceProfile(
            provider="elevenlabs",
            language=language,
            voice_id=voice_id,
            voice_name=str(
                voice_entry.get(
                    "voice_name",
                    "Anika (Hindi / Indian)" if language == "hi" else "Raju (Indian English)",
                )
            ),
            model=self.settings.elevenlabs_model,
            accent="hi-IN" if language == "hi" else "en-IN",
            language_code_bcp47=language,
            speech_rate=float(voice_entry.get("speed", self.settings.elevenlabs_speech_speed)),
            stability=float(voice_entry.get("stability", self.settings.elevenlabs_stability)),
            similarity_boost=float(
                voice_entry.get("similarity_boost", self.settings.elevenlabs_similarity_boost)
            ),
            style=float(voice_entry.get("style", self.settings.elevenlabs_style)),
            use_speaker_boost=bool(voice_entry.get("use_speaker_boost", True)),
        )

    def build_livekit_tts(self, initial_language: LanguageCode = "en") -> tts.TTS:
        """Build configured LiveKit TTS plugin for the initial session language."""
        self._active_language = initial_language
        profile = self.get_voice_profile(initial_language)

        if profile.provider == "sarvam":
            api_key = self.settings.sarvam_api_key.get_secret_value().strip() or None
            plugin: tts.TTS = sarvam.TTS(
                target_language_code=profile.language_code_bcp47,
                model=profile.model,
                speaker=profile.voice_id,
                pace=profile.speech_rate,
                api_key=api_key,
            )
            self._tts_instance = plugin
            return plugin

        api_key = self.settings.elevenlabs_api_key.get_secret_value().strip() or None
        el_kwargs: dict[str, Any] = {
            "voice_id": profile.voice_id,
            "model": profile.model,
            "language": profile.language_code_bcp47,
            "voice_settings": elevenlabs.VoiceSettings(
                stability=profile.stability,
                similarity_boost=profile.similarity_boost,
                style=profile.style,
                speed=profile.speech_rate,
                use_speaker_boost=profile.use_speaker_boost,
            ),
            "apply_text_normalization": "auto",
        }
        if api_key:
            el_kwargs["api_key"] = api_key
        plugin = elevenlabs.TTS(**el_kwargs)
        self._tts_instance = plugin
        return plugin

    def switch_language(
        self,
        language: LanguageCode,
        *,
        tts_plugin: tts.TTS | None = None,
    ) -> TTSVoiceProfile:
        """Update active TTS voice & prosody dynamically when session language changes."""
        profile = self.get_voice_profile(language)
        target_tts = tts_plugin or self._tts_instance
        self._active_language = language

        if target_tts is None:
            return profile

        if isinstance(target_tts, elevenlabs.TTS):
            target_tts.update_options(
                voice_id=profile.voice_id,
                language=profile.language_code_bcp47,
                voice_settings=elevenlabs.VoiceSettings(
                    stability=profile.stability,
                    similarity_boost=profile.similarity_boost,
                    style=profile.style,
                    speed=profile.speech_rate,
                    use_speaker_boost=profile.use_speaker_boost,
                ),
            )
        elif isinstance(target_tts, sarvam.TTS):
            target_tts.update_options(
                target_language_code=profile.language_code_bcp47,
                speaker=profile.voice_id,
                pace=profile.speech_rate,
            )
        elif hasattr(target_tts, "update_options"):
            target_tts.update_options(language=profile.language_code_bcp47)  # type: ignore[call-arg]

        logger.info(
            "Updated TTS voice profile",
            extra={
                "provider": profile.provider,
                "language": language,
                "voice_id": profile.voice_id,
                "accent": profile.accent,
            },
        )
        return profile

    @staticmethod
    def prepare_text_for_speech(text: str) -> str:
        """Clean markdown artifacts and normalize punctuation for natural Indian speech synthesis."""
        cleaned = _MARKDOWN_RE.sub("", text or "")
        cleaned = cleaned.replace("—", ", ").replace("–", ", ")
        cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
        return cleaned

    @staticmethod
    def estimate_speech_duration_seconds(text: str, *, target_wpm: float = 155.0) -> float:
        """Estimate speech duration at Indian English target pace (150-160 WPM)."""
        words = len((text or "").split())
        if words == 0:
            return 0.0
        return round((words / target_wpm) * 60.0, 3)

    async def synthesize_with_retry(
        self,
        synth_fn: Callable[[str, TTSVoiceProfile], Awaitable[bytes]],
        text: str,
        *,
        language: LanguageCode = "en",
        max_retries: int = 2,
    ) -> tuple[bytes, float, TTSVoiceProfile]:
        """Execute an async synthesis callable with timeout, bounded retry, and latency tracking."""
        prepared = self.prepare_text_for_speech(text)
        profile = self.get_voice_profile(language)
        last_exc: Exception | None = None

        for attempt in range(max_retries + 1):
            t0 = time.perf_counter()
            try:
                audio = await asyncio.wait_for(
                    synth_fn(prepared, profile),
                    timeout=self.settings.tts_timeout_seconds,
                )
                latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
                if not audio:
                    raise TTSProviderError("TTS provider returned empty audio buffer.")
                return audio, latency_ms, profile
            except asyncio.TimeoutError as exc:
                last_exc = exc
                logger.warning("TTS timeout on attempt %d/%d", attempt + 1, max_retries + 1)
            except Exception as exc:
                last_exc = exc
                logger.warning("TTS failure on attempt %d/%d: %s", attempt + 1, max_retries + 1, exc)
            if attempt < max_retries:
                await asyncio.sleep(min(0.2 * (2**attempt), 1.0))

        raise TTSProviderError(
            f"TTS synthesis failed after {max_retries + 1} attempts: {last_exc}"
        ) from last_exc
