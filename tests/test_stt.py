"""Automated unit & mocked integration tests for STT Engine (English, Hindi, noise, errors)."""

from __future__ import annotations

import asyncio

import pytest
from livekit.agents import stt

from src.stt_engine import STTEngine, STTProviderError


@pytest.mark.unit
def test_stt_english_recognition_normalization(test_settings, sales_scenario_config):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)
    event = stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[
            stt.SpeechData(
                language="en-IN",
                text="Please explain your product features and integrations.",
                confidence=0.94,
            )
        ],
    )
    segment = engine.normalize_speech_event(event, latency_ms=240.0)
    assert segment.is_empty is False
    assert segment.is_low_confidence is False
    assert segment.language == "en-IN"
    assert segment.confidence == pytest.approx(0.94)
    assert "product features" in segment.text
    assert segment.latency_ms == pytest.approx(240.0)


@pytest.mark.unit
def test_stt_hindi_recognition_normalization(test_settings, sales_scenario_config):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)
    event = stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[
            stt.SpeechData(
                language="hi",
                text="नमस्ते, कृपया अपने प्रोडक्ट के फीचर्स बताइए।",
                confidence=0.91,
            )
        ],
    )
    segment = engine.normalize_speech_event(event, latency_ms=310.0)
    assert segment.is_empty is False
    assert segment.is_low_confidence is False
    assert segment.language == "hi"
    assert "प्रोडक्ट" in segment.text


@pytest.mark.unit
def test_stt_empty_input_and_no_speech(test_settings, sales_scenario_config):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)

    no_alts = stt.SpeechEvent(type=stt.SpeechEventType.END_OF_SPEECH, alternatives=[])
    seg_no_alts = engine.normalize_speech_event(no_alts)
    assert seg_no_alts.is_empty is True
    assert seg_no_alts.quality_warning == "no_speech_alternatives"

    filler_only = stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[stt.SpeechData(language="en", text="uhh... hmm...", confidence=0.8)],
    )
    seg_filler = engine.normalize_speech_event(filler_only)
    assert seg_filler.is_empty is True
    assert seg_filler.quality_warning == "silence_or_background_noise_only"
    assert "listening" in engine.no_speech_prompt("en").lower()
    assert "sun raha" in engine.no_speech_prompt("hi").lower()


@pytest.mark.unit
def test_stt_poor_audio_low_confidence(test_settings, sales_scenario_config):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)
    event = stt.SpeechEvent(
        type=stt.SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[stt.SpeechData(language="en", text="mumble", confidence=0.22)],
    )
    segment = engine.normalize_speech_event(event)
    assert segment.is_empty is False
    assert segment.is_low_confidence is True
    assert segment.quality_warning == "poor_audio_low_confidence"
    assert "repeat" in engine.poor_audio_clarification("en").lower()
    assert "dobara" in engine.poor_audio_clarification("hi").lower()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_stt_bounded_retry_recovers_from_transient_error(test_settings, sales_scenario_config):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)
    attempts = {"count": 0}

    async def flaky_stt():
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ConnectionError("Transient Deepgram WebSocket drop")
        return stt.SpeechEvent(
            type=stt.SpeechEventType.FINAL_TRANSCRIPT,
            alternatives=[stt.SpeechData(language="en", text="Product overview", confidence=0.95)],
        )

    seg = await engine.recognize_with_retry(flaky_stt, max_retries=2)
    assert attempts["count"] == 2
    assert seg.text == "Product overview"
    assert seg.is_empty is False


@pytest.mark.asyncio
@pytest.mark.integration
async def test_stt_provider_persistent_failure_raises_without_faking_success(
    test_settings, sales_scenario_config
):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)

    async def failing_stt():
        raise TimeoutError("STT socket timed out")

    with pytest.raises(STTProviderError):
        await engine.recognize_with_retry(failing_stt, max_retries=1, timeout_seconds=0.2)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_stt_timeout_enforced(test_settings, sales_scenario_config):
    engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)

    async def slow_stt():
        await asyncio.sleep(0.5)
        return stt.SpeechEvent(type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[])

    with pytest.raises(STTProviderError):
        await engine.recognize_with_retry(slow_stt, max_retries=0, timeout_seconds=0.05)


@pytest.mark.unit
def test_stt_plugin_instantiation_deepgram_and_sarvam(test_settings, sales_scenario_config):
    dg_engine = STTEngine(settings=test_settings, scenario_config=sales_scenario_config)
    dg_stt = dg_engine.build_livekit_stt()
    assert dg_stt is not None

    sarvam_settings = test_settings.model_copy(update={"stt_provider": "sarvam"})
    sv_engine = STTEngine(settings=sarvam_settings, scenario_config=sales_scenario_config)
    sv_stt = sv_engine.build_livekit_stt()
    assert sv_stt is not None
