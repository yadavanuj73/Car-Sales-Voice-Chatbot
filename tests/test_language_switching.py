"""Automated tests for bilingual English/Hindi/Hinglish detection, switching, and voice profiles."""

from __future__ import annotations

import pytest

from src.tts_engine import TTSEngine


@pytest.mark.unit
def test_english_to_hindi_explicit_and_natural_switch(language_detector):
    res_explicit = language_detector.detect(
        "Please switch to Hindi now.",
        current_language="en",
    )
    assert res_explicit.language == "hi"
    assert res_explicit.switch_requested is True
    assert res_explicit.switch_executed is True
    assert res_explicit.detection_latency_ms < 100.0

    res_natural = language_detector.detect(
        "Kya aap mujhe product ke features ke baare mein samjha sakte hain?",
        current_language="en",
    )
    assert res_natural.language == "hi"
    assert res_natural.switch_executed is True
    assert res_natural.detection_latency_ms < 100.0


@pytest.mark.unit
def test_hindi_to_english_switch_and_devanagari(language_detector):
    res_devanagari = language_detector.detect(
        "नमस्ते, कृपया इस प्लेटफॉर्म के मुख्य फीचर्स समझाइए।",
        current_language="en",
    )
    assert res_devanagari.language == "hi"
    assert res_devanagari.confidence >= 0.85

    res_to_en = language_detector.detect(
        "English please, I want to know how webhooks work.",
        current_language="hi",
    )
    assert res_to_en.language == "en"
    assert res_to_en.switch_requested is True
    assert res_to_en.switch_executed is True


@pytest.mark.unit
def test_single_word_anti_flip_guard(language_detector):
    # Single Hindi greeting inside an English sentence must NOT flip session to Hindi.
    res_en = language_detector.detect(
        "Namaste, could you explain your technical architecture and integrations?",
        current_language="en",
    )
    assert res_en.language == "en"
    assert res_en.switch_executed is False

    # Single English technical noun inside a Hindi sentence must NOT flip session to English.
    res_hi = language_detector.detect(
        "Aapka platform Google Calendar integration kaise karta hai?",
        current_language="hi",
    )
    assert res_hi.language == "hi"
    assert res_hi.switch_executed is False


@pytest.mark.unit
def test_ambiguous_input_asks_clarification(language_detector):
    res_ambig = language_detector.detect(
        "Hindi or English?",
        current_language="en",
    )
    assert res_ambig.needs_clarification is True
    assert res_ambig.clarification_message is not None
    assert "English" in res_ambig.clarification_message
    assert "Hindi" in res_ambig.clarification_message

    res_short = language_detector.detect(
        "hmm",
        current_language="en",
        stt_confidence=0.40,
    )
    assert res_short.needs_clarification is True


@pytest.mark.unit
def test_context_preservation_and_repeated_switching(conversation_manager, language_detector):
    cid = conversation_manager.create_session(initial_language="en").conversation_id
    conversation_manager.add_turn(
        cid,
        role="user",
        content="Tell me about Renault Kwid Apple CarPlay integration for city driving.",
        language="en",
    )
    # Switch En -> Hi
    r1 = language_detector.detect("Hindi mein baat karein.", current_language="en")
    assert r1.language == "hi"
    conversation_manager.add_turn(
        cid,
        role="user",
        content="Hindi mein baat karein, kya Android Auto aur Triber bhi available hai?",
        language=r1.language,
    )
    # Switch Hi -> En
    r2 = language_detector.detect("Switch back to English please.", current_language="hi")
    assert r2.language == "en"
    ctx = conversation_manager.add_turn(
        cid,
        role="user",
        content="Can you share a family car showcase case study?",
        language=r2.language,
    )
    assert ctx.language_history == ["en", "hi", "en"]
    assert ctx.language_switches == 2
    assert "renault kwid" in ctx.entities_extracted.get("car_models", [])
    assert "triber" in ctx.entities_extracted.get("car_models", [])
    assert "apple carplay" in ctx.entities_extracted.get("integrations", [])
    assert "android auto" in ctx.entities_extracted.get("integrations", [])
    assert "city" in ctx.entities_extracted.get("use_cases", [])
    assert ctx.turn_count == 3


@pytest.mark.unit
def test_tts_voice_selection_indian_english_and_hindi(test_settings, sales_scenario_config):
    tts_engine = TTSEngine(settings=test_settings, scenario_config=sales_scenario_config)
    tts_engine.build_livekit_tts("en")

    en_profile = tts_engine.get_voice_profile("en")
    assert en_profile.provider == "elevenlabs"
    assert en_profile.accent == "en-IN"
    assert en_profile.voice_id == test_settings.elevenlabs_voice_id_en
    assert en_profile.speech_rate == pytest.approx(0.98)

    hi_profile = tts_engine.switch_language("hi")
    assert hi_profile.accent == "hi-IN"
    assert hi_profile.voice_id == test_settings.elevenlabs_voice_id_hi

    # Also verify Sarvam Indian voice profiles resolve properly.
    sv_settings = test_settings.model_copy(update={"tts_provider": "sarvam"})
    sv_tts = TTSEngine(settings=sv_settings, scenario_config=sales_scenario_config)
    assert sv_tts.get_voice_profile("en").language_code_bcp47 == "en-IN"
    assert sv_tts.get_voice_profile("en").voice_id == "simran_en_sales"
    assert sv_tts.get_voice_profile("hi").language_code_bcp47 == "hi-IN"
    assert sv_tts.get_voice_profile("hi").voice_id == "simran_hi_sales"
