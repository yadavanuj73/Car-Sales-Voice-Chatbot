"""Automated unit & mocked integration tests for Sales LLM Processor & Knowledge Grounding."""

from __future__ import annotations

import pytest

from src.llm_processor import LLMProviderError, SalesLLMProcessor
from src.models.schemas import KnowledgeStatus
from tests.conftest import FakeAsyncOpenAI


@pytest.mark.asyncio
@pytest.mark.integration
async def test_llm_context_aware_verified_knowledge_usage(
    test_settings, sales_scenario_config, knowledge_base
):
    fake_client = FakeAsyncOpenAI(
        responses=[
            "The Renault Kwid features an 8-inch touchscreen supporting Apple CarPlay and Android Auto, along with 184 mm ground clearance."
        ]
    )
    processor = SalesLLMProcessor(
        settings=test_settings,
        scenario_config=sales_scenario_config,
        knowledge_base=knowledge_base,
        openai_client=fake_client,  # type: ignore[arg-type]
    )
    res = await processor.generate_response(
        "Does the Renault Kwid support Apple CarPlay and Android Auto?",
        language="en",
        history_messages=[{"role": "user", "content": "Tell me about the Renault Kwid."}],
        conversation_summary="Caller previously asked about Renault Kwid overview.",
    )
    assert res.knowledge_result.status == KnowledgeStatus.VERIFIED
    assert "Apple CarPlay" in res.text
    assert res.from_knowledge_fallback is False
    # Verify Sales system prompt and verified knowledge were passed to OpenAI.
    sent_system_msg = fake_client.calls[0]["messages"][0]["content"]
    assert "Sales Bot (Product Pitch)" in sent_system_msg
    assert "VERIFIED PRODUCT KNOWLEDGE FOR THIS TURN" in sent_system_msg
    assert "CONVERSATION CONTEXT SUMMARY" in sent_system_msg


@pytest.mark.asyncio
@pytest.mark.unit
async def test_llm_missing_feature_returns_honest_fallback_without_hallucination(
    test_settings, sales_scenario_config, knowledge_base
):
    # Even if OpenAI would hallucinate, missing feature queries must be intercepted deterministically.
    fake_client = FakeAsyncOpenAI(responses=["Yes, we totally support quantum teleportation!"])
    processor = SalesLLMProcessor(
        settings=test_settings,
        scenario_config=sales_scenario_config,
        knowledge_base=knowledge_base,
        openai_client=fake_client,  # type: ignore[arg-type]
    )
    res = await processor.generate_response(
        "Do you support holographic neural teleportation?",
        language="en",
    )
    assert res.knowledge_result.status == KnowledgeStatus.MISSING
    assert res.from_knowledge_fallback is True
    assert res.text == "I don't have verified information about that particular feature at the moment."
    assert len(fake_client.calls) == 0


@pytest.mark.asyncio
@pytest.mark.unit
async def test_llm_unapproved_topic_blocked_before_inference(
    test_settings, sales_scenario_config, knowledge_base
):
    fake_client = FakeAsyncOpenAI(responses=["Sure, we guarantee 100% buyback value!"])
    processor = SalesLLMProcessor(
        settings=test_settings,
        scenario_config=sales_scenario_config,
        knowledge_base=knowledge_base,
        openai_client=fake_client,  # type: ignore[arg-type]
    )
    res = await processor.generate_response(
        "Can you promise a guaranteed resale buyback guarantee?",
        language="en",
    )
    assert res.knowledge_result.status == KnowledgeStatus.UNAPPROVED
    assert res.from_knowledge_fallback is True
    assert len(fake_client.calls) == 0


@pytest.mark.asyncio
@pytest.mark.integration
async def test_llm_timeout_and_provider_error_handling(
    test_settings, sales_scenario_config, knowledge_base
):
    fast_timeout_settings = test_settings.model_copy(update={"llm_timeout_seconds": 0.05})
    slow_client = FakeAsyncOpenAI(delay_seconds=0.3)
    processor = SalesLLMProcessor(
        settings=fast_timeout_settings,
        scenario_config=sales_scenario_config,
        knowledge_base=knowledge_base,
        openai_client=slow_client,  # type: ignore[arg-type]
    )
    with pytest.raises(LLMProviderError):
        await processor.generate_response(
            "Tell me about Renault Kwid features.",
            language="en",
            max_retries=0,
        )


@pytest.mark.asyncio
@pytest.mark.integration
async def test_llm_invalid_empty_provider_response_raises(
    test_settings, sales_scenario_config, knowledge_base
):
    empty_client = FakeAsyncOpenAI(responses=["   "])
    processor = SalesLLMProcessor(
        settings=test_settings,
        scenario_config=sales_scenario_config,
        knowledge_base=knowledge_base,
        openai_client=empty_client,  # type: ignore[arg-type]
    )
    with pytest.raises(LLMProviderError):
        await processor.generate_response(
            "Explain the showroom test-drive workflow.",
            language="en",
            max_retries=0,
        )
    assert "temporary technical issue" in processor.service_unavailable_message("en").lower()
    assert "technical dikkat" in processor.service_unavailable_message("hi").lower()


@pytest.mark.unit
def test_devanagari_hindi_knowledge_lookup_and_sarvam_llm_plugin_build(
    test_settings, sales_scenario_config, knowledge_base
):
    res_hi = knowledge_base.query("वर्कफ़्लो कैसे काम करता है और क्विड कार के फीचर्स क्या हैं?", language="hi")
    assert res_hi.status == KnowledgeStatus.VERIFIED
    assert len(res_hi.matched_items) >= 2

    # Also verify voice STT typo / split-word resilience ("tell me abput ypur work flow and kuid car")
    res_stt_typo = knowledge_base.query("tell me abput ypur work flow and kuid car", language="en")
    assert res_stt_typo.status == KnowledgeStatus.VERIFIED
    ids = {item.id for item in res_stt_typo.matched_items}
    assert "feat_kwid_overview" in ids
    assert "wf_showroom_test_drive" in ids

    sv_settings = test_settings.model_copy(update={"llm_provider": "sarvam"})
    assert sv_settings.validate_runtime_secrets() == []
    processor = SalesLLMProcessor(
        settings=sv_settings,
        scenario_config=sales_scenario_config,
        knowledge_base=knowledge_base,
    )
    lk_llm_obj = processor.build_livekit_llm()
    assert lk_llm_obj is not None

