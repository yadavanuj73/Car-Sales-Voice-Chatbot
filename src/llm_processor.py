"""Sales Bot LLM processor with verified knowledge grounding, timeouts, and retries."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from livekit.agents import llm as lk_llm
from livekit.plugins import openai as lk_openai, sarvam as lk_sarvam
from openai import AsyncOpenAI

from config.settings import (
    ScenarioConfig,
    Settings,
    get_active_scenario_config,
    get_settings,
    load_system_prompt,
)
from src.models.schemas import KnowledgeQueryResult, KnowledgeStatus, LanguageCode
from src.services.knowledge_base import ProductKnowledgeBase

logger = logging.getLogger("voicebot.llm")

_CONVERSATIONAL_SMALLTALK = frozenset(
    {
        "hi",
        "hello",
        "hey",
        "namaste",
        "namaskar",
        "good morning",
        "good afternoon",
        "good evening",
        "thank you",
        "thanks",
        "shukriya",
        "dhanyavaad",
        "ok",
        "okay",
        "theek hai",
        "accha",
        "ji",
        "haan",
        "yes",
        "bye",
        "goodbye",
        "english please",
        "hindi please",
    }
)

_CONTEXTUAL_FOLLOWUP_HINTS = (
    "tell me more",
    "more details",
    "explain more",
    "elaborate",
    "aur bataiye",
    "aur samjhaiye",
    "iske baare",
    "that feature",
    "that integration",
    "that workflow",
    "continue",
    "in hindi",
    "in english",
    "hindi mein",
    "english mein",
    "switch to",
)


class LLMProviderError(RuntimeError):
    """Raised when the LLM provider fails or returns an invalid/empty response."""


@dataclass
class LLMGenerationResult:
    """Structured LLM generation result with latency and grounding metadata."""

    text: str
    model_used: str
    latency_ms: float
    ttft_ms: float
    knowledge_result: KnowledgeQueryResult
    from_knowledge_fallback: bool = False


class SalesLLMProcessor:
    """Coordinates system prompt, controlled product knowledge grounding, and OpenAI inference."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        scenario_config: ScenarioConfig | None = None,
        knowledge_base: ProductKnowledgeBase | None = None,
        openai_client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.scenario_config = scenario_config or get_active_scenario_config()
        if self.scenario_config.scenario_id != "sales":
            raise ValueError("SalesLLMProcessor only operates under active 'sales' scenario.")
        self.system_prompt = load_system_prompt("sales")
        self.knowledge_base = knowledge_base or ProductKnowledgeBase()
        self._client = openai_client

    def _get_async_client(self) -> AsyncOpenAI:
        if self._client is not None:
            return self._client
        if self.settings.llm_provider == "sarvam":
            api_key = self.settings.sarvam_api_key.get_secret_value().strip()
            if not api_key or api_key.startswith("your_"):
                raise LLMProviderError("SARVAM_API_KEY is not configured.")
            base_url = (
                "https://api.sarvam.ai/v1"
                if "conversations" in self.settings.sarvam_llm_model
                else "https://api.sarvam.ai/v2"
            )
            self._client = AsyncOpenAI(
                api_key=api_key,
                base_url=base_url,
                default_headers={"api-subscription-key": api_key},
                timeout=self.settings.llm_timeout_seconds,
                max_retries=0,
            )
            return self._client

        api_key = self.settings.openai_api_key.get_secret_value().strip()
        if not api_key or api_key.startswith("your_"):
            raise LLMProviderError("OPENAI_API_KEY is not configured.")
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "timeout": self.settings.llm_timeout_seconds,
            "max_retries": 0,  # We manage bounded retries explicitly.
        }
        if self.settings.openai_base_url:
            kwargs["base_url"] = self.settings.openai_base_url
        self._client = AsyncOpenAI(**kwargs)
        return self._client

    def build_livekit_llm(self) -> lk_llm.LLM:
        """Instantiate LiveKit LLM plugin (OpenAI or Sarvam, with fallback when configured)."""
        if self.settings.llm_provider == "sarvam":
            sv_key = self.settings.sarvam_api_key.get_secret_value().strip() or None
            kwargs_sv: dict[str, Any] = {
                "model": self.settings.sarvam_llm_model,
                "temperature": self.settings.llm_temperature,
                "max_tokens": self.settings.llm_max_tokens,
            }
            if sv_key:
                kwargs_sv["api_key"] = sv_key
            return lk_sarvam.LLM(**kwargs_sv)

        api_key = self.settings.openai_api_key.get_secret_value().strip() or None
        base_url = self.settings.openai_base_url or None
        primary_kwargs: dict[str, Any] = {
            "model": self.settings.openai_model,
            "temperature": self.settings.llm_temperature,
            "max_completion_tokens": self.settings.llm_max_tokens,
        }
        if api_key:
            primary_kwargs["api_key"] = api_key
        if base_url:
            primary_kwargs["base_url"] = base_url

        primary = lk_openai.LLM(**primary_kwargs)
        if self.settings.openai_fallback_model and self.settings.openai_fallback_model != self.settings.openai_model:
            fb_kwargs = dict(primary_kwargs)
            fb_kwargs["model"] = self.settings.openai_fallback_model
            fallback = lk_openai.LLM(**fb_kwargs)
            return lk_llm.FallbackAdapter([primary, fallback])
        return primary

    @staticmethod
    def is_smalltalk_or_followup(user_text: str) -> bool:
        """Return True for greetings, thanks, or explicit language-switch follow-ups."""
        low = user_text.strip().lower().rstrip("?.!")
        if low in _CONVERSATIONAL_SMALLTALK:
            return True
        if any(hint in low for hint in _CONTEXTUAL_FOLLOWUP_HINTS):
            return True
        return False

    def build_turn_instructions(
        self,
        *,
        language: LanguageCode,
        knowledge_result: KnowledgeQueryResult,
        conversation_summary: str = "",
    ) -> str:
        """Compose strict per-turn system instructions embedding only verified knowledge."""
        lang_directive = (
            "Respond naturally in conversational Hindi (using polite 'Aap' phrasing and crisp phrasing suitable for TTS)."
            if language == "hi"
            else "Respond naturally in polite, professional Indian English phrasing (concise 2-4 sentences)."
        )
        parts = [
            self.system_prompt,
            "",
            f"ACTIVE RESPONSE LANGUAGE: {language}",
            lang_directive,
        ]
        if conversation_summary:
            parts.append(f"CONVERSATION CONTEXT SUMMARY: {conversation_summary}")

        if knowledge_result.status == KnowledgeStatus.VERIFIED and knowledge_result.context_text:
            parts.append("VERIFIED PRODUCT KNOWLEDGE FOR THIS TURN (USE ONLY THESE FACTS):")
            parts.append(knowledge_result.context_text)
        elif knowledge_result.status == KnowledgeStatus.MISSING:
            parts.append(
                "VERIFIED PRODUCT KNOWLEDGE STATUS: MISSING. Do NOT invent features. "
                f"If the caller asked about a specific unverified feature, respond with: "
                f"\"{knowledge_result.fallback_message(language)}\""
            )
        elif knowledge_result.status == KnowledgeStatus.UNAPPROVED:
            parts.append(
                "VERIFIED PRODUCT KNOWLEDGE STATUS: UNAPPROVED. Refuse politely without fabricating claims."
            )

        return "\n".join(parts)

    async def generate_response(
        self,
        user_text: str,
        *,
        language: LanguageCode = "en",
        history_messages: list[dict[str, str]] | None = None,
        conversation_summary: str = "",
        context_entities: list[str] | None = None,
        max_retries: int = 1,
    ) -> LLMGenerationResult:
        """Generate a grounded Sales Bot response using KnowledgeBase + OpenAI with timeout & retry."""
        t0 = time.perf_counter()
        knowledge_result = self.knowledge_base.query(
            user_text,
            language=language,
            context_entities=context_entities,
        )

        # Deterministic anti-hallucination guard when topic is missing or unapproved
        # and the turn is not a simple greeting / language-switch / contextual follow-up.
        if knowledge_result.status == KnowledgeStatus.UNAPPROVED:
            return LLMGenerationResult(
                text=knowledge_result.fallback_message(language),
                model_used="knowledge_guard",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                ttft_ms=0.0,
                knowledge_result=knowledge_result,
                from_knowledge_fallback=True,
            )

        if knowledge_result.status == KnowledgeStatus.MISSING and not self.is_smalltalk_or_followup(user_text):
            return LLMGenerationResult(
                text=knowledge_result.fallback_message(language),
                model_used="knowledge_guard",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                ttft_ms=0.0,
                knowledge_result=knowledge_result,
                from_knowledge_fallback=True,
            )

        system_instructions = self.build_turn_instructions(
            language=language,
            knowledge_result=knowledge_result,
            conversation_summary=conversation_summary,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_instructions}]
        if history_messages:
            for m in history_messages:
                if m.get("role") in ("user", "assistant", "system") and m.get("content"):
                    messages.append({"role": m["role"], "content": m["content"]})
        if not history_messages or history_messages[-1].get("content") != user_text:
            messages.append({"role": "user", "content": user_text})

        client = self._get_async_client()
        if self.settings.llm_provider == "sarvam":
            models_to_try = [self.settings.sarvam_llm_model]
        else:
            models_to_try = [self.settings.openai_model]
            if (
                self.settings.openai_fallback_model
                and self.settings.openai_fallback_model != self.settings.openai_model
            ):
                models_to_try.append(self.settings.openai_fallback_model)

        last_exc: Exception | None = None
        for model_name in models_to_try:
            for attempt in range(max_retries + 1):
                call_start = time.perf_counter()
                try:
                    text, ttft_ms = await asyncio.wait_for(
                        self._stream_openai_completion(client, model_name, messages),
                        timeout=self.settings.llm_timeout_seconds,
                    )
                    if not text.strip():
                        raise LLMProviderError(f"Empty completion returned by model '{model_name}'.")
                    total_ms = (time.perf_counter() - call_start) * 1000.0
                    return LLMGenerationResult(
                        text=text.strip(),
                        model_used=model_name,
                        latency_ms=round(total_ms, 3),
                        ttft_ms=round(ttft_ms, 3),
                        knowledge_result=knowledge_result,
                        from_knowledge_fallback=False,
                    )
                except asyncio.TimeoutError as exc:
                    last_exc = exc
                    logger.warning(
                        "LLM timeout for model=%s attempt=%d/%d",
                        model_name,
                        attempt + 1,
                        max_retries + 1,
                    )
                except Exception as exc:
                    last_exc = exc
                    logger.warning(
                        "LLM error for model=%s attempt=%d/%d: %s",
                        model_name,
                        attempt + 1,
                        max_retries + 1,
                        exc,
                    )
                if attempt < max_retries:
                    await asyncio.sleep(min(0.2 * (2**attempt), 1.0))

        raise LLMProviderError(
            f"All LLM attempts failed ({', '.join(models_to_try)}): {last_exc}"
        ) from last_exc

    async def _stream_openai_completion(
        self,
        client: AsyncOpenAI,
        model_name: str,
        messages: list[dict[str, str]],
    ) -> tuple[str, float]:
        t_start = time.perf_counter()
        ttft_ms = 0.0
        chunks: list[str] = []

        stream: AsyncIterator[Any] = await client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            stream=True,
        )
        async for chunk in stream:
            choices = getattr(chunk, "choices", None)
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            content = getattr(delta, "content", None) if delta else None
            if content:
                if not chunks:
                    ttft_ms = (time.perf_counter() - t_start) * 1000.0
                chunks.append(content)

        return "".join(chunks), ttft_ms

    @staticmethod
    def service_unavailable_message(language: LanguageCode = "en") -> str:
        """Honest graceful spoken error response when external LLM fails."""
        if language == "hi":
            return (
                "Maaf kijiye, abhi response generate karne mein technical dikkat aa rahi hai. "
                "Kripaya kuch der baad dobara koshish karein."
            )
        return (
            "I'm sorry, I'm experiencing a temporary technical issue generating a response right now. "
            "Please try asking again in a moment."
        )
