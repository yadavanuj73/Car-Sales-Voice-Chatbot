"""Shared pytest fixtures, isolated test settings, and deterministic provider mocks."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from config.settings import Settings, get_active_scenario_config
from src.conversation_manager import ConversationManager
from src.language_detector import LanguageDetector
from src.scope_validator import ScopeValidator
from src.services.analytics import AnalyticsService
from src.services.knowledge_base import ProductKnowledgeBase


class FakeStreamChunk:
    """Minimal OpenAI-compatible streaming chunk."""

    def __init__(self, content: str | None) -> None:
        self.choices = [SimpleNamespace(delta=SimpleNamespace(content=content))]


class FakeAsyncOpenAI:
    """Deterministic async OpenAI client mock supporting streaming completions and failures."""

    def __init__(
        self,
        responses: list[str] | None = None,
        *,
        error: Exception | None = None,
        delay_seconds: float = 0.0,
    ) -> None:
        self._responses = list(responses or ["Our platform provides verified bilingual voice automation in English and Hindi."])
        self._error = error
        self._delay = delay_seconds
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs: Any) -> AsyncIterator[FakeStreamChunk]:
        import asyncio

        self.calls.append(kwargs)
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._error is not None:
            raise self._error

        text = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        words = text.split(" ")

        async def _gen() -> AsyncIterator[FakeStreamChunk]:
            for idx, w in enumerate(words):
                piece = w if idx == len(words) - 1 else f"{w} "
                yield FakeStreamChunk(piece)

        return _gen()


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    """Isolated Settings instance hermetically decoupled from local .env files."""
    return Settings(
        _env_file=None,
        active_scenario="sales",
        environment="test",
        livekit_url="wss://test-livekit.example.invalid",
        livekit_api_key=SecretStr("LKTESTKEY123456"),
        livekit_api_secret=SecretStr("LKTESTSECRET_SUPER_SECRET_VALUE_999"),
        stt_provider="deepgram",
        llm_provider="openai",
        tts_provider="elevenlabs",
        openai_base_url="",
        deepgram_api_key=SecretStr("dg_test_key_1234567890"),
        openai_api_key=SecretStr("sk-test-openai-key-1234567890"),
        elevenlabs_api_key=SecretStr("xi_test_elevenlabs_key_1234567890"),
        sarvam_api_key=SecretStr("sv_test_sarvam_key_1234567890"),
        api_auth_token=SecretStr("test-bearer-auth-secret-token-xyz"),
        analytics_log_dir=str(tmp_path / "logs"),
        allowed_origins="http://localhost:3000",
        rate_limit_requests=10,
        rate_limit_window_seconds=60,
        llm_timeout_seconds=1.5,
        stt_timeout_seconds=1.5,
        tts_timeout_seconds=1.5,
    )


@pytest.fixture
def sales_scenario_config():
    """Active Option B Sales Bot scenario configuration."""
    return get_active_scenario_config()


@pytest.fixture
def knowledge_base() -> ProductKnowledgeBase:
    """Loaded controlled product knowledge base."""
    return ProductKnowledgeBase()


@pytest.fixture
def language_detector() -> LanguageDetector:
    """Deterministic bilingual language detector."""
    return LanguageDetector()


@pytest.fixture
def conversation_manager() -> ConversationManager:
    """Fresh isolated ConversationManager per test."""
    return ConversationManager(max_turns_in_context=6, summary_trigger_turns=4)


@pytest.fixture
def scope_validator(sales_scenario_config) -> ScopeValidator:
    """Independent Sales Bot scope validator."""
    return ScopeValidator(sales_scenario_config)


@pytest.fixture
def analytics_service(test_settings: Settings) -> AnalyticsService:
    """Temp-directory backed AnalyticsService."""
    return AnalyticsService(log_dir=test_settings.analytics_log_dir, settings=test_settings)
