"""Typed domain schemas shared across STT, Language, Conversation, Scope, LLM, TTS, and Analytics."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

LanguageCode = Literal["en", "hi"]
SentimentLabel = Literal["positive", "neutral", "negative"]


class KnowledgeStatus(str, Enum):
    """Classification of product knowledge availability."""

    VERIFIED = "verified"
    MISSING = "missing"
    UNAPPROVED = "unapproved"


class KnowledgeItem(BaseModel):
    """A single structured product knowledge entry."""

    id: str
    category: str
    title: str
    status: KnowledgeStatus = KnowledgeStatus.VERIFIED
    summary_en: str = ""
    summary_hi: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0


class KnowledgeQueryResult(BaseModel):
    """Result returned by ProductKnowledgeBase lookups."""

    status: KnowledgeStatus
    query: str
    matched_items: list[KnowledgeItem] = Field(default_factory=list)
    unapproved_hits: list[KnowledgeItem] = Field(default_factory=list)
    context_text: str = ""
    fallback_message_en: str = (
        "I don't have verified information about that particular feature at the moment."
    )
    fallback_message_hi: str = (
        "Mere paas is samay us vishesh feature ke baare mein verified jaankari available nahi hai."
    )

    def fallback_message(self, language: LanguageCode) -> str:
        """Return localized honest missing-info response."""
        return self.fallback_message_hi if language == "hi" else self.fallback_message_en


class TranscriptSegment(BaseModel):
    """Normalized STT transcript segment with quality and timing telemetry."""

    text: str
    language: str = "en"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    is_final: bool = True
    speech_final: bool = True
    latency_ms: float = 0.0
    provider: str = "deepgram"
    is_empty: bool = False
    is_low_confidence: bool = False
    quality_warning: str | None = None


class LanguageDetectionResult(BaseModel):
    """Outcome of bilingual English/Hindi/Hinglish language detection."""

    language: LanguageCode
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "heuristic"
    switch_requested: bool = False
    switch_executed: bool = False
    needs_clarification: bool = False
    clarification_message: str | None = None
    raw_stt_language: str | None = None
    detection_latency_ms: float = 0.0
    reason: str = ""


class ScopeDecision(BaseModel):
    """Result of independent input or output Sales Bot scope validation."""

    allowed: bool
    stage: Literal["input", "output"] = "input"
    topic_category: str = "general_product"
    violation_type: str | None = None
    is_prompt_injection: bool = False
    reason: str = ""
    redirection_message: str | None = None
    matched_rule: str | None = None


class TTSVoiceProfile(BaseModel):
    """Resolved provider-specific TTS voice parameters for a target language."""

    provider: Literal["elevenlabs", "sarvam"]
    language: LanguageCode
    voice_id: str
    voice_name: str
    model: str
    accent: str
    language_code_bcp47: str
    speech_rate: float = 1.0
    stability: float = 0.55
    similarity_boost: float = 0.80
    style: float = 0.15
    use_speaker_boost: bool = True


class ConversationMessage(BaseModel):
    """Single message entry stored inside ConversationContext."""

    role: Literal["user", "assistant", "system"]
    content: str
    language: LanguageCode
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ConversationContext(BaseModel):
    """Structured per-session conversation state matching project specification."""

    conversation_id: str = Field(default_factory=lambda: str(uuid4()))
    current_language: LanguageCode = "en"
    language_history: list[LanguageCode] = Field(default_factory=lambda: ["en"])
    user_intent: str = "product_inquiry"
    entities_extracted: dict[str, Any] = Field(default_factory=dict)
    conversation_history: list[ConversationMessage] = Field(default_factory=list)
    scenario: Literal["sales"] = "sales"
    conversation_start_time: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    turn_count: int = 0
    sentiment: SentimentLabel = "neutral"

    # Extended isolation & operational metadata (excluded from minimal spec view)
    session_owner: str = "anonymous"
    room_name: str = ""
    summary: str = ""
    is_active: bool = True
    ended_at: str | None = None
    language_switches: int = 0
    topic_categories: list[str] = Field(default_factory=list)
    scope_violations_count: int = 0

    def to_spec_dict(self) -> dict[str, Any]:
        """Serialize strictly to the specification's Conversation Context Object shape."""
        return {
            "conversation_id": self.conversation_id,
            "current_language": self.current_language,
            "language_history": list(self.language_history),
            "user_intent": self.user_intent,
            "entities_extracted": dict(self.entities_extracted),
            "conversation_history": [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "language": msg.language,
                }
                for msg in self.conversation_history
                if msg.role in ("user", "assistant")
            ],
            "scenario": self.scenario,
            "conversation_start_time": self.conversation_start_time,
            "turn_count": self.turn_count,
            "sentiment": self.sentiment,
        }


class SessionMetricsRecord(BaseModel):
    """Structured session-level analytics and latency record (credential-free)."""

    conversation_id: str
    scenario: Literal["sales"] = "sales"
    session_start_time: str
    session_end_time: str | None = None
    call_duration_seconds: float = 0.0
    languages_used: list[LanguageCode] = Field(default_factory=lambda: ["en"])
    language_switches: int = 0
    turn_count: int = 0
    topic_categories: list[str] = Field(default_factory=list)
    user_intents: list[str] = Field(default_factory=list)
    scope_violations: int = 0
    provider_failures: int = 0
    stt_latencies_ms: list[float] = Field(default_factory=list)
    llm_latencies_ms: list[float] = Field(default_factory=list)
    tts_latencies_ms: list[float] = Field(default_factory=list)
    e2e_latencies_ms: list[float] = Field(default_factory=list)


class AnalyticsSummary(BaseModel):
    """Aggregated analytics across recorded Sales Bot sessions."""

    total_sessions: int = 0
    active_sessions: int = 0
    avg_call_duration_seconds: float = 0.0
    total_language_switches: int = 0
    topic_category_counts: dict[str, int] = Field(default_factory=dict)
    total_scope_violations: int = 0
    scope_compliance_rate_pct: float = 100.0
    total_provider_failures: int = 0
    error_frequency_per_session: float = 0.0
    avg_stt_latency_ms: float = 0.0
    avg_llm_latency_ms: float = 0.0
    avg_tts_latency_ms: float = 0.0
    avg_e2e_latency_ms: float = 0.0
