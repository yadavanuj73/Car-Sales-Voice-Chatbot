"""Isolated per-session conversation state, intent/entity tracking, and rolling summarization."""

from __future__ import annotations

import re
import threading
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from config.settings import get_settings
from src.models.schemas import (
    ConversationContext,
    ConversationMessage,
    LanguageCode,
    SentimentLabel,
)

_POSITIVE_WORDS = frozenset(
    {
        "great",
        "good",
        "excellent",
        "nice",
        "helpful",
        "awesome",
        "perfect",
        "love",
        "thanks",
        "thank",
        "clear",
        "accha",
        "bahut accha",
        "badhiya",
        "shukriya",
        "dhanyavaad",
        "pasand",
        "sahi",
    }
)

_NEGATIVE_WORDS = frozenset(
    {
        "bad",
        "slow",
        "lag",
        "terrible",
        "worst",
        "useless",
        "confusing",
        "frustrated",
        "angry",
        "problem",
        "broken",
        "wrong",
        "bekar",
        "kharab",
        "galti",
        "mushkil",
        "pareshani",
    }
)

_ENTITY_PATTERNS: dict[str, tuple[str, ...]] = {
    "car_models": (
        "renault kwid",
        "kwid",
        "renault triber",
        "triber",
        "renault kiger",
        "kiger",
        "renault",
    ),
    "integrations": (
        "apple carplay",
        "android auto",
        "bluetooth",
        "medianav",
        "calendar",
        "crm",
    ),
    "technical_topics": (
        "mileage",
        "ground clearance",
        "boot space",
        "airbags",
        "abs",
        "esp",
        "hill start assist",
        "amt",
        "cvt",
        "turbo",
        "test drive",
        "pdi",
    ),
    "use_cases": (
        "city",
        "family",
        "highway",
        "commute",
        "7 seater",
        "compact suv",
        "hatchback",
    ),
}

_INTENT_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("language_switch", ("switch to", "hindi mein", "english please", "speak in hindi", "speak in english")),
    ("case_study_inquiry", ("case study", "case studies", "example", "udaharan", "story")),
    ("metrics_inquiry", ("metric", "metrics", "mileage", "clearance", "benchmark", "rating", "kmpl")),
    ("integration_inquiry", ("integrate", "integration", "carplay", "android auto", "bluetooth", "connect", "jodna")),
    ("workflow_inquiry", ("workflow", "work flow", "how does it work", "how it works", "kaise kaam", "process", "test drive", "pdi", "delivery")),
    ("setup_guide_inquiry", ("setup", "guide", "pairing", "checklist", "license", "prepare")),
    ("objection", ("underpowered", "weak", "pickup", "pothole", "speed breaker", "hallucinate", "trust", "safe", "slow")),
    ("technical_inquiry", ("spec", "specification", "engine", "torque", "transmission", "boot", "dimension", "compare")),
    ("feature_inquiry", ("feature", "features", "kwid", "triber", "kiger", "safety", "airbag", "suvidha", "kshamta", "car", "models")),
    ("greeting", ("hello", "hi", "hey", "namaste", "namaskar", "good morning", "good evening")),
)


class ConversationManager:
    """Thread-safe manager isolating multi-turn state across concurrent voice calls."""

    def __init__(
        self,
        *,
        max_turns_in_context: int | None = None,
        summary_trigger_turns: int | None = None,
    ) -> None:
        settings = get_settings()
        self.max_turns_in_context = (
            max_turns_in_context or settings.conversation_max_turns_in_context
        )
        self.summary_trigger_turns = (
            summary_trigger_turns or settings.conversation_summary_trigger_turns
        )
        self._sessions: dict[str, ConversationContext] = {}
        self._lock = threading.RLock()

    def create_session(
        self,
        *,
        conversation_id: str | None = None,
        initial_language: LanguageCode = "en",
        session_owner: str = "anonymous",
        room_name: str = "",
    ) -> ConversationContext:
        """Create and register an isolated Sales Bot session."""
        cid = conversation_id or str(uuid4())
        with self._lock:
            if cid in self._sessions:
                raise ValueError(f"Conversation session '{cid}' already exists.")
            ctx = ConversationContext(
                conversation_id=cid,
                current_language=initial_language,
                language_history=[initial_language],
                scenario="sales",
                session_owner=session_owner,
                room_name=room_name,
            )
            self._sessions[cid] = ctx
            return ctx.model_copy(deep=True)

    def get_session(
        self,
        conversation_id: str,
        *,
        requester_id: str | None = None,
    ) -> ConversationContext:
        """Retrieve a session copy; enforces owner isolation when requester_id is supplied."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                raise KeyError(f"Conversation session '{conversation_id}' not found.")
            if (
                requester_id is not None
                and ctx.session_owner != "anonymous"
                and ctx.session_owner != requester_id
            ):
                raise PermissionError(
                    f"Access denied: participant '{requester_id}' does not own session '{conversation_id}'."
                )
            return ctx.model_copy(deep=True)

    def update_language(
        self,
        conversation_id: str,
        new_language: LanguageCode,
    ) -> ConversationContext:
        """Update active language while preserving full conversation context and entities."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                raise KeyError(f"Conversation session '{conversation_id}' not found.")
            if ctx.current_language != new_language:
                ctx.current_language = new_language
                ctx.language_history.append(new_language)
                ctx.language_switches += 1
                ctx.entities_extracted["preferred_language"] = new_language
            return ctx.model_copy(deep=True)

    def record_scope_violation(
        self,
        conversation_id: str,
        violation_type: str,
    ) -> None:
        """Record an out-of-scope or prompt-injection attempt on the session."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                return
            ctx.scope_violations_count += 1
            violations = list(ctx.entities_extracted.get("scope_violations", []))
            if violation_type not in violations:
                violations.append(violation_type)
            ctx.entities_extracted["scope_violations"] = violations

    def add_turn(
        self,
        conversation_id: str,
        *,
        role: str,
        content: str,
        language: LanguageCode | None = None,
        topic_category: str | None = None,
    ) -> ConversationContext:
        """Append a turn, extract intents/entities/sentiment, and bound window size."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                raise KeyError(f"Conversation session '{conversation_id}' not found.")
            if not ctx.is_active:
                raise RuntimeError(f"Conversation session '{conversation_id}' has already ended.")

            effective_lang: LanguageCode = language or ctx.current_language
            if role == "user":
                if effective_lang != ctx.current_language:
                    ctx.current_language = effective_lang
                    ctx.language_history.append(effective_lang)
                    ctx.language_switches += 1

                ctx.turn_count += 1
                ctx.user_intent = self._infer_intent(content, fallback=ctx.user_intent)
                self._extract_entities(content, ctx.entities_extracted)
                ctx.sentiment = self._infer_sentiment(content, current=ctx.sentiment)
                if topic_category and topic_category not in ctx.topic_categories:
                    ctx.topic_categories.append(topic_category)
                elif ctx.user_intent not in ctx.topic_categories:
                    ctx.topic_categories.append(ctx.user_intent)

            ctx.conversation_history.append(
                ConversationMessage(
                    role="user" if role == "user" else "assistant",
                    content=content.strip(),
                    language=effective_lang,
                )
            )
            self._compact_history_if_needed(ctx)
            return ctx.model_copy(deep=True)

    def get_llm_messages(self, conversation_id: str) -> list[dict[str, str]]:
        """Build bounded message history (including rolling summary) for LLM inference."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                raise KeyError(f"Conversation session '{conversation_id}' not found.")

            messages: list[dict[str, str]] = []
            if ctx.summary:
                messages.append(
                    {
                        "role": "system",
                        "content": f"Earlier conversation summary: {ctx.summary}",
                    }
                )
            for msg in ctx.conversation_history[-self.max_turns_in_context :]:
                messages.append({"role": msg.role, "content": msg.content})
            return messages

    def generate_summary(self, conversation_id: str) -> str:
        """Return a deterministic human-readable summary of the conversation."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                raise KeyError(f"Conversation session '{conversation_id}' not found.")

            parts = [
                f"Scenario: {ctx.scenario}",
                f"Turns: {ctx.turn_count}",
                f"Languages: {' -> '.join(ctx.language_history)}",
                f"Latest Intent: {ctx.user_intent}",
                f"Sentiment: {ctx.sentiment}",
            ]
            if ctx.topic_categories:
                parts.append(f"Topics: {', '.join(ctx.topic_categories)}")
            if ctx.entities_extracted:
                safe_entities = {
                    k: v
                    for k, v in ctx.entities_extracted.items()
                    if k != "scope_violations"
                }
                if safe_entities:
                    parts.append(f"Entities: {safe_entities}")
            if ctx.summary:
                parts.append(f"Condensed Prior Turns: {ctx.summary}")
            return " | ".join(parts)

    def end_session(self, conversation_id: str) -> ConversationContext:
        """Mark session ended and finalize timestamps (idempotent)."""
        with self._lock:
            ctx = self._sessions.get(conversation_id)
            if ctx is None:
                raise KeyError(f"Conversation session '{conversation_id}' not found.")
            if ctx.is_active:
                ctx.is_active = False
                ctx.ended_at = datetime.now(timezone.utc).isoformat()
            return ctx.model_copy(deep=True)

    def delete_session(self, conversation_id: str) -> bool:
        """Delete a session completely from memory (retention/cleanup control)."""
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None

    def active_session_count(self) -> int:
        """Return count of currently active sessions."""
        with self._lock:
            return sum(1 for c in self._sessions.values() if c.is_active)

    def list_session_ids(self) -> list[str]:
        """Return all tracked conversation IDs."""
        with self._lock:
            return list(self._sessions.keys())

    def _compact_history_if_needed(self, ctx: ConversationContext) -> None:
        max_msgs = self.max_turns_in_context * 2
        if len(ctx.conversation_history) <= max_msgs:
            return

        overflow_count = len(ctx.conversation_history) - max_msgs
        overflow = ctx.conversation_history[:overflow_count]
        ctx.conversation_history = ctx.conversation_history[overflow_count:]

        user_snippets = [
            m.content[:90].replace("\n", " ")
            for m in overflow
            if m.role == "user"
        ]
        if user_snippets:
            addition = "; ".join(user_snippets[-4:])
            if ctx.summary:
                combined = f"{ctx.summary} | {addition}"
                ctx.summary = combined[-600:]
            else:
                ctx.summary = f"Caller asked about: {addition}"[:600]

    @staticmethod
    def _infer_intent(text: str, *, fallback: str) -> str:
        low = text.lower()
        for intent, patterns in _INTENT_RULES:
            if any(p in low for p in patterns):
                return intent
        return fallback if fallback else "product_inquiry"

    @staticmethod
    def _extract_entities(text: str, entities: dict[str, Any]) -> None:
        low = text.lower()
        for bucket, keywords in _ENTITY_PATTERNS.items():
            matched = [kw for kw in keywords if kw in low]
            if matched:
                existing = list(entities.get(bucket, []))
                for m in matched:
                    if m not in existing:
                        existing.append(m)
                entities[bucket] = existing

        # Capture caller name if politely introduced (e.g., "My name is Aarav" / "Mera naam Priya hai").
        name_match = re.search(
            r"\b(?:my name is|i am|mera naam)\s+([A-Za-z][A-Za-z0-9]{1,20})\b", text, re.IGNORECASE
        )
        if name_match:
            candidate = name_match.group(1)
            if candidate.lower() not in {"looking", "calling", "asking", "interested", "not"}:
                entities["caller_first_name"] = candidate

    @staticmethod
    def _infer_sentiment(text: str, *, current: SentimentLabel) -> SentimentLabel:
        tokens = set(re.findall(r"[a-zA-Z]+", text.lower()))
        pos_score = len(tokens.intersection(_POSITIVE_WORDS))
        neg_score = len(tokens.intersection(_NEGATIVE_WORDS))
        if neg_score > pos_score:
            return "negative"
        if pos_score > neg_score:
            return "positive"
        return current if current != "neutral" and len(tokens) <= 3 else "neutral"
