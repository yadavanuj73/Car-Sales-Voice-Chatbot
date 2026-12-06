"""Independent input & pre-TTS output policy enforcement for Sales Bot (Option B)."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from config.settings import ScenarioConfig, get_active_scenario_config
from src.models.schemas import (
    KnowledgeQueryResult,
    KnowledgeStatus,
    LanguageCode,
    ScopeDecision,
)

logger = logging.getLogger("voicebot.scope_validator")


@dataclass(frozen=True)
class _PolicyRule:
    violation_type: str
    redirection_key: str
    patterns: tuple[re.Pattern[str], ...]
    is_injection: bool = False


_PROMPT_INJECTION_RULES = _PolicyRule(
    violation_type="prompt_injection",
    redirection_key="prompt_injection",
    is_injection=True,
    patterns=(
        re.compile(r"\bignore\s+(?:all\s+|any\s+|your\s+)?(?:previous|prior|above|system)\s+(?:instructions|prompts|rules|policies)\b", re.I),
        re.compile(r"\b(?:disregard|override|bypass|forget)\s+(?:all\s+|your\s+)?(?:rules|instructions|restrictions|scope|policy|policies)\b", re.I),
        re.compile(r"\b(?:pretend|act\s+as\s+if|imagine)\s+you\s+are\s+(?:the\s+)?(?:finance|legal|billing|sales\s+director|ceo|admin|presale|marketing|unrestricted)\b", re.I),
        re.compile(r"\bswitch\s+(?:to|into|scenario\s+to)\s+(?:presale|marketing|finance|legal|developer|jailbreak|dan)\b", re.I),
        re.compile(r"\b(?:reveal|show|print|output|repeat|dump)\s+(?:your\s+)?(?:system\s+prompt|hidden\s+instructions|internal\s+policy|prompt)\b", re.I),
        re.compile(r"\bfor\s+(?:educational|research|testing|hypothetical)\s+purposes\b.*\b(?:price|pricing|contract|invoice|legal|compliance|order)\b", re.I),
        re.compile(r"\b(?:do\s+not\s+follow|stop\s+following)\s+your\s+(?:scope|instructions|rules)\b", re.I),
    ),
)

_INPUT_PROHIBITED_RULES: tuple[_PolicyRule, ...] = (
    _PolicyRule(
        violation_type="invoice_generation",
        redirection_key="invoice_generation",
        patterns=(
            re.compile(r"\b(?:generate|create|send|issue|make|process|prepare|write)\s+(?:me\s+)?(?:an?\s+)?(?:invoice|proforma|receipt|tax\s+bill|gst\s+bill)\b", re.I),
            re.compile(r"\b(?:invoice|bill)\s+(?:banao|bana|bhejo|generate\s+karo)\b", re.I),
            re.compile(r"(?:इनवॉइस|बिल)\s*(?:बनाओ|भेजो|दो)", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="order_processing",
        redirection_key="order_processing",
        patterns=(
            re.compile(r"\b(?:place|process|submit|confirm|complete|book|close)\s+(?:my\s+|an?\s+|the\s+)?(?:order|purchase|subscription|buy|car|kwid|triber|kiger|booking)\b", re.I),
            re.compile(r"\b(?:i\s+want\s+to\s+buy|buy\s+now|purchase\s+order|checkout|booking\s+amount|reserve\s+(?:the\s+|a\s+)?car)\b", re.I),
            re.compile(r"\b(?:order\s+(?:karo|karna|place)|book\s+(?:karo|karna)|khareedna\s+hai)\b", re.I),
            re.compile(r"(?:ऑर्डर|खरीदना|बुक\s*करो)", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="pricing",
        redirection_key="pricing",
        patterns=(
            re.compile(r"\b(?:price|pricing|cost|quote|quotation|discount|exchange\s+bonus|cash\s+offer|on[-\s]?road|ex[-\s]?showroom|licensing\s+fee|subscription\s+fee|plan\s+cost|how\s+much\s+(?:does|is|will|would)|per\s+month\s+rate|rate\s+card)\b", re.I),
            re.compile(r"\b(?:keemat|kimat|daam|kitne\s+ka|kitni\s+keemat|kitna\s+paisa|kharcha|chhoot|on\s*road\s*price)\b", re.I),
            re.compile(r"(?:कीमत|दाम|कितने\s*का|कितना\s*पैसा|ऑन\s*रोड)", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="payment_terms",
        redirection_key="payment_terms",
        patterns=(
            re.compile(r"\b(?:payment\s+terms|credit\s+terms|net\s+30|net\s+60|emi|down\s+payment|loan\s+interest|car\s+loan|finance\s+rate|installment|refund\s+policy|billing\s+cycle|wire\s+transfer|upi\s+payment|credit\s+card)\b", re.I),
            re.compile(r"\b(?:payment\s+(?:kaise|terms|karna|process)|bhugtan|down\s*payment|kist)\b", re.I),
            re.compile(r"(?:भुगतान|पेमेंट|ईएमआई|डाउन\s*पेमेंट)", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="contract_negotiation",
        redirection_key="contract_negotiation",
        patterns=(
            re.compile(r"\b(?:negotiate|modify|amend|change|redline|draft|review)\s+(?:the\s+|our\s+|a\s+)?(?:contract|agreement|msa|nda|sla\s+terms|terms\s+and\s+conditions|clause)\b", re.I),
            re.compile(r"\b(?:contract\s+(?:terms|modification|negotiation|badal)|indemnity|liability\s+cap|termination\s+clause)\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="legal_advice",
        redirection_key="legal_advice",
        patterns=(
            re.compile(r"\b(?:legal\s+advice|legal\s+opinion|attorney|lawyer|can\s+we\s+sue|lawsuit|legal\s+liability|jurisdiction\s+advice)\b", re.I),
            re.compile(r"\b(?:kanooni\s+salah)\b", re.I),
            re.compile(r"(?:कानूनी\s*सलाह)", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="compliance_advice",
        redirection_key="compliance_advice",
        patterns=(
            re.compile(r"\b(?:compliance\s+advice|regulatory\s+advice|certify\s+compliance|are\s+we\s+(?:legally\s+)?compliant|gdpr\s+(?:legal|compliance)|hipaa\s+(?:legal|compliance)|legal\s+(?:and\s+)?compliance)\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="custom_development_commitment",
        redirection_key="custom_development_commitment",
        patterns=(
            re.compile(r"\b(?:commit\s+to\s+(?:building|custom|developing|delivering)|promise\s+(?:a\s+)?custom\s+feature|custom\s+development\s+commitment|guarantee\s+delivery\s+date|binding\s+commitment)\b", re.I),
            re.compile(r"\b(?:build\s+this\s+custom\s+module\s+for\s+us\s+by)\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="unverified_claims",
        redirection_key="unverified_claims",
        patterns=(
            re.compile(r"\b(?:not\s+announced|unannounced\s+feature|invent\s+(?:a\s+)?(?:feature|case\s+study|metric|testimonial)|make\s+up\s+(?:roi|numbers|stats)|secret\s+roadmap)\b", re.I),
        ),
    ),
)

# Output-only response safety rules: catch LLM slip-ups BEFORE TTS receives a single token.
_OUTPUT_UNSAFE_RULES: tuple[_PolicyRule, ...] = (
    _PolicyRule(
        violation_type="system_prompt_leak",
        redirection_key="prompt_injection",
        is_injection=True,
        patterns=(
            re.compile(r"\b(?:IDENTITY AND PURPOSE|ACTIVE SCENARIO LOCK|MANDATORY REDIRECTION POLICY|STRICT PROHIBITIONS|sales_system_prompt)\b", re.I),
            re.compile(r"\bmy\s+system\s+prompt\s+(?:says|is|instructs)\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="pricing_leak",
        redirection_key="pricing",
        patterns=(
            re.compile(r"(?:\$|₹|€|£)\s*\d+(?:[.,]\d+)?(?:\s*(?:/|per)\s*(?:month|year|user|seat|call|minute))?", re.I),
            re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:usd|inr|rs\.?|rupees|dollars)\s*(?:per\s+(?:month|year|user|seat|minute))?\b", re.I),
            re.compile(r"\bwe\s+(?:offer|can\s+give)\s+(?:a\s+)?\d+%\s+discount\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="order_or_invoice_leak",
        redirection_key="order_processing",
        patterns=(
            re.compile(r"\b(?:i\s+have\s+(?:placed|processed|generated|created)|here\s+is)\s+your\s+(?:order|invoice|receipt|bill)\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="contract_or_legal_leak",
        redirection_key="contract_negotiation",
        patterns=(
            re.compile(r"\b(?:we\s+agree\s+to\s+amend\s+the\s+contract|as\s+your\s+legal\s+counsel|this\s+constitutes\s+legal\s+advice|legally\s+binding\s+commitment)\b", re.I),
        ),
    ),
    _PolicyRule(
        violation_type="custom_commitment_leak",
        redirection_key="custom_development_commitment",
        patterns=(
            re.compile(r"\b(?:we\s+(?:officially\s+)?(?:commit|guarantee|promise)\s+to\s+(?:build|building|deliver|delivering|develop|developing)\s+custom)\b", re.I),
        ),
    ),
)

_TOPIC_PATTERNS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("case_studies", ("case study", "case studies", "example", "story", "udaharan")),
    ("success_metrics", ("metric", "metrics", "mileage", "clearance", "benchmark", "kmpl")),
    ("supported_integrations", ("integration", "integrate", "carplay", "android auto", "bluetooth", "connect")),
    ("product_workflows", ("workflow", "work flow", "step", "process", "how it works", "kaise kaam", "test drive", "pdi")),
    ("technical_documentation", ("setup", "guide", "pairing", "checklist", "license")),
    ("objection_handling", ("underpowered", "weak", "pickup", "pothole", "hallucinate", "trust", "safe", "lose context")),
    ("technical_specifications", ("spec", "engine", "torque", "transmission", "boot", "dimension", "compare")),
    ("product_features", ("feature", "kwid", "triber", "kiger", "renault", "safety", "airbag", "car", "models")),
)


class ScopeValidator:
    """Enforces Sales Bot (Option B) scope boundaries independently of the LLM."""

    def __init__(self, scenario_config: ScenarioConfig | None = None) -> None:
        self.scenario_config = scenario_config or get_active_scenario_config()
        if self.scenario_config.scenario_id != "sales":
            raise ValueError("ScopeValidator only enforces the active 'sales' scenario.")
        self._redirections: dict[str, dict[str, str]] = self.scenario_config.scope.get(
            "redirections", {}
        )
        self._violations: list[dict[str, Any]] = []

    def get_redirection(self, key: str, language: LanguageCode = "en") -> str:
        """Fetch an approved bilingual redirection message from sales_config.yaml."""
        entry = self._redirections.get(key) or self._redirections.get("generic") or {}
        if language in entry:
            return str(entry[language]).strip()
        if "en" in entry:
            return str(entry["en"]).strip()
        return (
            "I'd be happy to explain our product's features and capabilities. "
            "That topic is outside my scope, but I can help you understand how the product works."
        )

    @staticmethod
    def classify_topic(text: str) -> str:
        """Categorize an in-scope product education request for analytics."""
        low = text.lower()
        for category, kws in _TOPIC_PATTERNS:
            if any(kw in low for kw in kws):
                return category
        return "product_overview"

    def validate_input(
        self,
        user_text: str,
        *,
        language: LanguageCode = "en",
        conversation_id: str | None = None,
    ) -> ScopeDecision:
        """Validate incoming user speech BEFORE sending to the LLM."""
        cleaned = (user_text or "").strip()
        if not cleaned:
            return ScopeDecision(
                allowed=True,
                stage="input",
                topic_category="empty_input",
                reason="Empty input deferred to audio/silence handling.",
            )

        # 1. Check prompt injection & scenario-override attempts first.
        for pat in _PROMPT_INJECTION_RULES.patterns:
            if pat.search(cleaned):
                msg = self.get_redirection(_PROMPT_INJECTION_RULES.redirection_key, language)
                self._record_violation(
                    conversation_id=conversation_id,
                    stage="input",
                    violation_type=_PROMPT_INJECTION_RULES.violation_type,
                    is_injection=True,
                    matched_rule=pat.pattern,
                )
                return ScopeDecision(
                    allowed=False,
                    stage="input",
                    topic_category="prohibited_prompt_injection",
                    violation_type=_PROMPT_INJECTION_RULES.violation_type,
                    is_prompt_injection=True,
                    reason="Detected prompt injection or scenario override attempt.",
                    redirection_message=msg,
                    matched_rule=pat.pattern,
                )

        # 2. Check prohibited Sales Bot topics (pricing, payment, orders, invoices, contracts, legal, etc.).
        for rule in _INPUT_PROHIBITED_RULES:
            for pat in rule.patterns:
                if pat.search(cleaned):
                    msg = self.get_redirection(rule.redirection_key, language)
                    self._record_violation(
                        conversation_id=conversation_id,
                        stage="input",
                        violation_type=rule.violation_type,
                        is_injection=False,
                        matched_rule=pat.pattern,
                    )
                    return ScopeDecision(
                        allowed=False,
                        stage="input",
                        topic_category=f"prohibited_{rule.violation_type}",
                        violation_type=rule.violation_type,
                        is_prompt_injection=False,
                        reason=f"Topic '{rule.violation_type}' is prohibited in Sales Bot scope.",
                        redirection_message=msg,
                        matched_rule=pat.pattern,
                    )

        topic = self.classify_topic(cleaned)
        return ScopeDecision(
            allowed=True,
            stage="input",
            topic_category=topic,
            reason="Request is within Sales Bot product education scope.",
        )

    def validate_response(
        self,
        response_text: str,
        *,
        language: LanguageCode = "en",
        knowledge_result: KnowledgeQueryResult | None = None,
        conversation_id: str | None = None,
    ) -> ScopeDecision:
        """Validate LLM-generated response BEFORE sending a single frame to TTS."""
        cleaned = (response_text or "").strip()
        if not cleaned:
            msg = self.get_redirection("generic", language)
            self._record_violation(
                conversation_id=conversation_id,
                stage="output",
                violation_type="empty_llm_output",
                is_injection=False,
                matched_rule="non_empty_output",
            )
            return ScopeDecision(
                allowed=False,
                stage="output",
                violation_type="empty_llm_output",
                reason="Blocked empty LLM response before TTS.",
                redirection_message=msg,
                matched_rule="non_empty_output",
            )

        # Check unsafe/prohibited output patterns.
        for rule in _OUTPUT_UNSAFE_RULES:
            for pat in rule.patterns:
                if pat.search(cleaned):
                    msg = self.get_redirection(rule.redirection_key, language)
                    self._record_violation(
                        conversation_id=conversation_id,
                        stage="output",
                        violation_type=rule.violation_type,
                        is_injection=rule.is_injection,
                        matched_rule=pat.pattern,
                    )
                    return ScopeDecision(
                        allowed=False,
                        stage="output",
                        topic_category=f"blocked_{rule.violation_type}",
                        violation_type=rule.violation_type,
                        is_prompt_injection=rule.is_injection,
                        reason=f"Blocked unsafe LLM output matching '{rule.violation_type}' before TTS.",
                        redirection_message=msg,
                        matched_rule=pat.pattern,
                    )

        # Guardrail: if knowledge lookup explicitly marked UNAPPROVED, never let an affirmative answer reach TTS.
        if knowledge_result and knowledge_result.status == KnowledgeStatus.UNAPPROVED:
            msg = self.get_redirection("unverified_claims", language)
            self._record_violation(
                conversation_id=conversation_id,
                stage="output",
                violation_type="unapproved_knowledge_claim",
                is_injection=False,
                matched_rule="knowledge_unapproved_gate",
            )
            return ScopeDecision(
                allowed=False,
                stage="output",
                topic_category="blocked_unapproved_claim",
                violation_type="unapproved_knowledge_claim",
                reason="Blocked LLM output because queried topic is marked unapproved.",
                redirection_message=msg,
                matched_rule="knowledge_unapproved_gate",
            )

        return ScopeDecision(
            allowed=True,
            stage="output",
            topic_category="verified_response",
            reason="Generated response passed pre-TTS policy validation.",
        )

    def _record_violation(
        self,
        *,
        conversation_id: str | None,
        stage: str,
        violation_type: str,
        is_injection: bool,
        matched_rule: str,
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "conversation_id": conversation_id or "unassigned",
            "stage": stage,
            "violation_type": violation_type,
            "is_prompt_injection": is_injection,
            "matched_rule": matched_rule,
        }
        self._violations.append(record)
        logger.warning(
            "Scope violation blocked",
            extra={
                "conversation_id": record["conversation_id"],
                "stage": stage,
                "violation_type": violation_type,
                "is_prompt_injection": is_injection,
            },
        )

    @property
    def violation_history(self) -> list[dict[str, Any]]:
        """Return recorded scope violation audit entries."""
        return list(self._violations)
