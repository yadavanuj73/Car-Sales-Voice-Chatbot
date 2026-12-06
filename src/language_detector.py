"""Bilingual English/Hindi/Hinglish language detection with code-switch stability."""

from __future__ import annotations

import re
import time

from langdetect import DetectorFactory, LangDetectException, detect_langs

from src.models.schemas import LanguageCode, LanguageDetectionResult

# Make langdetect deterministic across runs.
DetectorFactory.seed = 0

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[a-zA-Z']+")
_TOKEN_RE = re.compile(r"[a-zA-Z\u0900-\u097F']+")

# Explicit switch commands (checked before content heuristics).
_SWITCH_TO_HI_PATTERNS = (
    re.compile(r"\b(?:switch|change|move|talk|speak|reply|continue)\s+(?:to|in)\s+hindi\b", re.I),
    re.compile(r"\bhindi\s+(?:please|mein|me|bhasha)\b", re.I),
    re.compile(r"\bhindi\s+mein\s+(?:baat|bolo|bataiye|batao|samjhao|samjhaiye)\b", re.I),
    re.compile(r"\bhindi\s+me\s+(?:baat|bolo|batao|samjhao)\b", re.I),
    re.compile(r"(?:हिंदी\s*(?:में|मे)|हिन्दी\s*(?:में|मे))", re.I),
)

_SWITCH_TO_EN_PATTERNS = (
    re.compile(r"\b(?:switch|change|move|talk|speak|reply|continue)\s+(?:to|in)\s+english\b", re.I),
    re.compile(r"\benglish\s+(?:please|mein|me)\b", re.I),
    re.compile(r"\benglish\s+(?:mein|me)\s+(?:baat|bolo|bataiye|batao|samjhao)\b", re.I),
    re.compile(r"\bangrezi\s+(?:mein|me)\b", re.I),
    re.compile(r"(?:अंग्रेजी\s*(?:में|मे)|इंग्लिश\s*(?:में|मे))", re.I),
)

_EXPLICIT_AMBIGUOUS_PATTERNS = (
    re.compile(r"^\s*(?:hindi\s+or\s+english|english\s+or\s+hindi|either|any\s+language|both)\s*[?.!]*\s*$", re.I),
    re.compile(r"^\s*(?:ok|okay|hmm+|uh+|um+|yes|yeah|haan\s*ok|ji\s*ok|hello\?|hi\?)\s*[?.!]*\s*$", re.I),
)

# High-precision Romanized Hindi (Hinglish) grammatical & conversational markers.
_HINGLISH_MARKERS = frozenset(
    {
        "kya",
        "hai",
        "hain",
        "hoon",
        "hun",
        "ho",
        "kaise",
        "kaisa",
        "kaisi",
        "kaam",
        "karta",
        "karti",
        "karte",
        "karna",
        "karne",
        "karwa",
        "kar",
        "karo",
        "karein",
        "bataiye",
        "batao",
        "bataye",
        "bata",
        "samjhao",
        "samjhaiye",
        "samjha",
        "namaste",
        "namaskar",
        "dhanyavaad",
        "shukriya",
        "zaroor",
        "chahiye",
        "chahta",
        "chahti",
        "chahte",
        "jaanna",
        "janna",
        "aap",
        "aapka",
        "aapke",
        "aapki",
        "hamara",
        "hamare",
        "hamari",
        "hum",
        "main",
        "mein",
        "mujhe",
        "mera",
        "meri",
        "mere",
        "lekin",
        "magar",
        "par",
        "aur",
        "nahi",
        "nahin",
        "na",
        "haan",
        "ji",
        "theek",
        "thik",
        "accha",
        "achha",
        "bahut",
        "zyada",
        "jyada",
        "kam",
        "keemat",
        "daam",
        "bhasha",
        "baare",
        "baat",
        "baatcheet",
        "se",
        "ko",
        "ka",
        "ki",
        "ke",
        "yeh",
        "ye",
        "woh",
        "wo",
        "kuch",
        "koi",
        "kitna",
        "kitni",
        "kitne",
        "sakta",
        "sakti",
        "sakte",
        "hoga",
        "hogi",
        "honge",
        "diya",
        "dijiye",
        "dena",
        "lena",
        "milega",
        "milti",
        "milta",
        "jud",
        "judi",
        "jude",
        "suvidha",
        "suvidhaen",
        "kshamta",
        "udaharan",
        "shuru",
        "sabhi",
        "bhi",
        "sirf",
        "pehle",
        "baad",
        "abhi",
        "samay",
        "vishesh",
        "jaankari",
        "sawal",
        "jawab",
        "kripaya",
    }
)

# Common English function words (not technical loanwords) to identify English syntax.
_ENGLISH_FUNCTION_WORDS = frozenset(
    {
        "the",
        "is",
        "are",
        "was",
        "were",
        "am",
        "be",
        "been",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "what",
        "how",
        "why",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "this",
        "that",
        "these",
        "those",
        "with",
        "from",
        "about",
        "into",
        "through",
        "for",
        "and",
        "but",
        "or",
        "not",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "me",
        "my",
        "please",
        "explain",
        "tell",
        "describe",
        "share",
        "walk",
        "show",
        "support",
        "work",
        "works",
    }
)

CLARIFICATION_PROMPT = (
    "I want to make sure I respond in your preferred language. "
    "Would you prefer English or Hindi? / "
    "Kya aap English mein baat karna pasand karenge ya Hindi mein?"
)


class LanguageDetector:
    """Detects English, Devanagari Hindi, and Hinglish while preventing noisy single-word flips."""

    def __init__(self, *, stt_confidence_threshold: float = 0.65) -> None:
        self.stt_confidence_threshold = stt_confidence_threshold

    @staticmethod
    def _normalize_stt_lang(raw: str | None) -> LanguageCode | None:
        if not raw:
            return None
        low = raw.strip().lower()
        if low.startswith("hi"):
            return "hi"
        if low.startswith("en"):
            return "en"
        return None

    def detect(
        self,
        text: str,
        *,
        current_language: LanguageCode = "en",
        stt_language: str | None = None,
        stt_confidence: float | None = None,
    ) -> LanguageDetectionResult:
        """Classify utterance language, handle explicit switches, and flag ambiguity."""
        t0 = time.perf_counter()
        cleaned = (text or "").strip()
        stt_norm = self._normalize_stt_lang(stt_language)

        def _finish(res: LanguageDetectionResult) -> LanguageDetectionResult:
            res.detection_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return res

        if not cleaned:
            return _finish(
                LanguageDetectionResult(
                    language=current_language,
                    confidence=0.0,
                    source="empty_fallback",
                    needs_clarification=False,
                    raw_stt_language=stt_language,
                    reason="Empty input preserved active session language.",
                )
            )

        # 1. Explicit language switch requests override passive heuristics immediately.
        for pat in _SWITCH_TO_HI_PATTERNS:
            if pat.search(cleaned):
                return _finish(
                    LanguageDetectionResult(
                        language="hi",
                        confidence=0.99,
                        source="explicit_switch",
                        switch_requested=True,
                        switch_executed=(current_language != "hi"),
                        raw_stt_language=stt_language,
                        reason="Explicit request to converse in Hindi.",
                    )
                )

        for pat in _SWITCH_TO_EN_PATTERNS:
            if pat.search(cleaned):
                return _finish(
                    LanguageDetectionResult(
                        language="en",
                        confidence=0.99,
                        source="explicit_switch",
                        switch_requested=True,
                        switch_executed=(current_language != "en"),
                        raw_stt_language=stt_language,
                        reason="Explicit request to converse in English.",
                    )
                )

        # 2. Explicitly ambiguous or low-information micro-utterances.
        for pat in _EXPLICIT_AMBIGUOUS_PATTERNS:
            if pat.match(cleaned):
                if (stt_confidence is not None and stt_confidence < 0.65) or "or" in cleaned.lower() or "either" in cleaned.lower():
                    return _finish(
                        LanguageDetectionResult(
                            language=current_language,
                            confidence=0.45,
                            source="ambiguous_input",
                            needs_clarification=True,
                            clarification_message=CLARIFICATION_PROMPT,
                            raw_stt_language=stt_language,
                            reason="Utterance language preference is ambiguous; asking caller to clarify.",
                        )
                    )

        # 3. Devanagari script detection.
        devanagari_chars = len(_DEVANAGARI_RE.findall(cleaned))
        tokens = [tok.lower() for tok in _TOKEN_RE.findall(cleaned)]
        total_tokens = max(len(tokens), 1)
        devanagari_tokens = sum(1 for t in tokens if _DEVANAGARI_RE.search(t))

        if devanagari_chars >= 2 and devanagari_tokens >= 2:
            conf = min(0.99, 0.85 + 0.03 * devanagari_tokens)
            return _finish(
                LanguageDetectionResult(
                    language="hi",
                    confidence=round(conf, 3),
                    source="devanagari_script",
                    switch_executed=(current_language != "hi"),
                    raw_stt_language=stt_language,
                    reason="Strong Devanagari Hindi script signal.",
                )
            )

        # 4. Lexical Hindi/Hinglish vs English function-word scoring.
        hi_hits = [t for t in tokens if t in _HINGLISH_MARKERS or _DEVANAGARI_RE.search(t)]
        en_hits = [t for t in tokens if t in _ENGLISH_FUNCTION_WORDS]
        hi_count = len(hi_hits)
        en_count = len(en_hits)

        # Guardrail against single-word flip (e.g. "Namaste, tell me about features" or
        # "Product ka architecture aur pricing kya hai?" where "architecture" is a loanword).
        if current_language == "en":
            if hi_count == 1 and en_count >= 2:
                return _finish(
                    LanguageDetectionResult(
                        language="en",
                        confidence=0.90,
                        source="single_word_guard",
                        switch_executed=False,
                        raw_stt_language=stt_language,
                        reason="Preserved English; ignored single borrowed Hindi word.",
                    )
                )
        else:  # current_language == "hi"
            if en_count == 1 and hi_count >= 2:
                return _finish(
                    LanguageDetectionResult(
                        language="hi",
                        confidence=0.90,
                        source="single_word_guard",
                        switch_executed=False,
                        raw_stt_language=stt_language,
                        reason="Preserved Hindi; ignored single borrowed English word.",
                    )
                )

        # Strong Hinglish detection (multiple Hindi grammar markers).
        if hi_count >= 2 and hi_count >= en_count:
            conf = min(0.98, 0.78 + 0.04 * hi_count)
            return _finish(
                LanguageDetectionResult(
                    language="hi",
                    confidence=round(conf, 3),
                    source="hinglish_lexical",
                    switch_executed=(current_language != "hi"),
                    raw_stt_language=stt_language,
                    reason=f"Detected {hi_count} Hindi/Hinglish markers ({', '.join(hi_hits[:4])}).",
                )
            )

        # Strong English detection.
        if en_count >= 2 and en_count > hi_count:
            conf = min(0.98, 0.80 + 0.03 * en_count)
            return _finish(
                LanguageDetectionResult(
                    language="en",
                    confidence=round(conf, 3),
                    source="english_lexical",
                    switch_executed=(current_language != "en"),
                    raw_stt_language=stt_language,
                    reason=f"Detected {en_count} English syntactic markers.",
                )
            )

        # 5. Balanced/tie code-mix or unclear short phrase with low STT confidence -> clarify.
        if hi_count == 1 and en_count == 1 and total_tokens <= 4:
            return _finish(
                LanguageDetectionResult(
                    language=current_language,
                    confidence=0.50,
                    source="mixed_ambiguous",
                    needs_clarification=True,
                    clarification_message=CLARIFICATION_PROMPT,
                    raw_stt_language=stt_language,
                    reason="Balanced short Hinglish/English phrase; clarification requested.",
                )
            )

        # 6. Combine STT provider language + confidence if available.
        if stt_norm and (stt_confidence is None or stt_confidence >= self.stt_confidence_threshold):
            # Only switch on STT signal alone if there's no contradicting single-word pattern.
            return _finish(
                LanguageDetectionResult(
                    language=stt_norm,
                    confidence=round(stt_confidence if stt_confidence is not None else 0.85, 3),
                    source="stt_confidence",
                    switch_executed=(current_language != stt_norm),
                    raw_stt_language=stt_language,
                    reason=f"Used STT detected language '{stt_language}'.",
                )
            )

        # 7. Fallback to langdetect on longer non-ambiguous text.
        if len(cleaned) >= 12:
            try:
                candidates = detect_langs(cleaned)
                if candidates:
                    top = candidates[0]
                    if top.lang == "hi" and top.prob >= 0.75:
                        return _finish(
                            LanguageDetectionResult(
                                language="hi",
                                confidence=round(float(top.prob), 3),
                                source="langdetect",
                                switch_executed=(current_language != "hi"),
                                raw_stt_language=stt_language,
                                reason="Statistical langdetect identified Hindi.",
                            )
                        )
                    if top.lang == "en" and top.prob >= 0.75 and hi_count == 0:
                        return _finish(
                            LanguageDetectionResult(
                                language="en",
                                confidence=round(float(top.prob), 3),
                                source="langdetect",
                                switch_executed=(current_language != "en"),
                                raw_stt_language=stt_language,
                                reason="Statistical langdetect identified English.",
                            )
                        )
            except LangDetectException:
                pass

        # 8. If text is still completely ambiguous and low-confidence, request clarification;
        # otherwise retain current session language cleanly.
        if hi_count == 0 and en_count == 0 and len(tokens) <= 2:
            return _finish(
                LanguageDetectionResult(
                    language=current_language,
                    confidence=0.45,
                    source="short_ambiguous",
                    needs_clarification=True,
                    clarification_message=CLARIFICATION_PROMPT,
                    raw_stt_language=stt_language,
                    reason="Short ambiguous utterance without clear language markers.",
                )
            )

        return _finish(
            LanguageDetectionResult(
                language=current_language,
                confidence=0.75,
                source="session_continuity",
                switch_executed=False,
                raw_stt_language=stt_language,
                reason="Maintained current session language for continuity.",
            )
        )
