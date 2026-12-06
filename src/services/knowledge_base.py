"""Controlled, replaceable Product Knowledge Repository with Verified/Missing/Unapproved isolation."""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

import yaml

from config.settings import PROJECT_ROOT, get_settings
from src.models.schemas import (
    KnowledgeItem,
    KnowledgeQueryResult,
    KnowledgeStatus,
    LanguageCode,
)

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0900-\u097F]+")

_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "about",
        "abput",
        "your",
        "ypur",
        "you",
        "me",
        "my",
        "tell",
        "can",
        "could",
        "please",
        "explain",
        "what",
        "how",
        "does",
        "do",
        "this",
        "that",
        "it",
        "its",
        "and",
        "or",
        "support",
        "supports",
        "offer",
        "offers",
        "provide",
        "provides",
        "have",
        "has",
        "give",
        "share",
        "use",
        "using",
        "want",
        "need",
        "know",
        "learn",
        "hai",
        "hain",
        "ka",
        "ki",
        "ke",
        "ko",
        "mein",
        "me",
        "se",
        "aap",
        "aapke",
        "kya",
        "kaise",
        "baare",
        "bataiye",
        "batao",
        "samjhao",
        "kar",
        "sakta",
        "hoon",
        "yeh",
        "woh",
    }
)

_HINGLISH_SYNONYMS: dict[str, tuple[str, ...]] = {
    "suvidha": ("feature", "features", "capabilities"),
    "kshamta": ("capabilities", "features"),
    "kaise": ("workflow", "how it works", "process"),
    "kaam": ("workflow", "work", "process"),
    "jodna": ("integration", "integrations", "connect"),
    "udaharan": ("case study", "example"),
    "ankde": ("metrics", "benchmark"),
    "shuru": ("setup", "guide"),
    "suraksha": ("safety", "airbag", "esp", "abs"),
    "bhasha": ("language", "bilingual", "hindi", "english"),
    "gaadi": ("car",),
    "gadi": ("car",),
    "vehicle": ("car",),
    "average": ("mileage", "efficiency", "kmpl"),
    "dikki": ("boot", "space"),
    # Devanagari equivalents emitted by live Hindi STT (Sarvam Saaras / Deepgram)
    "फीचर": ("feature", "features", "capabilities"),
    "फीचर्स": ("feature", "features", "capabilities"),
    "सुविधा": ("feature", "features", "capabilities"),
    "सुविधाएं": ("feature", "features", "capabilities"),
    "क्षमता": ("capabilities", "features"),
    "कैसे": ("workflow", "how it works", "process"),
    "काम": ("workflow", "work", "process"),
    "प्रक्रिया": ("workflow", "process"),
    "वर्कफ़्लो": ("workflow", "process"),
    "प्लेटफॉर्म": ("overview", "showroom", "workflow"),
    "प्रोडक्ट": ("overview", "showroom"),
    "इंटीग्रेशन": ("integration", "integrations", "connect"),
    "उदाहरण": ("case study", "example"),
    "केस": ("case study", "example"),
    "मेट्रिक्स": ("metrics", "benchmark"),
    "आंकड़े": ("metrics", "benchmark"),
    "सेटअप": ("setup", "guide"),
    "गाइड": ("setup", "guide"),
    "सुरक्षा": ("safety", "airbag", "abs", "esp"),
    "सेफ्टी": ("safety", "airbag", "abs", "esp"),
    "एयरबैग": ("airbag", "safety"),
    "भाषा": ("language", "bilingual", "hindi", "english"),
    "गाड़ी": ("car",),
    "कार": ("car",),
    "मॉडल": ("models", "overview", "showroom"),
    "क्विड": ("kwid",),
    "ट्राइबर": ("triber",),
    "काइगर": ("kiger",),
    "माइलेज": ("mileage", "kmpl"),
    "बूट": ("boot", "space"),
    "इंजन": ("engine", "spec"),
    "डिलीवरी": ("delivery", "pdi"),
    "टचस्क्रीन": ("touchscreen", "infotainment"),
}

_GENERAL_OVERVIEW_HINTS = (
    "overview",
    "about your product",
    "what does your product do",
    "tell me about the product",
    "tell me about your cars",
    "what cars do you",
    "which cars do you",
    "what models do you",
    "car lineup",
    "car showcase",
    "kaun si gaadi",
    "kaun si car",
    "product ke baare",
    "cars ke baare",
    "product overview",
    "capabilities",
    "what can your product do",
    "kya features",
    "main features",
    "प्रोडक्ट के बारे",
    "प्लेटफॉर्म कैसे",
    "गाड़ियों के बारे",
)

# Common STT phonetic mistakes for domain words and car model names.
_STT_NORMALIZATIONS: tuple[tuple[str, str], ...] = (
    ("work flow", "workflow"),
    ("test drive", "testdrive"),
    ("groundclearance", "ground clearance"),
    ("apple car play", "apple carplay"),
    ("kuid", "kwid"),
    ("quid", "kwid"),
    ("qwid", "kwid"),
    ("kigar", "kiger"),
    ("keeger", "kiger"),
    ("triver", "triber"),
    ("tribar", "triber"),
    ("reno", "renault"),
    ("renolt", "renault"),
)

_FOLLOWUP_PRONOUN_HINTS = (
    "tell me more",
    "more details",
    "what about its",
    "its safety",
    "its mileage",
    "its engine",
    "its boot",
    "explain more",
    "elaborate",
    "aur bataiye",
    "aur samjhaiye",
    "iske features",
    "iska mileage",
    "iski safety",
)


def _stem_token(tok: str) -> str:
    """Lightweight English plural/suffix stemmer preserving domain nouns."""
    if len(tok) <= 4 or not tok.isascii():
        return tok
    if tok.endswith("ies") and len(tok) > 5:
        return tok[:-3] + "y"
    if tok.endswith("s") and not tok.endswith(("ss", "us", "is", "as")):
        return tok[:-1]
    return tok


class ProductKnowledgeBase:
    """Loads structured product YAML and retrieves strictly verified product facts."""

    def __init__(self, knowledge_path: str | Path | None = None) -> None:
        settings = get_settings()
        raw_path = knowledge_path or settings.product_knowledge_path
        path = Path(raw_path)
        self.knowledge_path = path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
        self._data: dict[str, Any] = {}
        self._verified_items: list[tuple[KnowledgeItem, set[str]]] = []
        self._unapproved_items: list[tuple[KnowledgeItem, set[str]]] = []
        self._vocabulary: set[str] = set()
        self.reload()

    def reload(self) -> None:
        """Load and index the product knowledge YAML from disk."""
        if not self.knowledge_path.exists():
            self._data = {}
            self._verified_items = []
            self._unapproved_items = []
            self._vocabulary = set()
            return

        with self.knowledge_path.open("r", encoding="utf-8") as fh:
            self._data = yaml.safe_load(fh) or {}

        self._verified_items = []
        self._unapproved_items = []
        self._vocabulary = set()

        product = self._data.get("product")
        if isinstance(product, dict):
            self._index_entry(
                category="product",
                entry=product,
                title=str(product.get("name", "Product Overview")),
                summary_en=str(product.get("description_en", "")),
                summary_hi=str(product.get("description_hi", "")),
                extra_keywords=["overview", "tagline", "description"],
            )

        category_specs = [
            ("features", "name", "summary_en", "summary_hi"),
            ("benefits", "name", "summary_en", "summary_hi"),
            ("technical_specifications", "topic", "spec_en", "spec_hi"),
            ("supported_integrations", "name", "summary_en", "summary_hi"),
            ("workflows", "name", "steps_en", "steps_hi"),
            ("case_studies", "title", "summary_en", "summary_hi"),
            ("success_metrics", "metric_name", "context_en", "context_hi"),
            ("documentation_and_setup_guides", "title", "guide_en", "guide_hi"),
            ("objection_handling", "objection_theme", "response_en", "response_hi"),
        ]

        for category, title_key, en_key, hi_key in category_specs:
            entries = self._data.get(category, []) or []
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                en_val = entry.get(en_key, "")
                hi_val = entry.get(hi_key, "")
                if isinstance(en_val, list):
                    en_val = " ".join(str(x) for x in en_val)
                if isinstance(hi_val, list):
                    hi_val = " ".join(str(x) for x in hi_val)
                self._index_entry(
                    category=category,
                    entry=entry,
                    title=str(entry.get(title_key, category)),
                    summary_en=str(en_val),
                    summary_hi=str(hi_val),
                )

        for entry in self._data.get("unapproved_topics", []) or []:
            if not isinstance(entry, dict):
                continue
            item = KnowledgeItem(
                id=str(entry.get("id", "unapproved")),
                category="unapproved_topics",
                title=str(entry.get("topic", "Unapproved Topic")),
                status=KnowledgeStatus.UNAPPROVED,
                summary_en=str(entry.get("reason", "")),
                summary_hi=str(entry.get("reason", "")),
                details={"keywords": entry.get("keywords", [])},
            )
            tokens = self._build_keyword_set(entry, item.title)
            self._unapproved_items.append((item, tokens))

        for _, item_tokens in self._verified_items:
            self._vocabulary.update(t for t in item_tokens if t.isascii() and len(t) >= 4)

    def _index_entry(
        self,
        *,
        category: str,
        entry: dict[str, Any],
        title: str,
        summary_en: str,
        summary_hi: str,
        extra_keywords: list[str] | None = None,
    ) -> None:
        raw_status = str(entry.get("status", "verified")).strip().lower()
        if raw_status == KnowledgeStatus.UNAPPROVED.value:
            status = KnowledgeStatus.UNAPPROVED
        elif raw_status == KnowledgeStatus.VERIFIED.value:
            status = KnowledgeStatus.VERIFIED
        else:
            status = KnowledgeStatus.MISSING

        details = {
            k: v
            for k, v in entry.items()
            if k not in {"id", "status"}
        }
        item = KnowledgeItem(
            id=str(entry.get("id", f"{category}_{len(self._verified_items)}")),
            category=category,
            title=title.strip(),
            status=status,
            summary_en=summary_en.strip(),
            summary_hi=summary_hi.strip(),
            details=details,
        )
        tokens = self._build_keyword_set(entry, title, summary_en, summary_hi, extra_keywords)
        if status == KnowledgeStatus.UNAPPROVED:
            self._unapproved_items.append((item, tokens))
        elif status == KnowledgeStatus.VERIFIED:
            self._verified_items.append((item, tokens))

    @staticmethod
    def _normalize_text(text: str) -> str:
        low = text.strip().lower()
        for src_phrase, target_phrase in _STT_NORMALIZATIONS:
            if src_phrase in low:
                low = low.replace(src_phrase, target_phrase)
        return low

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        tokens: set[str] = set()
        norm = ProductKnowledgeBase._normalize_text(text)
        for tok in _TOKEN_RE.findall(norm):
            if tok in _STOP_WORDS or len(tok) < 2:
                continue
            stemmed = _stem_token(tok)
            tokens.add(tok)
            tokens.add(stemmed)
            for candidate in (tok, stemmed):
                if candidate in _HINGLISH_SYNONYMS:
                    for syn in _HINGLISH_SYNONYMS[candidate]:
                        for s_tok in _TOKEN_RE.findall(syn.lower()):
                            tokens.add(s_tok)
                            tokens.add(_stem_token(s_tok))
        return tokens

    def _expand_fuzzy_query_tokens(self, tokens: set[str]) -> set[str]:
        """Match mild voice-STT phonetic typos (e.g. 'kuid' -> 'kwid') against verified vocabulary."""
        if not self._vocabulary:
            return tokens
        expanded = set(tokens)
        for tok in tokens:
            if not tok.isascii() or len(tok) < 4 or tok in self._vocabulary:
                continue
            matches = difflib.get_close_matches(tok, self._vocabulary, n=1, cutoff=0.80)
            if matches:
                expanded.add(matches[0])
        return expanded

    def _build_keyword_set(
        self,
        entry: dict[str, Any],
        title: str,
        summary_en: str = "",
        summary_hi: str = "",
        extra_keywords: list[str] | None = None,
    ) -> set[str]:
        kw_parts: list[str] = [title, summary_en, summary_hi]
        raw_kw = entry.get("keywords", []) or []
        kw_parts.extend(str(k) for k in raw_kw)
        if extra_keywords:
            kw_parts.extend(extra_keywords)
        return self._tokenize(" ".join(kw_parts))

    @property
    def product_name(self) -> str:
        """Return configured verified product name or neutral fallback."""
        product = self._data.get("product") or {}
        return str(product.get("name", "Configured Product"))

    @property
    def verified_count(self) -> int:
        """Return count of verified knowledge items loaded."""
        return len(self._verified_items)

    @property
    def unapproved_count(self) -> int:
        """Return count of explicitly unapproved items loaded."""
        return len(self._unapproved_items)

    def query(
        self,
        user_query: str,
        *,
        language: LanguageCode = "en",
        top_k: int = 4,
        context_entities: list[str] | None = None,
    ) -> KnowledgeQueryResult:
        """Search verified vs unapproved vs missing product knowledge for a caller query."""
        normalized = self._normalize_text(user_query or "")
        if not normalized:
            return KnowledgeQueryResult(status=KnowledgeStatus.MISSING, query=user_query)

        # 1. Check explicitly unapproved topics/claims first.
        unapproved_hits: list[KnowledgeItem] = []
        for item, _ in self._unapproved_items:
            raw_kws = [str(k).lower() for k in item.details.get("keywords", [])]
            phrase_hit = any(kw in normalized for kw in raw_kws)
            if phrase_hit:
                unapproved_hits.append(item.model_copy(update={"score": 1.0}))

        if unapproved_hits:
            return KnowledgeQueryResult(
                status=KnowledgeStatus.UNAPPROVED,
                query=user_query,
                unapproved_hits=unapproved_hits,
                context_text="",
            )

        # 2. Build query tokens (with synonym expansion + STT fuzzy correction + follow-up context).
        raw_tokens = self._tokenize(normalized)
        query_tokens = self._expand_fuzzy_query_tokens(raw_tokens)

        if context_entities and any(hint in normalized for hint in _FOLLOWUP_PRONOUN_HINTS):
            for ent in context_entities:
                query_tokens.update(self._tokenize(str(ent)))

        # 3. Score verified entries using exact keyword-phrase boosts + stemmed token overlap.
        direct_words = {t for t in _TOKEN_RE.findall(normalized) if t not in _STOP_WORDS and len(t) >= 2}
        direct_stemmed = direct_words | {_stem_token(t) for t in direct_words}

        scored: list[KnowledgeItem] = []
        is_overview_query = any(hint in normalized for hint in _GENERAL_OVERVIEW_HINTS)
        wants_case_study = any(
            hint in normalized
            for hint in ("case study", "example", "story", "udaharan", "उदाहरण", "केस")
        )

        for item, item_tokens in self._verified_items:
            score = 0.0
            explicit_kws = list(
                dict.fromkeys(
                    str(k).strip().lower()
                    for k in item.details.get("keywords", [])
                    if str(k).strip()
                )
            )
            explicit_seen: set[str] = set()
            for kw in explicit_kws:
                stemmed_kw = _stem_token(kw)
                if stemmed_kw in explicit_seen:
                    continue
                if " " in kw and kw in normalized:
                    score += 3.5
                    explicit_seen.add(stemmed_kw)
                elif kw in direct_stemmed or stemmed_kw in direct_stemmed:
                    score += 3.0
                    explicit_seen.add(stemmed_kw)
                elif kw in query_tokens or stemmed_kw in query_tokens:
                    score += 1.5
                    explicit_seen.add(stemmed_kw)

            # Title tokens (not already in explicit keywords) provide a gentle signal.
            title_kws = [
                t
                for t in _TOKEN_RE.findall((item.title or "").lower())
                if len(t) > 2 and t not in _STOP_WORDS and _stem_token(t) not in explicit_seen
            ]
            for kw in dict.fromkeys(title_kws):
                stemmed_kw = _stem_token(kw)
                if kw in direct_stemmed or stemmed_kw in direct_stemmed:
                    score += 1.5
                elif kw in query_tokens or stemmed_kw in query_tokens:
                    score += 0.75

            overlap = query_tokens.intersection(item_tokens)
            score += 0.75 * len(overlap)

            if is_overview_query and item.category in ("product", "features"):
                score += 1.5
            if score > 0 and item.category in ("features", "technical_specifications", "workflows"):
                score += 0.5
            if wants_case_study and item.category == "case_studies" and score > 0:
                score += 2.0

            if score >= 1.5:
                scored.append(item.model_copy(update={"score": round(score, 3)}))

        scored.sort(key=lambda x: x.score, reverse=True)
        matched = scored[:top_k]

        if not matched:
            return KnowledgeQueryResult(
                status=KnowledgeStatus.MISSING,
                query=user_query,
                matched_items=[],
                context_text="",
            )

        context_lines = [f"PRODUCT: {self.product_name} (Verified Knowledge Only)"]
        for item in matched:
            summary = item.summary_hi if (language == "hi" and item.summary_hi) else item.summary_en
            context_lines.append(f"[{item.category.upper()}] {item.title}: {summary}")
            if item.category == "case_studies" and item.details.get("verified_outcomes"):
                outcomes = "; ".join(str(o) for o in item.details["verified_outcomes"])
                context_lines.append(f"  Verified Outcomes: {outcomes}")
            if item.category == "technical_specifications" and item.details.get("details"):
                spec_pairs = ", ".join(
                    f"{k}={v}" for k, v in item.details["details"].items()
                )
                context_lines.append(f"  Verified Specs: {spec_pairs}")
            if item.category == "supported_integrations" and item.details.get("auth_methods"):
                auth_s = ", ".join(str(a) for a in item.details["auth_methods"])
                context_lines.append(f"  Connectivity: {auth_s}")

        return KnowledgeQueryResult(
            status=KnowledgeStatus.VERIFIED,
            query=user_query,
            matched_items=matched,
            context_text="\n".join(context_lines),
        )


def entry_keywords(item: KnowledgeItem) -> list[str]:
    """Extract deduplicated normalized keywords from a KnowledgeItem's details and title."""
    kws: list[str] = [str(k).strip().lower() for k in item.details.get("keywords", []) if str(k).strip()]
    if item.title:
        kws.extend(t for t in _TOKEN_RE.findall(item.title.lower()) if len(t) > 2)
    return list(dict.fromkeys(kws))
