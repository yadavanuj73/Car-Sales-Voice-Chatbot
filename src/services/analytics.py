"""Conversation audit logging, secret-free JSONL persistence, retention, and analytics."""

from __future__ import annotations

import json
import logging
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config.settings import PROJECT_ROOT, Settings, get_settings, redact_secrets
from src.models.schemas import AnalyticsSummary, LanguageCode, SessionMetricsRecord

logger = logging.getLogger("voicebot.analytics")


class AnalyticsService:
    """Tracks per-call metrics, latency distributions, scope compliance, and audit JSONL logs."""

    def __init__(
        self,
        *,
        log_dir: str | Path | None = None,
        retention_days: int | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        raw_dir = Path(log_dir) if log_dir else Path(self.settings.analytics_log_dir)
        self.log_dir = raw_dir if raw_dir.is_absolute() else (PROJECT_ROOT / raw_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.retention_days = retention_days or self.settings.analytics_retention_days
        self._records: dict[str, SessionMetricsRecord] = {}
        self._active_ids: set[str] = set()
        self._lock = threading.RLock()

    @property
    def audit_log_path(self) -> Path:
        """Daily rotated JSONL audit log path."""
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self.log_dir / f"conversations_{date_str}.jsonl"

    def start_session(
        self,
        conversation_id: str,
        *,
        initial_language: LanguageCode = "en",
    ) -> SessionMetricsRecord:
        """Initialize metrics tracking for a newly connected call."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            rec = SessionMetricsRecord(
                conversation_id=conversation_id,
                scenario="sales",
                session_start_time=now_iso,
                languages_used=[initial_language],
            )
            self._records[conversation_id] = rec
            self._active_ids.add(conversation_id)
        self._append_event(
            {
                "event": "session_started",
                "timestamp": now_iso,
                "conversation_id": conversation_id,
                "scenario": "sales",
                "initial_language": initial_language,
            }
        )
        return rec.model_copy(deep=True)

    def record_turn(
        self,
        conversation_id: str,
        *,
        language: LanguageCode,
        topic_category: str,
        user_intent: str,
        language_switched: bool = False,
        scope_violated: bool = False,
        stt_latency_ms: float | None = None,
        llm_latency_ms: float | None = None,
        tts_latency_ms: float | None = None,
        e2e_latency_ms: float | None = None,
    ) -> None:
        """Record turn-level performance, topic, intent, and policy telemetry."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            rec = self._records.get(conversation_id)
            if rec is None:
                rec = self.start_session(conversation_id, initial_language=language)
            rec.turn_count += 1
            if language not in rec.languages_used:
                rec.languages_used.append(language)
            if language_switched:
                rec.language_switches += 1
            if topic_category and topic_category not in rec.topic_categories:
                rec.topic_categories.append(topic_category)
            if user_intent and user_intent not in rec.user_intents:
                rec.user_intents.append(user_intent)
            if scope_violated:
                rec.scope_violations += 1
            if stt_latency_ms is not None and stt_latency_ms >= 0:
                rec.stt_latencies_ms.append(round(stt_latency_ms, 3))
            if llm_latency_ms is not None and llm_latency_ms >= 0:
                rec.llm_latencies_ms.append(round(llm_latency_ms, 3))
            if tts_latency_ms is not None and tts_latency_ms >= 0:
                rec.tts_latencies_ms.append(round(tts_latency_ms, 3))
            if e2e_latency_ms is not None and e2e_latency_ms >= 0:
                rec.e2e_latencies_ms.append(round(e2e_latency_ms, 3))

        self._append_event(
            {
                "event": "turn_completed",
                "timestamp": now_iso,
                "conversation_id": conversation_id,
                "language": language,
                "language_switched": language_switched,
                "topic_category": topic_category,
                "user_intent": user_intent,
                "scope_violated": scope_violated,
                "stt_latency_ms": stt_latency_ms,
                "llm_latency_ms": llm_latency_ms,
                "tts_latency_ms": tts_latency_ms,
                "e2e_latency_ms": e2e_latency_ms,
            }
        )

    def record_provider_failure(
        self,
        conversation_id: str,
        *,
        provider: str,
        stage: str,
        error_message: str,
    ) -> None:
        """Record sanitized provider failure telemetry (never stores credentials)."""
        now_iso = datetime.now(timezone.utc).isoformat()
        sanitized = redact_secrets(error_message, self.settings)
        with self._lock:
            rec = self._records.get(conversation_id)
            if rec is not None:
                rec.provider_failures += 1
        self._append_event(
            {
                "event": "provider_failure",
                "timestamp": now_iso,
                "conversation_id": conversation_id,
                "provider": provider,
                "stage": stage,
                "error": sanitized,
            }
        )

    def end_session(self, conversation_id: str) -> SessionMetricsRecord | None:
        """Finalize session end time, duration, and persist session summary record."""
        now = datetime.now(timezone.utc)
        now_iso = now.isoformat()
        with self._lock:
            rec = self._records.get(conversation_id)
            if rec is None:
                return None
            rec.session_end_time = now_iso
            start_dt = datetime.fromisoformat(rec.session_start_time)
            rec.call_duration_seconds = round(max((now - start_dt).total_seconds(), 0.0), 3)
            self._active_ids.discard(conversation_id)
            snapshot = rec.model_copy(deep=True)

        self._append_event(
            {
                "event": "session_ended",
                "timestamp": now_iso,
                "conversation_id": conversation_id,
                "call_duration_seconds": snapshot.call_duration_seconds,
                "turn_count": snapshot.turn_count,
                "language_switches": snapshot.language_switches,
                "scope_violations": snapshot.scope_violations,
                "provider_failures": snapshot.provider_failures,
            }
        )
        return snapshot

    def get_summary(self) -> AnalyticsSummary:
        """Aggregate analytics across all tracked calls."""
        with self._lock:
            records = list(self._records.values())
            active_count = len(self._active_ids)

        if not records:
            return AnalyticsSummary()

        durations = [r.call_duration_seconds for r in records if r.session_end_time is not None]
        topic_counter: Counter[str] = Counter()
        total_turns = 0
        total_switches = 0
        total_violations = 0
        total_failures = 0
        stt_all: list[float] = []
        llm_all: list[float] = []
        tts_all: list[float] = []
        e2e_all: list[float] = []

        for r in records:
            total_turns += r.turn_count
            total_switches += r.language_switches
            total_violations += r.scope_violations
            total_failures += r.provider_failures
            for t in r.topic_categories:
                topic_counter[t] += 1
            stt_all.extend(r.stt_latencies_ms)
            llm_all.extend(r.llm_latencies_ms)
            tts_all.extend(r.tts_latencies_ms)
            e2e_all.extend(r.e2e_latencies_ms)

        compliance = 100.0
        if total_turns > 0:
            # Compliant turns / total turns (all blocked attempts still produce safe redirects,
            # while tracking raw violation trigger rate separately).
            compliance = round(max(0.0, 100.0 * (1.0 - (total_violations / total_turns))), 2)

        def _avg(vals: list[float]) -> float:
            return round(sum(vals) / len(vals), 2) if vals else 0.0

        return AnalyticsSummary(
            total_sessions=len(records),
            active_sessions=active_count,
            avg_call_duration_seconds=_avg(durations),
            total_language_switches=total_switches,
            topic_category_counts=dict(topic_counter),
            total_scope_violations=total_violations,
            scope_compliance_rate_pct=compliance,
            total_provider_failures=total_failures,
            error_frequency_per_session=round(total_failures / len(records), 3),
            avg_stt_latency_ms=_avg(stt_all),
            avg_llm_latency_ms=_avg(llm_all),
            avg_tts_latency_ms=_avg(tts_all),
            avg_e2e_latency_ms=_avg(e2e_all),
        )

    def cleanup_expired_logs(self) -> int:
        """Delete audit log files older than configured retention days."""
        cutoff = datetime.now(timezone.utc) - timedelta(days=self.retention_days)
        removed = 0
        for file_path in self.log_dir.glob("conversations_*.jsonl"):
            mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
            if mtime < cutoff:
                file_path.unlink(missing_ok=True)
                removed += 1
        return removed

    def _append_event(self, payload: dict[str, Any]) -> None:
        safe_line = redact_secrets(json.dumps(payload, default=str, ensure_ascii=False), self.settings)
        try:
            with self._lock:
                with self.audit_log_path.open("a", encoding="utf-8") as fh:
                    fh.write(safe_line + "\n")
        except Exception as exc:  # pragma: no cover - filesystem error guard
            logger.error("Failed writing analytics audit event: %s", exc)
