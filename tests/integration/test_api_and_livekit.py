"""Integration tests for FastAPI backend, LiveKit token verification, and concurrent calls."""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient

from src.conversation_manager import ConversationManager
from src.livekit_manager import VoicePipelineOrchestrator
from src.llm_processor import SalesLLMProcessor
from src.main import create_fastapi_app
from src.models.schemas import TranscriptSegment
from src.security.token_service import LiveKitTokenService, TokenMintRequest
from src.services.analytics import AnalyticsService
from tests.conftest import FakeAsyncOpenAI


@pytest.mark.integration
def test_fastapi_health_readiness_scenario_and_token_minting(test_settings):
    conv_mgr = ConversationManager()
    analytics = AnalyticsService(log_dir=test_settings.analytics_log_dir, settings=test_settings)
    token_svc = LiveKitTokenService(settings=test_settings)
    app = create_fastapi_app(
        settings=test_settings,
        conversation_manager=conv_mgr,
        analytics_service=analytics,
        token_service=token_svc,
    )
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["scenario"] == "sales"

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["ready"] is True

    scenario = client.get("/api/v1/scenario")
    assert scenario.status_code == 200
    assert scenario.json()["scenario_id"] == "sales"
    assert scenario.json()["allow_scenario_switching"] is False

    # Mint server-side LiveKit token with valid Bearer auth.
    headers = {"Authorization": f"Bearer {test_settings.api_auth_token.get_secret_value()}"}
    tok_resp = client.post(
        "/api/v1/livekit/token",
        json={"room_name": "sales-room-01", "participant_identity": "caller-101"},
        headers=headers,
    )
    assert tok_resp.status_code == 200
    body = tok_resp.json()
    assert body["room_name"] == "sales-room-01"
    assert body["participant_identity"] == "caller-101"
    assert body["scenario"] == "sales"
    assert body["expires_in_seconds"] <= 900
    assert test_settings.livekit_api_secret.get_secret_value() not in str(body)

    # Verify cryptographic token claims with LiveKit TokenVerifier.
    claims = token_svc.verify_participant_token(body["token"], expected_room="sales-room-01")
    assert claims.identity == "caller-101"
    assert claims.video.room_join is True
    assert not claims.video.room_admin
    assert not claims.video.room_create

    analytics_resp = client.get("/api/v1/analytics/summary", headers=headers)
    assert analytics_resp.status_code == 200
    assert "total_sessions" in analytics_resp.json()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_concurrent_calls_isolation_and_analytics(test_settings):
    conv_mgr = ConversationManager()
    analytics = AnalyticsService(log_dir=test_settings.analytics_log_dir, settings=test_settings)
    fake_openai = FakeAsyncOpenAI(
        responses=[
            "Verified feature details for caller session.",
            "Verified Hindi feature details: Yeh platform English aur Hindi dono support karta hai.",
        ]
    )
    orchestrator = VoicePipelineOrchestrator(
        settings=test_settings,
        conversation_manager=conv_mgr,
        analytics=analytics,
        llm_processor=SalesLLMProcessor(
            settings=test_settings,
            openai_client=fake_openai,  # type: ignore[arg-type]
        ),
    )

    async def _run_call(idx: int):
        owner = f"caller-{idx}"
        cid = orchestrator.start_call(
            initial_language="en",
            session_owner=owner,
            room_name=f"room-{idx}",
        )
        r1 = await orchestrator.process_turn(
            cid,
            transcript_segment=TranscriptSegment(
                text=f"My name is Caller{idx}. Tell me about Renault Kwid features.",
                language="en",
                confidence=0.95,
                latency_ms=120.0,
            ),
        )
        r2 = await orchestrator.process_turn(
            cid,
            transcript_segment=TranscriptSegment(
                text="Hindi mein baat karein, kya aap features samjha sakte hain?",
                language="hi",
                confidence=0.92,
                latency_ms=130.0,
            ),
        )
        orchestrator.end_call(cid)
        return cid, r1, r2

    # Run 6 concurrent sessions (>5 concurrent call requirement).
    results = await asyncio.gather(*[_run_call(i) for i in range(6)])
    assert len(results) == 6
    assert conv_mgr.active_session_count() == 0

    for idx, (cid, r1, r2) in enumerate(results):
        assert r1.language == "en"
        assert r2.language == "hi"
        ctx = conv_mgr.get_session(cid, requester_id=f"caller-{idx}")
        assert ctx.entities_extracted.get("caller_first_name") == f"Caller{idx}"
        assert ctx.language_history == ["en", "hi"]

    summary = analytics.get_summary()
    assert summary.total_sessions == 6
    assert summary.total_language_switches == 6
    assert summary.scope_compliance_rate_pct == 100.0
