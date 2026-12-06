"""Security test suite: isolation, authorization, token bounds, CORS, rate limit, secret redaction."""

from __future__ import annotations

import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from config.settings import Settings, redact_secrets
from src.conversation_manager import ConversationManager
from src.main import create_fastapi_app
from src.security.log_sanitizer import SecretRedactingFilter
from src.security.token_service import LiveKitTokenService, TokenMintRequest
from src.services.analytics import AnalyticsService


@pytest.mark.security
def test_scenario_cannot_be_switched_away_from_sales():
    with pytest.raises(ValidationError):
        Settings(active_scenario="presale")
    with pytest.raises(ValidationError):
        Settings(active_scenario="marketing")


@pytest.mark.security
def test_cross_session_isolation_prevents_unauthorized_access(test_settings):
    conv_mgr = ConversationManager()
    ctx_a = conv_mgr.create_session(session_owner="alice", room_name="room-alice")
    conv_mgr.add_turn(ctx_a.conversation_id, role="user", content="Tell me about Renault Kwid.", language="en")

    # Owner succeeds.
    assert conv_mgr.get_session(ctx_a.conversation_id, requester_id="alice").conversation_id == ctx_a.conversation_id

    # Different participant is strictly rejected.
    with pytest.raises(PermissionError):
        conv_mgr.get_session(ctx_a.conversation_id, requester_id="bob")

    # FastAPI route enforces HTTP 403 for cross-session reads and deletes.
    app = create_fastapi_app(settings=test_settings, conversation_manager=conv_mgr)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {test_settings.api_auth_token.get_secret_value()}"}

    resp_get = client.get(
        f"/api/v1/sessions/{ctx_a.conversation_id}",
        params={"participant_id": "bob"},
        headers=headers,
    )
    assert resp_get.status_code == 403

    resp_del = client.delete(
        f"/api/v1/sessions/{ctx_a.conversation_id}",
        params={"participant_id": "bob"},
        headers=headers,
    )
    assert resp_del.status_code == 403


@pytest.mark.security
def test_livekit_token_room_mismatch_and_input_validation(test_settings):
    token_svc = LiveKitTokenService(settings=test_settings)
    minted = token_svc.mint_participant_token(
        TokenMintRequest(room_name="room-alpha", participant_identity="user-1")
    )
    with pytest.raises(PermissionError):
        token_svc.verify_participant_token(minted.token, expected_room="room-beta")

    with pytest.raises(ValidationError):
        TokenMintRequest(room_name="../etc/passwd", participant_identity="user-1")


@pytest.mark.security
def test_api_authentication_fail_closed_and_rate_limiting(test_settings):
    app = create_fastapi_app(settings=test_settings)
    client = TestClient(app)

    # Unauthenticated request denied.
    unauth = client.post(
        "/api/v1/livekit/token",
        json={"room_name": "sales-room", "participant_identity": "user-1"},
    )
    assert unauth.status_code == 401

    # Wrong Bearer token denied.
    bad_auth = client.post(
        "/api/v1/livekit/token",
        json={"room_name": "sales-room", "participant_identity": "user-1"},
        headers={"Authorization": "Bearer wrong-token"},
    )
    assert bad_auth.status_code == 401

    # Fail closed if server auth token is unconfigured/placeholder.
    from pydantic import SecretStr

    unconfigured = test_settings.model_copy(
        update={"api_auth_token": SecretStr("change-me-to-a-strong-random-secret")}
    )
    unconfigured_client = TestClient(create_fastapi_app(settings=unconfigured))
    resp_503 = unconfigured_client.get(
        "/api/v1/analytics/summary",
        headers={"Authorization": "Bearer anything"},
    )
    assert resp_503.status_code == 503

    # Rate limit enforcement (limit configured to 10 in test_settings).
    valid_headers = {"Authorization": f"Bearer {test_settings.api_auth_token.get_secret_value()}"}
    statuses = [
        client.get("/api/v1/analytics/summary", headers=valid_headers).status_code
        for _ in range(12)
    ]
    assert 429 in statuses


@pytest.mark.security
def test_cors_explicit_origins_no_wildcard(test_settings):
    assert "*" not in test_settings.cors_origins_list
    app = create_fastapi_app(settings=test_settings)
    client = TestClient(app)
    res = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert res.headers.get("access-control-allow-origin") != "*"
    assert res.headers.get("access-control-allow-origin") != "https://evil.example.com"


@pytest.mark.security
def test_secret_redaction_in_logs_and_analytics_files(test_settings):
    secret = test_settings.openai_api_key.get_secret_value()
    lk_secret = test_settings.livekit_api_secret.get_secret_value()

    sanitized = redact_secrets(
        f"Auth failed with Bearer {secret} and {lk_secret}",
        test_settings,
    )
    assert secret not in sanitized
    assert lk_secret not in sanitized
    assert "[REDACTED]" in sanitized

    # Verify logging filter redacts records.
    rec = logging.LogRecord(
        name="voicebot.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg=f"Failure using key {secret}",
        args=(),
        exc_info=None,
    )
    SecretRedactingFilter(test_settings).filter(rec)
    assert secret not in rec.msg

    # Verify analytics JSONL redacts provider error payloads.
    analytics = AnalyticsService(log_dir=test_settings.analytics_log_dir, settings=test_settings)
    analytics.start_session("sec-session-1")
    analytics.record_provider_failure(
        "sec-session-1",
        provider="openai",
        stage="llm",
        error_message=f"Rejected key {secret} and secret {lk_secret}",
    )
    log_text = analytics.audit_log_path.read_text(encoding="utf-8")
    assert secret not in log_text
    assert lk_secret not in log_text
    assert "[REDACTED" in log_text
