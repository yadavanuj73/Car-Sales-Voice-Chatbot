"""Application entrypoint: FastAPI service (health/tokens/analytics) and LiveKit Agent worker."""

from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from livekit.agents import cli

from config.settings import (
    PROJECT_ROOT,
    Settings,
    get_active_scenario_config,
    get_settings,
)
from src.conversation_manager import ConversationManager
from src.livekit_manager import build_agent_server
from src.models.schemas import AnalyticsSummary
from src.security.api_security import (
    SlidingWindowRateLimiter,
    enforce_rate_limit,
    require_bearer_auth,
)
from src.security.log_sanitizer import configure_logging
from src.security.token_service import (
    LiveKitTokenService,
    TokenMintRequest,
    TokenMintResponse,
)
from src.services.analytics import AnalyticsService
from src.services.knowledge_base import ProductKnowledgeBase

logger = logging.getLogger("voicebot.main")


def create_fastapi_app(
    *,
    settings: Settings | None = None,
    conversation_manager: ConversationManager | None = None,
    analytics_service: AnalyticsService | None = None,
    token_service: LiveKitTokenService | None = None,
) -> FastAPI:
    """Construct the FastAPI backend exposing health, LiveKit tokens, and analytics."""
    if settings is None and (PROJECT_ROOT / ".env").exists():
        load_dotenv(PROJECT_ROOT / ".env", override=True)
        get_settings.cache_clear()
    cfg = settings or get_settings()
    configure_logging(cfg)
    scenario_cfg = get_active_scenario_config()
    conv_mgr = conversation_manager or ConversationManager(
        max_turns_in_context=cfg.conversation_max_turns_in_context,
        summary_trigger_turns=cfg.conversation_summary_trigger_turns,
    )
    analytics = analytics_service or AnalyticsService(settings=cfg)
    tokens = token_service or LiveKitTokenService(settings=cfg)
    knowledge = ProductKnowledgeBase()
    rate_limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        analytics.cleanup_expired_logs()
        logger.info(
            "Voicebot API initialized",
            extra={
                "scenario": scenario_cfg.scenario_id,
                "knowledge_items": knowledge.verified_count,
            },
        )
        yield

    fastapi_app = FastAPI(
        title="LiveKit Multilingual Sales Voicebot API",
        version="1.0.0",
        description="Option B (Sales Bot) voicebot health, server-side LiveKit token minting, and analytics.",
        lifespan=lifespan,
        docs_url="/docs" if cfg.environment == "development" else None,
        redoc_url=None,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
    )

    fastapi_app.state.settings = cfg
    fastapi_app.state.conversation_manager = conv_mgr
    fastapi_app.state.analytics = analytics
    fastapi_app.state.token_service = tokens
    fastapi_app.state.knowledge_base = knowledge

    @fastapi_app.exception_handler(Exception)
    async def _sanitized_exception_handler(_req: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled API exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An internal server error occurred."},
        )

    @fastapi_app.get("/health")
    async def health_check() -> dict[str, Any]:
        """Liveness probe for container orchestration and local checks."""
        return {
            "status": "healthy",
            "scenario": scenario_cfg.scenario_id,
            "scenario_name": scenario_cfg.scenario_name,
            "active_sessions": conv_mgr.active_session_count(),
        }

    @fastapi_app.get("/ready")
    async def readiness_check() -> JSONResponse:
        """Readiness probe validating active scenario lock, knowledge base, and credentials."""
        missing = cfg.validate_runtime_secrets(require_api_auth=(cfg.environment == "production"))
        ready = len(missing) == 0 and knowledge.verified_count > 0
        payload = {
            "ready": ready,
            "scenario": scenario_cfg.scenario_id,
            "knowledge_verified_items": knowledge.verified_count,
            "missing_credentials": missing,
        }
        code = status.HTTP_200_OK if ready else status.HTTP_503_SERVICE_UNAVAILABLE
        return JSONResponse(status_code=code, content=payload)

    @fastapi_app.get("/api/v1/scenario")
    async def get_active_scenario() -> dict[str, Any]:
        """Expose active scenario policy summary (read-only; scenario switching disabled)."""
        return {
            "scenario_id": scenario_cfg.scenario_id,
            "scenario_name": scenario_cfg.scenario_name,
            "allow_scenario_switching": scenario_cfg.allow_scenario_switching,
            "supported_languages": scenario_cfg.languages.get("supported", ["en", "hi"]),
            "stt_provider": cfg.stt_provider,
            "tts_provider": cfg.tts_provider,
            "product_name": knowledge.product_name,
        }

    def _auth_dep(req: Request) -> str:
        from fastapi.security import HTTPAuthorizationCredentials

        enforce_rate_limit(req, rate_limiter)
        auth_header = req.headers.get("Authorization", "")
        creds = None
        if auth_header.lower().startswith("bearer "):
            creds = HTTPAuthorizationCredentials(
                scheme="Bearer", credentials=auth_header[7:].strip()
            )
        return require_bearer_auth(credentials=creds, settings=cfg)

    @fastapi_app.post("/api/v1/livekit/token", response_model=TokenMintResponse)
    async def create_livekit_token(
        payload: TokenMintRequest,
        _auth: str = Depends(_auth_dep),
    ) -> TokenMintResponse:
        """Issue a short-lived least-privilege LiveKit JWT token for a room participant."""
        try:
            return tokens.mint_participant_token(payload)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @fastapi_app.get("/api/v1/analytics/summary", response_model=AnalyticsSummary)
    async def get_analytics_summary(_auth: str = Depends(_auth_dep)) -> AnalyticsSummary:
        """Return aggregated call duration, language switch, scope compliance, and latency stats."""
        return analytics.get_summary()

    @fastapi_app.get("/api/v1/sessions/{conversation_id}")
    async def get_session_context(
        conversation_id: str,
        participant_id: str,
        _auth: str = Depends(_auth_dep),
    ) -> dict[str, Any]:
        """Retrieve isolated conversation context only if participant_id owns the session."""
        try:
            ctx = conv_mgr.get_session(conversation_id, requester_id=participant_id)
            return ctx.to_spec_dict()
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation session not found.",
            ) from exc
        except PermissionError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied for this conversation session.",
            ) from exc

    @fastapi_app.delete("/api/v1/sessions/{conversation_id}")
    async def delete_session_context(
        conversation_id: str,
        participant_id: str,
        _auth: str = Depends(_auth_dep),
    ) -> dict[str, Any]:
        """Delete a conversation session after verifying participant ownership."""
        try:
            conv_mgr.get_session(conversation_id, requester_id=participant_id)
        except KeyError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Conversation session not found.",
            ) from exc
        except PermissionError as exc:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access denied for this conversation session.",
            ) from exc
        deleted = conv_mgr.delete_session(conversation_id)
        return {"deleted": deleted, "conversation_id": conversation_id}

    return fastapi_app


app = create_fastapi_app()


async def _serve_combined() -> None:
    """Run FastAPI HTTP service alongside the LiveKit AgentServer worker."""
    cfg = get_settings()
    conv_mgr = app.state.conversation_manager
    analytics = app.state.analytics
    agent_server = build_agent_server(
        settings=cfg,
        conversation_manager=conv_mgr,
        analytics=analytics,
    )
    uv_config = uvicorn.Config(
        app,
        host=cfg.api_host,
        port=cfg.api_port,
        log_level=cfg.log_level.lower(),
    )
    uv_server = uvicorn.Server(uv_config)
    await asyncio.gather(
        uv_server.serve(),
        agent_server.run(),
    )


def main() -> None:
    """CLI dispatcher: `api`, `serve`, or LiveKit `start`/`dev`/`console`."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(env_file, override=True)
        get_settings.cache_clear()
    cfg = get_settings()
    configure_logging(cfg)
    mode = sys.argv[1] if len(sys.argv) > 1 else "api"

    if mode == "api":
        uvicorn.run(
            "src.main:app",
            host=cfg.api_host,
            port=cfg.api_port,
            log_level=cfg.log_level.lower(),
        )
        return

    if mode == "serve":
        asyncio.run(_serve_combined())
        return

    # Standard LiveKit Agents worker CLI (start | dev | console | download-files)
    server = build_agent_server(
        settings=cfg,
        conversation_manager=app.state.conversation_manager,
        analytics=app.state.analytics,
    )
    cli.run_app(server)


if __name__ == "__main__":
    main()
