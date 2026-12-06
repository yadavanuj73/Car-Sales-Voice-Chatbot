"""Server-side LiveKit access token minting, least-privilege grants, and ownership checks."""

from __future__ import annotations

import re
import threading
from datetime import timedelta

from livekit import api as lk_api
from pydantic import BaseModel, Field, field_validator

from config.settings import Settings, get_settings

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")


class TokenMintRequest(BaseModel):
    """Validated request payload for minting a participant LiveKit room token."""

    room_name: str = Field(..., min_length=3, max_length=64)
    participant_identity: str = Field(..., min_length=3, max_length=64)
    participant_name: str | None = Field(default=None, max_length=64)
    ttl_seconds: int | None = Field(default=None, ge=60, le=3600)

    @field_validator("room_name", "participant_identity")
    @classmethod
    def validate_safe_identifier(cls, value: str) -> str:
        cleaned = value.strip()
        if not _SAFE_ID_RE.match(cleaned):
            raise ValueError(
                "Identifier must be 3-64 characters containing only letters, digits, '-' or '_'."
            )
        return cleaned


class TokenMintResponse(BaseModel):
    """Server-minted LiveKit connection bundle (never exposes API secrets)."""

    token: str
    livekit_url: str
    room_name: str
    participant_identity: str
    expires_in_seconds: int
    scenario: str = "sales"


class LiveKitTokenService:
    """Issues and verifies short-lived, room-scoped LiveKit JWT tokens server-side."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._room_owners: dict[str, set[str]] = {}
        self._lock = threading.RLock()

    def _require_credentials(self) -> tuple[str, str]:
        api_key = self.settings.livekit_api_key.get_secret_value().strip()
        api_secret = self.settings.livekit_api_secret.get_secret_value().strip()
        if (
            not api_key
            or not api_secret
            or api_key.startswith("your_")
            or api_secret.startswith("your_")
        ):
            raise RuntimeError("LiveKit server credentials are not configured.")
        return api_key, api_secret

    def mint_participant_token(self, req: TokenMintRequest) -> TokenMintResponse:
        """Mint a short-lived least-privilege JWT bound strictly to one room and identity."""
        api_key, api_secret = self._require_credentials()
        ttl = min(
            req.ttl_seconds or self.settings.livekit_token_ttl_seconds,
            3600,
        )

        # Least-privilege participant permissions: can join/publish/subscribe in assigned room only.
        grants = lk_api.VideoGrants(
            room_join=True,
            room=req.room_name,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=False,
            room_admin=False,
            room_create=False,
            room_list=False,
            room_record=False,
            hidden=False,
            agent=False,
        )

        token_builder = (
            lk_api.AccessToken(api_key, api_secret)
            .with_identity(req.participant_identity)
            .with_name(req.participant_name or req.participant_identity)
            .with_ttl(timedelta(seconds=ttl))
            .with_grants(grants)
        )
        if self.settings.livekit_agent_name.strip():
            token_builder = token_builder.with_room_config(
                lk_api.RoomConfiguration(
                    agents=[
                        lk_api.RoomAgentDispatch(
                            agent_name=self.settings.livekit_agent_name.strip()
                        )
                    ]
                )
            )
        jwt_token = token_builder.to_jwt()

        with self._lock:
            owners = self._room_owners.setdefault(req.room_name, set())
            owners.add(req.participant_identity)

        return TokenMintResponse(
            token=jwt_token,
            livekit_url=self.settings.livekit_url,
            room_name=req.room_name,
            participant_identity=req.participant_identity,
            expires_in_seconds=ttl,
            scenario="sales",
        )

    def verify_participant_token(
        self,
        token: str,
        *,
        expected_room: str | None = None,
    ) -> lk_api.access_token.Claims:
        """Verify token cryptographic signature, expiration, and room binding."""
        api_key, api_secret = self._require_credentials()
        verifier = lk_api.TokenVerifier(api_key=api_key, api_secret=api_secret)
        claims = verifier.verify(token, verify_signature=True)

        if expected_room and claims.video.room != expected_room:
            raise PermissionError(
                f"Token room '{claims.video.room}' does not match requested room '{expected_room}'."
            )
        if not claims.video.room_join:
            raise PermissionError("Token lacks room_join permission.")
        if claims.video.room_admin or claims.video.room_create:
            raise PermissionError("Participant token must not carry admin or room_create privileges.")
        return claims

    def authorize_room_access(self, room_name: str, participant_identity: str) -> bool:
        """Check whether a participant identity was explicitly authorized for a room."""
        with self._lock:
            owners = self._room_owners.get(room_name)
            if not owners:
                return False
            return participant_identity in owners
