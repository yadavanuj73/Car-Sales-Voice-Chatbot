"""Centralized configuration, scenario enforcement, and secret hygiene."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCENARIOS_DIR = PROJECT_ROOT / "config" / "scenarios"
PROMPTS_DIR = PROJECT_ROOT / "config" / "prompts"

ALLOWED_ACTIVE_SCENARIO = "sales"
VALID_SCENARIO_NAMES = ("presale", "sales", "marketing")


class ScenarioConfig(BaseModel):
    """Validated representation of a business scenario YAML file."""

    scenario_id: Literal["presale", "sales", "marketing"]
    scenario_name: str
    active: bool = False
    runtime_enabled: bool = False
    allow_scenario_switching: bool = False
    system_prompt_file: str
    knowledge_file: str | None = None
    languages: dict[str, Any] = Field(default_factory=dict)
    stt: dict[str, Any] = Field(default_factory=dict)
    tts: dict[str, Any] = Field(default_factory=dict)
    llm: dict[str, Any] = Field(default_factory=dict)
    scope: dict[str, Any] = Field(default_factory=dict)


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Scenario lock: Option B (Sales Bot) is strictly enforced at runtime.
    active_scenario: str = Field(default=ALLOWED_ACTIVE_SCENARIO)
    environment: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    # LiveKit credentials and worker settings
    livekit_url: str = ""
    livekit_api_key: SecretStr = SecretStr("")
    livekit_api_secret: SecretStr = SecretStr("")
    livekit_agent_name: str = "sales-voicebot-agent"
    livekit_token_ttl_seconds: int = Field(default=900, ge=60, le=3600)

    # STT configuration
    stt_provider: Literal["deepgram", "sarvam"] = "deepgram"
    deepgram_api_key: SecretStr = SecretStr("")
    deepgram_model: str = "nova-3"
    deepgram_language: str = "multi"
    deepgram_language_hint: str = "en,hi"
    deepgram_endpointing_ms: int = Field(default=300, ge=25, le=3000)
    deepgram_utterance_end_ms: int = Field(default=1000, ge=500, le=5000)
    stt_timeout_seconds: float = Field(default=8.0, ge=1.0, le=30.0)

    # LLM configuration
    llm_provider: Literal["openai", "sarvam"] = "openai"
    openai_api_key: SecretStr = SecretStr("")
    openai_model: str = "gpt-4o-mini"
    openai_fallback_model: str = "gpt-4o"
    openai_base_url: str = ""
    sarvam_llm_model: str = "sarvam-105b-conversations"
    llm_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    llm_max_tokens: int = Field(default=220, ge=50, le=1024)
    llm_timeout_seconds: float = Field(default=8.0, ge=1.0, le=30.0)

    # TTS configuration
    tts_provider: Literal["elevenlabs", "sarvam"] = "elevenlabs"
    elevenlabs_api_key: SecretStr = SecretStr("")
    elevenlabs_model: str = "eleven_flash_v2_5"
    elevenlabs_voice_id_en: str = "pzxut4zZz4GImZNlqQ3H"
    elevenlabs_voice_id_hi: str = "90ipbRoKi4CpHXvKVtl0"
    elevenlabs_speech_speed: float = Field(default=0.98, ge=0.8, le=1.2)
    elevenlabs_stability: float = Field(default=0.55, ge=0.0, le=1.0)
    elevenlabs_similarity_boost: float = Field(default=0.80, ge=0.0, le=1.0)
    elevenlabs_style: float = Field(default=0.15, ge=0.0, le=1.0)
    tts_timeout_seconds: float = Field(default=8.0, ge=1.0, le=30.0)

    # Sarvam AI configuration
    sarvam_api_key: SecretStr = SecretStr("")
    sarvam_stt_model: str = "saaras:v4"
    sarvam_tts_model: str = "bulbul:v4-flash"
    sarvam_voice_en: str = "simran_en_sales"
    sarvam_voice_hi: str = "simran_hi_sales"

    # Controlled product knowledge file
    product_knowledge_path: str = "config/knowledge/product_knowledge.yaml"

    # FastAPI & API security
    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    api_auth_token: SecretStr = SecretStr("")
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    rate_limit_requests: int = Field(default=60, ge=1, le=5000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    # Conversation & analytics settings
    conversation_max_turns_in_context: int = Field(default=12, ge=4, le=100)
    conversation_summary_trigger_turns: int = Field(default=8, ge=2, le=50)
    analytics_log_dir: str = "logs"
    analytics_retention_days: int = Field(default=30, ge=1, le=365)
    loki_url: str = ""
    loki_tags_app: str = "sales-voicebot"

    @field_validator("active_scenario")
    @classmethod
    def enforce_sales_scenario_only(cls, value: str) -> str:
        """Strictly lock runtime operation to Option B: Sales Bot."""
        normalized = value.strip().lower()
        if normalized != ALLOWED_ACTIVE_SCENARIO:
            raise ValueError(
                f"Active scenario '{value}' is not permitted. Only '{ALLOWED_ACTIVE_SCENARIO}' "
                "(Option B: Sales Bot) is active in this deployment."
            )
        return normalized

    @property
    def cors_origins_list(self) -> list[str]:
        """Return explicit, non-wildcard CORS origins list."""
        origins = [o.strip() for o in self.allowed_origins.split(",") if o.strip()]
        return origins

    @property
    def deepgram_language_hints_list(self) -> list[str]:
        """Return parsed language hint list for Deepgram Nova-3."""
        return [item.strip() for item in self.deepgram_language_hint.split(",") if item.strip()]

    def resolve_path(self, relative_or_abs: str) -> Path:
        """Resolve a configured file path relative to the project root."""
        p = Path(relative_or_abs)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    def configured_secret_values(self) -> list[str]:
        """Collect non-empty, non-placeholder secrets for log redaction."""
        placeholders = {
            "",
            "your_livekit_api_key",
            "your_livekit_api_secret",
            "your_deepgram_api_key",
            "your_openai_api_key",
            "your_elevenlabs_api_key",
            "your_sarvam_api_key",
            "change-me-to-a-strong-random-secret",
        }
        secret_fields = (
            self.livekit_api_key,
            self.livekit_api_secret,
            self.deepgram_api_key,
            self.openai_api_key,
            self.elevenlabs_api_key,
            self.sarvam_api_key,
            self.api_auth_token,
        )
        values: list[str] = []
        for s in secret_fields:
            raw = s.get_secret_value().strip()
            if raw and raw not in placeholders and len(raw) >= 6:
                values.append(raw)
        return values

    def validate_runtime_secrets(self, *, require_api_auth: bool = False) -> list[str]:
        """Validate that required provider credentials are present and non-placeholder."""
        missing: list[str] = []

        def _is_missing(val: str) -> bool:
            v = val.strip()
            return not v or v.startswith("your_") or v.startswith("change-me")

        if not self.livekit_url or "your-project" in self.livekit_url:
            missing.append("LIVEKIT_URL")
        if _is_missing(self.livekit_api_key.get_secret_value()):
            missing.append("LIVEKIT_API_KEY")
        if _is_missing(self.livekit_api_secret.get_secret_value()):
            missing.append("LIVEKIT_API_SECRET")
        if self.llm_provider == "openai" and _is_missing(
            self.openai_api_key.get_secret_value()
        ):
            missing.append("OPENAI_API_KEY")
        elif self.llm_provider == "sarvam" and _is_missing(
            self.sarvam_api_key.get_secret_value()
        ):
            missing.append("SARVAM_API_KEY")

        if self.stt_provider == "deepgram" and _is_missing(
            self.deepgram_api_key.get_secret_value()
        ):
            missing.append("DEEPGRAM_API_KEY")
        elif self.stt_provider == "sarvam" and _is_missing(
            self.sarvam_api_key.get_secret_value()
        ):
            missing.append("SARVAM_API_KEY")

        if self.tts_provider == "elevenlabs" and _is_missing(
            self.elevenlabs_api_key.get_secret_value()
        ):
            missing.append("ELEVENLABS_API_KEY")
        elif self.tts_provider == "sarvam" and _is_missing(
            self.sarvam_api_key.get_secret_value()
        ):
            missing.append("SARVAM_API_KEY")

        if require_api_auth and _is_missing(self.api_auth_token.get_secret_value()):
            missing.append("API_AUTH_TOKEN")

        return missing

    def masked_summary(self) -> dict[str, Any]:
        """Return safe non-secret runtime diagnostics summary."""
        return {
            "active_scenario": self.active_scenario,
            "environment": self.environment,
            "stt_provider": self.stt_provider,
            "llm_provider": self.llm_provider,
            "tts_provider": self.tts_provider,
            "openai_model": self.sarvam_llm_model if self.llm_provider == "sarvam" else self.openai_model,
            "livekit_configured": bool(self.livekit_url and "your-project" not in self.livekit_url),
            "missing_credentials": self.validate_runtime_secrets(),
        }


def load_scenario_config(scenario_name: str = ALLOWED_ACTIVE_SCENARIO) -> ScenarioConfig:
    """Load and validate a scenario YAML file without activating inactive scenarios."""
    normalized = scenario_name.strip().lower()
    if normalized not in VALID_SCENARIO_NAMES:
        raise ValueError(f"Unknown scenario '{scenario_name}'. Expected one of {VALID_SCENARIO_NAMES}.")

    path = SCENARIOS_DIR / f"{normalized}_config.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Scenario configuration not found: {path}")

    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    return ScenarioConfig.model_validate(raw)


def get_active_scenario_config() -> ScenarioConfig:
    """Return the active runtime scenario configuration (strictly locked to Sales Bot)."""
    config = load_scenario_config(ALLOWED_ACTIVE_SCENARIO)
    if not config.active or not config.runtime_enabled or config.scenario_id != ALLOWED_ACTIVE_SCENARIO:
        raise RuntimeError(
            "Invalid runtime configuration: 'sales_config.yaml' must have active=true and runtime_enabled=true."
        )
    return config


def load_system_prompt(scenario_name: str = ALLOWED_ACTIVE_SCENARIO) -> str:
    """Load system prompt text for the specified scenario (runtime uses 'sales' only)."""
    cfg = load_scenario_config(scenario_name)
    prompt_path = (PROJECT_ROOT / cfg.system_prompt_file).resolve()
    if not prompt_path.exists():
        raise FileNotFoundError(f"System prompt file not found: {prompt_path}")
    content = prompt_path.read_text(encoding="utf-8").strip()
    if not content:
        raise ValueError(f"System prompt file is empty: {prompt_path}")
    return content


_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/]+=*", re.IGNORECASE)
_SK_KEY_PATTERN = re.compile(
    r"\b(sk[-_][A-Za-z0-9_\-]{10,}|dg_[A-Za-z0-9_\-]{10,}|xi_[A-Za-z0-9_\-]{10,}|AQ\.[A-Za-z0-9_\-]{12,}|AIza[A-Za-z0-9_\-]{20,})\b"
)


def redact_secrets(text: str, settings: Settings | None = None) -> str:
    """Redact known configured credentials and common API key patterns from text."""
    if not text:
        return text
    redacted = _BEARER_PATTERN.sub(r"\1[REDACTED]", text)
    redacted = _SK_KEY_PATTERN.sub("[REDACTED_API_KEY]", redacted)
    cfg = settings or get_settings()
    for secret in cfg.configured_secret_values():
        if secret in redacted:
            redacted = redacted.replace(secret, "[REDACTED]")
    return redacted


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
