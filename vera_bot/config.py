"""Configuration management with clean .env support and safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv_if_present() -> None:
    """Load simple KEY=VALUE pairs from .env without overriding real env vars."""
    root = Path(__file__).resolve().parent.parent
    env_path = root / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


_load_dotenv_if_present()

DEFAULT_MODELS = {
    "gemini": "gemini-3.5-flash",
    "vertex_express": "gemini-3.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-20241022",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.3-70b-versatile",
    "openrouter": "anthropic/claude-3.5-sonnet",
    "ollama": "llama3",
    "none": "deterministic-grounded-v2",
}


@dataclass(frozen=True)
class Settings:
    team_name: str = field(default_factory=lambda: os.getenv("BOT_TEAM_NAME", "Himanshu Kumar Bairwa"))
    team_members: list[str] = field(
        default_factory=lambda: [
            m.strip()
            for m in os.getenv("BOT_TEAM_MEMBERS", "Himanshu Kumar Bairwa").split(",")
            if m.strip()
        ]
    )
    contact_email: str = field(
        default_factory=lambda: os.getenv("BOT_CONTACT_EMAIL", "himanshu.kumar_ug23@nsut.ac.in")
    )
    version: str = field(default_factory=lambda: os.getenv("BOT_VERSION", "3.0.0"))
    submitted_at: str = field(
        default_factory=lambda: os.getenv("BOT_SUBMITTED_AT", "2026-12-15T09:00:00Z")
    )
    approach: str = field(
        default_factory=lambda: os.getenv(
            "BOT_APPROACH",
            "5-stage deterministic grounded composer with facts ledger, trigger strategy router, "
            "rubric-aware anti-slop guardrails, LLM circuit breaker, and dual-scope multi-turn replay state machine",
        )
    )

    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower())
    llm_api_key: str = field(
        default_factory=lambda: (
            os.getenv("LLM_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("VERTEX_API_KEY")
            or ""
        ).strip()
    )
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "").strip())
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434").strip())

    llm_timeout_seconds: float = field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "12.0"))
    )
    tick_deadline_seconds: float = field(
        default_factory=lambda: float(os.getenv("TICK_DEADLINE_SECONDS", "24.0"))
    )
    reply_deadline_seconds: float = field(
        default_factory=lambda: float(os.getenv("REPLY_DEADLINE_SECONDS", "20.0"))
    )
    max_actions_per_tick: int = field(
        default_factory=lambda: min(20, max(1, int(os.getenv("MAX_ACTIONS_PER_TICK", "20"))))
    )
    max_llm_concurrency: int = field(
        default_factory=lambda: max(1, int(os.getenv("MAX_LLM_CONCURRENCY", "4")))
    )
    opt_out_cooldown_days: int = field(
        default_factory=lambda: int(os.getenv("OPT_OUT_COOLDOWN_DAYS", "30"))
    )
    db_path: str = field(
        default_factory=lambda: os.getenv(
            "BOT_DB_PATH",
            str(Path(__file__).resolve().parent.parent / "data" / "vera_state.db"),
        )
    )
    reset_on_start: bool = field(
        default_factory=lambda: os.getenv("RESET_STATE_ON_START", "false").lower() == "true"
    )

    @property
    def active_model_label(self) -> str:
        if not self.llm_api_key and self.llm_provider != "ollama":
            return "vera-grounded-hybrid-v3 (deterministic+LLM-ready)"
        return self.llm_model or DEFAULT_MODELS.get(self.llm_provider, "custom-llm")

    @property
    def llm_enabled(self) -> bool:
        if self.llm_provider == "none":
            return False
        if self.llm_provider == "ollama":
            return True
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    return Settings()
