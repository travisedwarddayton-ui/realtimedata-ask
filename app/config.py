"""Environment-driven settings. No secrets are hardcoded; nothing here is logged."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List


def _csv(name: str, default: str) -> List[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except ValueError:
        return default


def _secret(name: str, file_name: str) -> str:
    """A secret given directly, or read from the file the env points at."""
    direct = os.getenv(name, "")
    if direct:
        return direct
    path = os.getenv(file_name, "")
    if not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return fh.read().strip()
    except OSError:
        return ""


@dataclass(frozen=True)
class Settings:
    # ---- upstream model (local vLLM, OpenAI-compatible) ----
    llm_base_url: str = os.getenv("ASK_LLM_BASE_URL", "http://127.0.0.1:8000/v1")
    llm_model: str = os.getenv("ASK_LLM_MODEL", "qwen3-30b")
    llm_api_key: str = os.getenv("ASK_LLM_API_KEY", "not-needed")
    llm_timeout_s: int = _int("ASK_LLM_TIMEOUT_S", 120)
    llm_temperature: float = float(os.getenv("ASK_LLM_TEMPERATURE", "0.3"))
    llm_max_tokens: int = _int("ASK_LLM_MAX_TOKENS", 900)

    # ---- ReAct loop budget ----
    max_react_steps: int = _int("ASK_MAX_REACT_STEPS", 4)
    max_turns_per_session: int = _int("ASK_MAX_TURNS", 40)
    max_input_chars: int = _int("ASK_MAX_INPUT_CHARS", 2000)

    # ---- service ----
    host: str = os.getenv("ASK_HOST", "127.0.0.1")
    port: int = _int("ASK_PORT", 8145)
    allowed_origins: List[str] = field(default_factory=lambda: _csv(
        "ASK_ALLOWED_ORIGINS",
        "https://realtimedata.ai,https://www.realtimedata.ai,https://realtimedata-ai.web.app",
    ))

    # ---- abuse control: one 4090 is the whole capacity ----
    rate_turns_per_window: int = _int("ASK_RATE_TURNS", 25)
    rate_window_s: int = _int("ASK_RATE_WINDOW_S", 600)
    rate_sessions_per_window: int = _int("ASK_RATE_SESSIONS", 5)
    rate_contacts_per_window: int = _int("ASK_RATE_CONTACTS", 5)
    max_concurrent_generations: int = _int("ASK_MAX_CONCURRENCY", 4)
    queue_wait_s: int = _int("ASK_QUEUE_WAIT_S", 20)

    # ---- persistence (Deathstar-Lakehouse, tenant RealtimeData) ----
    lakehouse_uri: str = os.getenv(
        "ASK_LAKEHOUSE_URI", "/mnt/projects/Deathstar-Lakehouse/lance/RealtimeData"
    )
    persist_enabled: bool = os.getenv("ASK_PERSIST", "1") == "1"

    # ---- email (Proton Bridge on loopback) ----
    smtp_host: str = os.getenv("ASK_SMTP_HOST", "127.0.0.1")
    smtp_port: int = _int("ASK_SMTP_PORT", 1025)
    smtp_user: str = os.getenv("ASK_SMTP_USER", "")
    # The Bridge password already lives in one file on this box. Pointing at it
    # beats copying a secret into a second file that then drifts.
    smtp_pass: str = field(default_factory=lambda: _secret("ASK_SMTP_PASS", "ASK_SMTP_PASS_FILE"))
    mail_from: str = os.getenv("ASK_MAIL_FROM", "travis.dayton@realtimedata.ai")
    mail_bcc: str = os.getenv("ASK_MAIL_BCC", "travis.dayton@realtimedata.ai")
    email_enabled: bool = os.getenv("ASK_EMAIL", "0") == "1"

    # ---- privacy ----
    ip_hash_salt: str = os.getenv("ASK_IP_SALT", "")

    # ---- studio contact shown when the assistant hands off ----
    studio_email: str = os.getenv("ASK_STUDIO_EMAIL", "travis.dayton@realtimedata.ai")


settings = Settings()
