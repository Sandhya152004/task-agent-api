"""Runtime configuration, read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:  # optional: load a local .env during development
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

AIPROXY_BASE_URL = "https://aiproxy.sanand.workers.dev/openai/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    llm_api_key: str | None
    llm_base_url: str
    llm_model: str
    embedding_model: str
    transcription_model: str
    max_agent_steps: int
    allowed_script_hosts: tuple[str, ...]

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_api_key)


def get_settings() -> Settings:
    """Read settings on every call so tests (and reloads) can change the environment."""
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("AIPROXY_TOKEN")
    default_base = AIPROXY_BASE_URL if (os.getenv("AIPROXY_TOKEN") and not os.getenv("LLM_API_KEY") and not os.getenv("OPENAI_API_KEY")) else OPENAI_BASE_URL
    hosts = os.getenv("ALLOWED_SCRIPT_HOSTS", "raw.githubusercontent.com")
    return Settings(
        data_dir=Path(os.getenv("DATA_DIR", "/data")).resolve(),
        llm_api_key=api_key,
        llm_base_url=os.getenv("LLM_BASE_URL", default_base).rstrip("/"),
        llm_model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-3-small"),
        transcription_model=os.getenv("TRANSCRIPTION_MODEL", "whisper-1"),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "8")),
        allowed_script_hosts=tuple(h.strip() for h in hosts.split(",") if h.strip()),
    )
