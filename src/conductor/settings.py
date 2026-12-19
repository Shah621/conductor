"""Configuration from the environment (`CONDUCTOR_*`), 12-factor style."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_WORKFLOWS = (
    "conductor.workflows.research,conductor.workflows.support,conductor.workflows.analyst,"
    "conductor.workflows.saga,conductor.workflows.showcase"
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CONDUCTOR_", env_file=".env", extra="ignore")

    service_name: str = "conductor"
    database_url: str = "sqlite:///conductor.db"
    workflow_modules: str = DEFAULT_WORKFLOWS

    # models
    llm_provider: Literal["auto", "anthropic", "scripted", "mock"] = "auto"
    default_model: str = "claude-opus-5-5"
    anthropic_base_url: str | None = None
    refusal_fallback: bool = True
    pricing_file: str | None = None
    precise_token_counting: bool = False

    # engine / workers
    lease_ttl: float = 30.0
    max_crashes: int = 5
    worker_concurrency: int = 8
    poll_interval: float = 1.0
    default_max_cost_usd: float | None = None
    worker_metrics_port: int = 9100

    # API
    api_keys: str = ""  # "key1:tenant-a,key2:tenant-b"
    auth_disabled: bool = False
    embedded_worker: bool = False
    public_url: str = "http://localhost:8000"
    cors_origins: str = ""
    # Host headers accepted by /mcp (DNS-rebinding protection). Empty = off; the endpoint still needs an API key.
    mcp_allowed_hosts: str = ""

    # tools
    mcp_config: str | None = None
    sandbox_backend: Literal["process", "docker"] = "process"
    sandbox_image: str = "python:3.12.16-slim-bookworm"
    sandbox_timeout: float = 20.0
    sandbox_memory_mb: int = 512

    # observability
    log_level: str = "INFO"
    log_json: bool = False
    otel_endpoint: str | None = None

    @property
    def workflow_module_list(self) -> list[str]:
        return [m.strip() for m in self.workflow_modules.split(",") if m.strip()]

    @property
    def api_key_map(self) -> dict[str, str]:
        out = {}
        for item in self.api_keys.split(","):
            item = item.strip()
            if not item:
                continue
            key, _, tenant = item.partition(":")
            out[key] = tenant or "default"
        return out

    def resolved_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            return "anthropic"
        if (Path.home() / ".config" / "anthropic").exists():  # `ant auth login` profile
            return "anthropic"
        return "scripted"


@lru_cache
def get_settings() -> Settings:
    return Settings()
