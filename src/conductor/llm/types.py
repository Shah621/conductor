"""Provider-facing request/response types.

Messages and content blocks use the Anthropic Messages API shapes as plain dicts. Responses are stored
verbatim in the event log (thinking blocks included, signatures intact), because preserved thinking
requires passing them back unchanged on later turns.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class LLMRequest(BaseModel):
    model: str
    messages: list[dict[str, Any]]
    system: str | list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] = Field(default_factory=list)
    max_tokens: int = 64000
    effort: Effort | None = None
    thinking: dict[str, Any] | None = Field(default_factory=lambda: {"type": "adaptive"})
    output_schema: dict[str, Any] | None = None
    stop_sequences: list[str] | None = None
    stream: bool = True
    cache: bool = True
    cache_ttl: Literal["5m", "1h"] = "5m"
    task_budget_tokens: int | None = None
    compaction: bool = False
    #: "default" = the server's refusal-fallback chain; a list names fallback models; None disables.
    fallbacks: Literal["default"] | list[str] | None = "default"
    #: not sent to the API: agent name etc. for tracing and offline scripted models
    metadata: dict[str, Any] = Field(default_factory=dict)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens + self.cache_read_tokens + self.cache_write_tokens


class LLMResponse(BaseModel):
    id: str = ""
    model: str
    requested_model: str = ""
    content: list[dict[str, Any]]
    stop_reason: str | None = None
    stop_details: dict[str, Any] | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    fallback_used: bool = False

    @property
    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content if b.get("type") == "text")

    @property
    def tool_uses(self) -> list[dict[str, Any]]:
        return [b for b in self.content if b.get("type") == "tool_use"]

    def usage_event(self) -> dict[str, Any]:
        """Usage contribution recorded with the activity (summed into run usage and budgets)."""
        return {
            "cost_usd": self.cost_usd,
            "input_tokens": self.usage.input_tokens + self.usage.cache_read_tokens + self.usage.cache_write_tokens,
            "output_tokens": self.usage.output_tokens,
            "cache_read_tokens": self.usage.cache_read_tokens,
            "cache_write_tokens": self.usage.cache_write_tokens,
            "llm_calls": 1,
        }


TextCallback = Callable[[str], None]


class ModelProvider(Protocol):
    name: str

    async def complete(self, request: LLMRequest, *, on_text: TextCallback | None = None) -> LLMResponse: ...

    async def count_tokens(self, request: LLMRequest) -> int: ...
