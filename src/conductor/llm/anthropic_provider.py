"""Claude via the official Anthropic SDK.

Request shaping follows current Claude API guidance:

* streaming for every call (`messages.stream` + `get_final_message()`), so large `max_tokens` never hits HTTP
  timeouts;
* adaptive thinking (Claude Opus 5.5 always thinks; `output_config.effort` sets the depth);
* prompt caching: one explicit breakpoint on the static system prompt plus top-level automatic caching for
  the growing conversation tail, the recommended combination for agent loops;
* `eager_input_streaming` on client tools while streaming, with tool inputs validated by the agent loop;
* server-side refusal fallback (`fallbacks: "default"`), optional compaction and task budgets (betas);
* never forced `tool_choice` (rejected by current models), never `temperature`/`top_p`.
"""

from __future__ import annotations

import time
from typing import Any

import anthropic

from conductor.errors import NonRetryableError
from conductor.llm.pricing import PriceTable
from conductor.llm.types import LLMRequest, LLMResponse, TextCallback, TokenUsage

FALLBACK_BETA = "server-side-fallback-2026-07-01"
COMPACTION_BETA = "compact-2026-01-12"
TASK_BUDGET_BETA = "task-budgets-2026-03-13"

_RETRYABLE = (
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
)


class ProviderError(Exception):
    def __init__(self, message: str, *, retryable: bool, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class AnthropicProvider:
    name = "anthropic"

    def __init__(
        self,
        *,
        pricing: PriceTable | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 600.0,
        max_retries: int = 2,
        fallbacks_enabled: bool = True,
        client: anthropic.AsyncAnthropic | None = None,
        agent_header: bool = False,
    ) -> None:
        self.pricing = pricing or PriceTable()
        self.fallbacks_enabled = fallbacks_enabled
        self.agent_header = agent_header  # only for the local mock API: lets it route to per-agent scripts
        kwargs: dict[str, Any] = {"timeout": timeout, "max_retries": max_retries}
        if api_key:
            kwargs["api_key"] = api_key
        if base_url:
            kwargs["base_url"] = base_url
        self.client = client or anthropic.AsyncAnthropic(**kwargs)

    # ------------------------------------------------------------------ request shaping
    def build_params(self, req: LLMRequest) -> dict[str, Any]:
        params: dict[str, Any] = {"model": req.model, "max_tokens": req.max_tokens, "messages": req.messages}
        betas: list[str] = []
        cache_control: dict[str, Any] = {"type": "ephemeral"}
        if req.cache_ttl == "1h":
            cache_control["ttl"] = "1h"
        if req.system:
            blocks: list[dict[str, Any]] = (
                [{"type": "text", "text": req.system}] if isinstance(req.system, str) else [dict(b) for b in req.system]
            )
            if req.cache and blocks:
                blocks[-1] = {**blocks[-1], "cache_control": cache_control}
            params["system"] = blocks
        if req.cache:
            params["cache_control"] = dict(cache_control)
        if req.tools:
            tools = []
            for t in req.tools:
                t = dict(t)
                is_client_tool = "input_schema" in t
                if is_client_tool and (req.stream or req.max_tokens > 16000) and not t.get("strict"):
                    t["eager_input_streaming"] = True
                tools.append(t)
            params["tools"] = tools
        if req.thinking is not None:
            params["thinking"] = req.thinking
        output_config: dict[str, Any] = {}
        if req.effort:
            output_config["effort"] = req.effort
        if req.output_schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": req.output_schema}
        if req.task_budget_tokens:
            output_config["task_budget"] = {"type": "tokens", "total": max(20000, req.task_budget_tokens)}
            betas.append(TASK_BUDGET_BETA)
        if output_config:
            params["output_config"] = output_config
        if req.stop_sequences:
            params["stop_sequences"] = req.stop_sequences
        if req.compaction:
            betas.append(COMPACTION_BETA)
            params["context_management"] = {"edits": [{"type": "compact_20260112"}]}
        if self.fallbacks_enabled and req.fallbacks is not None:
            betas.append(FALLBACK_BETA)
            params["fallbacks"] = req.fallbacks if req.fallbacks == "default" else [{"model": m} for m in req.fallbacks]
        if betas:
            params["betas"] = betas
        if self.agent_header and req.metadata.get("agent"):
            params["extra_headers"] = {"x-conductor-agent": str(req.metadata["agent"])}
        return params

    # ------------------------------------------------------------------ calls
    async def complete(self, request: LLMRequest, *, on_text: TextCallback | None = None) -> LLMResponse:
        params = self.build_params(request)
        started = time.perf_counter()
        # the SDK refuses non-streaming calls that could outlive an HTTP timeout; stream those instead
        stream = request.stream or request.max_tokens > 16000
        json_retries = 0
        while True:
            try:
                if stream:
                    try:
                        async with self.client.beta.messages.stream(**params) as s:
                            async for event in s:
                                if on_text is not None and event.type == "text":
                                    on_text(event.text)
                            message = await s.get_final_message()
                    except ValueError:
                        # a tool input the SDK could not parse at all (eager input streaming): re-issue, bounded
                        json_retries += 1
                        if json_retries > 2:
                            raise
                        continue
                else:
                    message = await self.client.beta.messages.create(**params)
                break
            except _RETRYABLE as exc:
                raise ProviderError(str(exc), retryable=True, status=getattr(exc, "status_code", None)) from exc
            except anthropic.APIStatusError as exc:
                retryable = exc.status_code in (408, 409, 429, 500, 502, 503, 504, 529)
                if retryable:
                    raise ProviderError(str(exc), retryable=True, status=exc.status_code) from exc
                raise NonRetryableError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        return self._to_response(message, request, time.perf_counter() - started)

    def _to_response(self, message: Any, request: LLMRequest, seconds: float) -> LLMResponse:
        u = message.usage
        usage = TokenUsage(
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", None) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", None) or 0,
        )
        iterations = getattr(u, "iterations", None) or []
        fallback_used = any(getattr(i, "type", None) == "fallback_message" for i in iterations)
        served = message.model or request.model
        cost = self.pricing.cost(
            served,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            cache_ttl=request.cache_ttl,
        )
        details = message.stop_details.to_dict() if getattr(message, "stop_details", None) else None
        return LLMResponse(
            id=message.id,
            model=served,
            requested_model=request.model,
            content=[b.to_dict() for b in message.content],
            stop_reason=message.stop_reason,
            stop_details=details,
            usage=usage,
            cost_usd=round(cost, 8),
            latency_ms=round(seconds * 1000, 1),
            fallback_used=fallback_used,
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        params = self.build_params(request)
        keep = {"model", "messages", "system", "tools", "thinking", "output_config", "extra_headers"}
        body = {k: v for k, v in params.items() if k in keep}
        if "output_config" in body:
            body["output_config"] = {k: v for k, v in body["output_config"].items() if k in ("effort", "format")}
        if "tools" in body:
            body["tools"] = [{k: v for k, v in t.items() if k != "eager_input_streaming"} for t in body["tools"]]
        result = await self.client.messages.count_tokens(**body)
        return int(result.input_tokens)
