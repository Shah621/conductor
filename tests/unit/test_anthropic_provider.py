"""The real Anthropic SDK against a local mock of the Messages API: request shaping and response parsing."""

from __future__ import annotations

from typing import Any

import anthropic
import httpx2
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from conductor.durable import events as ev
from conductor.errors import NonRetryableError
from conductor.llm import LLMRequest
from conductor.llm import scripted as s
from conductor.llm.anthropic_provider import FALLBACK_BETA, AnthropicProvider, ProviderError
from conductor.llm.mock_anthropic import create_mock_anthropic_app
from tests.conftest import make_engine


def provider_for(app: FastAPI, **kw: Any) -> AnthropicProvider:
    client = anthropic.AsyncAnthropic(
        api_key="test",
        base_url="http://mock",
        max_retries=0,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.ASGITransport(app=app)),
    )
    return AnthropicProvider(client=client, agent_header=True, **kw)


TOOL = {
    "name": "get_weather",
    "description": "w",
    "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}


async def test_request_shaping_and_streaming() -> None:
    app = create_mock_anthropic_app(
        {
            "bot": lambda r: [
                s.thinking("hm"),
                s.text("Hello there, friend!"),
                s.tool_call("get_weather", {"city": "Paris"}),
            ]
        }
    )
    p = provider_for(app)
    deltas: list[str] = []
    req = LLMRequest(
        model="claude-opus-5-5",
        system="You are helpful." * 50,
        tools=[TOOL],
        effort="high",
        messages=[{"role": "user", "content": "weather?"}],
        metadata={"agent": "bot"},
        output_schema=None,
        task_budget_tokens=30000,
    )
    resp = await p.complete(req, on_text=deltas.append)
    body = app.state.requests[0]["body"]
    headers = app.state.requests[0]["headers"]
    assert body["stream"] is True
    assert body["thinking"] == {"type": "adaptive"}
    assert body["output_config"]["effort"] == "high" and body["output_config"]["task_budget"]["total"] == 30000
    assert body["system"][-1]["cache_control"] == {"type": "ephemeral"}  # explicit breakpoint on the static prefix
    assert body["cache_control"] == {"type": "ephemeral"}  # automatic caching for the conversation tail
    assert body["tools"][0]["eager_input_streaming"] is True
    assert body["fallbacks"] == "default" and FALLBACK_BETA in headers["anthropic-beta"]
    assert "temperature" not in body and "tool_choice" not in body
    assert resp.stop_reason == "tool_use" and "".join(deltas) == "Hello there, friend!"
    assert resp.tool_uses[0]["input"] == {"city": "Paris"}
    assert resp.content[0]["type"] == "thinking" and resp.content[0]["signature"]  # kept verbatim for replay
    assert resp.usage.cache_write_tokens > 0 and resp.cost_usd > 0

    resp2 = await p.complete(req)
    assert resp2.usage.cache_read_tokens > 0  # same prefix: served from cache
    assert resp2.cost_usd < resp.cost_usd


async def test_structured_output_and_no_fallback() -> None:
    app = create_mock_anthropic_app(default=lambda r: {"ok": True})
    p = provider_for(app, fallbacks_enabled=False)
    resp = await p.complete(
        LLMRequest(
            model="claude-opus-5-5",
            messages=[{"role": "user", "content": "x"}],
            output_schema={"type": "object"},
            stream=False,
            cache=False,
            max_tokens=4000,
        )
    )
    body = app.state.requests[0]["body"]
    assert body["output_config"]["format"]["type"] == "json_schema" and "fallbacks" not in body
    assert resp.text == '{"ok":true}'
    assert await p.count_tokens(LLMRequest(model="claude-opus-5-5", messages=[{"role": "user", "content": "x"}])) > 0


async def test_error_mapping() -> None:
    app = FastAPI()

    @app.post("/v1/messages")
    async def err() -> Any:
        return JSONResponse(
            {"type": "error", "error": {"type": app.state.kind, "message": "boom"}}, status_code=app.state.code
        )

    p = provider_for(app)
    req = LLMRequest(model="claude-opus-5-5", messages=[{"role": "user", "content": "x"}])
    app.state.kind, app.state.code = "invalid_request_error", 400
    with pytest.raises(NonRetryableError):
        await p.complete(req)
    app.state.kind, app.state.code = "overloaded_error", 529
    with pytest.raises(ProviderError) as exc:
        await p.complete(req)
    assert exc.value.retryable


async def test_agent_workflow_through_real_sdk(store: Any) -> None:
    from conductor.workflows import support
    from tests.conftest import drive

    app = create_mock_anthropic_app(support.scripted_policies())
    eng = make_engine(store, support.workflows(), provider=provider_for(app))
    eng.services.resources["helpdesk"] = support.HelpdeskEnv(":memory:")
    rec = await eng.run_workflow(
        "customer_support",
        {"messages": [{"role": "user", "content": "I'm ben@example.com, refund my cable O-5002 please"}]},
    )
    rec = await drive(eng, rec.id)
    assert rec.status == ev.COMPLETED and "refunded $19.00" in rec.output["reply"]
    assert len(app.state.requests) == 4
    assert rec.usage["cost_usd"] > 0 and rec.usage["cache_read_tokens"] >= 0
