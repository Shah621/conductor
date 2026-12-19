"""A local stand-in for the Claude Messages API (`POST /v1/messages`, streaming and not, plus
`/v1/messages/count_tokens`). It lets tests and the smoke script exercise the *real* Anthropic SDK code
path, request shaping included, with no network and no API key. Responses come from scripted policies.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from conductor.llm.scripted import Policy, estimate, normalise
from conductor.llm.types import LLMRequest


def _sse(event: str, data: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()


def create_mock_anthropic_app(policies: dict[str, Policy] | None = None, default: Policy | None = None) -> FastAPI:
    app = FastAPI(title="mock-anthropic")
    app.state.requests = []  # (headers, body) of every call, for assertions
    seen_prefixes: set[str] = set()
    policies = dict(policies or {})

    def to_request(body: dict[str, Any], agent: str) -> LLMRequest:
        return LLMRequest(
            model=body["model"],
            messages=body["messages"],
            system=body.get("system"),
            tools=body.get("tools", []),
            max_tokens=body.get("max_tokens", 1024),
            output_schema=(body.get("output_config") or {}).get("format"),
            metadata={"agent": agent},
        )

    def usage_for(body: dict[str, Any], blocks: list[dict[str, Any]]) -> dict[str, int]:
        system = body.get("system") or ""
        prefix = hashlib.sha1(
            json.dumps([system, body.get("tools", [])], sort_keys=True).encode(), usedforsecurity=False
        ).hexdigest()
        sys_tokens = estimate([system, body.get("tools", [])])
        cached = bool(body.get("cache_control")) or "cache_control" in json.dumps(system)
        read = write = 0
        if cached and sys_tokens >= 1:
            if prefix in seen_prefixes:
                read = sys_tokens
            else:
                write = sys_tokens
                seen_prefixes.add(prefix)
        total_in = estimate([system, body["messages"], body.get("tools", [])])
        return {
            "input_tokens": max(1, total_in - read - write),
            "output_tokens": estimate(blocks),
            "cache_read_input_tokens": read,
            "cache_creation_input_tokens": write,
        }

    @app.post("/v1/messages")
    async def messages(request: Request) -> Any:
        body = await request.json()
        app.state.requests.append({"headers": dict(request.headers), "body": body})
        # the provider's test mode names the calling agent in a header (see AnthropicProvider.agent_header)
        req = to_request(body, request.headers.get("x-conductor-agent", ""))
        policy = policies.get(str(req.metadata.get("agent"))) or default
        blocks = normalise(policy(req) if policy else "ok", req)
        stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
        usage = usage_for(body, blocks)
        msg_id = "msg_mock_" + uuid.uuid4().hex[:16]
        if not body.get("stream"):
            return JSONResponse(
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": body["model"],
                    "content": blocks,
                    "stop_reason": stop,
                    "stop_sequence": None,
                    "usage": usage,
                }
            )

        async def gen() -> AsyncIterator[bytes]:
            start_usage = {**usage, "output_tokens": 1}
            yield _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": msg_id,
                        "type": "message",
                        "role": "assistant",
                        "model": body["model"],
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": start_usage,
                    },
                },
            )
            for i, b in enumerate(blocks):
                if b["type"] == "text":
                    yield _sse(
                        "content_block_start",
                        {"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}},
                    )
                    for k in range(0, len(b["text"]), 24):
                        yield _sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": i,
                                "delta": {"type": "text_delta", "text": b["text"][k : k + 24]},
                            },
                        )
                elif b["type"] == "tool_use":
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {"type": "tool_use", "id": b["id"], "name": b["name"], "input": {}},
                        },
                    )
                    raw = json.dumps(b["input"])
                    for k in range(0, len(raw), 16):
                        yield _sse(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": i,
                                "delta": {"type": "input_json_delta", "partial_json": raw[k : k + 16]},
                            },
                        )
                elif b["type"] == "thinking":
                    yield _sse(
                        "content_block_start",
                        {
                            "type": "content_block_start",
                            "index": i,
                            "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                        },
                    )
                    yield _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {"type": "thinking_delta", "thinking": b.get("thinking", "")},
                        },
                    )
                    yield _sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": i,
                            "delta": {"type": "signature_delta", "signature": b.get("signature", "")},
                        },
                    )
                yield _sse("content_block_stop", {"type": "content_block_stop", "index": i})
            yield _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop, "stop_sequence": None},
                    "usage": {"output_tokens": usage["output_tokens"]},
                },
            )
            yield _sse("message_stop", {"type": "message_stop"})

        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Any:
        body = await request.json()
        return {"input_tokens": estimate([body.get("system"), body["messages"], body.get("tools", [])])}

    return app
