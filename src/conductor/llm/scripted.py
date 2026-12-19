"""Deterministic offline "models" for tests, CI, demos and evals without an API key.

A *policy* maps an `LLMRequest` to the assistant turn it should produce, using the helpers below to read
the conversation. Policies are registered per agent name (`request.metadata["agent"]`).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import Any

from conductor import serde
from conductor.llm.pricing import PriceTable
from conductor.llm.types import LLMRequest, LLMResponse, TextCallback, TokenUsage

Block = dict[str, Any]
PolicyResult = str | Block | list[Block] | dict[str, Any]
Policy = Callable[[LLMRequest], PolicyResult]


# ---------------------------------------------------------------------- building turns
def text(value: str) -> Block:
    return {"type": "text", "text": value}


def tool_call(name: str, args: dict[str, Any], *, call_id: str | None = None) -> Block:
    return {"type": "tool_use", "id": call_id or "", "name": name, "input": args}


def thinking(summary: str = "") -> Block:
    return {"type": "thinking", "thinking": summary, "signature": "c2NyaXB0ZWQ="}


# ---------------------------------------------------------------------- reading conversations
def _content(msg: dict[str, Any]) -> list[Block]:
    c = msg.get("content")
    if isinstance(c, str):
        return [{"type": "text", "text": c}]
    return list(c or [])


def first_user_text(req: LLMRequest) -> str:
    for m in req.messages:
        if m.get("role") == "user":
            texts = [b.get("text", "") for b in _content(m) if b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return ""


def last_user_text(req: LLMRequest) -> str:
    for m in reversed(req.messages):
        if m.get("role") == "user":
            texts = [b.get("text", "") for b in _content(m) if b.get("type") == "text"]
            if texts:
                return "\n".join(texts)
    return ""


def tool_results(req: LLMRequest) -> list[dict[str, Any]]:
    """Tool results in the latest user message, with the tool name resolved from the matching call."""
    names: dict[str, str] = {}
    for m in req.messages:
        if m.get("role") == "assistant":
            for b in _content(m):
                if b.get("type") == "tool_use":
                    names[b["id"]] = b["name"]
    for m in reversed(req.messages):
        if m.get("role") == "user":
            out = []
            for b in _content(m):
                if b.get("type") == "tool_result":
                    content = b.get("content")
                    if isinstance(content, list):
                        content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
                    out.append(
                        {
                            "name": names.get(b["tool_use_id"], "?"),
                            "content": content,
                            "is_error": bool(b.get("is_error")),
                        }
                    )
            return out
    return []


def all_tool_results(req: LLMRequest) -> list[dict[str, Any]]:
    names: dict[str, str] = {}
    out = []
    for m in req.messages:
        for b in _content(m):
            if b.get("type") == "tool_use":
                names[b["id"]] = b["name"]
            elif b.get("type") == "tool_result":
                content = b.get("content")
                if isinstance(content, list):
                    content = "".join(x.get("text", "") for x in content if isinstance(x, dict))
                out.append(
                    {"name": names.get(b["tool_use_id"], "?"), "content": content, "is_error": bool(b.get("is_error"))}
                )
    return out


def called_tools(req: LLMRequest) -> list[str]:
    return [
        b["name"]
        for m in req.messages
        if m.get("role") == "assistant"
        for b in _content(m)
        if b.get("type") == "tool_use"
    ]


def tool_names(req: LLMRequest) -> list[str]:
    return [t["name"] for t in req.tools if "name" in t]


def system_text(req: LLMRequest) -> str:
    if isinstance(req.system, str):
        return req.system
    return "\n".join(b.get("text", "") for b in (req.system or []))


def parse_json_result(content: Any) -> Any:
    try:
        return json.loads(content) if isinstance(content, str) else content
    except ValueError:
        return content


# ---------------------------------------------------------------------- provider
def normalise(result: PolicyResult, req: LLMRequest) -> list[Block]:
    if isinstance(result, str):
        blocks: list[Block] = [text(result)]
    elif isinstance(result, list):
        blocks = [dict(b) for b in result]
    elif isinstance(result, dict) and result.get("type") in ("text", "tool_use", "thinking"):
        blocks = [dict(result)]
    else:  # structured output
        blocks = [text(serde.dumps(result))]
    salt = hashlib.sha1(serde.dumpb([len(req.messages), req.metadata.get("agent")]), usedforsecurity=False).hexdigest()[
        :10
    ]
    for i, b in enumerate(blocks):
        if b.get("type") == "tool_use" and not b.get("id"):
            b["id"] = f"toolu_{salt}{i:02d}"
    return blocks


def estimate(value: Any) -> int:
    return max(1, len(serde.dumps(value)) // 4)


class ScriptedProvider:
    name = "scripted"

    def __init__(
        self,
        policies: dict[str, Policy] | None = None,
        *,
        default: Policy | None = None,
        pricing: PriceTable | None = None,
        latency: float = 0.0,
    ) -> None:
        self.policies: dict[str, Policy] = dict(policies or {})
        self.default = default
        self.pricing = pricing or PriceTable()
        self.latency = latency
        self.calls: list[LLMRequest] = []

    def register(self, agent: str, policy: Policy) -> None:
        self.policies[agent] = policy

    def policy_for(self, req: LLMRequest) -> Policy:
        agent = str(req.metadata.get("agent", ""))
        policy = self.policies.get(agent) or self.default
        if policy is None:
            return lambda r: f"(scripted model: no policy for agent {agent!r}) {last_user_text(r)[:200]}"
        return policy

    async def complete(self, request: LLMRequest, *, on_text: TextCallback | None = None) -> LLMResponse:
        self.calls.append(request)
        if self.latency:
            await asyncio.sleep(self.latency)
        blocks = normalise(self.policy_for(request)(request), request)
        if on_text is not None:
            for b in blocks:
                if b.get("type") == "text":
                    on_text(b["text"])
        usage = TokenUsage(
            input_tokens=estimate([request.system, request.messages, request.tools]), output_tokens=estimate(blocks)
        )
        cost = self.pricing.cost(request.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        stop = "tool_use" if any(b.get("type") == "tool_use" for b in blocks) else "end_turn"
        return LLMResponse(
            id="msg_scripted_" + hashlib.sha1(serde.dumpb(blocks), usedforsecurity=False).hexdigest()[:12],
            model=request.model,
            requested_model=request.model,
            content=blocks,
            stop_reason=stop,
            usage=usage,
            cost_usd=round(cost, 8),
        )

    async def count_tokens(self, request: LLMRequest) -> int:
        return estimate([request.system, request.messages, request.tools])
