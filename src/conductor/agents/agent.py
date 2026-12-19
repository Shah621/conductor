"""Durable agent loop on the Claude Messages API.

We run the tool loop ourselves (rather than an SDK tool runner) because every model turn, tool call and
human approval must be a recorded, replayable step of the surrounding durable run:

* each model call is `ctx.llm(...)`: budgeted, cost-accounted and replayed after a crash;
* each tool call runs in its own deterministic scope (named by its tool_use id), so parallel calls stay
  replayable, and is executed through `ctx.activity` with a stable idempotency key;
* tools flagged `requires_approval` pause the run (one interrupt per turn, batching parallel calls) until a
  human approves, edits or rejects them;
* all tool results of one turn go back in a single user message, which keeps parallel tool use working.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ValidationError

from conductor.agents.tools import Tool, ToolContext, strict_schema
from conductor.errors import ActivityError, ToolInputError
from conductor.graph.types import Command
from conductor.llm.types import Effort, LLMRequest
from conductor.serde import dumps

if TYPE_CHECKING:
    from conductor.durable.context import NodeContext

WRAP_UP_NOTE = (
    "Budget note from the operator: this run has used most of its budget. Do not start new lines of work; "
    "finish now with the best answer you can give from what you already have."
)


@runtime_checkable
class Toolset(Protocol):
    """A dynamic source of tools (an MCP server, remote A2A agents). `resolve` must record any I/O through
    `ctx.activity` so replays see the same tool definitions."""

    async def resolve(self, ctx: NodeContext) -> list[Tool]: ...


@dataclass
class Agent:
    name: str
    instructions: str
    model: str | None = None
    tools: Sequence[Tool | Toolset] = ()
    handoffs: Sequence[str] = ()
    description: str = ""
    effort: Effort | None = "medium"
    max_turns: int = 16
    max_tokens: int = 32000
    output_type: type[BaseModel] | None = None
    thinking_display: Literal["omitted", "summarized"] | None = None
    server_tools: Sequence[dict[str, Any]] = ()
    task_budget_tokens: int | None = None
    compaction: bool = False
    cache_ttl: Literal["5m", "1h"] = "5m"

    def system_prompt(self) -> str:
        text = self.instructions.strip()
        if self.handoffs:
            text += (
                "\n\nIf another specialist is better placed to handle the request, call the matching "
                "transfer_to_<agent> tool with a short message that gives them the context they need."
            )
        return text


@dataclass
class AgentResult:
    new_messages: list[dict[str, Any]]
    text: str
    output: Any
    stop_reason: str
    turns: int
    handoff: str | None = None
    handoff_message: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _handoff_tool(target: str) -> dict[str, Any]:
    return {
        "name": f"transfer_to_{target}",
        "description": f"Hand the conversation to the {target} agent.",
        "input_schema": {
            "type": "object",
            "properties": {"message": {"type": "string", "description": "Context for the next agent."}},
            "required": ["message"],
        },
    }


def _result_text(value: Any, limit: int) -> str:
    text = value if isinstance(value, str) else dumps(value)
    if len(text) > limit:
        cut = len(text) - limit
        text = text[: limit // 2] + f"\n...[truncated {cut} characters]...\n" + text[-limit // 2 :]
    return text


async def resolve_tools(ctx: NodeContext, agent: Agent) -> list[Tool]:
    tools: list[Tool] = []
    for item in agent.tools:
        if isinstance(item, Tool):
            tools.append(item)
        else:
            tools.extend(await item.resolve(ctx))
    names = [t.name for t in tools]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise ValueError(f"agent {agent.name!r} has duplicate tool names: {sorted(dupes)}")
    return tools


async def run_agent(
    ctx: NodeContext,
    agent: Agent,
    messages: Sequence[dict[str, Any]],
    *,
    model: str | None = None,
) -> AgentResult:
    """Run the agent until it answers, hands off, refuses or hits `max_turns`."""
    tools = await resolve_tools(ctx, agent)
    by_name = {t.name: t for t in tools}
    handoffs = {f"transfer_to_{h}": h for h in agent.handoffs}
    tool_defs = [t.definition() for t in tools] + [_handoff_tool(h) for h in agent.handoffs]
    tool_defs += [dict(t) for t in agent.server_tools]
    schema = strict_schema(agent.output_type.model_json_schema()) if agent.output_type else None
    thinking: dict[str, Any] = {"type": "adaptive"}
    if agent.thinking_display:
        thinking["display"] = agent.thinking_display

    convo: list[dict[str, Any]] = [dict(m) for m in messages]
    new: list[dict[str, Any]] = []
    calls: list[dict[str, Any]] = []
    warned = False
    turns = 0
    last_text = ""
    repaired = False

    def push(msg: dict[str, Any]) -> None:
        convo.append(msg)
        new.append(msg)

    while turns < agent.max_turns:
        turns += 1
        if not warned and ctx.budget.wrap_up and convo and convo[-1].get("role") == "user":
            # mid-conversation system message: operator authority without invalidating the cached prefix
            push({"role": "system", "content": WRAP_UP_NOTE})
            warned = True
        request = LLMRequest(
            model=model or agent.model or ctx.services.default_model,
            system=agent.system_prompt(),
            messages=convo,
            tools=tool_defs,
            max_tokens=agent.max_tokens,
            effort=agent.effort,
            thinking=thinking,
            output_schema=schema,
            task_budget_tokens=agent.task_budget_tokens,
            compaction=agent.compaction,
            cache_ttl=agent.cache_ttl,
            metadata={"agent": agent.name},
        )
        resp = await ctx.llm(request)
        push({"role": "assistant", "content": resp.content})
        last_text = resp.text or last_text

        if resp.stop_reason == "refusal":
            return AgentResult(new, resp.text, None, "refusal", turns, tool_calls=calls)
        if resp.stop_reason == "pause_turn":  # a long server-tool turn: send it back to continue
            continue
        uses = resp.tool_uses
        if not uses:
            output: Any = resp.text
            if agent.output_type is not None:
                try:
                    output = agent.output_type.model_validate_json(resp.text).model_dump(mode="json")
                except ValidationError as exc:
                    if repaired:
                        raise
                    repaired = True
                    push(
                        {
                            "role": "user",
                            "content": f"Your reply did not match the required JSON schema: {exc}. "
                            "Reply again with only the corrected JSON.",
                        }
                    )
                    continue
            return AgentResult(new, resp.text, output, resp.stop_reason or "end_turn", turns, tool_calls=calls)

        if resp.stop_reason == "max_tokens":
            push(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": u["id"],
                            "is_error": True,
                            "content": "The tool input was cut off by max_tokens and was not executed. Send a smaller input.",
                        }
                        for u in uses
                    ],
                }
            )
            continue

        handoff = next((u for u in uses if u["name"] in handoffs), None)
        if handoff is not None:
            message = str((handoff.get("input") or {}).get("message", ""))
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": u["id"],
                    "content": f"Transferred to {handoffs[u['name']]}."
                    if u is handoff
                    else "Not executed: handed off.",
                }
                for u in uses
            ]
            push({"role": "user", "content": results})
            return AgentResult(
                new,
                last_text,
                last_text,
                "handoff",
                turns,
                handoff=handoffs[handoff["name"]],
                handoff_message=message,
                tool_calls=calls,
            )

        results = await _execute_tools(ctx, agent, uses, by_name, calls)
        push({"role": "user", "content": results})

    return AgentResult(new, last_text, last_text, "max_turns", turns, tool_calls=calls)


async def _execute_tools(
    ctx: NodeContext,
    agent: Agent,
    uses: list[dict[str, Any]],
    by_name: dict[str, Tool],
    calls: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    ready: list[tuple[dict[str, Any], Tool, dict[str, Any]]] = []
    for u in uses:
        t = by_name.get(u["name"])
        if t is None:
            results[u["id"]] = {
                "type": "tool_result",
                "tool_use_id": u["id"],
                "is_error": True,
                "content": f"Unknown tool {u['name']!r}.",
            }
            continue
        try:
            args = t.validate(u.get("input"))
        except ToolInputError as exc:
            results[u["id"]] = {
                "type": "tool_result",
                "tool_use_id": u["id"],
                "is_error": True,
                "content": json.dumps({"INVALID_JSON": dumps(u.get("input")), "errors": str(exc)}),
            }
            continue
        ready.append((u, t, args))

    need = [(u, t, a) for u, t, a in ready if t.needs_approval(a)]
    if need:
        decision = await ctx.interrupt(
            {
                "type": "tool_approval",
                "agent": agent.name,
                "calls": [{"tool_use_id": u["id"], "tool": t.name, "input": a} for u, t, a in need],
                "help": 'Resume with {"approved": true}, {"approved": false, "reason": "..."}, or per call: '
                '{"decisions": {"<tool_use_id>": {"approved": true, "input": {...edited...}}}}',
            },
            kind="tool_approval",
        )
        approved: list[tuple[dict[str, Any], Tool, dict[str, Any]]] = []
        needs_ids = {u["id"] for u, _, _ in need}
        for u, t, a in ready:
            if u["id"] not in needs_ids:
                approved.append((u, t, a))
                continue
            d = _decision_for(decision, u["id"])
            if d.get("approved"):
                edited = d.get("input")
                try:
                    approved.append((u, t, t.validate(edited) if isinstance(edited, dict) else a))
                except ToolInputError as exc:
                    results[u["id"]] = {
                        "type": "tool_result",
                        "tool_use_id": u["id"],
                        "is_error": True,
                        "content": f"Edited input was invalid: {exc}",
                    }
            else:
                reason = d.get("reason") or "no reason given"
                results[u["id"]] = {
                    "type": "tool_result",
                    "tool_use_id": u["id"],
                    "is_error": True,
                    "content": f"A human reviewer rejected this call: {reason}",
                }
                calls.append({"tool": t.name, "input": a, "approved": False})
        ready = approved

    async def run_one(u: dict[str, Any], t: Tool, args: dict[str, Any]) -> None:
        scoped = ctx.scope(f"tool:{u['id']}")
        tctx = ToolContext(
            node=scoped, agent=agent.name, tool_use_id=u["id"], idempotency_key=f"{ctx.run_id}:{u['id']}"
        )
        try:
            ctx.budget.check_tool_call()
            if t.kind == "agent":  # sub-agents are durable step by step; no outer activity
                value = await t.invoke(args, tctx)
            else:
                value = await scoped.activity(
                    f"tool:{t.name}",
                    t.invoke,
                    args,
                    tctx,
                    kind="tool",
                    retry=t.retry,
                    timeout=t.timeout,
                    at_most_once=t.at_most_once,
                    usage=lambda _v: {"tool_calls": 1},
                )
            content: Any = _result_text(value, t.max_result_chars)
            results[u["id"]] = {"type": "tool_result", "tool_use_id": u["id"], "content": content}
            calls.append({"tool": t.name, "input": args, "ok": True})
        except ActivityError as exc:
            results[u["id"]] = {
                "type": "tool_result",
                "tool_use_id": u["id"],
                "is_error": True,
                "content": f"{exc.error_type}: {exc}",
            }
            calls.append({"tool": t.name, "input": args, "ok": False})

    outcomes = await asyncio.gather(*(run_one(u, t, a) for u, t, a in ready), return_exceptions=True)
    for o in outcomes:  # suspensions / budget errors / lease loss surface after every branch settled
        if isinstance(o, BaseException):
            raise o
    return [results[u["id"]] for u in uses]


def _decision_for(decision: Any, tool_use_id: str) -> dict[str, Any]:
    if isinstance(decision, bool):
        return {"approved": decision}
    if not isinstance(decision, dict):
        return {"approved": False, "reason": "unrecognised decision"}
    per = decision.get("decisions")
    if isinstance(per, dict) and tool_use_id in per:
        d = per[tool_use_id]
        return d if isinstance(d, dict) else {"approved": bool(d)}
    return {
        "approved": bool(decision.get("approved")),
        "reason": decision.get("reason"),
        "input": decision.get("input"),
    }


def as_tool(agent: Agent, *, name: str | None = None, description: str | None = None) -> Tool:
    """Expose an agent as a tool of another agent (delegation with an isolated context window)."""

    async def delegate(task: str, ctx: ToolContext) -> str:
        res = await run_agent(ctx.node, agent, [{"role": "user", "content": task}])
        return res.text if not isinstance(res.output, (dict, list)) else dumps(res.output)

    return Tool(
        name=name or f"delegate_to_{agent.name}",
        description=description or agent.description or f"Delegate a task to the {agent.name} agent.",
        input_schema={
            "type": "object",
            "properties": {"task": {"type": "string", "description": "A complete, self-contained task."}},
            "required": ["task"],
        },
        fn=delegate,
        takes_ctx="ctx",
        kind="agent",
        timeout=None,
    )


def transcript_view(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """A text-only view of a shared multi-agent transcript.

    Another agent's turns carry thinking blocks bound to *its* conversation and tool calls for tools this
    agent doesn't have, so agents that take over a conversation see plain text instead.
    """
    out: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    for m in messages:
        role = m.get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
        parts: list[str] = []
        for b in blocks:
            typ = b.get("type")
            if typ == "text" and b.get("text"):
                parts.append(b["text"])
            elif typ == "tool_use":
                names[b.get("id", "")] = b.get("name", "?")
                parts.append(f"[called {b.get('name')} {dumps(b.get('input'))[:500]}]")
            elif typ == "tool_result":
                c = b.get("content")
                if isinstance(c, list):
                    c = "".join(x.get("text", "") for x in c if isinstance(x, dict))
                parts.append(f"[{names.get(b.get('tool_use_id', ''), 'tool')} result: {str(c)[:1000]}]")
        if not parts:
            continue
        text = "\n".join(parts)
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    if out and out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "(conversation so far)"})
    if out and out[-1]["role"] != "user":
        out.append({"role": "user", "content": "Please continue."})
    return out


def agent_node(
    agent: Agent,
    *,
    messages_key: str = "messages",
    output_key: str | None = None,
    route_handoffs: bool = True,
    isolate: bool = False,
) -> Any:
    """Graph node running `agent` on the conversation stored in `state.<messages_key>`.

    `isolate=True` gives the agent a text-only view of the shared transcript (use it when several agents
    write to the same conversation, e.g. handoffs).
    """

    async def node(state: Any, ctx: NodeContext) -> Any:
        history = list(getattr(state, messages_key))
        result = await run_agent(ctx, agent, transcript_view(history) if isolate else history)
        update: dict[str, Any] = {messages_key: result.new_messages}
        if output_key:
            update[output_key] = result.output
        if result.handoff and route_handoffs:
            return Command(update=update, goto=result.handoff)
        return update

    node.__name__ = f"agent_{agent.name}"
    node.__doc__ = agent.description or f"Run the {agent.name} agent."
    return node
