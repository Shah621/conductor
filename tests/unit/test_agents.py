from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from conductor.agents import Agent, ToolContext, agent_node, run_agent, tool
from conductor.agents.agent import as_tool, transcript_view
from conductor.agents.patterns import ChatState
from conductor.agents.tools import strict_schema
from conductor.durable import events as ev
from conductor.durable.context import NodeContext
from conductor.graph import START, Graph
from conductor.llm import LLMRequest
from conductor.llm import scripted as s
from conductor.llm.scripted import ScriptedProvider
from tests.conftest import drive, make_engine

CALLS: list[tuple[str, Any]] = []


@tool
def add(a: int, b: int) -> int:
    """Add two integers.

    Args:
        a: First addend.
        b: Second addend.
    """
    CALLS.append(("add", (a, b)))
    return a + b


@tool(requires_approval=lambda args: args["amount"] > 100)
async def pay(amount: float, ctx: ToolContext) -> dict[str, Any]:
    """Pay money.

    Args:
        amount: USD.
    """
    CALLS.append(("pay", amount))
    return {"paid": amount, "key": ctx.idempotency_key}


def test_tool_schema_from_signature() -> None:
    d = add.definition()
    assert d["name"] == "add" and d["description"] == "Add two integers."
    assert d["input_schema"]["properties"]["a"] == {"type": "integer", "description": "First addend."}
    assert d["input_schema"]["required"] == ["a", "b"]
    assert "ctx" not in pay.input_schema["properties"]
    assert pay.needs_approval({"amount": 150}) and not pay.needs_approval({"amount": 5})
    with pytest.raises(Exception, match="valid integer"):
        add.validate({"a": "x", "b": 1})
    st = strict_schema({"type": "object", "properties": {"x": {"type": "string", "default": "a"}}})
    assert st["additionalProperties"] is False and st["required"] == ["x"] and "default" not in st["properties"]["x"]


def _wf(agent: Agent) -> Any:
    g = Graph(ChatState, name="chat")
    g.add_node("agent", agent_node(agent, output_key="output"))
    g.add_edge(START, "agent")
    return g.compile()


def _user(text: str) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": text}]}


async def test_tool_loop_with_parallel_calls_and_bad_input(store: Any) -> None:
    CALLS.clear()

    def policy(req: LLMRequest) -> Any:
        res = s.tool_results(req)
        if not res:
            return [
                s.text("Computing."),
                s.tool_call("add", {"a": 1, "b": 2}),
                s.tool_call("add", {"a": "x"}),
                s.tool_call("nope", {}),
            ]
        assert len(res) == 3  # all results of a turn come back in one user message
        assert res[0]["content"] == "3" and res[1]["is_error"] and res[2]["is_error"]
        return "The answer is 3."

    agent = Agent(name="calc", instructions="calc", tools=[add])
    eng = make_engine(store, [_wf(agent)], provider=ScriptedProvider({"calc": policy}))
    rec = await eng.run_workflow("chat", _user("1+2?"))
    assert rec.status == ev.COMPLETED and rec.output["output"] == "The answer is 3."
    assert CALLS == [("add", (1, 2))]
    assert rec.usage["llm_calls"] == 2 and rec.usage["tool_calls"] == 1


async def test_approval_approve_reject_and_edit(store: Any) -> None:
    def policy(req: LLMRequest) -> Any:
        res = s.tool_results(req)
        if not res:
            return [s.tool_call("pay", {"amount": 500}), s.tool_call("pay", {"amount": 5})]
        return " | ".join(str(r["content"]) for r in res)

    agent = Agent(name="payer", instructions="pay", tools=[pay])
    for decision, expect in [
        ({"approved": True}, "'paid': 500"),
        ({"approved": False, "reason": "too much"}, "rejected this call: too much"),
    ]:
        CALLS.clear()
        eng = make_engine(store, [_wf(agent)], provider=ScriptedProvider({"payer": policy}))
        rec = await eng.run_workflow("chat", _user("pay"))
        assert rec.status == ev.WAITING
        [i] = rec.pending_interrupts
        assert i["kind"] == "tool_approval" and [c["input"] for c in i["value"]["calls"]] == [{"amount": 500.0}]
        rec = await drive(eng, rec.id, decide=lambda _i, d=decision: d)
        assert rec.status == ev.COMPLETED
        text = rec.output["output"].replace('"', "'")
        assert expect.replace(" ", "") in text.replace(" ", "")
        assert ("pay", 5.0) in CALLS  # the call that needed no approval ran either way

    CALLS.clear()
    eng = make_engine(store, [_wf(agent)], provider=ScriptedProvider({"payer": policy}))
    rec = await eng.run_workflow("chat", _user("pay"))
    tid = rec.pending_interrupts[0]["value"]["calls"][0]["tool_use_id"]
    await drive(eng, rec.id, decide=lambda _i: {"decisions": {tid: {"approved": True, "input": {"amount": 120}}}})
    assert ("pay", 120.0) in CALLS


async def test_parallel_tool_crash_replays_by_scope(store: Any) -> None:
    """Parallel tool calls are keyed by tool_use id, so replay is exact regardless of completion order."""
    done: list[str] = []
    gate = asyncio.Event()

    @tool
    async def fetch(name: str) -> str:
        """Fetch.

        Args:
            name: what
        """
        if name == "slow":
            await gate.wait()
        done.append(name)
        return name.upper()

    def policy(req: LLMRequest) -> Any:
        if not s.tool_results(req):
            return [s.tool_call("fetch", {"name": "slow"}), s.tool_call("fetch", {"name": "fast"})]
        return ",".join(str(r["content"]) for r in s.tool_results(req))

    agent = Agent(name="par", instructions="x", tools=[fetch])
    wf = _wf(agent)
    eng = make_engine(store, [wf], provider=ScriptedProvider({"par": policy}), lease_ttl=0.3)
    rec = await eng.start_run("chat", _user("go"))
    task = asyncio.create_task(eng.run_inline(rec.id))
    while "fast" not in done:
        await asyncio.sleep(0.01)
    task.cancel()  # the worker stops while "slow" is still running
    with pytest.raises(asyncio.CancelledError):
        await task
    gate.set()
    eng2 = make_engine(store, [wf], provider=ScriptedProvider({"par": policy}))
    rec = await eng2.run_inline(rec.id)
    assert rec.status == ev.COMPLETED and rec.output["output"] == "SLOW,FAST"
    assert done.count("fast") == 1 and done.count("slow") == 1  # fast replayed, slow re-run


async def test_structured_output_refusal_and_max_tokens(store: Any) -> None:
    class Answer(BaseModel):
        value: int

    agent = Agent(name="st", instructions="x", output_type=Answer)
    eng = make_engine(store, [_wf(agent)], provider=ScriptedProvider({"st": lambda r: {"value": 7}}))
    rec = await eng.run_workflow("chat", _user("q"))
    assert rec.output["output"] == {"value": 7}

    class Refuse(ScriptedProvider):
        async def complete(self, request: LLMRequest, *, on_text: Any = None) -> Any:
            resp = await super().complete(request)
            return resp.model_copy(update={"stop_reason": "refusal"})

    eng = make_engine(store, [_wf(Agent(name="r", instructions="x"))], provider=Refuse(default=lambda r: ""))
    rec = await eng.run_workflow("chat", _user("q"))
    assert rec.status == ev.COMPLETED

    class Truncate(ScriptedProvider):
        async def complete(self, request: LLMRequest, *, on_text: Any = None) -> Any:
            resp = await super().complete(request)
            first = len(request.messages) == 1
            return resp.model_copy(update={"stop_reason": "max_tokens" if first else "end_turn"})

    seen: list[Any] = []

    def p(req: LLMRequest) -> Any:
        if len(req.messages) == 1:
            return s.tool_call("add", {"a": 1})
        seen.append(s.tool_results(req))
        return "ok"

    eng = make_engine(store, [_wf(Agent(name="t", instructions="x", tools=[add]))], provider=Truncate({"t": p}))
    CALLS.clear()
    rec = await eng.run_workflow("chat", _user("q"))
    assert rec.status == ev.COMPLETED and CALLS == [] and "cut off" in seen[0][0]["content"]


async def test_budget_wrap_up_injects_system_message(store: Any) -> None:
    requests: list[LLMRequest] = []

    def policy(req: LLMRequest) -> Any:
        requests.append(req)
        return s.tool_call("add", {"a": 1, "b": 1}) if len(requests) < 4 else "done"

    agent = Agent(name="w", instructions="x", tools=[add])
    eng = make_engine(store, [_wf(agent)], provider=ScriptedProvider({"w": policy}))
    rec = await eng.run_workflow("chat", _user("loop"), budget={"max_llm_calls": 5, "soft_limit": 0.5})
    assert rec.status == ev.COMPLETED
    sys_msgs = [m for m in requests[-1].messages if m["role"] == "system"]
    assert len(sys_msgs) == 1 and "budget" in sys_msgs[0]["content"].lower()
    idx = requests[-1].messages.index(sys_msgs[0])
    assert requests[-1].messages[idx - 1]["role"] == "user"  # API rule: follows a user turn


async def test_delegation_and_handoff(store: Any) -> None:
    worker = Agent(name="worker", instructions="w", tools=[add])

    def boss(req: LLMRequest) -> Any:
        if not s.tool_results(req):
            return [
                s.tool_call("delegate_to_worker", {"task": "add 2 and 3"}),
                s.tool_call("delegate_to_worker", {"task": "add 4 and 5"}),
            ]
        return "Totals: " + ", ".join(str(r["content"]) for r in s.tool_results(req))

    def work(req: LLMRequest) -> Any:
        if not s.tool_results(req):
            nums = [int(x) for x in s.first_user_text(req).split() if x.isdigit()]
            return s.tool_call("add", {"a": nums[0], "b": nums[1]})
        return f"sum={s.tool_results(req)[0]['content']}"

    lead = Agent(name="boss", instructions="b", tools=[as_tool(worker)])
    eng = make_engine(store, [_wf(lead)], provider=ScriptedProvider({"boss": boss, "worker": work}))
    rec = await eng.run_workflow("chat", _user("go"))
    assert rec.output["output"] == "Totals: sum=5, sum=9"

    triage = Agent(name="triage", instructions="t", handoffs=["other"])
    other = Agent(name="other", instructions="o")
    g = Graph(ChatState, name="ho")
    g.add_node("triage", agent_node(triage, isolate=True))
    g.add_node("other", agent_node(other, output_key="output", isolate=True))
    g.add_edge(START, "triage")
    eng = make_engine(
        store,
        [g.compile()],
        provider=ScriptedProvider(
            {
                "triage": lambda r: s.tool_call("transfer_to_other", {"message": "please help"}),
                "other": lambda r: "handled: " + str(r.messages[0]["content"]),
            }
        ),
    )
    rec = await eng.run_workflow("ho", _user("hi"))
    assert rec.status == ev.COMPLETED and rec.output["output"].startswith("handled: hi")


def test_transcript_view() -> None:
    msgs = [
        {"role": "user", "content": "hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "", "signature": "x"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"a": 1}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"}]},
        {"role": "system", "content": "note"},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    v = transcript_view(msgs)
    assert [m["role"] for m in v] == ["user", "assistant", "user", "assistant", "user"]
    assert "[f result: 42]" in v[2]["content"] and "thinking" not in str(v)


async def test_run_agent_directly_in_node(store: Any) -> None:
    class S(BaseModel):
        q: str
        a: str | None = None

    agent = Agent(name="direct", instructions="x")

    async def node(state: S, ctx: NodeContext) -> dict[str, Any]:
        res = await run_agent(ctx, agent, [{"role": "user", "content": state.q}])
        return {"a": res.text}

    g = Graph(S, name="d")
    g.add_node("n", node)
    g.add_edge(START, "n")
    eng = make_engine(store, [g.compile()], provider=ScriptedProvider({"direct": lambda r: "pong"}))
    assert (await eng.run_workflow("d", {"q": "ping"})).output["a"] == "pong"
