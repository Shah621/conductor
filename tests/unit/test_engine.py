"""Durable execution semantics: replay, crash recovery, interrupts, signals, timers, children, budgets."""

from __future__ import annotations

import asyncio
from typing import Annotated, Any

import pytest
from pydantic import BaseModel, Field

from conductor.durable import events as ev
from conductor.durable.context import NodeContext
from conductor.durable.events import NewEvent
from conductor.durable.history import History
from conductor.durable.store.base import RunUpdate
from conductor.errors import LeaseLostError, NonRetryableError, RunStateError
from conductor.graph import END, START, Graph, RetryPolicy, Send, append
from conductor.llm import LLMRequest
from conductor.llm.scripted import ScriptedProvider
from tests.conftest import drive, make_engine


class Crash(BaseException):
    """Simulates the process dying mid-activity (not catchable as Exception)."""


class St(BaseModel):
    n: int = 3
    log: Annotated[list[str], append] = Field(default_factory=list)
    answer: Any = None


class SideEffects:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.crash_on: str | None = None

    def do(self, name: str, key: str) -> str:
        if self.crash_on == name:
            self.crash_on = None
            raise Crash(name)
        self.calls.append((name, key))
        return f"{name}-done"


def pipeline(fx: SideEffects) -> Any:
    async def a(state: St, ctx: NodeContext) -> dict[str, Any]:
        out = []
        for i in range(state.n):
            out.append(await ctx.activity(f"step{i}", lambda i=i: fx.do(f"step{i}", ctx.idempotency_key())))
        return {"log": out}

    async def b(state: St, ctx: NodeContext) -> dict[str, Any]:
        r = await ctx.activity("final", lambda: fx.do("final", ctx.idempotency_key()))
        return {"answer": r}

    g = Graph(St, name="pipe")
    g.add_node("a", a)
    g.add_node("b", b)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", END)
    return g.compile()


async def test_completes_and_records(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [pipeline(fx)])
    rec = await eng.run_workflow("pipe", {"n": 2})
    assert rec.status == ev.COMPLETED
    assert rec.output["answer"] == "final-done" and rec.output["log"] == ["step0-done", "step1-done"]
    types = [e.type for e in await store.load_events(rec.id)]
    assert types[0] == ev.RUN_CREATED and types[-1] == ev.RUN_COMPLETED
    assert types.count(ev.STEP_COMPLETED) == 2


async def test_crash_recovery_replays_completed_work(store: Any) -> None:
    fx = SideEffects()
    wf = pipeline(fx)
    eng1 = make_engine(store, [wf], lease_ttl=0.3)
    rec = await eng1.start_run("pipe", {"n": 3})
    fx.crash_on = "step2"
    with pytest.raises(Crash):
        await eng1.run_inline(rec.id)
    assert [c[0] for c in fx.calls] == ["step0", "step1"]
    run = await store.get_run(rec.id)
    assert run.status == ev.RUNNING  # the "dead" worker still holds the lease
    await asyncio.sleep(0.4)  # lease expires
    eng2 = make_engine(store, [wf], lease_ttl=5)
    done = await eng2.run_inline(rec.id)
    assert done.status == ev.COMPLETED
    # step0/step1 were replayed from the log, step2 (in flight at the crash) ran again, exactly once now
    assert [c[0] for c in fx.calls] == ["step0", "step1", "step2", "final"]
    events = await store.load_events(rec.id)
    tc = next(e for e in events if e.type == ev.TASK_COMPLETED and e.data["node"] == "a")
    assert tc.data["replayed_activities"] == 2
    keys = [e.data["idempotency_key"] for e in events if e.type == ev.ACTIVITY_SCHEDULED and e.data["name"] == "step2"]
    # scheduled once; the re-execution after the crash used the same idempotency key
    assert len(keys) == 1 and ("step2", keys[0]) in fx.calls
    assert (await store.get_run(rec.id)).crash_count == 1


async def test_lease_fencing(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [pipeline(fx)], lease_ttl=0.2)
    rec = await eng.start_run("pipe", {})
    lease1 = await store.claim("w1", 0.2)
    await asyncio.sleep(0.3)
    lease2 = await store.claim("w2", 5)
    assert lease2 is not None and lease2.epoch == lease1.epoch + 1
    with pytest.raises(LeaseLostError):
        await store.append(rec.id, [NewEvent(ev.CUSTOM, {})], lease=lease1)
    await store.append(rec.id, [NewEvent(ev.CUSTOM, {})], lease=lease2)
    with pytest.raises(RunStateError):  # only external event types without a lease
        await store.append(rec.id, [NewEvent(ev.STEP_STARTED, {})])


class Approval(BaseModel):
    amount: float
    decision: Any = None
    done: bool = False


def approval_wf(fx: SideEffects) -> Any:
    async def ask(state: Approval, ctx: NodeContext) -> dict[str, Any]:
        await ctx.activity("prepare", lambda: fx.do("prepare", ""))
        d = await ctx.interrupt({"amount": state.amount}, kind="approval")
        return {"decision": d}

    async def finish(state: Approval, ctx: NodeContext) -> dict[str, Any]:
        return {"done": True}

    g = Graph(Approval, name="approve")
    g.add_node("ask", ask)
    g.add_node("finish", finish)
    g.add_edge(START, "ask")
    g.add_edge("ask", "finish")
    return g.compile()


async def test_interrupt_waits_durably_and_resumes(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [approval_wf(fx)])
    rec = await eng.run_workflow("approve", {"amount": 10})
    assert rec.status == ev.WAITING and rec.lease_owner is None
    [pending] = rec.pending_interrupts
    assert pending["kind"] == "approval" and pending["value"] == {"amount": 10}
    assert (await store.waiting_for_input())[0].id == rec.id
    with pytest.raises(RunStateError):
        await eng.resolve_interrupt(rec.id, "nope", {})
    await eng.resolve_interrupt(rec.id, pending["interrupt_id"], {"approved": True})
    eng2 = make_engine(store, [approval_wf(fx)])  # a different process resumes it
    done = await eng2.run_inline(rec.id)
    assert done.status == ev.COMPLETED and done.output["decision"] == {"approved": True}
    assert fx.calls.count(("prepare", "")) == 1  # the activity before the interrupt was not repeated


async def test_signal_during_activation_is_not_lost(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [approval_wf(fx)])
    rec = await eng.start_run("approve", {"amount": 1})
    lease = await store.claim("w", 30, run_id=rec.id)
    hist = History.build(rec.id, await store.load_events(rec.id))
    # a signal lands after the worker read the log...
    await store.signal(rec.id, "anything", {"x": 1})
    # ...so its attempt to park the run leaves it runnable instead of waiting forever
    await store.append(
        rec.id,
        [NewEvent(ev.RUN_WAITING, {})],
        lease=lease,
        update=RunUpdate(status=ev.WAITING),
        observed_seq=hist.last_seq,
    )
    assert (await store.get_run(rec.id)).status == ev.PENDING


class TimerState(BaseModel):
    got: Any = "unset"
    shipped: bool = False


def timers_wf() -> Any:
    async def wait(state: TimerState, ctx: NodeContext) -> dict[str, Any]:
        await ctx.sleep(0.2)
        got = await ctx.wait_for_signal("go", timeout=0.3)
        return {"got": got}

    g = Graph(TimerState, name="timers")
    g.add_node("wait", wait)
    g.add_edge(START, "wait")
    return g.compile()


async def test_timers_and_signal_timeout(store: Any) -> None:
    eng = make_engine(store, [timers_wf()])
    rec = await eng.run_workflow("timers", {})
    assert rec.status == ev.WAITING and rec.wake_at is not None
    rec = await eng.run_inline(rec.id, max_timer_wait=1.0)
    assert rec.status == ev.COMPLETED and rec.output["got"] is None  # timed out


async def test_signal_delivery(store: Any) -> None:
    eng = make_engine(store, [timers_wf()])
    rec = await eng.run_workflow("timers", {})
    await asyncio.sleep(0.25)
    rec = await eng.run_inline(rec.id)  # past the sleep, now waiting for the signal
    assert rec.status == ev.WAITING
    await eng.signal(rec.id, "go", {"ok": 1})
    rec = await eng.run_inline(rec.id)
    assert rec.status == ev.COMPLETED and rec.output["got"] == {"ok": 1}
    with pytest.raises(RunStateError):
        await eng.signal(rec.id, "go", {})


class Parent(BaseModel):
    items: list[int] = Field(default_factory=lambda: [1, 2, 3])
    results: Annotated[list[int], append] = Field(default_factory=list)
    child_out: Any = None


class Child(BaseModel):
    x: int
    y: int = 0


def family() -> list[Any]:
    async def square(state: Child) -> dict[str, Any]:
        return {"y": state.x * state.x}

    cg = Graph(Child, name="child")
    cg.add_node("sq", square)
    cg.add_edge(START, "sq")
    child = cg.compile(output=lambda s: s.y)

    def fan(state: Parent) -> list[Send]:
        return [Send("work", i) for i in state.items]

    async def work(x: int, ctx: NodeContext) -> dict[str, Any]:
        return {"results": [x * 10]}

    async def call(state: Parent, ctx: NodeContext) -> dict[str, Any]:
        return {"child_out": await ctx.call_child("child", {"x": sum(state.results)})}

    pg = Graph(Parent, name="parent")
    pg.add_node("start", lambda s: None)
    pg.add_node("work", work)
    pg.add_node("call", call)
    pg.add_edge(START, "start")
    pg.add_conditional_edges("start", fan)
    pg.add_edge("work", "call")
    return [pg.compile(), child]


async def test_fan_out_and_child_workflow(store: Any) -> None:
    eng = make_engine(store, family())
    rec = await eng.run_workflow("parent", {})
    assert rec.status == ev.WAITING  # waiting on the child run
    children = await store.list_runs(parent_id=rec.id)
    assert len(children) == 1
    await eng.run_inline(children[0].id)
    rec = await eng.run_inline(rec.id)
    assert rec.status == ev.COMPLETED
    assert sorted(rec.output["results"]) == [10, 20, 30] and rec.output["child_out"] == 3600


class R(BaseModel):
    out: Any = None


async def test_node_and_activity_retries(store: Any) -> None:
    attempts = {"node": 0, "act": 0}

    async def flaky(state: R, ctx: NodeContext) -> dict[str, Any]:
        def act() -> str:
            attempts["act"] += 1
            if attempts["act"] < 2:
                raise ConnectionError("transient")
            return "ok"

        v = await ctx.activity("api", act, retry=RetryPolicy(max_attempts=3, initial_interval=0.01))
        attempts["node"] += 1
        if attempts["node"] < 2:
            raise ValueError("node bug, retried")
        return {"out": v}

    g = Graph(R, name="flaky")
    g.add_node("f", flaky, retry=RetryPolicy(max_attempts=2, initial_interval=0.01))
    g.add_edge(START, "f")
    eng = make_engine(store, [g.compile()])
    rec = await eng.run_workflow("flaky", {})
    assert rec.status == ev.COMPLETED and rec.output["out"] == "ok"
    assert attempts["act"] == 3  # 2 in attempt 0 (one retry), 1 in attempt 1 (new attempt namespace)


async def test_permanent_failure(store: Any) -> None:
    async def bad(state: R, ctx: NodeContext) -> None:
        await ctx.activity("x", lambda: (_ for _ in ()).throw(NonRetryableError("nope")))

    g = Graph(R, name="bad")
    g.add_node("b", bad)
    g.add_edge(START, "b")
    rec = await make_engine(store, [g.compile()]).run_workflow("bad", {})
    assert rec.status == ev.FAILED and "nope" in rec.error["message"]


async def test_nondeterminism_detected(store: Any) -> None:
    calls = {"n": 0}

    def wf(name: str) -> Any:
        async def node(state: R, ctx: NodeContext) -> dict[str, Any]:
            await ctx.activity(name, lambda: 1)
            await ctx.interrupt("wait")
            return {"out": 1}

        g = Graph(R, name="nd")
        g.add_node("n", node)
        g.add_edge(START, "n")
        return g.compile()

    rec = await make_engine(store, [wf("first")]).run_workflow("nd", {})
    await store.signal(rec.id, ev.interrupt_signal(rec.pending_interrupts[0]["interrupt_id"]), "go")
    calls["n"] += 1
    rec = await make_engine(store, [wf("renamed")]).run_inline(rec.id)  # code changed under a live run
    assert rec.status == ev.FAILED and rec.error["kind"] == "nondeterminism"


async def test_cancel_waiting_and_running(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [approval_wf(fx)])
    rec = await eng.run_workflow("approve", {"amount": 1})
    rec = await eng.cancel(rec.id)
    assert rec.status == ev.CANCELLED

    started = asyncio.Event()

    async def slow(state: R, ctx: NodeContext) -> None:
        async def act() -> None:
            started.set()
            await asyncio.sleep(30)

        await ctx.activity("slow", act)

    g = Graph(R, name="slow")
    g.add_node("s", slow)
    g.add_edge(START, "s")
    eng2 = make_engine(store, [g.compile()], lease_ttl=0.3)
    rec = await eng2.start_run("slow", {})
    task = asyncio.create_task(eng2.run_inline(rec.id))
    await started.wait()
    await eng2.cancel(rec.id)
    rec = await asyncio.wait_for(task, 5)
    assert rec.status == ev.CANCELLED


async def test_budget_limits_llm_calls(store: Any) -> None:
    async def chat(state: R, ctx: NodeContext) -> dict[str, Any]:
        for _ in range(5):
            await ctx.llm(
                LLMRequest(model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}], max_tokens=1000)
            )
        return {"out": "unreachable"}

    g = Graph(R, name="spend")
    g.add_node("c", chat)
    g.add_edge(START, "c")
    eng = make_engine(store, [g.compile()], provider=ScriptedProvider(default=lambda r: "ok"))
    rec = await eng.run_workflow("spend", {}, budget={"max_llm_calls": 2})
    assert rec.status == ev.FAILED and rec.error["kind"] == "budget_exceeded"
    assert rec.usage["llm_calls"] == 2


async def test_budget_caps_max_tokens(store: Any) -> None:
    seen: list[int] = []

    def policy(r: LLMRequest) -> str:
        seen.append(r.max_tokens)
        return "ok"

    async def chat(state: R, ctx: NodeContext) -> dict[str, Any]:
        await ctx.llm(
            LLMRequest(model="claude-opus-5-5", messages=[{"role": "user", "content": "hi"}], max_tokens=64000)
        )
        return {"out": "done"}

    g = Graph(R, name="cap")
    g.add_node("c", chat)
    g.add_edge(START, "c")
    eng = make_engine(store, [g.compile()], provider=ScriptedProvider(default=policy))
    rec = await eng.run_workflow("cap", {}, budget={"max_cost_usd": 0.05})
    assert rec.status == ev.COMPLETED
    assert 64 <= seen[0] < 64000  # $0.05 at $20/MTok output pays for at most ~2,500 tokens
    assert seen[0] <= 2500


async def test_idempotent_start_fork_and_state(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [pipeline(fx)])
    a = await eng.start_run("pipe", {"n": 1}, idempotency_key="k1")
    b = await eng.start_run("pipe", {"n": 1}, idempotency_key="k1")
    assert a.id == b.id
    done = await eng.run_inline(a.id)
    assert (await eng.state_at(a.id, 0))["state"]["log"] == ["step0-done"]
    forked = await eng.fork(a.id, step=0, state_patch={"log": ["patched"]})
    calls_before = len(fx.calls)
    out = await eng.run_inline(forked.id)
    assert out.status == ev.COMPLETED and out.output["log"] == ["step0-done", "patched"]
    assert len(fx.calls) == calls_before + 1  # only node b ran in the fork
    assert done.output["answer"] == out.output["answer"]


async def test_update_state_while_waiting(store: Any) -> None:
    fx = SideEffects()
    eng = make_engine(store, [approval_wf(fx)])
    rec = await eng.run_workflow("approve", {"amount": 5})
    await eng.update_state(rec.id, {"amount": 7})
    rec = await drive(eng, rec.id)
    assert rec.output["amount"] == 7


async def test_at_most_once_activity_asks_a_human(store: Any) -> None:
    fx = SideEffects()

    async def pay(state: R, ctx: NodeContext) -> dict[str, Any]:
        r = await ctx.activity("charge", lambda: fx.do("charge", ""), at_most_once=True)
        return {"out": r}

    g = Graph(R, name="pay")
    g.add_node("p", pay)
    g.add_edge(START, "p")
    wf = g.compile()
    eng = make_engine(store, [wf], lease_ttl=0.2)
    rec = await eng.start_run("pay", {})
    fx.crash_on = "charge"
    with pytest.raises(Crash):
        await eng.run_inline(rec.id)
    await asyncio.sleep(0.3)
    eng2 = make_engine(store, [wf])
    rec = await eng2.run_inline(rec.id)
    assert rec.status == ev.WAITING and rec.pending_interrupts[0]["kind"] == "indeterminate_activity"
    rec = await drive(eng2, rec.id, decide=lambda i: {"action": "skip", "result": "charged-elsewhere"})
    assert rec.status == ev.COMPLETED and rec.output["out"] == "charged-elsewhere"
    assert fx.calls == []  # never charged twice
