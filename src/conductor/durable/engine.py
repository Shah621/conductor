"""The durable execution engine.

An *activation* is one worker's turn at a run: load the event log, rebuild state, execute supersteps
until the run completes, fails, or has to wait (for a human, a timer, a signal or a child run), then
give the run back. Every side effect inside a step is recorded as it happens, so an activation can die
at any instruction and the next one, on any worker, continues from the last recorded effect.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import inspect
import logging
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel

from conductor import ids
from conductor.durable import events as ev
from conductor.durable.budget import Budget, BudgetTracker
from conductor.durable.context import NodeContext
from conductor.durable.events import NewEvent
from conductor.durable.history import History, TaskHistory
from conductor.durable.registry import WorkflowRegistry
from conductor.durable.store.base import Lease, NewRun, RunRecord, RunUpdate, Store
from conductor.errors import (
    ActivityError,
    BudgetExceededError,
    ConductorError,
    GraphError,
    InvalidUpdateError,
    LeaseLostError,
    NonDeterminismError,
    NonRetryableError,
    RunNotFoundError,
    RunStateError,
    Suspend,
)
from conductor.graph.builder import NodeSpec
from conductor.graph.types import TaskSpec
from conductor.graph.workflow import TaskOutcome, Workflow
from conductor.llm.types import LLMRequest
from conductor.observability.metrics import METRICS, Metrics
from conductor.observability.tracing import span

if TYPE_CHECKING:
    from conductor.runtime import Services

log = logging.getLogger("conductor.engine")


@dataclass
class EngineSettings:
    lease_ttl: float = 30.0
    max_crashes: int = 5
    default_budget: Budget = field(default_factory=Budget)
    llm_retries: int = 3
    precise_token_counting: bool = False


@dataclass
class TaskResult:
    kind: str  # completed | suspended | failed
    outcome: TaskOutcome | None = None
    suspend: Suspend | None = None
    error: dict[str, Any] | None = None


class LiveBus:
    """Best-effort, in-process fan-out of non-durable events (token deltas) to live viewers."""

    def __init__(self) -> None:
        self._subs: dict[str, set[asyncio.Queue[dict[str, Any]]]] = {}

    def publish(self, run_id: str, event: dict[str, Any]) -> None:
        for q in self._subs.get(run_id, ()):
            if q.qsize() < 1000:
                q.put_nowait(event)

    @contextlib.asynccontextmanager
    async def subscribe(self, run_id: str) -> AsyncIterator[asyncio.Queue[dict[str, Any]]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subs.setdefault(run_id, set()).add(q)
        try:
            yield q
        finally:
            self._subs.get(run_id, set()).discard(q)


def estimate_tokens(request: LLMRequest) -> int:
    """Cheap upper-leaning estimate (about 3.5 characters per token) used to reserve budget."""
    from conductor import serde

    size = len(serde.dumps(request.messages)) + len(serde.dumps(request.tools))
    size += len(request.system) if isinstance(request.system, str) else len(serde.dumps(request.system or []))
    return int(size / 3.5) + 16


class Engine:
    def __init__(
        self,
        store: Store,
        registry: WorkflowRegistry,
        services: Services | None = None,
        settings: EngineSettings | None = None,
        metrics: Metrics | None = None,
    ) -> None:
        from conductor.runtime import Services

        self.store = store
        self.registry = registry
        self.services = services or Services()
        self.settings = settings or EngineSettings()
        self.metrics = metrics or METRICS
        self.live = LiveBus()
        self.owner = ids.worker_id()

    # ================================================================== starting runs
    async def start_run(
        self,
        workflow: str,
        run_input: dict[str, Any] | BaseModel,
        *,
        version: str | None = None,
        idempotency_key: str | None = None,
        budget: Budget | dict[str, Any] | None = None,
        labels: dict[str, Any] | None = None,
        tenant: str = "default",
        priority: int = 0,
        parent_id: str | None = None,
        run_id: str | None = None,
    ) -> RunRecord:
        wf = self.registry.get(workflow, version)
        data = run_input.model_dump(mode="json") if isinstance(run_input, BaseModel) else dict(run_input)
        wf.initial_state(data)  # validate early: bad input is the caller's error, not a failed run
        b = budget if isinstance(budget, Budget) else Budget.from_json(budget)
        b = self.settings.default_budget.merged(b)
        rid = run_id or ids.new_run_id()
        record, created = await self.store.create_run(
            NewRun(
                id=rid,
                workflow=wf.name,
                version=wf.version,
                input=data,
                created_event={
                    "workflow": wf.name,
                    "version": wf.version,
                    "graph_hash": wf.graph_hash,
                    "input": data,
                    "budget": b.to_json(),
                    "parent_id": parent_id,
                    "labels": labels or {},
                },
                tenant=tenant,
                priority=priority,
                parent_id=parent_id,
                idempotency_key=idempotency_key,
                labels=labels or {},
                budget=b.to_json(),
            )
        )
        if created:
            self.metrics.run_started(wf.name)
        return record

    async def start_child(
        self, act: Activation, workflow: str, run_input: dict[str, Any], key: str, budget: dict[str, Any] | None
    ) -> str:
        """Child budget defaults to what remains of the parent's."""
        remaining = act.budget.remaining_usd
        child_budget = Budget.from_json(budget)
        if remaining is not None:
            child_budget = child_budget.merged(Budget(max_cost_usd=max(0.0, remaining)))
        rec = await self.start_run(
            workflow,
            run_input,
            idempotency_key=key,
            budget=child_budget,
            tenant=act.run.tenant,
            parent_id=act.run.id,
            labels={"parent_run": act.run.id},
        )
        return rec.id

    # ================================================================== LLM calls
    async def call_llm(self, act: Activation, request: LLMRequest) -> dict[str, Any]:
        provider = self.services.model_provider(request.model)
        pricing = self.services.pricing
        est_in = estimate_tokens(request)
        tracker = act.budget
        if self.settings.precise_token_counting and tracker.remaining_usd is not None:
            with contextlib.suppress(Exception):
                est_in = await provider.count_tokens(request)
        max_cost = pricing.max_cost(request.model, input_tokens=est_in, max_output_tokens=request.max_tokens)
        min_cost = pricing.cost(request.model, input_tokens=est_in, output_tokens=64)
        reservation = await tracker.reserve_llm(
            min_cost_usd=min_cost, max_cost_usd=max_cost, tokens=est_in + request.max_tokens
        )
        cap = request.max_tokens
        if reservation.cost_usd < max_cost:
            cap = min(
                cap,
                pricing.affordable_output_tokens(request.model, budget_usd=reservation.cost_usd, input_tokens=est_in),
            )
        if tracker.remaining_tokens is not None:
            cap = min(cap, max(0, reservation.tokens - est_in))
        if cap < 64:
            await tracker.release(reservation)
            raise BudgetExceededError(
                "budget too small for another model call",
                limit="cost_usd",
                spent=tracker.usage.cost_usd,
                maximum=tracker.budget.max_cost_usd or 0.0,
            )
        if cap != request.max_tokens:
            request = request.model_copy(update={"max_tokens": cap})

        def on_text(text: str) -> None:
            self.live.publish(act.run.id, {"type": "llm.delta", "text": text, "agent": request.metadata.get("agent")})

        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": provider.name,
            "gen_ai.request.model": request.model,
            "gen_ai.request.max_tokens": request.max_tokens,
            "gen_ai.agent.name": str(request.metadata.get("agent", "")),
            "conductor.run_id": act.run.id,
        }
        try:
            with span(f"chat {request.model}", attrs) as sp:
                last: Exception | None = None
                for attempt in range(self.settings.llm_retries):
                    try:
                        resp = await provider.complete(request, on_text=on_text)
                        break
                    except NonRetryableError:
                        raise
                    except ConductorError:
                        raise
                    except Exception as exc:
                        if not getattr(exc, "retryable", False) or attempt + 1 >= self.settings.llm_retries:
                            raise
                        last = exc
                        await asyncio.sleep(min(20.0, 2.0 * 2**attempt))
                else:  # pragma: no cover - loop always breaks or raises
                    raise RuntimeError(str(last))
                sp.set_attribute("gen_ai.response.model", resp.model)
                sp.set_attribute("gen_ai.usage.input_tokens", resp.usage.input_tokens)
                sp.set_attribute("gen_ai.usage.output_tokens", resp.usage.output_tokens)
                sp.set_attribute("gen_ai.response.finish_reasons", [resp.stop_reason or ""])
        finally:
            await tracker.release(reservation)
        self.metrics.llm_call(resp.model, resp.usage, resp.cost_usd)
        return resp.model_dump(mode="json")

    # ================================================================== activations
    async def execute(self, lease: Lease) -> str:
        run = await self.store.get_run(lease.run_id)
        if run is None:
            return "missing"
        events = await self.store.load_events(run.id)
        history = History.build(run.id, events)
        try:
            wf = self.registry.get(run.workflow, run.version)
        except ConductorError:
            log.warning("run %s needs %s, which this worker does not have; releasing", run.id, run.workflow_key)
            await self.store.release(lease)
            return "released"
        act = Activation(self, run, lease, history, wf)
        with span("conductor.activation", {"conductor.run_id": run.id, "conductor.workflow": wf.key}):
            status = await act.activate()
        return status

    async def run_inline(self, run_id: str, *, max_timer_wait: float = 0.0) -> RunRecord:
        """Drive one run in this process until it finishes or waits for something external."""
        while True:
            lease = await self.store.claim(self.owner, self.settings.lease_ttl, run_id=run_id)
            if lease is not None:
                await self.execute(lease)
                continue
            run = await self.store.get_run(run_id)
            if run is None:
                raise RunNotFoundError(run_id)
            if run.status in ev.TERMINAL:
                return run
            if run.status == ev.WAITING and run.wake_at is not None:
                delay = (run.wake_at - dt.datetime.now(dt.UTC)).total_seconds()
                if delay <= max_timer_wait:
                    await asyncio.sleep(max(0.0, delay) + 0.01)
                    continue
                return run
            if run.status == ev.RUNNING:
                await self.store.wait_for_run_change(run_id, run.last_seq, timeout=1.0)
                continue
            if run.status == ev.WAITING:
                return run

    async def run_workflow(self, workflow: str, run_input: dict[str, Any] | BaseModel, **kwargs: Any) -> RunRecord:
        """Convenience: start a run and drive it inline (tests, notebooks, evals, the CLI)."""
        max_timer_wait = kwargs.pop("max_timer_wait", 0.0)
        rec = await self.start_run(workflow, run_input, **kwargs)
        return await self.run_inline(rec.id, max_timer_wait=max_timer_wait)

    # ================================================================== control plane
    async def resolve_interrupt(self, run_id: str, interrupt_id: str, value: Any, tenant: str | None = None) -> int:
        run = await self.store.get_run(run_id, tenant)
        if run is None:
            raise RunNotFoundError(run_id)
        if interrupt_id not in {i["interrupt_id"] for i in run.pending_interrupts}:
            events = await self.store.load_events(run_id)
            hist = History.build(run_id, events)
            if interrupt_id not in {i["interrupt_id"] for i in hist.pending_interrupts()}:
                raise RunStateError(f"interrupt {interrupt_id} is not pending on run {run_id}")
        return await self.store.signal(run_id, ev.interrupt_signal(interrupt_id), value, tenant)

    async def signal(self, run_id: str, name: str, payload: Any, tenant: str | None = None) -> int:
        return await self.store.signal(run_id, name, payload, tenant)

    async def cancel(self, run_id: str, reason: str = "cancelled by user", tenant: str | None = None) -> RunRecord:
        rec = await self.store.request_cancel(run_id, reason, tenant)
        for child in await self.store.list_runs(parent_id=run_id, limit=500):
            if child.status not in ev.TERMINAL:
                await self.cancel(child.id, f"parent {run_id} cancelled", None)
        return rec

    async def update_state(self, run_id: str, patch: dict[str, Any], tenant: str | None = None) -> int:
        """Human edit of a paused run's state (applied through the reducers, like a node write)."""
        run = await self.store.get_run(run_id, tenant)
        if run is None:
            raise RunNotFoundError(run_id)
        if run.status not in (ev.WAITING, ev.PENDING):
            raise RunStateError("state can only be edited while the run is waiting")
        wf = self.registry.get(run.workflow, run.version)
        hist = History.build(run_id, await self.store.load_events(run_id))
        state = hist.state if hist.state is not None else wf.initial_state(run.input)
        new_state = wf.apply_writes(state, [("human", patch)])
        return await self.store.append(run_id, [NewEvent(ev.STATE_UPDATED, {"state": new_state, "reason": "edit"})])

    async def state_at(self, run_id: str, step: int | None = None, tenant: str | None = None) -> dict[str, Any]:
        run = await self.store.get_run(run_id, tenant)
        if run is None:
            raise RunNotFoundError(run_id)
        events = await self.store.load_events(run_id)
        wf = self.registry.get(run.workflow, run.version)
        if step is None:
            hist = History.build(run_id, events)
            return {"step": hist.step, "state": hist.state if hist.state is not None else wf.initial_state(run.input)}
        for e in events:
            if e.type == ev.STEP_COMPLETED and int(e.data["step"]) == step:
                return {"step": step, "state": e.data["state"]}
        raise RunStateError(f"run {run_id} has no checkpoint for step {step}")

    async def fork(
        self,
        run_id: str,
        *,
        step: int | None = None,
        state_patch: dict[str, Any] | None = None,
        tenant: str | None = None,
    ) -> RunRecord:
        """Time travel: a new run that shares history up to a checkpoint, optionally with an edited state."""
        src = await self.store.get_run(run_id, tenant)
        if src is None:
            raise RunNotFoundError(run_id)
        wf = self.registry.get(src.workflow, src.version)
        events = await self.store.load_events(run_id)
        cut = 0
        state: dict[str, Any] | None = None
        if step is not None:
            for i, e in enumerate(events):
                if e.type == ev.STEP_COMPLETED and int(e.data["step"]) == step:
                    cut, state = i, e.data["state"]
                    break
            else:
                raise RunStateError(f"run {run_id} has no checkpoint for step {step}")
        created = dict(events[0].data)
        created["forked_from"] = {"run_id": run_id, "step": step}
        extra = [NewEvent(e.type, e.data) for e in events[1 : cut + 1]]
        extra.append(NewEvent(ev.RUN_FORKED, {"from_run": run_id, "from_step": step}))
        if state_patch:
            base = state if state is not None else wf.initial_state(src.input)
            extra.append(
                NewEvent(ev.STATE_UPDATED, {"state": wf.apply_writes(base, [("fork", state_patch)]), "reason": "fork"})
            )
        new_id = ids.new_run_id()
        rec, _ = await self.store.create_run(
            NewRun(
                id=new_id,
                workflow=src.workflow,
                version=src.version,
                input=src.input,
                created_event=created,
                tenant=src.tenant,
                labels={**src.labels, "forked_from": run_id},
                budget=src.budget,
                extra_events=extra,
            )
        )
        return rec


class Activation:
    def __init__(self, engine: Engine, run: RunRecord, lease: Lease, history: History, wf: Workflow) -> None:
        self.engine = engine
        self.store = engine.store
        self.run = run
        self.lease = lease
        self.history = history
        self.wf = wf
        self.step = history.step
        self.observed_seq = history.last_seq
        budget = Budget.from_json(run.budget)
        started = history.first_ts.timestamp() if history.first_ts else time.time()
        self.budget = BudgetTracker(budget, history.usage, steps_completed=history.steps_completed, started_at=started)
        self.cancel_flag = False
        self.cancel_reason = "cancelled"
        self.lease_lost = False
        self._body: asyncio.Task[str] | None = None

    # ------------------------------------------------------------------ plumbing
    async def append(self, *events: NewEvent, update: RunUpdate | None = None, observed: bool = False) -> int:
        return await self.store.append(
            self.run.id,
            list(events),
            lease=self.lease,
            update=update,
            observed_seq=self.observed_seq if observed else None,
        )

    def raise_if_cancelled(self) -> None:
        if self.cancel_flag:
            raise asyncio.CancelledError

    async def _heartbeat(self) -> None:
        ttl = self.engine.settings.lease_ttl
        while True:
            await asyncio.sleep(ttl / 3)
            try:
                ok, cancel = await self.store.heartbeat(self.lease, ttl)
            except Exception as exc:
                log.warning("heartbeat for %s failed: %s", self.run.id, exc)
                continue
            if not ok:
                self.lease_lost = True
                self.engine.metrics.lease_lost()
                if self._body is not None:
                    self._body.cancel()
                return
            if cancel and not self.cancel_flag:
                self.cancel_flag = True
                self.cancel_reason = "cancel requested"
                if self._body is not None:
                    self._body.cancel()

    async def activate(self) -> str:
        self._body = asyncio.create_task(self._run_body(), name=f"activation:{self.run.id}")
        hb = asyncio.create_task(self._heartbeat(), name=f"heartbeat:{self.run.id}")
        try:
            return await self._body
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                # the worker is shutting down: hand the run back so another worker resumes it right away
                self._body.cancel()
                with contextlib.suppress(BaseException):
                    await asyncio.shield(self.store.release(self.lease))
                raise
            if self.lease_lost:
                return "lease_lost"
            if self.cancel_flag:
                return await self._finish_cancel(self.cancel_reason)
            raise
        except LeaseLostError:
            self.engine.metrics.lease_lost()
            return "lease_lost"
        finally:
            hb.cancel()

    # ------------------------------------------------------------------ main loop
    async def _run_body(self) -> str:
        hist = self.history
        if hist.terminal is not None:
            status = {ev.RUN_COMPLETED: ev.COMPLETED, ev.RUN_FAILED: ev.FAILED}.get(hist.terminal.type, ev.CANCELLED)
            await self.append(update=RunUpdate(status=status))
            return status
        if hist.cancel_requested is not None:
            return await self._finish_cancel(hist.cancel_requested.get("reason", "cancelled"))
        if self.lease.crash_count > self.engine.settings.max_crashes:
            return await self._fail(
                {"type": "CrashLoop", "message": f"run crashed its worker {self.lease.crash_count} times"}, "crash_loop"
            )
        if hist.created.get("graph_hash") not in (None, self.wf.graph_hash):
            log.warning("run %s started on a different graph shape of %s", self.run.id, self.wf.key)
        try:
            state = hist.state if hist.state is not None else self.wf.initial_state(self.run.input)
            if hist.step_started:
                tasks = [th.spec for th in hist.tasks.values()]
            elif hist.pending_tasks is not None:
                tasks = hist.pending_tasks
            else:
                tasks = self.wf.first_tasks(state)
            barriers = hist.barriers
            step = hist.step
            while True:
                self.step = step
                if not tasks:
                    return await self._complete(state)
                if step >= self.wf.max_steps:
                    raise GraphError(f"step limit {self.wf.max_steps} reached (an unbounded loop?)")
                self.budget.check_step()
                if not hist.step_started:
                    await self.append(NewEvent(ev.STEP_STARTED, {"step": step, "tasks": [t.to_json() for t in tasks]}))
                    hist.tasks = {t.id: TaskHistory(spec=t) for t in tasks}
                    hist.step_started = True
                with span("conductor.step", {"conductor.run_id": self.run.id, "conductor.step": step}):
                    results = await self._run_step(state, tasks)
                failed = [r for r in results.values() if r.kind == "failed"]
                if failed:
                    err = failed[0].error or {}
                    return await self._fail(err, err.get("kind", "error"))
                suspended = [r for r in results.values() if r.kind == "suspended"]
                if suspended:
                    return await self._wait(suspended)
                writes = [(t.id, (results[t.id].outcome or TaskOutcome()).writes) for t in tasks]
                new_state = self.wf.apply_writes(state, writes)
                done = [(t, results[t.id].outcome or TaskOutcome()) for t in tasks]
                next_tasks, barriers = self.wf.next_tasks(step + 1, new_state, done, barriers)
                self.budget.steps_completed += 1
                usage = self.budget.usage.to_json()
                await self.append(
                    NewEvent(
                        ev.STEP_COMPLETED,
                        {
                            "step": step,
                            "state": new_state,
                            "next_tasks": [t.to_json() for t in next_tasks],
                            "barriers": barriers,
                            "usage": usage,
                        },
                    ),
                    update=RunUpdate(usage=usage),
                )
                self.engine.metrics.step(self.wf.name)
                state, tasks, step = new_state, next_tasks, step + 1
                hist.tasks, hist.step_started = {}, False
        except BudgetExceededError as exc:
            return await self._fail(
                {"type": "BudgetExceeded", "message": str(exc), "limit": exc.limit}, "budget_exceeded"
            )
        except NonDeterminismError as exc:
            return await self._fail({"type": "NonDeterminism", "message": str(exc)}, "nondeterminism")
        except (GraphError, InvalidUpdateError) as exc:
            return await self._fail({"type": type(exc).__name__, "message": str(exc)}, "error")

    async def _run_step(self, state: dict[str, Any], tasks: list[TaskSpec]) -> dict[str, TaskResult]:
        results: dict[str, TaskResult] = {}
        running: list[asyncio.Task[None]] = []

        async def runner(spec: TaskSpec) -> None:
            res = await self._run_task(spec, state)
            results[spec.id] = res
            if res.kind == "failed":  # fail fast: siblings' finished work stays recorded
                for t in running:
                    if t is not asyncio.current_task():
                        t.cancel()

        running.extend(asyncio.create_task(runner(t), name=f"task:{t.id}") for t in tasks)
        try:
            outcomes = await asyncio.gather(*running, return_exceptions=True)
        except asyncio.CancelledError:
            for t in running:
                t.cancel()
            await asyncio.gather(*running, return_exceptions=True)
            raise
        for o in outcomes:
            if isinstance(o, LeaseLostError):
                raise o
        if any(r.kind == "failed" for r in results.values()):
            return results
        for o in outcomes:
            if isinstance(o, asyncio.CancelledError):
                raise o
            if isinstance(o, BaseException):
                raise o
        return results

    async def _run_task(self, spec: TaskSpec, state: dict[str, Any]) -> TaskResult:
        th = self.history.tasks[spec.id]
        if th.completed is not None:
            d = th.completed
            return TaskResult("completed", TaskOutcome(d.get("writes", {}), d.get("goto", []), d.get("sends", [])))
        if th.permanently_failed:
            return TaskResult("failed", error=th.failures[-1].get("error"))
        node = self.wf.nodes[spec.node]
        attempt = th.attempt
        while True:
            ctx = NodeContext(self, spec, th, attempt)
            started = time.perf_counter()
            try:
                with span(f"conductor.node {spec.node}", {"conductor.task_id": spec.id, "conductor.attempt": attempt}):
                    result = await self._invoke(node, spec, state, ctx)
                outcome = self.wf.normalise_result(spec.node, result)
                await self.append(
                    NewEvent(
                        ev.TASK_COMPLETED,
                        {
                            "task_id": spec.id,
                            "attempt": attempt,
                            "node": spec.node,
                            "writes": outcome.writes,
                            "goto": outcome.goto,
                            "sends": outcome.sends,
                            "replayed_activities": ctx.replayed,
                            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                        },
                    )
                )
                th.completed = {"writes": outcome.writes, "goto": outcome.goto, "sends": outcome.sends}
                return TaskResult("completed", outcome)
            except Suspend as s:
                return TaskResult("suspended", suspend=s)
            except (LeaseLostError, asyncio.CancelledError):
                raise
            except BudgetExceededError as exc:
                return TaskResult(
                    "failed",
                    error={
                        "type": "BudgetExceeded",
                        "message": str(exc),
                        "limit": exc.limit,
                        "kind": "budget_exceeded",
                        "task_id": spec.id,
                    },
                )
            except NonDeterminismError as exc:
                return TaskResult(
                    "failed",
                    error={"type": "NonDeterminism", "message": str(exc), "kind": "nondeterminism", "task_id": spec.id},
                )
            except Exception as exc:
                retry = node.retry
                will_retry = retry is not None and retry.should_retry(exc, attempt)
                error = {
                    "type": type(exc).__name__,
                    "message": str(exc)[:4000],
                    "task_id": spec.id,
                    "node": spec.node,
                    "kind": "error",
                }
                if isinstance(exc, ActivityError):
                    error["activity"] = exc.activity
                await self.append(
                    NewEvent(
                        ev.TASK_FAILED,
                        {"task_id": spec.id, "attempt": attempt, "error": error, "will_retry": will_retry},
                    )
                )
                th.failures.append({"error": error, "will_retry": will_retry})
                if not will_retry or retry is None:
                    log.warning("task %s failed: %s", spec.id, exc)
                    return TaskResult("failed", error=error)
                await asyncio.sleep(retry.delay(attempt, ctx.random().random()))
                attempt += 1

    async def _invoke(self, node: NodeSpec, spec: TaskSpec, state: dict[str, Any], ctx: NodeContext) -> Any:
        if spec.node in self.wf.interrupt_before:
            await ctx.interrupt(
                {"type": "breakpoint", "node": spec.node, "state": state}, kind="breakpoint", key="breakpoint"
            )
        arg: Any
        if spec.has_arg:
            arg = spec.arg
            params = list(inspect.signature(node.fn).parameters.values())
            ann = params[0].annotation if params else None
            if isinstance(ann, str):
                ann = inspect.get_annotations(node.fn, eval_str=True).get(params[0].name)
            if isinstance(ann, type) and issubclass(ann, BaseModel):
                arg = ann.model_validate(arg)
        else:
            arg = self.wf.typed_state(state)
        call_args = (arg, ctx) if node.takes_ctx else (arg,)
        if inspect.iscoroutinefunction(node.fn):
            coro = node.fn(*call_args)
            return await (asyncio.wait_for(coro, node.timeout) if node.timeout else coro)
        result = await asyncio.to_thread(node.fn, *call_args)
        if inspect.isawaitable(result):
            result = await result
        return result

    # ------------------------------------------------------------------ endings
    async def _wait(self, suspended: list[TaskResult]) -> str:
        wake_ats = [r.suspend.wake_at for r in suspended if r.suspend and r.suspend.wake_at is not None]
        wake = min(wake_ats) if wake_ats else None
        interrupts = self.history.pending_interrupts()
        signals = sorted({r.suspend.signal for r in suspended if r.suspend and r.suspend.signal})
        usage = self.budget.usage.to_json()
        await self.append(
            NewEvent(
                ev.RUN_WAITING, {"step": self.step, "interrupts": interrupts, "signals": signals, "wake_at": wake}
            ),
            update=RunUpdate(
                status=ev.WAITING,
                wake_at=dt.datetime.fromtimestamp(wake, dt.UTC) if wake else None,
                pending_interrupts=interrupts,
                usage=usage,
            ),
            observed=True,
        )
        return ev.WAITING

    async def _complete(self, state: dict[str, Any]) -> str:
        output = self.wf.output(state)
        usage = self.budget.usage.to_json()
        await self.append(
            NewEvent(ev.RUN_COMPLETED, {"output": output, "usage": usage}),
            update=RunUpdate(status=ev.COMPLETED, output=output, usage=usage),
        )
        self.engine.metrics.run_finished(self.wf.name, ev.COMPLETED)
        await self._notify_parent({"status": ev.COMPLETED, "output": output})
        return ev.COMPLETED

    async def _fail(self, error: dict[str, Any], kind: str) -> str:
        error = {**error, "kind": kind}
        usage = self.budget.usage.to_json()
        await self.append(
            NewEvent(ev.RUN_FAILED, {"error": error, "usage": usage}),
            update=RunUpdate(status=ev.FAILED, error=error, usage=usage),
        )
        self.engine.metrics.run_finished(self.wf.name, ev.FAILED)
        await self._notify_parent({"status": ev.FAILED, "error": error})
        return ev.FAILED

    async def _finish_cancel(self, reason: str) -> str:
        usage = self.budget.usage.to_json()
        await self.append(
            NewEvent(ev.RUN_CANCELLED, {"reason": reason}),
            update=RunUpdate(status=ev.CANCELLED, error={"type": "cancelled", "message": reason}, usage=usage),
        )
        self.engine.metrics.run_finished(self.wf.name, ev.CANCELLED)
        for child in await self.store.list_runs(parent_id=self.run.id, limit=500):
            if child.status not in ev.TERMINAL:
                await self.engine.cancel(child.id, f"parent {self.run.id} cancelled")
        await self._notify_parent({"status": ev.CANCELLED, "error": {"message": reason}})
        return ev.CANCELLED

    async def _notify_parent(self, payload: dict[str, Any]) -> None:
        if self.run.parent_id:
            await self.store.complete_child(self.run.parent_id, self.run.id, payload)
