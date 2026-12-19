"""`NodeContext`: the durable API available to node code.

Rule of durable execution: anything non-deterministic or side-effecting (LLM calls, tools, HTTP, the
clock, randomness) goes through the context. The first execution records each result in the event log;
re-executions after a crash, retry or resume *replay* the recorded results in order instead of doing the
work again. Node code between those calls must be deterministic.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import inspect
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from conductor import ids
from conductor.durable import events as ev
from conductor.durable.events import NewEvent
from conductor.durable.history import TaskHistory
from conductor.errors import (
    ActivityError,
    BudgetExceededError,
    LeaseLostError,
    NonDeterminismError,
    NonRetryableError,
    Suspend,
)
from conductor.graph.builder import RetryPolicy
from conductor.graph.types import TaskSpec
from conductor.llm.types import LLMRequest, LLMResponse
from conductor.serde import to_jsonable

if TYPE_CHECKING:
    from conductor.durable.engine import Activation
    from conductor.runtime import Services

log = logging.getLogger("conductor.node")

DEFAULT_ACTIVITY_RETRY = RetryPolicy(max_attempts=3, initial_interval=1.0, backoff=2.0, max_interval=20.0)


class NodeContext:
    def __init__(self, activation: Activation, spec: TaskSpec, th: TaskHistory, attempt: int, prefix: str = "") -> None:
        self._act = activation
        self.spec = spec
        self._th = th
        self.attempt = attempt
        self._prefix = prefix
        self._seq = 0
        self._last_seq = ""
        self._interrupts = 0
        self._replayed = [0]
        seed = int(ids.deterministic_id(activation.run.id, spec.id, attempt, prefix)[:12], 16)
        self._rng = random.Random(seed)

    def scope(self, name: str) -> NodeContext:
        """A child context with its own call counter, for concurrent branches inside one node.

        Durable calls are keyed by their position in the task's call sequence. Branches that run
        concurrently (parallel tool calls, sub-agents) would interleave nondeterministically, so each gets a
        stable named scope (e.g. its tool_use id) and numbers its calls independently.
        """
        child = NodeContext(self._act, self.spec, self._th, self.attempt, prefix=f"{self._prefix}{name}/")
        child._replayed = self._replayed
        return child

    @property
    def replayed(self) -> int:
        """Durable calls answered from the log instead of executed (across all scopes)."""
        return self._replayed[0]

    # ------------------------------------------------------------------ identity
    @property
    def run_id(self) -> str:
        return self._act.run.id

    @property
    def workflow(self) -> str:
        return self._act.run.workflow

    @property
    def task_id(self) -> str:
        return self.spec.id

    @property
    def node(self) -> str:
        return self.spec.node

    @property
    def step(self) -> int:
        return self._act.step

    @property
    def run_input(self) -> Any:
        return self._act.run.input

    @property
    def labels(self) -> dict[str, Any]:
        return self._act.run.labels

    @property
    def services(self) -> Services:
        return self._act.engine.services

    @property
    def budget(self) -> Any:
        return self._act.budget

    @property
    def log(self) -> logging.LoggerAdapter[logging.Logger]:
        return logging.LoggerAdapter(log, {"run_id": self.run_id, "task_id": self.task_id})

    def _next_seq(self) -> str:
        self._seq += 1
        self._last_seq = f"{self._prefix}{self._seq}"
        return self._last_seq

    def idempotency_key(self, seq: str | None = None) -> str:
        """Stable across retries and replays of the same call: pass it to external APIs to dedupe."""
        return f"{self.run_id}:{self.task_id}:{self.attempt}:{seq if seq is not None else self._last_seq}"

    # ------------------------------------------------------------------ deterministic helpers
    def uuid(self) -> str:
        """A fresh id that is identical on replay."""
        return ids.deterministic_id(self.run_id, self.task_id, self.attempt, "uuid", self._rng.random())

    def random(self) -> random.Random:
        """A per-task RNG seeded from the run and task ids: same sequence on every replay."""
        return self._rng

    async def now(self) -> dt.datetime:
        """Wall-clock time, recorded: replays see the original value."""
        value = await self.activity("now", _now_iso, kind="now", retry=None, record_schedule=False)
        return dt.datetime.fromisoformat(value)

    async def emit(self, kind: str, data: Any = None) -> None:
        """Record a custom progress event (shown in the UI and event stream), exactly once."""
        await self.activity(
            f"emit:{kind}", _identity, to_jsonable(data), kind="emit", retry=None, record_schedule=False
        )

    # ------------------------------------------------------------------ activities
    async def activity(
        self,
        name: str,
        fn: Callable[..., Awaitable[Any] | Any],
        *args: Any,
        kind: str = "activity",
        retry: RetryPolicy | None = DEFAULT_ACTIVITY_RETRY,
        timeout: float | None = None,
        at_most_once: bool = False,
        record_schedule: bool = True,
        usage: Callable[[Any], dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run `fn(*args, **kwargs)` at most once per recorded completion and return its (JSON) result.

        * Completed before: the recorded result is returned without calling `fn`.
        * Started but never completed (the worker died mid-call): `fn` runs again with the *same*
          `ctx.idempotency_key()`, i.e. at-least-once. Pass `at_most_once=True` for side effects that
          cannot be deduplicated downstream; the run then asks a human what happened instead.
        """
        seq = self._next_seq()
        key = (self.attempt, seq)
        rec = self._th.activities.get(key)
        if rec is not None:
            if rec.name != name:
                raise NonDeterminismError(
                    f"task {self.task_id} call #{seq} was {rec.name!r} in the recorded history but {name!r} now; "
                    "node code must make the same durable calls in the same order on replay"
                )
            if rec.status == "completed":
                self._replayed[0] += 1
                return rec.result
            if rec.status == "failed":
                err = rec.error or {}
                raise ActivityError(
                    err.get("message", "activity failed"),
                    activity=name,
                    error_type=err.get("type", "Error"),
                    retryable=False,
                )
            if at_most_once:
                return await self._resolve_indeterminate(name, seq, args, kwargs)
        elif record_schedule:
            await self._act.append(
                NewEvent(
                    ev.ACTIVITY_SCHEDULED,
                    {
                        "task_id": self.task_id,
                        "attempt": self.attempt,
                        "seq": seq,
                        "name": name,
                        "kind": kind,
                        "idempotency_key": self.idempotency_key(seq),
                    },
                )
            )

        tries = 0
        started = time.perf_counter()
        while True:
            self._act.raise_if_cancelled()
            try:
                result = fn(*args, **kwargs)
                if inspect.isawaitable(result):
                    result = await (asyncio.wait_for(result, timeout) if timeout else result)
                value = to_jsonable(result)
                break
            except (Suspend, LeaseLostError, asyncio.CancelledError, BudgetExceededError, NonDeterminismError):
                raise
            except Exception as exc:
                if retry is not None and not isinstance(exc, NonRetryableError) and retry.should_retry(exc, tries):
                    delay = retry.delay(tries, self._rng.random())
                    self.log.warning("activity %s failed (%s), retry %d in %.1fs", name, exc, tries + 1, delay)
                    tries += 1
                    await asyncio.sleep(delay)
                    continue
                error = {"type": type(exc).__name__, "message": str(exc)[:4000]}
                await self._act.append(
                    NewEvent(
                        ev.ACTIVITY_FAILED,
                        {
                            "task_id": self.task_id,
                            "attempt": self.attempt,
                            "seq": seq,
                            "name": name,
                            "kind": kind,
                            "error": error,
                            "tries": tries + 1,
                        },
                    )
                )
                raise ActivityError(str(exc), activity=name, error_type=type(exc).__name__, retryable=False) from exc
        used = usage(value) if usage else {}
        self._act.budget.record(used)
        await self._act.append(
            NewEvent(
                ev.ACTIVITY_COMPLETED,
                {
                    "task_id": self.task_id,
                    "attempt": self.attempt,
                    "seq": seq,
                    "name": name,
                    "kind": kind,
                    "result": value,
                    "usage": used,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 2),
                    "tries": tries + 1,
                },
            )
        )
        self._act.engine.metrics.activity(kind, time.perf_counter() - started)
        return value

    async def _resolve_indeterminate(self, name: str, seq: str, args: Any, kwargs: Any) -> Any:
        """An at-most-once activity was in flight when its worker died. Ask a human what happened."""
        answer = await self.interrupt(
            {
                "type": "indeterminate_activity",
                "activity": name,
                "args": to_jsonable(list(args)),
                "kwargs": to_jsonable(kwargs),
                "question": "The worker stopped while this side effect was running. Resume with "
                '{"action": "retry"} to run it again or {"action": "skip", "result": ...} if it already happened.',
            },
            kind="indeterminate_activity",
        )
        action = (answer or {}).get("action", "retry") if isinstance(answer, dict) else "retry"
        result = answer.get("result") if isinstance(answer, dict) else None
        await self._act.append(
            NewEvent(
                ev.ACTIVITY_COMPLETED if action == "skip" else ev.ACTIVITY_FAILED,
                {
                    "task_id": self.task_id,
                    "attempt": self.attempt,
                    "seq": seq,
                    "name": name,
                    "kind": "activity",
                    "result": result,
                    "usage": {},
                    "error": None if action == "skip" else {"type": "Indeterminate", "message": "retry requested"},
                    "resolved_by": "human",
                },
            )
        )
        if action == "skip":
            return result
        raise ActivityError(
            "indeterminate activity: retry requested", activity=name, error_type="Indeterminate", retryable=True
        )

    # ------------------------------------------------------------------ LLM
    async def llm(self, request: LLMRequest, *, name: str | None = None) -> LLMResponse:
        """One model call as a durable activity: budget-checked, cost-accounted, replayed after crashes."""
        label = name or f"llm:{request.metadata.get('agent', request.model)}"
        data = await self.activity(
            label,
            self._act.engine.call_llm,
            self._act,
            request,
            kind="llm",
            retry=None,  # the SDK retries transient errors itself; the engine adds overload retries
            usage=lambda v: LLMResponse.model_validate(v).usage_event(),
        )
        return LLMResponse.model_validate(data)

    # ------------------------------------------------------------------ human-in-the-loop & waiting
    async def interrupt(self, value: Any, *, kind: str = "input", key: str | None = None) -> Any:
        """Pause the run until a human (or system) answers; returns the answer.

        The run's state is durable while it waits, for minutes or months; no process stays blocked. When the
        answer arrives the task re-executes from its start, its earlier activities replay from the log, and
        this call returns the answer.
        """
        self._interrupts += 1
        iid = ids.deterministic_id(self.run_id, self.task_id, key or f"{self.attempt}:{self._prefix}{self._interrupts}")
        sigs = self._act.history.signals.get(ev.interrupt_signal(iid))
        if sigs:
            return sigs[0]["payload"]
        if iid not in self._th.interrupts:
            data = {
                "task_id": self.task_id,
                "attempt": self.attempt,
                "interrupt_id": iid,
                "kind": kind,
                "node": self.node,
                "value": to_jsonable(value),
            }
            await self._act.append(NewEvent(ev.TASK_INTERRUPTED, data))
            self._th.interrupts[iid] = data
        raise Suspend(reason="interrupt", interrupt_id=iid, value=value)

    async def sleep(self, seconds: float) -> None:
        """Durable timer: the run sleeps in the database, not in memory. Survives restarts."""
        seq = self._next_seq()
        key = (self.attempt, seq)
        timer = self._th.timers.get(key)
        if timer is None:
            wake_at = time.time() + max(0.0, seconds)
            data = {"task_id": self.task_id, "attempt": self.attempt, "seq": seq, "wake_at": wake_at}
            await self._act.append(NewEvent(ev.TIMER_STARTED, data))
            self._th.timers[key] = data
        else:
            wake_at = float(timer["wake_at"])
        if time.time() >= wake_at:
            return
        raise Suspend(reason="timer", wake_at=wake_at)

    async def wait_for_signal(self, name: str, *, timeout: float | None = None) -> Any:
        """Wait for an external signal (`POST /v1/runs/{id}/signals/{name}`). Returns its payload, or None on
        timeout. Each call consumes one signal, in arrival order."""
        deadline: float | None = None
        if timeout is not None:
            seq_t = self._next_seq()
            timer = self._th.timers.get((self.attempt, seq_t))
            if timer is None:
                deadline = time.time() + timeout
                data = {"task_id": self.task_id, "attempt": self.attempt, "seq": seq_t, "wake_at": deadline}
                await self._act.append(NewEvent(ev.TIMER_STARTED, data))
                self._th.timers[(self.attempt, seq_t)] = data
            else:
                deadline = float(timer["wake_at"])
        seq = self._next_seq()
        rec = self._th.activities.get((self.attempt, seq))
        if rec is not None and rec.status == "completed":
            self._replayed[0] += 1
            return rec.result
        hist = self._act.history
        available = hist.signals.get(name, [])
        consumed = hist.consumed_signals.get(name, 0)
        if len(available) > consumed:
            payload = available[consumed]["payload"]
            hist.consumed_signals[name] = consumed + 1
            await self._record_signal(seq, name, payload, timed_out=False)
            return payload
        if deadline is not None and time.time() >= deadline:
            await self._record_signal(seq, name, None, timed_out=True)
            return None
        raise Suspend(reason="signal", signal=name, wake_at=deadline)

    async def _record_signal(self, seq: str, name: str, payload: Any, *, timed_out: bool) -> None:
        data = {
            "task_id": self.task_id,
            "attempt": self.attempt,
            "seq": seq,
            "name": name,
            "kind": "signal" if not timed_out else "signal_timeout",
            "result": payload,
            "usage": {},
        }
        await self._act.append(NewEvent(ev.ACTIVITY_COMPLETED, data))

    # ------------------------------------------------------------------ child workflows
    async def start_child(
        self, workflow: str, run_input: dict[str, Any], *, budget: dict[str, Any] | None = None
    ) -> str:
        """Start a child run (idempotent) and return its id."""
        return str(
            await self.activity(
                f"child:{workflow}",
                self._act.engine.start_child,
                self._act,
                workflow,
                run_input,
                f"child:{self.run_id}:{self.task_id}:{self.attempt}:{self._prefix}{self._seq + 1}",
                budget,
                kind="child",
                retry=None,
            )
        )

    async def call_child(
        self, workflow: str, run_input: dict[str, Any], *, budget: dict[str, Any] | None = None
    ) -> Any:
        """Run a child workflow to completion and return its output (the parent waits durably)."""
        child_id = await self.start_child(workflow, run_input, budget=budget)
        result = await self.wait_for_signal(ev.child_signal(child_id))
        if not isinstance(result, dict) or result.get("status") != ev.COMPLETED:
            status = result.get("status") if isinstance(result, dict) else "unknown"
            raise ActivityError(
                f"child run {child_id} ({workflow}) ended {status}: {(result or {}).get('error')}",
                activity=f"child:{workflow}",
                error_type="ChildRunFailed",
            )
        return result.get("output")


def _now_iso() -> str:
    return dt.datetime.now(dt.UTC).isoformat()


def _identity(value: Any) -> Any:
    return value
