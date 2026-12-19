"""Fold a run's event log into the view the engine needs to resume it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from conductor.durable import events as ev
from conductor.durable.events import StoredEvent
from conductor.graph.types import TaskSpec


@dataclass
class ActivityRecord:
    seq: str
    name: str
    kind: str
    status: str  # scheduled | completed | failed
    result: Any = None
    error: dict[str, Any] | None = None
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskHistory:
    spec: TaskSpec
    completed: dict[str, Any] | None = None  # TASK_COMPLETED data
    failures: list[dict[str, Any]] = field(default_factory=list)  # TASK_FAILED data, in order
    activities: dict[tuple[int, str], ActivityRecord] = field(default_factory=dict)
    interrupts: dict[str, dict[str, Any]] = field(default_factory=dict)  # interrupt_id -> data
    timers: dict[tuple[int, str], dict[str, Any]] = field(default_factory=dict)

    @property
    def attempt(self) -> int:
        """Current attempt number: failed attempts that were retried move it forward."""
        return sum(1 for f in self.failures if f.get("will_retry"))

    @property
    def permanently_failed(self) -> bool:
        return any(not f.get("will_retry") for f in self.failures)


@dataclass
class Usage:
    cost_usd: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0

    def add(self, data: dict[str, Any]) -> None:
        self.cost_usd += float(data.get("cost_usd", 0.0))
        self.input_tokens += int(data.get("input_tokens", 0))
        self.output_tokens += int(data.get("output_tokens", 0))
        self.cache_read_tokens += int(data.get("cache_read_tokens", 0))
        self.cache_write_tokens += int(data.get("cache_write_tokens", 0))
        self.llm_calls += int(data.get("llm_calls", 0))
        self.tool_calls += int(data.get("tool_calls", 0))

    def to_json(self) -> dict[str, Any]:
        return {
            "cost_usd": round(self.cost_usd, 6),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
        }


@dataclass
class History:
    run_id: str
    created: dict[str, Any]
    last_seq: int
    state: dict[str, Any] | None
    step: int
    barriers: dict[str, list[str]]
    pending_tasks: list[TaskSpec] | None  # next tasks known from the last checkpoint (None before step 0)
    step_started: bool
    tasks: dict[str, TaskHistory]
    signals: dict[str, list[dict[str, Any]]]
    consumed_signals: dict[str, int]
    usage: Usage
    cancel_requested: dict[str, Any] | None
    terminal: StoredEvent | None
    steps_completed: int
    first_ts: Any

    @classmethod
    def build(cls, run_id: str, events: list[StoredEvent]) -> History:
        if not events or events[0].type != ev.RUN_CREATED:
            raise ValueError(f"run {run_id} has no run.created event")
        created = events[0].data
        state: dict[str, Any] | None = None
        step = 0
        barriers: dict[str, list[str]] = {}
        pending: list[TaskSpec] | None = None
        tasks: dict[str, TaskHistory] = {}
        step_started = False
        signals: dict[str, list[dict[str, Any]]] = {}
        consumed: dict[str, int] = {}
        usage = Usage()
        cancel: dict[str, Any] | None = None
        terminal: StoredEvent | None = None
        steps_completed = 0

        for e in events:
            d = e.data
            t = e.type
            if t in (ev.STEP_COMPLETED, ev.STATE_UPDATED):
                if t == ev.STEP_COMPLETED:
                    steps_completed += 1
                    step = int(d["step"]) + 1
                    pending = [TaskSpec.from_json(x) for x in d.get("next_tasks", [])]
                    barriers = {k: list(v) for k, v in d.get("barriers", {}).items()}
                    tasks = {}
                    step_started = False
                else:
                    if "next_tasks" in d and d["next_tasks"] is not None:
                        pending = [TaskSpec.from_json(x) for x in d["next_tasks"]]
                        tasks = {}
                        step_started = False
                    if "step" in d and d["step"] is not None:
                        step = int(d["step"])
                state = d["state"]
            elif t == ev.STEP_STARTED:
                step_started = True
                step = int(d["step"])
                for raw in d["tasks"]:
                    spec = TaskSpec.from_json(raw)
                    tasks.setdefault(spec.id, TaskHistory(spec=spec))
            elif t in (ev.ACTIVITY_SCHEDULED, ev.ACTIVITY_COMPLETED, ev.ACTIVITY_FAILED):
                th = tasks.get(d["task_id"])
                key = (int(d["attempt"]), str(d["seq"]))
                if t == ev.ACTIVITY_COMPLETED:
                    usage.add(d.get("usage") or {})
                    if d.get("kind") == "signal":
                        consumed[d["name"]] = consumed.get(d["name"], 0) + 1
                if th is None:
                    continue
                status = {ev.ACTIVITY_SCHEDULED: "scheduled", ev.ACTIVITY_COMPLETED: "completed"}.get(t, "failed")
                th.activities[key] = ActivityRecord(
                    seq=key[1],
                    name=d["name"],
                    kind=d.get("kind", "activity"),
                    status=status,
                    result=d.get("result"),
                    error=d.get("error"),
                    data=d,
                )
            elif t == ev.TASK_COMPLETED:
                if d["task_id"] in tasks:
                    tasks[d["task_id"]].completed = d
            elif t == ev.TASK_FAILED:
                if d["task_id"] in tasks:
                    tasks[d["task_id"]].failures.append(d)
            elif t == ev.TASK_INTERRUPTED:
                if d["task_id"] in tasks:
                    tasks[d["task_id"]].interrupts[d["interrupt_id"]] = d
            elif t == ev.TIMER_STARTED:
                if d["task_id"] in tasks:
                    tasks[d["task_id"]].timers[(int(d["attempt"]), str(d["seq"]))] = d
            elif t == ev.SIGNAL_RECEIVED:
                signals.setdefault(d["name"], []).append({"payload": d.get("payload"), "seq": e.seq})
            elif t == ev.CANCEL_REQUESTED:
                cancel = d
            elif t in (ev.RUN_COMPLETED, ev.RUN_FAILED, ev.RUN_CANCELLED):
                terminal = e

        return cls(
            run_id=run_id,
            created=created,
            last_seq=events[-1].seq,
            state=state,
            step=step,
            barriers=barriers,
            pending_tasks=pending,
            step_started=step_started,
            tasks=tasks,
            signals=signals,
            consumed_signals=consumed,
            usage=usage,
            cancel_requested=cancel,
            terminal=terminal,
            steps_completed=steps_completed,
            first_ts=events[0].ts,
        )

    def pending_interrupts(self) -> list[dict[str, Any]]:
        """Interrupts of the current step whose resolving signal has not arrived yet."""
        out = []
        for th in self.tasks.values():
            if th.completed is not None:
                continue
            for iid, data in th.interrupts.items():
                if not self.signals.get(ev.interrupt_signal(iid)):
                    out.append(
                        {
                            "interrupt_id": iid,
                            "task_id": th.spec.id,
                            "node": th.spec.node,
                            "kind": data.get("kind", "input"),
                            "value": data.get("value"),
                        }
                    )
        return out
