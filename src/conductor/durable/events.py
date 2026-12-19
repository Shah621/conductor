"""Event types of the append-only run log.

Every state change of a run is an event; nothing else is persisted. Rebuilding a run is a fold over its
events (see `History`), which is what makes runs resumable, replayable, auditable and forkable.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any, Final

RUN_CREATED: Final = "run.created"
RUN_FORKED: Final = "run.forked"
STEP_STARTED: Final = "step.started"
TASK_STARTED: Final = "task.started"
ACTIVITY_SCHEDULED: Final = "activity.scheduled"
ACTIVITY_COMPLETED: Final = "activity.completed"
ACTIVITY_FAILED: Final = "activity.failed"
TASK_COMPLETED: Final = "task.completed"
TASK_FAILED: Final = "task.failed"
TASK_INTERRUPTED: Final = "task.interrupted"
TIMER_STARTED: Final = "timer.started"
SIGNAL_RECEIVED: Final = "signal.received"
CUSTOM: Final = "custom"
STEP_COMPLETED: Final = "step.completed"
STATE_UPDATED: Final = "state.updated"
RUN_WAITING: Final = "run.waiting"
RUN_RESUMED: Final = "run.resumed"
RUN_COMPLETED: Final = "run.completed"
RUN_FAILED: Final = "run.failed"
CANCEL_REQUESTED: Final = "cancel.requested"
RUN_CANCELLED: Final = "run.cancelled"

#: Event types that external callers (API, other runs) may append without holding the run's lease.
EXTERNAL_TYPES: Final = frozenset({SIGNAL_RECEIVED, CANCEL_REQUESTED, RUN_CANCELLED, STATE_UPDATED})

PENDING: Final = "pending"
RUNNING: Final = "running"
WAITING: Final = "waiting"
COMPLETED: Final = "completed"
FAILED: Final = "failed"
CANCELLED: Final = "cancelled"
TERMINAL: Final = frozenset({COMPLETED, FAILED, CANCELLED})
STATUSES: Final = (PENDING, RUNNING, WAITING, COMPLETED, FAILED, CANCELLED)


@dataclass
class NewEvent:
    type: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class StoredEvent:
    run_id: str
    seq: int
    type: str
    data: dict[str, Any]
    ts: dt.datetime

    def to_json(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "seq": self.seq, "type": self.type, "data": self.data, "ts": self.ts.isoformat()}


def interrupt_signal(interrupt_id: str) -> str:
    """Name of the signal that resolves a given interrupt."""
    return f"interrupt:{interrupt_id}"


def child_signal(child_run_id: str) -> str:
    return f"child:{child_run_id}"
