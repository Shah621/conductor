"""Exception hierarchy.

Control-flow signals used by the durable engine (`Suspend`, `LeaseLostError`) derive from `BaseException`
so that a broad `except Exception` in user node code cannot swallow them by accident.
"""

from __future__ import annotations

from typing import Any


class ConductorError(Exception):
    """Base class for all conductor errors."""


class GraphError(ConductorError):
    """The graph definition is invalid (unknown node, missing entry point, ...)."""


class InvalidUpdateError(ConductorError):
    """A node produced a state update that cannot be applied (unknown key, conflicting writes)."""


class NonDeterminismError(ConductorError):
    """Replay diverged from the recorded history: node code changed or is not deterministic."""


class WorkflowNotFoundError(ConductorError):
    pass


class RunNotFoundError(ConductorError):
    pass


class RunStateError(ConductorError):
    """The requested operation is not valid for the run's current status."""


class BudgetExceededError(ConductorError):
    """A hard budget limit was reached. Never retried."""

    def __init__(self, message: str, *, limit: str, spent: float, maximum: float) -> None:
        super().__init__(message)
        self.limit = limit
        self.spent = spent
        self.maximum = maximum


class ActivityError(ConductorError):
    """An activity failed permanently (after its retries). Replays as the same error."""

    def __init__(self, message: str, *, activity: str, error_type: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.activity = activity
        self.error_type = error_type
        self.retryable = retryable


class NonRetryableError(ConductorError):
    """Raise from an activity or node to stop retries immediately."""


class ToolInputError(ConductorError):
    """Tool input failed schema validation."""


class LeaseLostError(BaseException):
    """Another worker took over the run (lease expired or fenced). Abandon the activation silently."""


class Suspend(BaseException):
    """Raised inside a task to park it durably (interrupt, timer or signal wait)."""

    def __init__(
        self,
        *,
        reason: str,
        interrupt_id: str | None = None,
        value: Any = None,
        wake_at: float | None = None,
        signal: str | None = None,
    ) -> None:
        super().__init__(reason)
        self.reason = reason
        self.interrupt_id = interrupt_id
        self.value = value
        self.wake_at = wake_at
        self.signal = signal


class StoreConflictError(ConductorError):
    """Optimistic-concurrency or uniqueness conflict in the event store."""
