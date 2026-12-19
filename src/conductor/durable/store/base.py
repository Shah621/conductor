"""Event store interface.

The store is both the event log and the work queue. Its guarantees, which the engine relies on:

* **Atomic appends.** Events and the run-row update they imply (status, output, wake time) commit in one
  transaction, with gap-free per-run sequence numbers.
* **Fencing.** A worker appends only while it holds the run's current lease epoch. A worker whose lease
  expired (a GC pause, a network partition) gets `LeaseLostError` instead of corrupting the log.
* **No lost wake-ups.** A worker can move a run to `waiting` only if nobody appended (a signal, a cancel)
  since it last read the log; otherwise the run becomes runnable again.
"""

from __future__ import annotations

import abc
import asyncio
import contextlib
import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from conductor.durable.events import NewEvent, StoredEvent


class _Unset:
    def __repr__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


@dataclass
class RunRecord:
    id: str
    workflow: str
    version: str
    tenant: str
    status: str
    priority: int
    input: Any
    output: Any
    error: Any
    parent_id: str | None
    idempotency_key: str | None
    labels: dict[str, Any]
    budget: dict[str, Any] | None
    usage: dict[str, Any]
    pending_interrupts: list[dict[str, Any]]
    wake_at: dt.datetime | None
    lease_owner: str | None
    lease_epoch: int
    lease_expires_at: dt.datetime | None
    crash_count: int
    last_seq: int
    cancel_requested: bool
    created_at: dt.datetime
    updated_at: dt.datetime
    completed_at: dt.datetime | None

    @property
    def workflow_key(self) -> str:
        return f"{self.workflow}@{self.version}"

    def to_json(self) -> dict[str, Any]:
        def ts(v: dt.datetime | None) -> str | None:
            return v.isoformat() if v else None

        return {
            "id": self.id,
            "workflow": self.workflow,
            "version": self.version,
            "tenant": self.tenant,
            "status": self.status,
            "priority": self.priority,
            "input": self.input,
            "output": self.output,
            "error": self.error,
            "parent_id": self.parent_id,
            "idempotency_key": self.idempotency_key,
            "labels": self.labels,
            "budget": self.budget,
            "usage": self.usage,
            "pending_interrupts": self.pending_interrupts,
            "wake_at": ts(self.wake_at),
            "lease_owner": self.lease_owner,
            "cancel_requested": self.cancel_requested,
            "last_seq": self.last_seq,
            "created_at": ts(self.created_at),
            "updated_at": ts(self.updated_at),
            "completed_at": ts(self.completed_at),
        }


@dataclass
class NewRun:
    id: str
    workflow: str
    version: str
    input: Any
    created_event: dict[str, Any]
    tenant: str = "default"
    priority: int = 0
    parent_id: str | None = None
    idempotency_key: str | None = None
    labels: dict[str, Any] = field(default_factory=dict)
    budget: dict[str, Any] | None = None
    extra_events: list[NewEvent] = field(default_factory=list)


@dataclass
class RunUpdate:
    status: Any = UNSET
    output: Any = UNSET
    error: Any = UNSET
    wake_at: Any = UNSET  # dt.datetime | None
    usage: Any = UNSET
    pending_interrupts: Any = UNSET


@dataclass(frozen=True)
class Lease:
    run_id: str
    owner: str
    epoch: int
    crash_count: int = 0


class Notifier:
    """In-process wake-ups. Cross-process delivery is backend-specific (LISTEN/NOTIFY, or polling)."""

    def __init__(self) -> None:
        self._runs: dict[str, set[asyncio.Event]] = {}
        self._work: set[asyncio.Event] = set()

    def run_event(self, run_id: str) -> asyncio.Event:
        e = asyncio.Event()
        self._runs.setdefault(run_id, set()).add(e)
        return e

    def drop_run_event(self, run_id: str, e: asyncio.Event) -> None:
        s = self._runs.get(run_id)
        if s is not None:
            s.discard(e)
            if not s:
                self._runs.pop(run_id, None)

    def work_event(self) -> asyncio.Event:
        e = asyncio.Event()
        self._work.add(e)
        return e

    def drop_work_event(self, e: asyncio.Event) -> None:
        self._work.discard(e)

    def publish_run(self, run_id: str) -> None:
        for e in self._runs.get(run_id, ()):
            e.set()

    def publish_work(self) -> None:
        for e in self._work:
            e.set()


class Store(abc.ABC):
    """Abstract event store + run queue."""

    poll_interval: float = 0.5

    def __init__(self) -> None:
        self.notifier = Notifier()

    # lifecycle ------------------------------------------------------------------
    async def open(self) -> None:  # noqa: B027 - optional hook
        """Connect (and start background listeners)."""

    async def close(self) -> None:  # noqa: B027 - optional hook
        """Release connections."""

    @abc.abstractmethod
    async def migrate(self) -> None: ...

    # runs -----------------------------------------------------------------------
    @abc.abstractmethod
    async def create_run(self, new: NewRun) -> tuple[RunRecord, bool]:
        """Insert a run with its `run.created` event. Idempotent on (tenant, idempotency_key)."""

    @abc.abstractmethod
    async def get_run(self, run_id: str, tenant: str | None = None) -> RunRecord | None: ...

    @abc.abstractmethod
    async def find_run(self, tenant: str, idempotency_key: str) -> RunRecord | None:
        """Look a run up by its idempotency key."""

    @abc.abstractmethod
    async def list_runs(
        self,
        *,
        tenant: str | None = None,
        status: str | None = None,
        workflow: str | None = None,
        parent_id: str | None = None,
        limit: int = 50,
        before: str | None = None,
    ) -> list[RunRecord]: ...

    @abc.abstractmethod
    async def load_events(self, run_id: str, after_seq: int = 0, limit: int | None = None) -> list[StoredEvent]: ...

    @abc.abstractmethod
    async def append(
        self,
        run_id: str,
        events: Sequence[NewEvent],
        *,
        lease: Lease | None = None,
        update: RunUpdate | None = None,
        observed_seq: int | None = None,
    ) -> int:
        """Append events (fenced by `lease` when given) and apply `update` atomically. Returns the last seq."""

    # queue ----------------------------------------------------------------------
    @abc.abstractmethod
    async def claim(
        self, owner: str, ttl: float, workflow_keys: Sequence[str] | None = None, run_id: str | None = None
    ) -> Lease | None:
        """Lease one runnable run: pending, waiting with an elapsed timer, or running with an expired lease."""

    @abc.abstractmethod
    async def heartbeat(self, lease: Lease, ttl: float) -> tuple[bool, bool]:
        """Extend the lease. Returns (still_owner, cancel_requested)."""

    @abc.abstractmethod
    async def release(self, lease: Lease) -> None:
        """Give a run back to the queue without changing its log (graceful shutdown)."""

    @abc.abstractmethod
    async def signal(self, run_id: str, name: str, payload: Any, tenant: str | None = None) -> int:
        """Deliver an external signal: append `signal.received` and make a waiting run runnable."""

    @abc.abstractmethod
    async def request_cancel(self, run_id: str, reason: str, tenant: str | None = None) -> RunRecord: ...

    @abc.abstractmethod
    async def complete_child(self, parent_id: str, child_id: str, payload: Any) -> None:
        """Deliver a finished child's result to its waiting parent (signal + make runnable)."""

    @abc.abstractmethod
    async def queue_stats(self) -> dict[str, int]: ...

    @abc.abstractmethod
    async def waiting_for_input(self, tenant: str | None = None, limit: int = 100) -> list[RunRecord]: ...

    # waiting --------------------------------------------------------------------
    async def wait_for_run_change(self, run_id: str, after_seq: int, timeout: float) -> bool:
        """Block until the run's log grows past `after_seq` (or `timeout`). Returns True on change."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        event = self.notifier.run_event(run_id)
        try:
            while True:
                run = await self.get_run(run_id)
                if run is None or run.last_seq > after_seq:
                    return True
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return False
                event.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(event.wait(), timeout=min(remaining, self.poll_interval))
        finally:
            self.notifier.drop_run_event(run_id, event)

    async def wait_for_work(self, timeout: float) -> None:
        event = self.notifier.work_event()
        try:
            await asyncio.wait_for(event.wait(), timeout=timeout)
        except TimeoutError:
            pass
        finally:
            self.notifier.drop_work_event(event)


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC)


def open_store(url: str) -> Store:
    """`sqlite:///path.db`, `sqlite://:memory:` or `postgresql://user:pass@host/db`."""
    if url.startswith(("postgresql://", "postgres://", "postgresql+psycopg://")):
        from conductor.durable.store.postgres import PostgresStore

        return PostgresStore(url.replace("postgresql+psycopg://", "postgresql://"))
    if url.startswith("sqlite://"):
        from conductor.durable.store.sqlite import SQLiteStore

        # sqlite:///relative.db -> relative.db ; sqlite:////abs/x.db -> /abs/x.db ; sqlite://:memory:
        path = url.removeprefix("sqlite://")
        if path.startswith("/"):
            path = path[1:]
        return SQLiteStore(path or ":memory:")
    if url in ("memory", "memory://", ":memory:"):
        from conductor.durable.store.sqlite import SQLiteStore

        return SQLiteStore(":memory:")
    raise ValueError(f"unsupported database url: {url!r}")
