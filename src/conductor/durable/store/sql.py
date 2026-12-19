"""Shared SQL implementation of the store for SQLite and PostgreSQL.

Queries are written once with `?` placeholders and `{now}` / `{now_plus}` / `{lock}` template slots that each
dialect fills in. PostgreSQL uses the database clock (`now()`) for leases, so worker clock skew can't
break mutual exclusion.
"""

from __future__ import annotations

import abc
import datetime as dt
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager
from typing import Any

from conductor.durable import events as ev
from conductor.durable.events import NewEvent, StoredEvent
from conductor.durable.store.base import UNSET, Lease, NewRun, RunRecord, RunUpdate, Store
from conductor.errors import LeaseLostError, RunNotFoundError, RunStateError


class Conn(abc.ABC):
    @abc.abstractmethod
    async def one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None: ...

    @abc.abstractmethod
    async def all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]: ...

    @abc.abstractmethod
    async def run(self, sql: str, params: Sequence[Any] = ()) -> int: ...

    @abc.abstractmethod
    async def many(self, sql: str, rows: Sequence[Sequence[Any]]) -> None: ...

    async def notify(self, channel: str, payload: str) -> None:  # noqa: B027 - optional hook
        """Cross-process notification inside the transaction (PostgreSQL only)."""


class SQLStore(Store):
    now_sql: str = "?"
    now_plus_sql: str = "?"
    lock_sql: str = ""

    # dialect hooks ----------------------------------------------------------------------------
    @abc.abstractmethod
    def tx(self) -> AbstractAsyncContextManager[Conn]: ...

    @abc.abstractmethod
    def jsonp(self, value: Any) -> Any:
        """Adapt a Python value for a JSON column."""

    @abc.abstractmethod
    def jsonr(self, value: Any) -> Any:
        """Read a JSON column."""

    @abc.abstractmethod
    def tsr(self, value: Any) -> dt.datetime | None: ...

    @abc.abstractmethod
    def tsp(self, value: dt.datetime | None) -> Any: ...

    @abc.abstractmethod
    def secs(self, seconds: float) -> Any:
        """Parameter for `{now_plus}`."""

    @abc.abstractmethod
    def is_unique_violation(self, exc: BaseException) -> bool: ...

    def q(self, sql: str) -> str:
        return sql.format(now=self.now_sql, now_plus=self.now_plus_sql, lock=self.lock_sql)

    def now_params(self, n: int) -> list[Any]:
        """Parameters consumed by `{now}` slots (none when the dialect uses a SQL function)."""
        return []

    # mapping ----------------------------------------------------------------------------------
    def to_run(self, r: dict[str, Any]) -> RunRecord:
        return RunRecord(
            id=r["id"],
            workflow=r["workflow"],
            version=r["version"],
            tenant=r["tenant"],
            status=r["status"],
            priority=int(r["priority"]),
            input=self.jsonr(r["input"]),
            output=self.jsonr(r["output"]),
            error=self.jsonr(r["error"]),
            parent_id=r["parent_id"],
            idempotency_key=r["idempotency_key"],
            labels=self.jsonr(r["labels"]) or {},
            budget=self.jsonr(r["budget"]),
            usage=self.jsonr(r["usage"]) or {},
            pending_interrupts=self.jsonr(r["pending_interrupts"]) or [],
            wake_at=self.tsr(r["wake_at"]),
            lease_owner=r["lease_owner"],
            lease_epoch=int(r["lease_epoch"]),
            lease_expires_at=self.tsr(r["lease_expires_at"]),
            crash_count=int(r["crash_count"]),
            last_seq=int(r["last_seq"]),
            cancel_requested=bool(r["cancel_requested"]),
            created_at=self.tsr(r["created_at"]) or dt.datetime.now(dt.UTC),
            updated_at=self.tsr(r["updated_at"]) or dt.datetime.now(dt.UTC),
            completed_at=self.tsr(r["completed_at"]),
        )

    # helpers ----------------------------------------------------------------------------------
    async def _insert_events(self, c: Conn, run_id: str, first_seq: int, events: Sequence[NewEvent]) -> int:
        rows = []
        seq = first_seq - 1
        for i, e in enumerate(events):
            seq = first_seq + i
            rows.append([run_id, seq, e.type, self.jsonp(e.data)])
        if rows:
            await c.many(
                self.q("INSERT INTO conductor_events (run_id, seq, type, data, ts) VALUES (?, ?, ?, ?, {now})"),
                [r + self.now_params(1) for r in rows],
            )
        return seq

    async def _row(self, c: Conn, run_id: str, *, lock: bool = True) -> dict[str, Any]:
        row = await c.one(self.q("SELECT * FROM conductor_runs WHERE id = ?" + (" {lock}" if lock else "")), [run_id])
        if row is None:
            raise RunNotFoundError(run_id)
        return row

    # runs -------------------------------------------------------------------------------------
    async def create_run(self, new: NewRun) -> tuple[RunRecord, bool]:
        try:
            return await self._create_run(new)
        except Exception as exc:
            if new.idempotency_key and self.is_unique_violation(exc):
                existing = await self.find_run(new.tenant, new.idempotency_key)
                if existing is not None:
                    return existing, False
            raise

    async def find_run(self, tenant: str, key: str) -> RunRecord | None:
        async with self.tx() as c:
            row = await c.one("SELECT * FROM conductor_runs WHERE tenant = ? AND idempotency_key = ?", [tenant, key])
        return self.to_run(row) if row else None

    async def _create_run(self, new: NewRun) -> tuple[RunRecord, bool]:
        async with self.tx() as c:
            if new.idempotency_key:
                row = await c.one(
                    "SELECT * FROM conductor_runs WHERE tenant = ? AND idempotency_key = ?",
                    [new.tenant, new.idempotency_key],
                )
                if row is not None:
                    return self.to_run(row), False
            events = [NewEvent(ev.RUN_CREATED, new.created_event), *new.extra_events]
            await c.run(
                self.q(
                    "INSERT INTO conductor_runs (id, workflow, version, workflow_key, tenant, status, priority, input,"
                    " parent_id, idempotency_key, labels, budget, usage, pending_interrupts, last_seq, created_at,"
                    " updated_at) VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?, {now}, {now})"
                ),
                [
                    new.id,
                    new.workflow,
                    new.version,
                    f"{new.workflow}@{new.version}",
                    new.tenant,
                    new.priority,
                    self.jsonp(new.input),
                    new.parent_id,
                    new.idempotency_key,
                    self.jsonp(new.labels),
                    self.jsonp(new.budget),
                    self.jsonp({}),
                    self.jsonp([]),
                    len(events),
                    *self.now_params(2),
                ],
            )
            await self._insert_events(c, new.id, 1, events)
            await c.notify("conductor_runs", new.id)
            await c.notify("conductor_work", new.id)
            row = await self._row(c, new.id, lock=False)
        self.notifier.publish_run(new.id)
        self.notifier.publish_work()
        return self.to_run(row), True

    async def get_run(self, run_id: str, tenant: str | None = None) -> RunRecord | None:
        async with self.tx() as c:
            row = await c.one("SELECT * FROM conductor_runs WHERE id = ?", [run_id])
        if row is None or (tenant is not None and row["tenant"] != tenant):
            return None
        return self.to_run(row)

    async def list_runs(
        self,
        *,
        tenant: str | None = None,
        status: str | None = None,
        workflow: str | None = None,
        parent_id: str | None = None,
        limit: int = 50,
        before: str | None = None,
    ) -> list[RunRecord]:
        where: list[str] = []
        params: list[Any] = []
        for col, val in (("tenant", tenant), ("status", status), ("workflow", workflow), ("parent_id", parent_id)):
            if val is not None:
                where.append(f"{col} = ?")
                params.append(val)
        if before:
            where.append("id < ?")
            params.append(before)
        sql = "SELECT * FROM conductor_runs"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(limit, 500)))
        async with self.tx() as c:
            rows = await c.all(sql, params)
        return [self.to_run(r) for r in rows]

    async def load_events(self, run_id: str, after_seq: int = 0, limit: int | None = None) -> list[StoredEvent]:
        sql = "SELECT seq, type, data, ts FROM conductor_events WHERE run_id = ? AND seq > ? ORDER BY seq"
        params: list[Any] = [run_id, after_seq]
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        async with self.tx() as c:
            rows = await c.all(sql, params)
        return [
            StoredEvent(
                run_id=run_id,
                seq=int(r["seq"]),
                type=r["type"],
                data=self.jsonr(r["data"]),
                ts=self.tsr(r["ts"]) or dt.datetime.now(dt.UTC),
            )
            for r in rows
        ]

    async def append(
        self,
        run_id: str,
        events: Sequence[NewEvent],
        *,
        lease: Lease | None = None,
        update: RunUpdate | None = None,
        observed_seq: int | None = None,
    ) -> int:
        wake_work = False
        async with self.tx() as c:
            row = await self._row(c, run_id)
            if lease is not None:
                if (
                    row["lease_owner"] != lease.owner
                    or int(row["lease_epoch"]) != lease.epoch
                    or row["status"] != ev.RUNNING
                ):
                    raise LeaseLostError(run_id)
            else:
                bad = [e.type for e in events if e.type not in ev.EXTERNAL_TYPES]
                if bad:
                    raise RunStateError(f"events {bad} can only be appended by the worker holding the lease")
            last = int(row["last_seq"])
            seq = await self._insert_events(c, run_id, last + 1, events) if events else last
            sets = ["last_seq = ?", "updated_at = {now}"]
            params: list[Any] = [seq, *self.now_params(1)]
            u = update or RunUpdate()
            status = u.status
            wake_at = u.wake_at
            if status == ev.WAITING and observed_seq is not None and last > observed_seq:
                # A signal or cancel that arrived after the worker last read the log must not be slept
                # through: the run stays runnable and the next activation sees it.
                types = sorted(ev.EXTERNAL_TYPES)
                foreign = await c.one(
                    "SELECT seq FROM conductor_events WHERE run_id = ? AND seq > ? AND type IN ("
                    + ", ".join("?" for _ in types)
                    + ") LIMIT 1",
                    [run_id, observed_seq, *types],
                )
                if foreign is not None:
                    status, wake_at = ev.PENDING, None
            if status is not UNSET:
                sets.append("status = ?")
                params.append(status)
                if status != ev.RUNNING:
                    sets += ["lease_owner = NULL", "lease_expires_at = NULL"]
                if status in ev.TERMINAL:
                    sets.append("completed_at = {now}")
                    params += self.now_params(1)
                    sets.append("pending_interrupts = ?")
                    params.append(self.jsonp([]))
                if status == ev.PENDING or (status == ev.WAITING and wake_at not in (UNSET, None)):
                    wake_work = True
            for col, val in (("output", u.output), ("error", u.error), ("usage", u.usage)):
                if val is not UNSET:
                    sets.append(f"{col} = ?")
                    params.append(self.jsonp(val))
            if u.pending_interrupts is not UNSET and status not in ev.TERMINAL:
                sets.append("pending_interrupts = ?")
                params.append(self.jsonp(u.pending_interrupts if status != ev.PENDING else []))
            if wake_at is not UNSET:
                sets.append("wake_at = ?")
                params.append(self.tsp(wake_at))
            params.append(run_id)
            await c.run(self.q(f"UPDATE conductor_runs SET {', '.join(sets)} WHERE id = ?"), params)
            await c.notify("conductor_runs", run_id)
            if wake_work:
                await c.notify("conductor_work", run_id)
        self.notifier.publish_run(run_id)
        if wake_work:
            self.notifier.publish_work()
        return seq

    # queue ------------------------------------------------------------------------------------
    async def claim(
        self, owner: str, ttl: float, workflow_keys: Sequence[str] | None = None, run_id: str | None = None
    ) -> Lease | None:
        where = (
            "(status = 'pending' OR (status = 'running' AND lease_expires_at < {now})"
            " OR (status = 'waiting' AND wake_at IS NOT NULL AND wake_at <= {now}))"
        )
        params: list[Any] = self.now_params(2)
        if workflow_keys is not None:
            if not workflow_keys:
                return None
            where += " AND workflow_key IN (" + ", ".join("?" for _ in workflow_keys) + ")"
            params += list(workflow_keys)
        if run_id is not None:
            where += " AND id = ?"
            params.append(run_id)
        sql = f"SELECT id, status, lease_epoch, crash_count FROM conductor_runs WHERE {where}"
        sql += " ORDER BY priority DESC, created_at, id LIMIT 1 {lock}"
        async with self.tx() as c:
            row = await c.one(self.q(sql), params)
            if row is None:
                return None
            crashed = 1 if row["status"] == ev.RUNNING else 0
            epoch = int(row["lease_epoch"]) + 1
            await c.run(
                self.q(
                    "UPDATE conductor_runs SET status = 'running', lease_owner = ?, lease_epoch = ?,"
                    " lease_expires_at = {now_plus}, crash_count = crash_count + ?, wake_at = NULL,"
                    " updated_at = {now} WHERE id = ?"
                ),
                [owner, epoch, self.secs(ttl), crashed, *self.now_params(1), row["id"]],
            )
        return Lease(run_id=row["id"], owner=owner, epoch=epoch, crash_count=int(row["crash_count"]) + crashed)

    async def heartbeat(self, lease: Lease, ttl: float) -> tuple[bool, bool]:
        async with self.tx() as c:
            row = await c.one(
                self.q(
                    "UPDATE conductor_runs SET lease_expires_at = {now_plus} WHERE id = ? AND lease_owner = ?"
                    " AND lease_epoch = ? AND status = 'running' RETURNING cancel_requested"
                ),
                [self.secs(ttl), lease.run_id, lease.owner, lease.epoch],
            )
        if row is None:
            return False, False
        return True, bool(row["cancel_requested"])

    async def release(self, lease: Lease) -> None:
        async with self.tx() as c:
            n = await c.run(
                self.q(
                    "UPDATE conductor_runs SET status = 'pending', lease_owner = NULL, lease_expires_at = NULL,"
                    " updated_at = {now} WHERE id = ? AND lease_owner = ? AND lease_epoch = ? AND status = 'running'"
                ),
                [*self.now_params(1), lease.run_id, lease.owner, lease.epoch],
            )
            if n:
                await c.notify("conductor_work", lease.run_id)
        if n:
            self.notifier.publish_work()

    async def signal(self, run_id: str, name: str, payload: Any, tenant: str | None = None) -> int:
        async with self.tx() as c:
            row = await self._row(c, run_id)
            if tenant is not None and row["tenant"] != tenant:
                raise RunNotFoundError(run_id)
            if row["status"] in ev.TERMINAL:
                raise RunStateError(f"run {run_id} is {row['status']}; it can no longer receive signals")
            seq = int(row["last_seq"]) + 1
            await self._insert_events(
                c, run_id, seq, [NewEvent(ev.SIGNAL_RECEIVED, {"name": name, "payload": payload})]
            )
            if row["status"] == ev.WAITING:
                await c.run(
                    self.q(
                        "UPDATE conductor_runs SET last_seq = ?, status = 'pending', wake_at = NULL,"
                        " pending_interrupts = ?, updated_at = {now} WHERE id = ?"
                    ),
                    [seq, self.jsonp([]), *self.now_params(1), run_id],
                )
                await c.notify("conductor_work", run_id)
            else:
                await c.run(
                    self.q("UPDATE conductor_runs SET last_seq = ?, updated_at = {now} WHERE id = ?"),
                    [seq, *self.now_params(1), run_id],
                )
            await c.notify("conductor_runs", run_id)
        self.notifier.publish_run(run_id)
        self.notifier.publish_work()
        return seq

    async def request_cancel(self, run_id: str, reason: str, tenant: str | None = None) -> RunRecord:
        async with self.tx() as c:
            row = await self._row(c, run_id)
            if tenant is not None and row["tenant"] != tenant:
                raise RunNotFoundError(run_id)
            if row["status"] not in ev.TERMINAL and not row["cancel_requested"]:
                seq = int(row["last_seq"])
                new_events = [NewEvent(ev.CANCEL_REQUESTED, {"reason": reason})]
                leased = row["status"] == ev.RUNNING
                if not leased:
                    new_events.append(NewEvent(ev.RUN_CANCELLED, {"reason": reason}))
                seq = await self._insert_events(c, run_id, seq + 1, new_events)
                if leased:
                    await c.run(
                        self.q(
                            "UPDATE conductor_runs SET last_seq = ?, cancel_requested = ?, updated_at = {now} WHERE id = ?"
                        ),
                        [seq, True, *self.now_params(1), run_id],
                    )
                else:
                    await c.run(
                        self.q(
                            "UPDATE conductor_runs SET last_seq = ?, cancel_requested = ?, status = 'cancelled',"
                            " pending_interrupts = ?, wake_at = NULL, completed_at = {now}, updated_at = {now},"
                            " error = ? WHERE id = ?"
                        ),
                        [
                            seq,
                            True,
                            self.jsonp([]),
                            *self.now_params(2),
                            self.jsonp({"type": "cancelled", "message": reason}),
                            run_id,
                        ],
                    )
                    if row["parent_id"]:
                        await self._signal_parent(c, row["parent_id"], run_id, {"status": ev.CANCELLED, "output": None})
                await c.notify("conductor_runs", run_id)
            row = await self._row(c, run_id, lock=False)
        self.notifier.publish_run(run_id)
        return self.to_run(row)

    async def _signal_parent(self, c: Conn, parent_id: str, child_id: str, payload: Any) -> None:
        prow = await c.one(self.q("SELECT status, last_seq FROM conductor_runs WHERE id = ? {lock}"), [parent_id])
        if prow is None or prow["status"] in ev.TERMINAL:
            return
        pseq = int(prow["last_seq"]) + 1
        await self._insert_events(
            c, parent_id, pseq, [NewEvent(ev.SIGNAL_RECEIVED, {"name": ev.child_signal(child_id), "payload": payload})]
        )
        new_status = ev.PENDING if prow["status"] == ev.WAITING else prow["status"]
        await c.run(
            self.q("UPDATE conductor_runs SET last_seq = ?, status = ?, updated_at = {now} WHERE id = ?"),
            [pseq, new_status, *self.now_params(1), parent_id],
        )
        await c.notify("conductor_runs", parent_id)
        await c.notify("conductor_work", parent_id)

    async def complete_child(self, parent_id: str, child_id: str, payload: Any) -> None:
        """Wake the parent of a finished child run (called by the engine after the child's final append)."""
        async with self.tx() as c:
            await self._signal_parent(c, parent_id, child_id, payload)
        self.notifier.publish_run(parent_id)
        self.notifier.publish_work()

    async def queue_stats(self) -> dict[str, int]:
        async with self.tx() as c:
            rows = await c.all("SELECT status, COUNT(*) AS n FROM conductor_runs GROUP BY status")
        out = dict.fromkeys(ev.STATUSES, 0)
        out.update({r["status"]: int(r["n"]) for r in rows})
        return out

    async def waiting_for_input(self, tenant: str | None = None, limit: int = 100) -> list[RunRecord]:
        sql = "SELECT * FROM conductor_runs WHERE status = 'waiting' AND pending_interrupts <> ?"
        params: list[Any] = [self.jsonp([])]
        if tenant is not None:
            sql += " AND tenant = ?"
            params.append(tenant)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        async with self.tx() as c:
            rows = await c.all(sql, params)
        return [self.to_run(r) for r in rows]
