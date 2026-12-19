"""PostgreSQL backend: the production store.

* `SELECT ... FOR UPDATE SKIP LOCKED` lets any number of workers claim runs without contending.
* Leases use the database clock, so worker clock skew cannot break mutual exclusion.
* `LISTEN/NOTIFY` (sent inside the writing transaction, so only on commit) wakes idle workers and
  live event streams immediately; polling remains as a fallback.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from importlib import resources
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from conductor.durable.store.sql import Conn, SQLStore

log = logging.getLogger(__name__)


def _pg(sql: str) -> str:
    return sql.replace("%", "%%").replace("?", "%s")


class _PgConn(Conn):
    def __init__(self, conn: psycopg.AsyncConnection[dict[str, Any]]) -> None:
        self.conn = conn

    async def one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        cur = await self.conn.execute(_pg(sql), list(params))
        return await cur.fetchone()

    async def all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        cur = await self.conn.execute(_pg(sql), list(params))
        return await cur.fetchall()

    async def run(self, sql: str, params: Sequence[Any] = ()) -> int:
        cur = await self.conn.execute(_pg(sql), list(params))
        return cur.rowcount

    async def many(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        async with self.conn.cursor() as cur:
            await cur.executemany(_pg(sql), [list(r) for r in rows])

    async def notify(self, channel: str, payload: str) -> None:
        await self.conn.execute("SELECT pg_notify(%s, %s)", [channel, payload])


class PostgresStore(SQLStore):
    now_sql = "now()"
    now_plus_sql = "now() + make_interval(secs => ?)"
    lock_sql = "FOR UPDATE SKIP LOCKED"

    def __init__(self, dsn: str, *, min_size: int = 1, max_size: int = 10) -> None:
        super().__init__()
        self.dsn = dsn
        self.pool = AsyncConnectionPool(
            dsn, min_size=min_size, max_size=max_size, open=False, kwargs={"row_factory": dict_row}
        )
        self._listener: asyncio.Task[None] | None = None
        self.poll_interval = 1.0

    async def open(self) -> None:
        if not self.pool.closed and self._listener is not None:
            return
        await self.pool.open(wait=True)
        self._listener = asyncio.create_task(self._listen(), name="conductor-pg-listener")

    async def close(self) -> None:
        if self._listener is not None:
            self._listener.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._listener
            self._listener = None
        await self.pool.close()

    async def migrate(self) -> None:
        await self.open()
        script = resources.files("conductor.durable.migrations").joinpath("postgres/0001_init.sql").read_text()
        async with self.pool.connection() as conn:
            # serialise concurrent migrations from several replicas
            await conn.execute("SELECT pg_advisory_lock(727001)")
            try:
                await conn.execute(script)
            finally:
                await conn.execute("SELECT pg_advisory_unlock(727001)")

    async def _listen(self) -> None:
        while True:
            try:
                async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
                    await conn.execute("LISTEN conductor_runs")
                    await conn.execute("LISTEN conductor_work")
                    async for n in conn.notifies():
                        if n.channel == "conductor_runs":
                            self.notifier.publish_run(n.payload)
                        else:
                            self.notifier.publish_work()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # reconnect; polling covers the gap
                log.warning("postgres listener disconnected: %s", exc)
                await asyncio.sleep(2.0)

    @asynccontextmanager
    async def tx(self) -> AsyncIterator[Conn]:
        if self.pool.closed:
            await self.open()
        async with self.pool.connection() as conn, conn.transaction():
            yield _PgConn(conn)  # type: ignore[arg-type]  # pool built with row_factory=dict_row

    def q(self, sql: str) -> str:
        # SELECT ... ORDER BY ... LIMIT 1 FOR UPDATE SKIP LOCKED is valid PostgreSQL;
        # single-row lookups by primary key use a plain FOR UPDATE (never skip the row we asked for).
        out = super().q(sql)
        if "WHERE id = ? FOR UPDATE SKIP LOCKED" in out:
            out = out.replace("WHERE id = ? FOR UPDATE SKIP LOCKED", "WHERE id = ? FOR UPDATE")
        return out

    def jsonp(self, value: Any) -> Any:
        return None if value is None else Jsonb(value, dumps=_dumps)

    def jsonr(self, value: Any) -> Any:
        return value

    def tsr(self, value: Any) -> dt.datetime | None:
        return value

    def tsp(self, value: dt.datetime | None) -> Any:
        return value

    def secs(self, seconds: float) -> Any:
        return float(seconds)

    def is_unique_violation(self, exc: BaseException) -> bool:
        return isinstance(exc, psycopg.errors.UniqueViolation)


def _dumps(value: Any) -> str:
    from conductor import serde

    return serde.dumps(value)
