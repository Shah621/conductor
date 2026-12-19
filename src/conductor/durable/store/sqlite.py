"""SQLite backend (WAL mode). Good for development, tests, single-node deployments and CI.

All access goes through one connection guarded by an asyncio lock, and every write transaction uses
`BEGIN IMMEDIATE`, so concurrent worker *processes* on the same file serialise on SQLite's write lock.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import sqlite3
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from importlib import resources
from typing import Any

import aiosqlite

from conductor import serde
from conductor.durable.store.sql import Conn, SQLStore

_ISO = "%Y-%m-%dT%H:%M:%fZ"


class _SQLiteConn(Conn):
    def __init__(self, db: aiosqlite.Connection) -> None:
        self.db = db

    async def one(self, sql: str, params: Sequence[Any] = ()) -> dict[str, Any] | None:
        async with self.db.execute(sql, list(params)) as cur:
            row = await cur.fetchone()
        return dict(row) if row is not None else None

    async def all(self, sql: str, params: Sequence[Any] = ()) -> list[dict[str, Any]]:
        async with self.db.execute(sql, list(params)) as cur:
            rows = await cur.fetchall()
        return [dict(r) for r in rows]

    async def run(self, sql: str, params: Sequence[Any] = ()) -> int:
        async with self.db.execute(sql, list(params)) as cur:
            return cur.rowcount

    async def many(self, sql: str, rows: Sequence[Sequence[Any]]) -> None:
        await self.db.executemany(sql, [list(r) for r in rows])


class SQLiteStore(SQLStore):
    now_sql = f"strftime('{_ISO}', 'now')"
    now_plus_sql = f"strftime('{_ISO}', 'now', ?)"
    lock_sql = ""

    def __init__(self, path: str = ":memory:") -> None:
        super().__init__()
        self.path = path
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self.poll_interval = 0.05 if path == ":memory:" else 0.25

    async def open(self) -> None:
        if self._db is not None:
            return
        self._db = await aiosqlite.connect(self.path, isolation_level=None, timeout=30)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA foreign_keys = ON")
        await self._db.execute("PRAGMA busy_timeout = 30000")
        if self.path != ":memory:":
            await self._db.execute("PRAGMA journal_mode = WAL")
            await self._db.execute("PRAGMA synchronous = NORMAL")

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    async def migrate(self) -> None:
        await self.open()
        assert self._db is not None
        script = resources.files("conductor.durable.migrations").joinpath("sqlite/0001_init.sql").read_text()
        async with self._lock:
            await self._db.executescript(script)

    @asynccontextmanager
    async def tx(self) -> AsyncIterator[Conn]:
        if self._db is None:
            await self.open()
        assert self._db is not None
        async with self._lock:
            await self._db.execute("BEGIN IMMEDIATE")
            try:
                yield _SQLiteConn(self._db)
            except BaseException:
                await self._db.execute("ROLLBACK")
                raise
            else:
                await self._db.execute("COMMIT")

    def jsonp(self, value: Any) -> Any:
        return None if value is None else serde.dumps(value)

    def jsonr(self, value: Any) -> Any:
        return serde.loads(value) if isinstance(value, (str, bytes)) else value

    def tsr(self, value: Any) -> dt.datetime | None:
        if value is None:
            return None
        return dt.datetime.fromisoformat(value)

    def tsp(self, value: dt.datetime | None) -> Any:
        if value is None:
            return None
        v = value.astimezone(dt.UTC)
        return v.strftime("%Y-%m-%dT%H:%M:%S.") + f"{v.microsecond // 1000:03d}Z"

    def secs(self, seconds: float) -> Any:
        return f"+{seconds:.3f} seconds"

    def is_unique_violation(self, exc: BaseException) -> bool:
        return isinstance(exc, sqlite3.IntegrityError) and "UNIQUE" in str(exc)
