"""The store contract and the engine against real PostgreSQL (CI service / `make up-deps`)."""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest

from conductor.durable import events as ev
from conductor.durable.events import NewEvent
from conductor.durable.store import NewRun
from conductor.durable.store.postgres import PostgresStore
from conductor.errors import LeaseLostError
from conductor.workflows import saga
from tests.conftest import drive, make_engine

pytestmark = pytest.mark.integration
DSN = os.environ.get("CONDUCTOR_TEST_DATABASE_URL")


@pytest.fixture
async def pg() -> AsyncIterator[PostgresStore]:
    if not DSN:
        pytest.skip("CONDUCTOR_TEST_DATABASE_URL not set")
    store = PostgresStore(DSN)
    await store.migrate()
    yield store
    await store.close()


def new_run(**kw: Any) -> NewRun:
    rid = "run_" + uuid.uuid4().hex
    return NewRun(id=rid, workflow="wf", version="1", input={}, created_event={"input": {}}, **kw)


async def test_concurrent_claims_are_exclusive(pg: PostgresStore) -> None:
    ids = set()
    for _ in range(30):
        rec, _ = await pg.create_run(new_run(labels={"t": "claims"}))
        ids.add(rec.id)
    got: list[str] = []

    async def grab(owner: str) -> None:
        while True:
            lease = await pg.claim(owner, 30, ["wf@1"])
            if lease is None:
                return
            got.append(lease.run_id)

    await asyncio.gather(*(grab(f"w{i}") for i in range(6)))
    mine = [g for g in got if g in ids]
    assert len(mine) == len(set(mine)) == 30


async def test_fencing_idempotency_and_notify(pg: PostgresStore) -> None:
    rec, created = await pg.create_run(new_run(idempotency_key=uuid.uuid4().hex))
    again, created2 = await pg.create_run(new_run(idempotency_key=rec.idempotency_key))
    assert created and not created2 and again.id == rec.id
    lease = await pg.claim("a", 0.5, run_id=rec.id)
    await asyncio.sleep(0.8)
    lease2 = await pg.claim("b", 30, run_id=rec.id)
    with pytest.raises(LeaseLostError):
        await pg.append(rec.id, [NewEvent(ev.CUSTOM, {})], lease=lease)
    waiter = asyncio.create_task(pg.wait_for_run_change(rec.id, (await pg.get_run(rec.id)).last_seq, 5))
    await asyncio.sleep(0.1)
    await pg.append(rec.id, [NewEvent(ev.CUSTOM, {"x": 1})], lease=lease2)
    assert await asyncio.wait_for(waiter, 5)


async def test_saga_on_postgres(pg: PostgresStore) -> None:
    eng = make_engine(pg, saga.workflows())
    rec = await eng.run_workflow("order_saga", {"order_id": "pg", "sku": "A", "amount": 900, "ship_timeout_s": 0.01})
    rec = await drive(eng, rec.id, decide=lambda i: {"approved": True})
    await asyncio.sleep(0.05)
    rec = await eng.run_inline(rec.id, max_timer_wait=1)
    assert rec.status == ev.COMPLETED and rec.output["status"] == "compensated"
