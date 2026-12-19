from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from conductor.durable import events as ev
from conductor.durable.store import NewRun, open_store
from conductor.durable.store.sqlite import SQLiteStore


def new_run(i: int, **kw: Any) -> NewRun:
    return NewRun(
        id=f"run_{i:04d}", workflow="wf", version="1", input={"i": i}, created_event={"input": {"i": i}}, **kw
    )


def test_open_store_urls() -> None:
    assert isinstance(open_store("sqlite://:memory:"), SQLiteStore)
    assert open_store("sqlite:///rel.db").path == "rel.db"  # type: ignore[attr-defined]
    assert open_store("sqlite:////abs/x.db").path == "/abs/x.db"  # type: ignore[attr-defined]


async def test_two_processes_never_claim_the_same_run(tmp_path: Path) -> None:
    path = str(tmp_path / "q.db")
    a, b = SQLiteStore(path), SQLiteStore(path)
    await a.migrate()
    await b.open()
    for i in range(20):
        await a.create_run(new_run(i))
    claimed: list[str] = []

    async def grab(store: SQLiteStore, owner: str) -> None:
        while True:
            lease = await store.claim(owner, 30)
            if lease is None:
                return
            claimed.append(lease.run_id)

    await asyncio.gather(grab(a, "A"), grab(b, "B"), grab(a, "A2"))
    assert len(set(claimed)) == len(claimed) == 20
    await a.close()
    await b.close()


async def test_priority_listing_stats_and_filters(store: Any) -> None:
    await store.create_run(new_run(1))
    await store.create_run(new_run(2, priority=5, tenant="t2"))
    lease = await store.claim("w", 30)
    assert lease.run_id == "run_0002"
    assert (await store.claim("w", 30, workflow_keys=["other@1"])) is None
    assert (await store.claim("w", 30, workflow_keys=["wf@1"])).run_id == "run_0001"
    stats = await store.queue_stats()
    assert stats["running"] == 2 and stats["pending"] == 0
    assert [r.id for r in await store.list_runs(tenant="t2")] == ["run_0002"]
    page = await store.list_runs(limit=1)
    assert [r.id for r in await store.list_runs(limit=1, before=page[0].id)] == ["run_0001"]
    assert await store.get_run("run_0002", tenant="default") is None
    ok, cancel = await store.heartbeat(lease, 30)
    assert ok and not cancel
    await store.request_cancel("run_0002", "stop")
    assert (await store.heartbeat(lease, 30)) == (True, True)
    await store.release(lease)
    assert (await store.get_run("run_0002")).status == ev.PENDING


async def test_idempotent_create(store: Any) -> None:
    r1, c1 = await store.create_run(new_run(1, idempotency_key="k"))
    r2, c2 = await store.create_run(new_run(2, idempotency_key="k"))
    assert c1 and not c2 and r1.id == r2.id
    assert (await store.find_run("default", "k")).id == r1.id
