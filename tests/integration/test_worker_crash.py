"""Hard-kill a real worker process mid-run (SIGKILL, no cleanup) and check another worker finishes the run
without repeating completed work."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from conductor.durable import events as ev
from conductor.durable.store.sqlite import SQLiteStore

pytestmark = pytest.mark.slow

WORKFLOW = """
from __future__ import annotations
import json, os, time
from typing import Any
from pydantic import BaseModel
from conductor.durable.context import NodeContext
from conductor.graph import START, Graph

class S(BaseModel):
    steps: int = 6
    done: list[int] = []

def side_effect(i: int, key: str) -> int:
    with open(os.environ["CRASH_LOG"], "a") as f:
        f.write(json.dumps({"i": i, "key": key, "pid": os.getpid()}) + "\\n")
    time.sleep(0.4)
    return i

async def work(state: S, ctx: NodeContext) -> dict[str, Any]:
    out = []
    for i in range(state.steps):
        out.append(await ctx.activity(f"step{i}", lambda i=i: side_effect(i, ctx.idempotency_key())))
    return {"done": out}

def workflows():
    g = Graph(S, name="crashy")
    g.add_node("work", work)
    g.add_edge(START, "work")
    return [g.compile()]
"""


def _worker(tmp: Path, env: dict[str, str]) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-m", "conductor", "worker", "--metrics-port", "0", "--concurrency", "1"],
        env=env,
        cwd=tmp,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


async def test_sigkill_worker_and_recover(tmp_path: Path) -> None:
    (tmp_path / "crashy_wf.py").write_text(WORKFLOW)
    db = tmp_path / "crash.db"
    log = tmp_path / "effects.jsonl"
    env = {
        **os.environ,
        "PYTHONPATH": f"{tmp_path}{os.pathsep}{os.environ.get('PYTHONPATH', '')}",
        "CONDUCTOR_DATABASE_URL": f"sqlite:///{db}",
        "CONDUCTOR_WORKFLOW_MODULES": "crashy_wf",
        "CONDUCTOR_LLM_PROVIDER": "scripted",
        "CONDUCTOR_LEASE_TTL": "2",
        "CONDUCTOR_POLL_INTERVAL": "0.2",
        "CRASH_LOG": str(log),
    }
    store = SQLiteStore(str(db))
    await store.migrate()
    import importlib

    sys.path.insert(0, str(tmp_path))
    try:
        mod = importlib.import_module("crashy_wf")
        from tests.conftest import make_engine

        eng = make_engine(store, mod.workflows())
        rec = await eng.start_run("crashy", {})
        first = _worker(tmp_path, env)
        deadline = time.time() + 30
        while time.time() < deadline and (not log.exists() or len(log.read_text().splitlines()) < 3):
            await asyncio.sleep(0.05)
        first.send_signal(signal.SIGKILL)  # no graceful shutdown, lease left dangling
        first.wait()
        second = _worker(tmp_path, env)
        try:
            deadline = time.time() + 60
            while time.time() < deadline:
                run = await store.get_run(rec.id)
                if run.status == ev.COMPLETED:
                    break
                await asyncio.sleep(0.2)
        finally:
            second.terminate()
            second.wait(10)
        run = await store.get_run(rec.id)
        assert run.status == ev.COMPLETED and run.output["done"] == list(range(6))
        effects: list[dict[str, Any]] = [json.loads(x) for x in log.read_text().splitlines()]
        steps = [e["i"] for e in effects]
        # every step happened; at most the one in flight at the kill happened twice, with the same key
        assert sorted(set(steps)) == list(range(6))
        dupes = [i for i in set(steps) if steps.count(i) > 1]
        assert len(dupes) <= 1
        for i in dupes:
            assert len({e["key"] for e in effects if e["i"] == i}) == 1
        assert len({e["pid"] for e in effects}) == 2 and run.crash_count == 1
    finally:
        sys.path.remove(str(tmp_path))
        await store.close()
