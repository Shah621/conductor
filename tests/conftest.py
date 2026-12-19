from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import pytest

from conductor.durable import events as ev
from conductor.durable.engine import Engine, EngineSettings
from conductor.durable.registry import WorkflowRegistry
from conductor.durable.store.sqlite import SQLiteStore
from conductor.graph.workflow import Workflow
from conductor.llm.scripted import ScriptedProvider
from conductor.runtime import Services, collect_scripted_policies
from conductor.settings import DEFAULT_WORKFLOWS

os.environ.setdefault("CONDUCTOR_LLM_PROVIDER", "scripted")


def example_policies() -> dict[str, Any]:
    return collect_scripted_policies([m for m in DEFAULT_WORKFLOWS.split(",") if m])


@pytest.fixture(autouse=True)
def _isolated_files(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep files that workflows write (reports, the helpdesk database) out of the working directory."""
    monkeypatch.setenv("CONDUCTOR_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CONDUCTOR_HELPDESK_DB", str(tmp_path / "helpdesk.db"))


@pytest.fixture
async def store() -> AsyncIterator[SQLiteStore]:
    s = SQLiteStore(":memory:")
    await s.open()
    await s.migrate()
    yield s
    await s.close()


def make_engine(store: Any, workflows: list[Workflow], provider: Any = None, **settings: Any) -> Engine:
    services = Services(provider=provider or ScriptedProvider())
    return Engine(store, WorkflowRegistry(workflows), services, EngineSettings(**settings))


async def drive(engine: Engine, run_id: str, decide: Any = None, rounds: int = 10) -> Any:
    """Run inline, answering interrupts with `decide(interrupt)` (default: approve)."""
    rec = await engine.run_inline(run_id)
    for _ in range(rounds):
        if rec.status != ev.WAITING or not rec.pending_interrupts:
            return rec
        for i in rec.pending_interrupts:
            await engine.resolve_interrupt(run_id, i["interrupt_id"], decide(i) if decide else {"approved": True})
        rec = await engine.run_inline(run_id)
    return rec
