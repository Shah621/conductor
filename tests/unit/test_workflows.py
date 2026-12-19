"""The bundled example workflows, end to end with the offline scripted model."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from conductor.durable import events as ev
from conductor.durable.registry import WorkflowRegistry
from conductor.llm.scripted import ScriptedProvider
from conductor.settings import DEFAULT_WORKFLOWS
from conductor.workflows.support import HelpdeskEnv
from tests.conftest import drive, example_policies, make_engine


@pytest.fixture
def engine(store: Any, tmp_path: Path, monkeypatch: Any) -> Any:
    monkeypatch.setenv("CONDUCTOR_DATA_DIR", str(tmp_path))
    reg = WorkflowRegistry().load_modules(DEFAULT_WORKFLOWS.split(","))
    eng = make_engine(store, reg.latest(), provider=ScriptedProvider(example_policies()))
    eng.services.resources["helpdesk"] = HelpdeskEnv(":memory:")
    from conductor.sandbox.process import ProcessSandbox

    eng.services.sandbox = ProcessSandbox(timeout=5)
    return eng


async def test_research_report_with_rejection_then_approval(engine: Any) -> None:
    rec = await engine.run_workflow("research_report", {"question": "What is durable execution?"})
    assert rec.status == ev.WAITING
    decisions = iter([{"approved": False, "feedback": "Mention idempotency."}, {"approved": True}])
    rec = await drive(engine, rec.id, decide=lambda i: next(decisions))
    assert rec.status == ev.COMPLETED and rec.output["approved"] is True
    assert Path(rec.output["published_to"]).read_text().startswith("# What is durable execution")
    events = await engine.store.load_events(rec.id)
    research = [e for e in events if e.type == ev.TASK_COMPLETED and e.data["node"] == "research"]
    assert len(research) == 3  # parallel fan-out, one task per sub-question
    mcp_calls = [e for e in events if e.type == ev.ACTIVITY_COMPLETED and e.data["name"] == "tool:kb__search_docs"]
    assert len(mcp_calls) == 3


async def test_support_refund_needs_approval_and_is_idempotent(engine: Any) -> None:
    msg = "Hi, I'm ada@example.com. My headphones (O-5001) stopped working, I'd like a refund."
    rec = await engine.run_workflow("customer_support", {"messages": [{"role": "user", "content": msg}]})
    assert rec.status == ev.WAITING
    assert rec.pending_interrupts[0]["value"]["calls"][0]["tool"] == "issue_refund"
    rec = await drive(engine, rec.id)
    assert rec.output["reply"] == "Done: I refunded $249.00 for order O-5001."
    assert engine.services.resources["helpdesk"].snapshot()["refunds"] == {"O-5001": 249.0}


async def test_support_shipping_with_simulated_customer(engine: Any) -> None:
    msg = "Where is my lamp? Order O-5004, I'm chen@example.com"
    rec = await engine.run_workflow(
        "customer_support",
        {
            "messages": [{"role": "user", "content": msg}],
            "user_goal": "find out where the lamp is",
            "max_user_turns": 3,
        },
    )
    assert rec.status == ev.COMPLETED
    assert "7720001" in rec.output["reply"] and rec.output["turns"] == 1 and rec.output["closed"]


async def test_support_live_chat_waits_for_next_message(engine: Any) -> None:
    rec = await engine.run_workflow(
        "customer_support", {"messages": [{"role": "user", "content": "hello"}], "max_user_turns": 2}
    )
    assert rec.status == ev.WAITING and not rec.pending_interrupts  # waiting for the customer, in the DB
    await engine.signal(rec.id, "user_message", {"text": "I want a refund for O-5002, ben@example.com"})
    rec = await engine.run_inline(rec.id)
    assert rec.status == ev.WAITING
    assert "refunded $19.00" in (await engine.state_at(rec.id))["state"]["messages"][-1]["content"][0]["text"]


async def test_saga_paths(engine: Any) -> None:
    ok = await engine.run_workflow("order_saga", {"order_id": "1", "sku": "A", "amount": 50})
    await engine.signal(ok.id, "shipped", {"tracking": "T"})
    ok = await engine.run_inline(ok.id)
    assert ok.output["status"] == "completed"
    declined = await engine.run_workflow(
        "order_saga", {"order_id": "2", "sku": "A", "amount": 50, "card": "4000000000000000"}
    )
    assert declined.output["status"] == "compensated" and "released" in declined.output["log"][-1]
    big = await engine.run_workflow("order_saga", {"order_id": "3", "sku": "A", "amount": 900})
    big = await drive(engine, big.id, decide=lambda i: {"approved": False})
    assert big.output["status"] == "compensated" and big.output["charge"] is None
    timeout = await engine.run_workflow("order_saga", {"order_id": "4", "sku": "A", "amount": 5, "ship_timeout_s": 0.2})
    await asyncio.sleep(0.25)
    timeout = await engine.run_inline(timeout.id)
    assert timeout.output["status"] == "compensated"
    pay = engine.services.resources["payments"]
    charges = [c for c in pay.calls if c[0] == "charge"]
    refunds = [c for c in pay.calls if c[0] == "refund"]
    assert len(charges) == 2 and len(refunds) == 1


async def test_analyst_brief_and_team(engine: Any) -> None:
    rec = await engine.run_workflow("data_analyst", {"question": "Stats of 3, 7, 7, 19, 24"})
    assert "mean=12.0000" in rec.output["answer"]
    gated = await engine.run_workflow("data_analyst", {"question": "1, 2", "require_code_approval": True})
    assert gated.pending_interrupts[0]["value"]["calls"][0]["tool"] == "run_python"
    brief = await engine.run_workflow("executive_brief", {"task": "Adopt durable execution?"})
    assert brief.output["accepted"] and brief.output["rounds"] == 2
    team = await engine.run_workflow("research_team", {"task": "durable agents"})
    assert team.output["subtasks"] == 2 and team.output["output"].startswith("Summary:")
