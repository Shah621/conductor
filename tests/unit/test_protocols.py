"""MCP (client + conductor-as-server) and A2A (server + client), all in-process."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from mcp import Client

from conductor.a2a.client import RemoteAgentToolset
from conductor.a2a.server import build_a2a_routes
from conductor.durable import events as ev
from conductor.mcp.client import MCPToolset
from conductor.mcp.demo_server import build_server
from conductor.mcp.server import build_conductor_mcp
from conductor.worker import Worker
from conductor.workflows import saga, support
from tests.conftest import make_engine


async def test_mcp_toolset_lists_and_calls() -> None:
    ts = MCPToolset("kb", build_server(), allowed_tools=["search_docs", "convert_units"])
    defs = await ts.list_definitions()
    assert {d["name"] for d in defs} == {"search_docs", "convert_units"}
    hits = await ts.call("search_docs", {"query": "event sourcing log"})
    assert hits["result"][0]["id"] == "event-sourcing"
    conv = await ts.call("convert_units", {"value": 10, "from_unit": "km", "to_unit": "mi"})
    assert abs(conv["value"] - 6.21371) < 1e-6
    try:
        await ts.call("get_doc", {"doc_id": "nope"})
    except Exception as exc:
        assert "unknown document" in str(exc)
    await ts.aclose()


async def test_conductor_as_mcp_server(store: Any) -> None:
    eng = make_engine(store, saga.workflows())
    server = build_conductor_mcp(eng)
    worker = Worker(eng, concurrency=2, poll_interval=0.05)
    wt = asyncio.create_task(worker.run())
    try:
        async with Client(server) as c:
            tools = {t.name for t in (await c.list_tools()).tools}
            assert {"start_run", "resolve_interrupt", "list_pending_approvals"} <= tools
            r = await c.call_tool(
                "start_run",
                {
                    "workflow": "order_saga",
                    "wait_seconds": 5,
                    "input": {"order_id": "M-1", "sku": "X", "amount": 900, "ship_timeout_s": 0.01},
                },
            )
            run = r.structured_content
            assert run["status"] == "waiting" and run["pending_interrupts"]
            pend = (await c.call_tool("list_pending_approvals", {})).structured_content["result"]
            iid = pend[0]["interrupts"][0]["interrupt_id"]
            await c.call_tool(
                "resolve_interrupt", {"run_id": run["id"], "interrupt_id": iid, "response": {"approved": False}}
            )
            for _ in range(100):
                got = (await c.call_tool("get_run", {"run_id": run["id"]})).structured_content
                if got["status"] == "completed":
                    break
                await asyncio.sleep(0.05)
            assert got["output"]["status"] == "compensated"
    finally:
        worker.stop()
        await wt


async def test_a2a_round_trip_with_input_required(store: Any) -> None:
    from fastapi import FastAPI

    eng = make_engine(store, support.workflows(), provider=None)
    from conductor.llm.scripted import ScriptedProvider

    eng.services.provider = ScriptedProvider(support.scripted_policies())
    eng.services.resources["helpdesk"] = support.HelpdeskEnv(":memory:")
    app = FastAPI()
    app.router.routes.extend(build_a2a_routes(eng, "http://agent"))
    worker = Worker(eng, concurrency=2, poll_interval=0.05)
    wt = asyncio.create_task(worker.run())
    remote = RemoteAgentToolset("store", "http://agent", transport=httpx.ASGITransport(app=app))
    try:
        card = await remote.fetch_card()
        assert card["name"] == "conductor" and card["skills"][0]["id"] == "customer_support"
        first = await remote.send("I'm ada@example.com; refund my headphones O-5001")
        assert first["needs_input"] and "issue_refund" in first["text"]  # $249 refund needs approval
        done = await remote.send("yes", task_id=first["task_id"], context_id=first["context_id"])
        assert done["state"] == "TASK_STATE_COMPLETED" and "refunded $249.00" in done["text"]
        snap = eng.services.resources["helpdesk"].snapshot()
        assert snap["refunds"] == {"O-5001": 249.0}
        runs = await store.list_runs()
        assert runs[0].status == ev.COMPLETED and runs[0].labels["source"] == "a2a"
    finally:
        worker.stop()
        await wt
