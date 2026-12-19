"""conductor as an MCP server: lets Claude Desktop / Claude Code (or any MCP client) start durable
workflows, watch them, and answer their approval requests.

Mounted at `/mcp` on the API (Streamable HTTP) and available over stdio with `conductor mcp serve`.
"""

from __future__ import annotations

import asyncio
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from conductor.durable import events as ev
from conductor.durable.engine import Engine


def build_conductor_mcp(engine: Engine, *, tenant: str = "default") -> MCPServer:
    server = MCPServer(
        "conductor",
        instructions="Start and supervise durable multi-agent workflows. Runs may pause for human approval: "
        "list them with list_pending_approvals and answer with resolve_interrupt.",
    )

    @server.tool()
    def list_workflows() -> list[dict[str, Any]]:
        """List the workflows that can be started, with their input schemas."""
        return [
            {
                "name": wf.name,
                "version": wf.version,
                "description": wf.description,
                "input_schema": wf.input_json_schema(),
                "examples": wf.examples,
            }
            for wf in engine.registry.latest()
        ]

    @server.tool()
    async def start_run(workflow: str, input: dict[str, Any], wait_seconds: float = 0.0) -> dict[str, Any]:
        """Start a durable run. Optionally wait up to `wait_seconds` for it to finish or pause."""
        rec = await engine.start_run(workflow, input, tenant=tenant, labels={"source": "mcp"})
        if wait_seconds > 0:
            rec = await _wait(engine, rec.id, wait_seconds)
        return rec.to_json()

    @server.tool()
    async def get_run(run_id: str) -> dict[str, Any]:
        """Status, output, usage and pending approvals of a run."""
        rec = await engine.store.get_run(run_id, tenant)
        if rec is None:
            raise ToolError(f"run {run_id} not found")
        return rec.to_json()

    @server.tool()
    async def list_pending_approvals() -> list[dict[str, Any]]:
        """Runs that are paused waiting for a human decision."""
        runs = await engine.store.waiting_for_input(tenant)
        return [{"run_id": r.id, "workflow": r.workflow, "interrupts": r.pending_interrupts} for r in runs]

    @server.tool()
    async def resolve_interrupt(run_id: str, interrupt_id: str, response: Any) -> dict[str, Any]:
        """Answer a paused run, e.g. {"approved": true} for a tool approval."""
        seq = await engine.resolve_interrupt(run_id, interrupt_id, response, tenant)
        return {"ok": True, "seq": seq}

    @server.tool()
    async def cancel_run(run_id: str) -> dict[str, Any]:
        """Cancel a run (and its child runs)."""
        rec = await engine.cancel(run_id, "cancelled via MCP", tenant)
        return rec.to_json()

    return server


async def _wait(engine: Engine, run_id: str, timeout: float) -> Any:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        rec = await engine.store.get_run(run_id)
        assert rec is not None
        if rec.status in ev.TERMINAL or (rec.status == ev.WAITING and rec.pending_interrupts):
            return rec
        remaining = deadline - loop.time()
        if remaining <= 0:
            return rec
        await engine.store.wait_for_run_change(run_id, rec.last_seq, timeout=min(remaining, 2.0))
