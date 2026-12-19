"""A small MCP server used by the `analyst` example and the tests: a searchable knowledge base of
engineering notes plus a unit converter. Run it standalone with `conductor mcp demo-server` (stdio)."""

from __future__ import annotations

import re

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

DOCS: dict[str, dict[str, str]] = {
    "durable-execution": {
        "title": "Durable execution",
        "text": "Durable execution persists every step of a workflow so it survives crashes. Systems such as "
        "Temporal record activity results in an event history and replay workflow code deterministically, "
        "re-executing only work that never completed. Side effects need idempotency keys because an activity "
        "that was in flight during a crash runs again.",
    },
    "event-sourcing": {
        "title": "Event sourcing",
        "text": "Event sourcing stores state as an append-only sequence of events; current state is a fold over "
        "the log. It gives a full audit trail, time travel (rebuild any past state) and easy forking.",
    },
    "agent-patterns": {
        "title": "Agent patterns",
        "text": "Common multi-agent shapes: orchestrator-workers (a planner fans subtasks out to workers), "
        "evaluator-optimizer (a generator revises until a critic accepts), routing, and supervisors that "
        "delegate to specialists with isolated context windows.",
    },
    "prompt-caching": {
        "title": "Prompt caching",
        "text": "Prompt caching is a prefix match: keep stable content (tools, system prompt) first and volatile "
        "content last. Cache reads cost a small fraction of the base input price, so agent loops that resend "
        "a long, stable prefix benefit the most.",
    },
    "slo": {
        "title": "Service level objectives",
        "text": "An SLO is a target for a service level indicator such as the fraction of requests served under "
        "300 ms. The error budget is one minus the SLO target over the window, e.g. 0.1% for 99.9%.",
    },
}

_UNITS = {
    ("km", "mi"): 0.621371,
    ("mi", "km"): 1.609344,
    ("kg", "lb"): 2.204623,
    ("lb", "kg"): 0.453592,
    ("m", "ft"): 3.280840,
    ("ft", "m"): 0.3048,
    ("l", "gal"): 0.264172,
    ("gal", "l"): 3.785412,
}


def build_server() -> MCPServer:
    server = MCPServer("conductor-demo-kb", instructions="Engineering knowledge base and unit conversion.")

    @server.tool()
    def search_docs(query: str, limit: int = 3) -> list[dict[str, str]]:
        """Search the engineering knowledge base. Returns matching documents with a snippet."""
        words = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2}
        scored = []
        for doc_id, doc in DOCS.items():
            hay = (doc["title"] + " " + doc["text"]).lower()
            score = sum(hay.count(w) for w in words)
            if score:
                scored.append((score, doc_id))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{"id": d, "title": DOCS[d]["title"], "snippet": DOCS[d]["text"][:160]} for _, d in scored[:limit]]

    @server.tool()
    def get_doc(doc_id: str) -> dict[str, str]:
        """Fetch one knowledge-base document by id."""
        if doc_id not in DOCS:
            raise ToolError(f"unknown document {doc_id!r}")
        return {"id": doc_id, **DOCS[doc_id]}

    @server.tool()
    def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, float | str]:
        """Convert a value between km/mi, kg/lb, m/ft and l/gal."""
        factor = _UNITS.get((from_unit.lower(), to_unit.lower()))
        if factor is None:
            raise ToolError(f"cannot convert {from_unit} to {to_unit}")
        return {"value": round(value * factor, 6), "unit": to_unit}

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":
    main()
