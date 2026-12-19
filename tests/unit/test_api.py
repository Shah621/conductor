from __future__ import annotations

import json
import time
from typing import Any

from fastapi.testclient import TestClient

from conductor.server.app import build_engine, create_app
from conductor.settings import Settings

KEY = "ck_test_key_1234567890"


def client(tmp_path: Any, **kw: Any) -> TestClient:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path}/api.db",
        llm_provider="scripted",
        api_keys=f"{KEY}:acme",
        poll_interval=0.05,
        **kw,
    )
    return TestClient(create_app(settings, engine=build_engine(settings), embedded_worker=True))


H = {"Authorization": f"Bearer {KEY}"}


def wait_for(c: TestClient, run_id: str, pred: Any, timeout: float = 20) -> dict[str, Any]:
    end = time.time() + timeout
    while time.time() < end:
        run = c.get(f"/v1/runs/{run_id}", headers=H).json()
        if pred(run):
            return run
        time.sleep(0.05)
    raise AssertionError(f"timed out: {run}")


def test_api_end_to_end(tmp_path: Any) -> None:
    with client(tmp_path) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        assert c.get("/v1/workflows").status_code == 401
        assert c.get("/v1/workflows", headers={"Authorization": "Bearer wrong"}).status_code == 401
        names = {w["name"] for w in c.get("/v1/workflows", headers=H).json()}
        assert {"research_report", "customer_support", "order_saga"} <= names
        assert "<title>conductor</title>" in c.get("/").text

        bad = c.post("/v1/runs", headers=H, json={"workflow": "order_saga", "input": {"order_id": 1}})
        assert bad.status_code == 422
        assert c.post("/v1/runs", headers=H, json={"workflow": "nope", "input": {}}).status_code == 404

        body = {"workflow": "research_report", "input": {"question": "What is event sourcing?"}, "wait_seconds": 20}
        r = c.post("/v1/runs", headers={**H, "Idempotency-Key": "idem-1"}, json=body)
        assert r.status_code == 201
        run = r.json()
        assert run["status"] == "waiting" and run["tenant"] == "acme"
        again = c.post("/v1/runs", headers={**H, "Idempotency-Key": "idem-1"}, json={**body, "wait_seconds": 0})
        assert again.json()["id"] == run["id"]

        inbox = c.get("/v1/interrupts", headers=H).json()
        assert inbox[0]["run_id"] == run["id"]
        iid = inbox[0]["interrupts"][0]["interrupt_id"]
        assert c.post(f"/v1/runs/{run['id']}/interrupts/bogus/resolve", headers=H, json={"value": 1}).status_code == 409
        c.post(f"/v1/runs/{run['id']}/interrupts/{iid}/resolve", headers=H, json={"value": {"approved": True}})
        done = wait_for(c, run["id"], lambda x: x["status"] == "completed")
        assert done["output"]["approved"] is True and done["usage"]["llm_calls"] >= 6

        events = c.get(f"/v1/runs/{run['id']}/events", headers=H).json()
        assert events[0]["type"] == "run.created" and events[-1]["type"] == "run.completed"
        with c.stream("GET", f"/v1/runs/{run['id']}/stream", headers=H) as s:
            text = "".join(s.iter_text())
        assert "event: run.completed" in text and "event: end" in text

        st = c.get(f"/v1/runs/{run['id']}/state", headers=H, params={"step": 0}).json()
        assert st["state"]["subquestions"]
        fork = c.post(
            f"/v1/runs/{run['id']}/fork", headers=H, json={"step": 0, "state_patch": {"require_approval": False}}
        ).json()
        forked = wait_for(c, fork["id"], lambda x: x["status"] == "completed")
        assert forked["output"]["published_to"] and forked["labels"]["forked_from"] == run["id"]

        saga = c.post(
            "/v1/runs",
            headers=H,
            json={
                "workflow": "order_saga",
                "input": {"order_id": "Z", "sku": "S", "amount": 10, "ship_timeout_s": 600},
                "wait_seconds": 10,
            },
        ).json()
        assert saga["status"] == "waiting"
        assert c.post(f"/v1/runs/{saga['id']}/signals/interrupt:x", headers=H, json={}).status_code == 400
        c.post(f"/v1/runs/{saga['id']}/signals/shipped", headers=H, json={"payload": {"tracking": "T1"}})
        assert wait_for(c, saga["id"], lambda x: x["status"] == "completed")["output"]["status"] == "completed"

        slow = c.post(
            "/v1/runs",
            headers=H,
            json={"workflow": "order_saga", "input": {"order_id": "Y", "sku": "S", "amount": 10}, "wait_seconds": 10},
        ).json()
        assert c.post(f"/v1/runs/{slow['id']}/cancel", headers=H, json={}).json()["status"] == "cancelled"

        listing = c.get("/v1/runs", headers=H, params={"limit": 2}).json()
        assert len(listing["runs"]) == 2 and listing["next"]
        assert "conductor_runs_started_total" in c.get("/metrics").text
        assert c.get("/.well-known/agent-card.json").json()["name"] == "conductor"
        assert c.post("/a2a", json={}).status_code == 401


def test_mcp_endpoint_requires_auth(tmp_path: Any) -> None:
    with client(tmp_path) as c:
        assert c.post("/mcp/", json={}).status_code == 401
        init = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "1"},
            },
        }
        r = c.post("/mcp/", headers={**H, "Accept": "application/json, text/event-stream"}, json=init)
        assert r.status_code == 200
        assert "conductor" in r.text and json is not None
