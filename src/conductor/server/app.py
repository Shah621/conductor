"""HTTP API: runs, live event streams, approvals inbox, time travel, plus A2A and MCP endpoints."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
from collections.abc import AsyncIterator
from importlib import resources
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from mcp.server.transport_security import TransportSecuritySettings
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sse_starlette.sse import EventSourceResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from conductor import serde
from conductor.durable import events as ev
from conductor.durable.budget import Budget
from conductor.durable.engine import Engine, EngineSettings
from conductor.durable.registry import WorkflowRegistry
from conductor.durable.store import open_store
from conductor.durable.store.base import RunRecord
from conductor.errors import (
    InvalidUpdateError,
    RunNotFoundError,
    RunStateError,
    WorkflowNotFoundError,
)
from conductor.observability.logging import setup_logging
from conductor.observability.tracing import setup_tracing
from conductor.runtime import Services
from conductor.server.schemas import CancelIn, ForkIn, ResolveIn, SignalIn, StartRun, StatePatchIn
from conductor.settings import Settings, get_settings
from conductor.worker import Worker

log = logging.getLogger("conductor.api")


def build_engine(settings: Settings, services: Services | None = None) -> Engine:
    store = open_store(settings.database_url)
    registry = WorkflowRegistry().load_modules(settings.workflow_module_list)
    return Engine(
        store,
        registry,
        services or Services.from_settings(settings),
        EngineSettings(
            lease_ttl=settings.lease_ttl,
            max_crashes=settings.max_crashes,
            default_budget=Budget(max_cost_usd=settings.default_max_cost_usd),
            precise_token_counting=settings.precise_token_counting,
        ),
    )


class _ProtocolAuth:
    """Bearer-key check in front of the mounted A2A JSON-RPC and MCP apps (agent cards stay public)."""

    def __init__(self, app: ASGIApp, settings: Settings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] == "http" and (path.startswith("/mcp") or path == "/a2a") and not self.settings.auth_disabled:
            headers = dict(scope.get("headers") or [])
            token = headers.get(b"authorization", b"").decode().removeprefix("Bearer ").strip()
            if _tenant_for(self.settings, token) is None:
                resp = JSONResponse({"detail": "invalid or missing API key"}, status_code=401)
                await resp(scope, receive, send)
                return
        await self.app(scope, receive, send)


def _tenant_for(settings: Settings, token: str) -> str | None:
    for key, tenant in settings.api_key_map.items():
        if token and hmac.compare_digest(key.encode(), token.encode()):
            return tenant
    return None


def get_engine(request: Request) -> Engine:
    return request.app.state.engine


def get_tenant(request: Request, authorization: Annotated[str | None, Header()] = None) -> str:
    settings: Settings = request.app.state.settings
    if settings.auth_disabled:
        return "default"
    token = (authorization or "").removeprefix("Bearer ").strip()
    found = _tenant_for(settings, token)
    if found is None:
        raise HTTPException(401, "invalid or missing API key", headers={"WWW-Authenticate": "Bearer"})
    return found


Eng = Annotated[Engine, Depends(get_engine)]
Tenant = Annotated[str, Depends(get_tenant)]


def create_app(
    settings: Settings | None = None, *, engine: Engine | None = None, embedded_worker: bool | None = None
) -> FastAPI:
    settings = settings or get_settings()
    run_worker = settings.embedded_worker if embedded_worker is None else embedded_worker

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_logging(settings.log_level, settings.log_json)
        setup_tracing(settings.service_name + "-api", settings.otel_endpoint)
        eng = engine or build_engine(settings)
        await eng.store.open()
        await eng.store.migrate()
        app.state.engine = eng
        from conductor.a2a.server import build_a2a_routes
        from conductor.mcp.server import build_conductor_mcp

        mcp_server = build_conductor_mcp(eng)
        hosts = [h.strip() for h in settings.mcp_allowed_hosts.split(",") if h.strip()]
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=bool(hosts),
            allowed_hosts=hosts,
            allowed_origins=[f"http://{h}" for h in hosts] + [f"https://{h}" for h in hosts],
        )
        mcp_app = mcp_server.streamable_http_app(
            streamable_http_path="/", stateless_http=True, transport_security=security
        )
        app.mount("/mcp", mcp_app)
        app.router.routes.extend(build_a2a_routes(eng, settings.public_url))
        worker_task = None
        if run_worker:
            worker = Worker(eng, concurrency=settings.worker_concurrency, poll_interval=settings.poll_interval)
            app.state.worker = worker
            worker_task = asyncio.create_task(worker.run())
        if not settings.api_key_map and not settings.auth_disabled:
            log.warning("no API keys configured (CONDUCTOR_API_KEYS): every API call will be rejected")
        async with mcp_server.session_manager.run():
            try:
                yield
            finally:
                if worker_task is not None:
                    app.state.worker.stop()
                    with contextlib.suppress(Exception):
                        await asyncio.wait_for(worker_task, timeout=30)
                await eng.services.aclose()
                await eng.store.close()

    app = FastAPI(
        title="conductor",
        version="1.0.0",
        description="Durable multi-agent orchestration API.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware, allow_origins=settings.cors_origins.split(","), allow_methods=["*"], allow_headers=["*"]
        )
    app.add_middleware(_ProtocolAuth, settings=settings)

    @app.exception_handler(RunNotFoundError)
    async def _nf(_: Request, exc: RunNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": f"run {exc} not found"}, status_code=404)

    @app.exception_handler(WorkflowNotFoundError)
    async def _wnf(_: Request, exc: WorkflowNotFoundError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(RunStateError)
    async def _conflict(_: Request, exc: RunStateError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(InvalidUpdateError)
    async def _invalid(_: Request, exc: InvalidUpdateError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=422)

    # ------------------------------------------------------------------ health & metrics
    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    async def readyz(engine: Eng) -> dict[str, Any]:
        return {"status": "ready", "runs": await engine.store.queue_stats()}

    @app.get("/metrics", include_in_schema=False)
    async def metrics(engine: Eng) -> Response:
        engine.metrics.set_queue(await engine.store.queue_stats())
        return Response(generate_latest(engine.metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    async def ui() -> HTMLResponse:
        return HTMLResponse(resources.files("conductor.ui").joinpath("index.html").read_text())

    # ------------------------------------------------------------------ workflows
    @app.get("/v1/workflows")
    async def list_workflows(engine: Eng, _t: Tenant) -> list[dict[str, Any]]:
        return [wf.describe() for wf in engine.registry.latest()]

    @app.get("/v1/workflows/{name}")
    async def get_workflow(name: str, engine: Eng, _t: Tenant, version: str | None = None) -> dict[str, Any]:
        return engine.registry.get(name, version).describe()

    # ------------------------------------------------------------------ runs
    async def _view(engine: Engine, rec: RunRecord) -> dict[str, Any]:
        return rec.to_json()

    @app.post("/v1/runs", status_code=201)
    async def start_run(
        body: StartRun,
        engine: Eng,
        t: Tenant,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
    ) -> dict[str, Any]:
        rec = await engine.start_run(
            body.workflow,
            body.input,
            version=body.version,
            idempotency_key=body.idempotency_key or idempotency_key,
            budget=body.budget.model_dump(exclude_none=True) if body.budget else None,
            labels=body.labels,
            tenant=t,
            priority=body.priority,
        )
        if body.wait_seconds > 0:
            rec = await _wait_settled(engine, rec.id, body.wait_seconds)
        return await _view(engine, rec)

    @app.get("/v1/runs")
    async def list_runs(
        engine: Eng,
        t: Tenant,
        status: str | None = None,
        workflow: str | None = None,
        limit: Annotated[int, Query(ge=1, le=500)] = 50,
        before: str | None = None,
    ) -> dict[str, Any]:
        runs = await engine.store.list_runs(tenant=t, status=status, workflow=workflow, limit=limit, before=before)
        return {"runs": [r.to_json() for r in runs], "next": runs[-1].id if len(runs) == limit else None}

    async def _get(engine: Engine, run_id: str, t: str) -> RunRecord:
        rec = await engine.store.get_run(run_id, t)
        if rec is None:
            raise RunNotFoundError(run_id)
        return rec

    @app.get("/v1/runs/{run_id}")
    async def get_run(run_id: str, engine: Eng, t: Tenant) -> dict[str, Any]:
        return await _view(engine, await _get(engine, run_id, t))

    @app.get("/v1/runs/{run_id}/children")
    async def children(run_id: str, engine: Eng, t: Tenant) -> list[dict[str, Any]]:
        await _get(engine, run_id, t)
        return [r.to_json() for r in await engine.store.list_runs(parent_id=run_id, tenant=t, limit=500)]

    @app.get("/v1/runs/{run_id}/events")
    async def events(
        run_id: str,
        engine: Eng,
        t: Tenant,
        after: Annotated[int, Query(ge=0)] = 0,
        limit: Annotated[int, Query(ge=1, le=5000)] = 1000,
    ) -> list[dict[str, Any]]:
        await _get(engine, run_id, t)
        return [e.to_json() for e in await engine.store.load_events(run_id, after, limit)]

    @app.get("/v1/runs/{run_id}/stream")
    async def stream(
        run_id: str,
        request: Request,
        engine: Eng,
        t: Tenant,
        after: Annotated[int, Query(ge=0)] = 0,
        last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    ) -> EventSourceResponse:
        await _get(engine, run_id, t)
        cursor = int(last_event_id) if last_event_id and last_event_id.isdigit() else after

        async def gen() -> AsyncIterator[dict[str, Any]]:
            nonlocal cursor
            async with engine.live.subscribe(run_id) as live:
                while not await request.is_disconnected():
                    batch = await engine.store.load_events(run_id, cursor, 500)
                    for e in batch:
                        cursor = e.seq
                        yield {"id": str(e.seq), "event": e.type, "data": serde.dumps(e.to_json())}
                    while not live.empty():
                        yield {"event": "llm.delta", "data": serde.dumps(live.get_nowait())}
                    if batch:
                        continue
                    rec = await engine.store.get_run(run_id)
                    if rec is None or (rec.status in ev.TERMINAL and rec.last_seq <= cursor):
                        yield {"event": "end", "data": serde.dumps({"status": rec.status if rec else "missing"})}
                        return
                    await engine.store.wait_for_run_change(run_id, cursor, timeout=0.5 if live.empty() else 0.05)

        return EventSourceResponse(gen(), ping=15)

    @app.get("/v1/runs/{run_id}/state")
    async def state(run_id: str, engine: Eng, t: Tenant, step: int | None = None) -> dict[str, Any]:
        return await engine.state_at(run_id, step, t)

    @app.patch("/v1/runs/{run_id}/state")
    async def patch_state(run_id: str, body: StatePatchIn, engine: Eng, t: Tenant) -> dict[str, Any]:
        seq = await engine.update_state(run_id, body.patch, t)
        return {"ok": True, "seq": seq}

    @app.post("/v1/runs/{run_id}/signals/{name}")
    async def signal(run_id: str, name: str, body: SignalIn, engine: Eng, t: Tenant) -> dict[str, Any]:
        if name.startswith(("interrupt:", "child:")):
            raise HTTPException(400, "reserved signal name")
        return {"ok": True, "seq": await engine.signal(run_id, name, body.payload, t)}

    @app.post("/v1/runs/{run_id}/interrupts/{interrupt_id}/resolve")
    async def resolve(run_id: str, interrupt_id: str, body: ResolveIn, engine: Eng, t: Tenant) -> dict[str, Any]:
        return {"ok": True, "seq": await engine.resolve_interrupt(run_id, interrupt_id, body.value, t)}

    @app.get("/v1/interrupts")
    async def inbox(engine: Eng, t: Tenant) -> list[dict[str, Any]]:
        runs = await engine.store.waiting_for_input(t)
        return [
            {
                "run_id": r.id,
                "workflow": r.workflow,
                "updated_at": r.updated_at.isoformat(),
                "interrupts": r.pending_interrupts,
            }
            for r in runs
        ]

    @app.post("/v1/runs/{run_id}/cancel")
    async def cancel(run_id: str, engine: Eng, t: Tenant, body: CancelIn | None = None) -> dict[str, Any]:
        rec = await engine.cancel(run_id, (body or CancelIn()).reason, t)
        return rec.to_json()

    @app.post("/v1/runs/{run_id}/fork", status_code=201)
    async def fork(run_id: str, body: ForkIn, engine: Eng, t: Tenant) -> dict[str, Any]:
        rec = await engine.fork(run_id, step=body.step, state_patch=body.state_patch, tenant=t)
        return rec.to_json()

    @app.get("/v1/stats")
    async def stats(engine: Eng, _t: Tenant) -> dict[str, Any]:
        return {"runs": await engine.store.queue_stats(), "workflows": engine.registry.keys()}

    return app


async def _wait_settled(engine: Engine, run_id: str, timeout: float) -> RunRecord:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while True:
        rec = await engine.store.get_run(run_id)
        assert rec is not None
        if rec.status in ev.TERMINAL or (rec.status == ev.WAITING and (rec.pending_interrupts or rec.wake_at is None)):
            return rec
        remaining = deadline - loop.time()
        if remaining <= 0:
            return rec
        await engine.store.wait_for_run_change(run_id, rec.last_seq, timeout=min(remaining, 2.0))


def app_factory() -> FastAPI:
    """`uvicorn --factory conductor.server.app:app_factory`."""
    return create_app()
