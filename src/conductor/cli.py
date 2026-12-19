"""Command-line interface: `conductor --help`."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.table import Table

from conductor import serde
from conductor.durable import events as ev
from conductor.settings import Settings, get_settings

app = typer.Typer(
    help="conductor: durable multi-agent orchestration.", no_args_is_help=True, pretty_exceptions_show_locals=False
)
runs_app = typer.Typer(help="Inspect and control runs (directly against the database).", no_args_is_help=True)
mcp_app = typer.Typer(help="Model Context Protocol servers.", no_args_is_help=True)
app.add_typer(runs_app, name="runs")
app.add_typer(mcp_app, name="mcp")
console = Console()


def _settings(db: str | None = None) -> Settings:
    s = get_settings()
    if db:
        s = s.model_copy(update={"database_url": db})
    return s


async def _engine(settings: Settings) -> Any:
    from conductor.observability.logging import setup_logging
    from conductor.server.app import build_engine

    setup_logging(settings.log_level, settings.log_json)
    engine = build_engine(settings)
    await engine.store.open()
    await engine.store.migrate()
    return engine


def _load_input(value: str) -> dict[str, Any]:
    if value.startswith("@"):
        value = Path(value[1:]).read_text()
    data = json.loads(value)
    if not isinstance(data, dict):
        raise typer.BadParameter("input must be a JSON object")
    return data


# ------------------------------------------------------------------------------- servers
@app.command()
def serve(
    host: str = "0.0.0.0",  # noqa: S104 - container default
    port: int = 8000,
    embedded_worker: Annotated[bool | None, typer.Option(help="Also run a worker in the API process.")] = None,
) -> None:
    """Run the HTTP API (and optionally an embedded worker)."""
    import uvicorn

    from conductor.server.app import create_app

    uvicorn.run(
        create_app(get_settings(), embedded_worker=embedded_worker),
        host=host,
        port=port,
        proxy_headers=True,
        log_level="info",
    )


@app.command()
def worker(
    concurrency: Annotated[int | None, typer.Option(help="Concurrent activations.")] = None,
    metrics_port: Annotated[int | None, typer.Option(help="Prometheus port (0 = off).")] = None,
) -> None:
    """Run a worker that executes runs from the queue."""
    from prometheus_client import start_http_server

    from conductor.observability.tracing import setup_tracing
    from conductor.worker import Worker

    settings = get_settings()

    async def main() -> None:
        setup_tracing(settings.service_name + "-worker", settings.otel_endpoint)
        engine = await _engine(settings)
        port = settings.worker_metrics_port if metrics_port is None else metrics_port
        if port:
            start_http_server(port, registry=engine.metrics.registry)
        w = Worker(engine, concurrency=concurrency or settings.worker_concurrency, poll_interval=settings.poll_interval)
        w.install_signal_handlers()
        try:
            await w.run()
        finally:
            await engine.services.aclose()
            await engine.store.close()

    asyncio.run(main())


@app.command()
def migrate(db: Annotated[str | None, typer.Option(help="Database URL.")] = None) -> None:
    """Create or upgrade the database schema."""

    async def main() -> None:
        engine = await _engine(_settings(db))
        await engine.store.close()
        console.print(f"[green]schema ready[/] at {_settings(db).database_url}")

    asyncio.run(main())


@app.command()
def workflows(
    mermaid: Annotated[str | None, typer.Option(help="Print the Mermaid diagram of one workflow.")] = None,
) -> None:
    """List registered workflows."""
    from conductor.durable.registry import WorkflowRegistry

    reg = WorkflowRegistry().load_modules(get_settings().workflow_module_list)
    if mermaid:
        console.print(reg.get(mermaid).mermaid())
        return
    t = Table("workflow", "version", "nodes", "a2a", "description")
    for wf in reg.latest():
        t.add_row(wf.name, wf.version, str(len(wf.nodes)), "yes" if wf.a2a else "", wf.description)
    console.print(t)


# ------------------------------------------------------------------------------- running inline
def _print_event(e: ev.StoredEvent) -> None:
    d = e.data
    if e.type == ev.ACTIVITY_COMPLETED:
        cost = (d.get("usage") or {}).get("cost_usd")
        extra = f" ${cost:.5f}" if cost else ""
        console.print(f"  [dim]#{e.seq}[/] [cyan]{d['name']}[/] [dim]{d.get('duration_ms', 0)} ms{extra}[/]")
    elif e.type == ev.STEP_STARTED:
        console.print(f"[bold]step {d['step']}[/]: " + ", ".join(t["node"] for t in d["tasks"]))
    elif e.type in (ev.TASK_FAILED, ev.ACTIVITY_FAILED):
        console.print(f"  [red]#{e.seq} {e.type}[/] {d.get('error')}")
    elif e.type == ev.TASK_INTERRUPTED:
        console.print(f"  [magenta]#{e.seq} waiting for input[/] ({d.get('kind')}) in {d['task_id']}")
    elif e.type in (ev.RUN_COMPLETED, ev.RUN_FAILED, ev.RUN_CANCELLED):
        console.print(f"[bold]{e.type}[/]")


def _ask(interrupt: dict[str, Any], auto: str | None) -> Any:
    value = interrupt.get("value")
    if auto == "approve":
        return {"approved": True, "action": "retry"}
    if auto == "reject":
        return {"approved": False, "reason": "rejected from the CLI"}
    console.print(f"\n[magenta bold]Input needed[/] ({interrupt['kind']}) in node [bold]{interrupt['node']}[/]:")
    console.print_json(serde.dumps(value))
    answer = typer.prompt("Approve? [y/n] or a JSON answer", default="y")
    if answer.strip().lower() in ("y", "yes"):
        return {"approved": True, "action": "retry"}
    if answer.strip().lower() in ("n", "no"):
        reason = typer.prompt("Reason / feedback", default="")
        return {"approved": False, "reason": reason, "feedback": reason}
    return json.loads(answer)


@app.command()
def run(
    workflow: str,
    input: Annotated[str, typer.Option("--input", "-i", help="JSON object or @file.json")] = "{}",
    db: Annotated[str | None, typer.Option(help="Database URL (default: settings).")] = None,
    approve_all: Annotated[bool, typer.Option(help="Approve every interrupt automatically.")] = False,
    reject_all: Annotated[bool, typer.Option(help="Reject every interrupt automatically.")] = False,
    max_cost_usd: Annotated[float | None, typer.Option(help="Hard spend limit for this run.")] = None,
) -> None:
    """Run a workflow in this process, printing its event log; ask for decisions on the terminal."""
    settings = _settings(db)
    auto = "approve" if approve_all else "reject" if reject_all else None

    async def main() -> None:
        engine = await _engine(settings)
        try:
            budget = {"max_cost_usd": max_cost_usd} if max_cost_usd else None
            rec = await engine.start_run(workflow, _load_input(input), budget=budget, labels={"source": "cli"})
            console.print(f"run [bold]{rec.id}[/] ({rec.workflow}@{rec.version})")
            seen = 0
            while True:
                task = asyncio.create_task(engine.run_inline(rec.id, max_timer_wait=60))
                while not task.done():
                    await asyncio.wait({task}, timeout=0.2)
                    for e in await engine.store.load_events(rec.id, seen):
                        seen = e.seq
                        _print_event(e)
                rec = task.result()
                for e in await engine.store.load_events(rec.id, seen):
                    seen = e.seq
                    _print_event(e)
                if rec.status == ev.WAITING and rec.pending_interrupts:
                    for i in rec.pending_interrupts:
                        await engine.resolve_interrupt(rec.id, i["interrupt_id"], _ask(i, auto))
                    continue
                break
            console.print(f"\nstatus: [bold]{rec.status}[/]   usage: {serde.dumps(rec.usage)}")
            if rec.status == ev.WAITING:
                console.print("[yellow]the run is waiting for a signal or timer; it will continue on a worker[/]")
            console.print_json(serde.dumps(rec.output if rec.output is not None else rec.error))
        finally:
            await engine.services.aclose()
            await engine.store.close()

    asyncio.run(main())


# ------------------------------------------------------------------------------- runs
def _with_engine(db: str | None, fn: Any) -> Any:
    async def main() -> Any:
        engine = await _engine(_settings(db))
        try:
            return await fn(engine)
        finally:
            await engine.services.aclose()
            await engine.store.close()

    return asyncio.run(main())


@runs_app.command("list")
def runs_list(
    status: str | None = None,
    workflow: str | None = None,
    limit: int = 20,
    db: Annotated[str | None, typer.Option()] = None,
) -> None:
    """List recent runs."""

    async def fn(engine: Any) -> None:
        t = Table("id", "workflow", "status", "cost $", "llm", "created")
        for r in await engine.store.list_runs(status=status, workflow=workflow, limit=limit):
            t.add_row(
                r.id,
                r.workflow,
                r.status,
                f"{r.usage.get('cost_usd', 0):.4f}",
                str(r.usage.get("llm_calls", 0)),
                r.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            )
        console.print(t)

    _with_engine(db, fn)


@runs_app.command("show")
def runs_show(run_id: str, db: Annotated[str | None, typer.Option()] = None) -> None:
    """Show one run (status, output, pending interrupts)."""

    async def fn(engine: Any) -> None:
        rec = await engine.store.get_run(run_id)
        if rec is None:
            raise typer.Exit(code=1)
        console.print_json(serde.dumps(rec.to_json()))

    _with_engine(db, fn)


@runs_app.command("events")
def runs_events(run_id: str, after: int = 0, db: Annotated[str | None, typer.Option()] = None) -> None:
    """Print a run's event log."""

    async def fn(engine: Any) -> None:
        for e in await engine.store.load_events(run_id, after):
            _print_event(e)

    _with_engine(db, fn)


@runs_app.command("resolve")
def runs_resolve(
    run_id: str, interrupt_id: str, value: str = '{"approved": true}', db: Annotated[str | None, typer.Option()] = None
) -> None:
    """Answer a pending interrupt (a worker continues the run)."""
    _with_engine(db, lambda e: e.resolve_interrupt(run_id, interrupt_id, json.loads(value)))
    console.print("[green]resolved[/]")


@runs_app.command("signal")
def runs_signal(
    run_id: str, name: str, payload: str = "null", db: Annotated[str | None, typer.Option()] = None
) -> None:
    """Send a signal to a run."""
    _with_engine(db, lambda e: e.signal(run_id, name, json.loads(payload)))
    console.print("[green]sent[/]")


@runs_app.command("cancel")
def runs_cancel(run_id: str, db: Annotated[str | None, typer.Option()] = None) -> None:
    """Cancel a run and its children."""
    rec = _with_engine(db, lambda e: e.cancel(run_id, "cancelled from the CLI"))
    console.print(f"{rec.id}: {rec.status} (cancel requested: {rec.cancel_requested})")


@runs_app.command("fork")
def runs_fork(
    run_id: str, step: int | None = None, patch: str | None = None, db: Annotated[str | None, typer.Option()] = None
) -> None:
    """Fork a run from a checkpoint, optionally patching its state."""
    rec = _with_engine(db, lambda e: e.fork(run_id, step=step, state_patch=json.loads(patch) if patch else None))
    console.print(f"forked: [bold]{rec.id}[/]")


# ------------------------------------------------------------------------------- evals
@app.command("eval")
def eval_cmd(
    suite: Path,
    trials: Annotated[int | None, typer.Option(help="Override trials per task (k).")] = None,
    task: Annotated[list[str] | None, typer.Option(help="Only these task ids.")] = None,
    out: Annotated[Path, typer.Option(help="Report directory.")] = Path("reports"),
    min_pass_hat_1: Annotated[float | None, typer.Option(help="Fail (exit 1) below this pass^1.")] = None,
) -> None:
    """Run an evaluation suite (pass^k, pass@k, cost, latency) and write JSON + Markdown reports."""
    from conductor.evals.runner import EvalRunner, write_report
    from conductor.evals.spec import EvalSuite

    spec = EvalSuite.load(suite)
    settings = _settings("sqlite://:memory:")

    async def main() -> Any:
        engine = await _engine(settings)
        try:
            return await EvalRunner(engine).run(spec, trials=trials, tasks=task)
        finally:
            await engine.services.aclose()
            await engine.store.close()

    report = asyncio.run(main())
    js, md = write_report(report, out)
    console.print(md.read_text())
    console.print(f"reports: {js} {md}")
    if min_pass_hat_1 is not None and report.summary()["pass_hat_k"][1] < min_pass_hat_1:
        raise typer.Exit(code=1)


# ------------------------------------------------------------------------------- MCP & mocks
@mcp_app.command("serve")
def mcp_serve(with_worker: Annotated[bool, typer.Option(help="Run a worker in-process.")] = True) -> None:
    """Expose conductor as an MCP server over stdio (for Claude Desktop / Claude Code)."""
    from conductor.mcp.server import build_conductor_mcp
    from conductor.worker import Worker

    settings = get_settings().model_copy(update={"log_level": "WARNING"})

    async def main() -> None:
        engine = await _engine(settings)
        server = build_conductor_mcp(engine)
        tasks = []
        if with_worker:
            tasks.append(asyncio.create_task(Worker(engine, concurrency=settings.worker_concurrency).run()))
        try:
            await server.run_stdio_async()
        finally:
            for t in tasks:
                t.cancel()
            await engine.services.aclose()
            await engine.store.close()

    asyncio.run(main())


@mcp_app.command("demo-server")
def mcp_demo_server() -> None:
    """Run the bundled knowledge-base MCP server over stdio."""
    from conductor.mcp.demo_server import main

    main()


@app.command("mock-anthropic")
def mock_anthropic(host: str = "127.0.0.1", port: int = 9000) -> None:
    """Serve a local mock of the Claude Messages API driven by the workflows' scripted policies."""
    import uvicorn

    from conductor.llm.mock_anthropic import create_mock_anthropic_app
    from conductor.runtime import collect_scripted_policies

    policies = collect_scripted_policies(get_settings().workflow_module_list)
    uvicorn.run(create_mock_anthropic_app(policies), host=host, port=port, log_level="warning")


@app.command()
def version() -> None:
    """Print the version."""
    from conductor import __version__

    console.print(__version__)


def main() -> None:  # pragma: no cover
    app(prog_name="conductor")


if __name__ == "__main__":  # pragma: no cover
    main()
