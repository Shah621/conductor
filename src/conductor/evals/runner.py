"""Run an evaluation suite: k trials per task against a fresh environment, interrupts auto-resolved by
policy, deterministic graders plus an optional LLM judge; reports pass^k / pass@k, cost and latency."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from conductor import serde
from conductor.durable import events as ev
from conductor.durable.engine import Engine
from conductor.evals import metrics
from conductor.evals.envs.helpdesk import HelpdeskEnv
from conductor.evals.graders import Grade, TrialRecord, deterministic_grades, judge_grade
from conductor.evals.spec import ApprovalRule, EvalSuite, EvalTask
from conductor.runtime import Services


@dataclass
class TrialResult:
    task_id: str
    trial: int
    run_id: str
    passed: bool
    grades: list[Grade]
    cost_usd: float
    duration_s: float
    llm_calls: int
    tool_calls: list[str]
    status: str
    error: str | None = None


@dataclass
class EvalReport:
    suite: str
    workflow: str
    trials: int
    results: list[TrialResult] = field(default_factory=list)

    def by_task(self) -> dict[str, list[TrialResult]]:
        out: dict[str, list[TrialResult]] = {}
        for r in self.results:
            out.setdefault(r.task_id, []).append(r)
        return out

    def summary(self) -> dict[str, Any]:
        tasks = self.by_task()
        ks = range(1, self.trials + 1)
        pass_hat = {
            k: metrics.mean([metrics.pass_hat_k(len(v), sum(r.passed for r in v), k) for v in tasks.values()])
            for k in ks
        }
        pass_at = {
            k: metrics.mean([metrics.pass_at_k(len(v), sum(r.passed for r in v), k) for v in tasks.values()])
            for k in ks
        }
        n = len(self.results)
        succ = sum(r.passed for r in self.results)
        lo, hi = metrics.wilson_interval(succ, n)
        durations = [r.duration_s for r in self.results]
        return {
            "suite": self.suite,
            "workflow": self.workflow,
            "tasks": len(tasks),
            "trials_per_task": self.trials,
            "success_rate": succ / n if n else 0.0,
            "success_rate_ci95": [lo, hi],
            "pass_hat_k": pass_hat,
            "pass_at_k": pass_at,
            "mean_cost_usd": metrics.mean([r.cost_usd for r in self.results]),
            "total_cost_usd": sum(r.cost_usd for r in self.results),
            "p50_duration_s": metrics.percentile(durations, 0.5),
            "p95_duration_s": metrics.percentile(durations, 0.95),
            "mean_llm_calls": metrics.mean([float(r.llm_calls) for r in self.results]),
        }

    def to_json(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "results": [r.__dict__ | {"grades": [g.__dict__ for g in r.grades]} for r in self.results],
        }

    def to_markdown(self) -> str:
        s = self.summary()
        lines = [
            f"# Eval: {self.suite} ({self.workflow})",
            "",
            f"{s['tasks']} tasks x {self.trials} trials · success {s['success_rate']:.1%} "
            f"(95% CI {s['success_rate_ci95'][0]:.1%}-{s['success_rate_ci95'][1]:.1%}) · "
            f"total cost ${s['total_cost_usd']:.4f} · p50 {s['p50_duration_s']:.2f}s",
            "",
            "| k | pass^k (all k succeed) | pass@k (any succeeds) |",
            "|---|---|---|",
        ]
        for k in range(1, self.trials + 1):
            lines.append(f"| {k} | {s['pass_hat_k'][k]:.3f} | {s['pass_at_k'][k]:.3f} |")
        lines += ["", "| task | passed | failing checks |", "|---|---|---|"]
        for task_id, rs in self.by_task().items():
            failing = sorted({g.name for r in rs for g in r.grades if not g.passed})
            lines.append(f"| {task_id} | {sum(r.passed for r in rs)}/{len(rs)} | {', '.join(failing) or '-'} |")
        return "\n".join(lines) + "\n"


def _decide(rules: list[ApprovalRule], interrupt: dict[str, Any]) -> Any:
    value = interrupt.get("value") or {}
    tools = [c.get("tool") for c in value.get("calls", [])] if isinstance(value, dict) else []
    for rule in rules:
        if rule.kind and rule.kind != interrupt.get("kind"):
            continue
        if rule.tool and rule.tool not in tools:
            continue
        if rule.decision == "approve":
            return {"approved": True, "action": "retry"}
        return {"approved": False, "reason": rule.reason, "feedback": rule.reason}
    return {"approved": True}


class EvalRunner:
    def __init__(self, engine: Engine) -> None:
        self.base = engine

    def _trial_engine(self, env: HelpdeskEnv | None) -> Engine:
        base = self.base.services
        services = Services(
            provider=base.provider,
            providers=base.providers,
            pricing=base.pricing,
            sandbox=base.sandbox,
            mcp=base.mcp,
            default_model=base.default_model,
            resources={"helpdesk": env} if env is not None else {},
        )
        return Engine(self.base.store, self.base.registry, services, self.base.settings, self.base.metrics)

    async def run_trial(self, suite: EvalSuite, task: EvalTask, trial: int) -> TrialResult:
        env = HelpdeskEnv(":memory:", seed=task.env_seed) if suite.env == "helpdesk" else None
        engine = self._trial_engine(env)
        started = time.perf_counter()
        try:
            rec = await engine.start_run(
                suite.workflow,
                task.input,
                budget=suite.budget,
                labels={"eval": suite.name, "task": task.id, "trial": str(trial)},
            )
            rec = await engine.run_inline(rec.id, max_timer_wait=5.0)
            for _ in range(suite.max_interrupt_rounds):
                if rec.status != ev.WAITING or not rec.pending_interrupts:
                    break
                for i in rec.pending_interrupts:
                    await engine.resolve_interrupt(rec.id, i["interrupt_id"], _decide(suite.approvals, i))
                rec = await engine.run_inline(rec.id, max_timer_wait=5.0)
            events = await engine.store.load_events(rec.id)
            record = TrialRecord.build(rec, events, env.snapshot() if env else None, time.perf_counter() - started)
            grades = deterministic_grades(task.expect, record)
            if task.expect.judge:
                grades.append(
                    await judge_grade(
                        engine.services.model_provider(suite.judge_model),
                        suite.judge_model,
                        task.expect.judge,
                        task.input,
                        record,
                    )
                )
            return TrialResult(
                task.id,
                trial,
                rec.id,
                all(g.passed for g in grades),
                grades,
                float(rec.usage.get("cost_usd", 0.0)),
                record.duration_s,
                int(rec.usage.get("llm_calls", 0)),
                record.tool_calls,
                rec.status,
                None if rec.error is None else serde.dumps(rec.error),
            )
        except Exception as exc:
            return TrialResult(
                task.id,
                trial,
                "",
                False,
                [Grade("exception", False, str(exc))],
                0.0,
                time.perf_counter() - started,
                0,
                [],
                "error",
                str(exc),
            )

    async def run(self, suite: EvalSuite, *, trials: int | None = None, tasks: list[str] | None = None) -> EvalReport:
        k = trials or suite.trials
        report = EvalReport(suite.name, suite.workflow, k)
        sem = asyncio.Semaphore(suite.concurrency)
        selected = [t for t in suite.tasks if not tasks or t.id in tasks]

        async def one(task: EvalTask, i: int) -> TrialResult:
            async with sem:
                return await self.run_trial(suite, task, i)

        report.results = list(await asyncio.gather(*(one(t, i) for t in selected for i in range(k))))
        return report


def write_report(report: EvalReport, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = report.suite.replace("/", "_")
    js, md = out / f"{stem}.json", out / f"{stem}.md"
    js.write_text(serde.dumps(report.to_json()))
    md.write_text(report.to_markdown())
    return js, md
