"""Prometheus metrics (one registry per process; workers expose it on their own port)."""

from __future__ import annotations

from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        r = self.registry
        self.runs_started = Counter("conductor_runs_started_total", "Runs started", ["workflow"], registry=r)
        self.runs_finished = Counter(
            "conductor_runs_finished_total", "Runs that reached a terminal state", ["workflow", "status"], registry=r
        )
        self.steps = Counter("conductor_steps_total", "Supersteps committed", ["workflow"], registry=r)
        self.activities = Histogram(
            "conductor_activity_seconds",
            "Duration of executed (not replayed) activities",
            ["kind"],
            buckets=(0.005, 0.02, 0.1, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300),
            registry=r,
        )
        self.llm_tokens = Counter("conductor_llm_tokens_total", "LLM tokens", ["model", "type"], registry=r)
        self.llm_cost = Counter("conductor_llm_cost_usd_total", "LLM spend in USD", ["model"], registry=r)
        self.llm_calls = Counter("conductor_llm_calls_total", "LLM calls", ["model"], registry=r)
        self.leases_lost = Counter("conductor_leases_lost_total", "Activations that lost their lease", registry=r)
        self.claims = Counter("conductor_claims_total", "Runs claimed by workers", registry=r)
        self.active = Gauge("conductor_worker_active_activations", "Activations in progress", registry=r)
        self.queue = Gauge("conductor_runs", "Runs by status (sampled)", ["status"], registry=r)

    def run_started(self, workflow: str) -> None:
        self.runs_started.labels(workflow).inc()

    def run_finished(self, workflow: str, status: str) -> None:
        self.runs_finished.labels(workflow, status).inc()

    def step(self, workflow: str) -> None:
        self.steps.labels(workflow).inc()

    def activity(self, kind: str, seconds: float) -> None:
        self.activities.labels(kind).observe(seconds)

    def llm_call(self, model: str, usage: Any, cost: float) -> None:
        self.llm_calls.labels(model).inc()
        self.llm_cost.labels(model).inc(cost)
        for typ, n in (
            ("input", usage.input_tokens),
            ("output", usage.output_tokens),
            ("cache_read", usage.cache_read_tokens),
            ("cache_write", usage.cache_write_tokens),
        ):
            if n:
                self.llm_tokens.labels(model, typ).inc(n)

    def lease_lost(self) -> None:
        self.leases_lost.inc()

    def claimed(self) -> None:
        self.claims.inc()

    def set_queue(self, stats: dict[str, int]) -> None:
        for status, n in stats.items():
            self.queue.labels(status).set(n)


METRICS = Metrics()
