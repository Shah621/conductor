from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from conductor.evals import metrics
from conductor.evals.graders import in_order, subset_match
from conductor.evals.runner import EvalRunner, write_report
from conductor.evals.spec import EvalSuite
from conductor.llm.scripted import ScriptedProvider
from conductor.sandbox.process import ProcessSandbox
from conductor.workflows import support
from tests.conftest import example_policies, make_engine

ROOT = Path(__file__).resolve().parents[2]


async def test_process_sandbox_runs_and_limits() -> None:
    sb = ProcessSandbox(timeout=3, memory_mb=256)
    r = await sb.run_python("import os\nopen('out/a.txt','w').write('hi')\nprint(sum(range(10)))")
    assert r.ok and r.stdout.strip() == "45" and r.files == {"a.txt": "hi"}
    r = await sb.run_python("while True: pass", timeout=0.5)
    assert r.timed_out and not r.ok
    r = await sb.run_python("x = bytearray(1024 * 1024 * 1024)")
    assert r.exit_code != 0 and "MemoryError" in r.stderr
    r = await sb.run_python("raise SystemExit(3)")
    assert r.exit_code == 3
    with pytest.raises(ValueError, match="escapes"):
        await sb.run_python("print(1)", files={"../evil": "x"})


def test_metrics() -> None:
    assert metrics.pass_hat_k(4, 4, 4) == 1.0
    assert metrics.pass_hat_k(4, 2, 2) == pytest.approx(1 / 6)
    assert metrics.pass_at_k(4, 2, 2) == pytest.approx(5 / 6)
    assert metrics.pass_at_k(4, 0, 1) == 0.0
    lo, hi = metrics.wilson_interval(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0
    assert subset_match({"a": {"b": 1.0}}, {"a": {"b": 1, "c": 2}}) == []
    assert subset_match({"a": 1}, {"a": 2})
    assert in_order(["x", "z"], ["x", "y", "z"]) and not in_order(["z", "x"], ["x", "y", "z"])


async def test_helpdesk_suite_offline(store: Any, tmp_path: Path) -> None:
    suite = EvalSuite.load(ROOT / "configs/evals/helpdesk.yaml")
    eng = make_engine(store, support.workflows(), provider=ScriptedProvider(example_policies()))
    report = await EvalRunner(eng).run(suite, trials=2)
    summary = report.summary()
    failing = {r.task_id: [g for g in r.grades if not g.passed] for r in report.results if not r.passed}
    assert summary["success_rate"] == 1.0, failing
    assert summary["pass_hat_k"][2] == 1.0
    js, md = write_report(report, tmp_path)
    assert "pass^k" in md.read_text() and js.exists()
