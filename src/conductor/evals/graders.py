"""Graders: deterministic outcome checks first, an LLM judge only for what code cannot check."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from conductor import serde
from conductor.durable import events as ev
from conductor.durable.events import StoredEvent
from conductor.durable.store.base import RunRecord
from conductor.evals.spec import Expectations
from conductor.llm.types import LLMRequest, ModelProvider


@dataclass
class Grade:
    name: str
    passed: bool
    detail: str = ""


@dataclass
class TrialRecord:
    run: RunRecord
    events: list[StoredEvent]
    env_snapshot: dict[str, Any] | None
    tool_calls: list[str] = field(default_factory=list)
    duration_s: float = 0.0

    @classmethod
    def build(
        cls, run: RunRecord, events: list[StoredEvent], env_snapshot: dict[str, Any] | None, duration_s: float
    ) -> TrialRecord:
        calls = [
            e.data["name"].removeprefix("tool:")
            for e in events
            if e.type in (ev.ACTIVITY_COMPLETED, ev.ACTIVITY_FAILED) and e.data.get("kind") == "tool"
        ]
        return cls(run, events, env_snapshot, calls, duration_s)

    @property
    def output_text(self) -> str:
        out = self.run.output
        return out if isinstance(out, str) else serde.dumps(out)


def subset_match(expected: Any, actual: Any, path: str = "") -> list[str]:
    """Differences where `actual` does not contain `expected` (dicts recursively, numbers with tolerance)."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return [f"{path or '<root>'}: expected an object"]
        diffs = []
        for k, v in expected.items():
            if k not in actual:
                diffs.append(f"{path}/{k}: missing")
            else:
                diffs += subset_match(v, actual[k], f"{path}/{k}")
        return diffs
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return [] if abs(expected - actual) <= 1e-6 * max(1.0, abs(expected)) else [f"{path}: {actual} != {expected}"]
    return [] if expected == actual else [f"{path}: {actual!r} != {expected!r}"]


def in_order(expected: list[str], actual: list[str]) -> bool:
    it = iter(actual)
    return all(any(a == e for a in it) for e in expected)


def deterministic_grades(exp: Expectations, t: TrialRecord) -> list[Grade]:
    grades = [Grade("status", t.run.status == exp.status, f"run {t.run.status}")]
    if exp.final_state is not None:
        diffs = subset_match(exp.final_state, t.env_snapshot or {})
        grades.append(Grade("final_state", not diffs, "; ".join(diffs[:5])))
    for name in exp.tools_called:
        grades.append(Grade(f"called:{name}", name in t.tool_calls, ""))
    for name in exp.tools_not_called:
        grades.append(Grade(f"not_called:{name}", name not in t.tool_calls, ""))
    if exp.trajectory is not None:
        grades.append(Grade("trajectory", in_order(exp.trajectory, t.tool_calls), " -> ".join(t.tool_calls)))
    text = t.output_text.lower()
    for s in exp.output_contains:
        grades.append(Grade(f"contains:{s}", s.lower() in text, ""))
    if exp.output_regex:
        grades.append(Grade("regex", re.search(exp.output_regex, t.output_text) is not None, exp.output_regex))
    if exp.max_cost_usd is not None:
        cost = float(t.run.usage.get("cost_usd", 0.0))
        grades.append(Grade("cost", cost <= exp.max_cost_usd, f"${cost:.4f}"))
    return grades


JUDGE_SCHEMA = {
    "type": "object",
    "properties": {"pass": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["pass", "reason"],
    "additionalProperties": False,
}


async def judge_grade(provider: ModelProvider, model: str, rubric: str, task_input: Any, t: TrialRecord) -> Grade:
    req = LLMRequest(
        model=model,
        system="You grade the output of an AI workflow against a rubric. Be strict: pass only if every "
        "criterion is clearly met. Judge the outcome, not the style.",
        messages=[
            {
                "role": "user",
                "content": f"Rubric:\n{rubric}\n\nTask input:\n{serde.dumps(task_input)}\n\n"
                f"Workflow output:\n{t.output_text[:20000]}",
            }
        ],
        output_schema=JUDGE_SCHEMA,
        max_tokens=4000,
        effort="low",
        metadata={"agent": "eval_judge"},
    )
    resp = await provider.complete(req)
    try:
        verdict = serde.loads(resp.text)
        return Grade("judge", bool(verdict["pass"]), str(verdict.get("reason", ""))[:300])
    except (ValueError, KeyError, TypeError):
        return Grade("judge", False, f"unparseable verdict: {resp.text[:200]}")


def offline_judge(req: LLMRequest) -> Any:
    """Scripted judge for offline runs: passes when every 'quoted' term of the rubric appears in the output."""
    text = req.messages[-1]["content"]
    rubric, _, rest = text.partition("\n\nTask input:")
    output = rest.split("Workflow output:\n", 1)[-1].lower()
    terms = re.findall(r"'([^']+)'", rubric)
    ok = all(term.lower() in output for term in terms) if terms else bool(output.strip())
    return {"pass": ok, "reason": "offline keyword judge"}
