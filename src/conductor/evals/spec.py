from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class ApprovalRule(BaseModel):
    tool: str | None = None  # tool name for tool approvals; None matches any interrupt
    kind: str | None = None
    decision: Literal["approve", "reject"] = "approve"
    reason: str = "rejected by evaluation policy"


class Expectations(BaseModel):
    final_state: dict[str, Any] | None = Field(default=None, description="Subset the env snapshot must match.")
    tools_called: list[str] = Field(default_factory=list)
    tools_not_called: list[str] = Field(default_factory=list)
    trajectory: list[str] | None = Field(default=None, description="Tool names that must appear in this order.")
    output_contains: list[str] = Field(default_factory=list)
    output_regex: str | None = None
    status: str = "completed"
    max_cost_usd: float | None = None
    judge: str | None = Field(default=None, description="Rubric for an LLM judge.")


class EvalTask(BaseModel):
    id: str
    input: dict[str, Any]
    expect: Expectations = Field(default_factory=Expectations)
    env_seed: dict[str, Any] | None = None
    tags: list[str] = Field(default_factory=list)


class EvalSuite(BaseModel):
    name: str
    workflow: str
    trials: int = Field(default=3, ge=1, le=64)
    concurrency: int = Field(default=4, ge=1, le=64)
    env: Literal["none", "helpdesk"] = "none"
    approvals: list[ApprovalRule] = Field(default_factory=lambda: [ApprovalRule()])
    budget: dict[str, Any] | None = None
    judge_model: str = "claude-opus-5-5"
    max_interrupt_rounds: int = 10
    tasks: list[EvalTask]

    @classmethod
    def load(cls, path: str | Path) -> EvalSuite:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
