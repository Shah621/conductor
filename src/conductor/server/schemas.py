from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class BudgetIn(BaseModel):
    max_cost_usd: float | None = Field(default=None, gt=0)
    max_tokens: int | None = Field(default=None, gt=0)
    max_llm_calls: int | None = Field(default=None, gt=0)
    max_tool_calls: int | None = Field(default=None, gt=0)
    max_steps: int | None = Field(default=None, gt=0)
    max_duration_s: float | None = Field(default=None, gt=0)


class StartRun(BaseModel):
    workflow: str
    input: dict[str, Any]
    version: str | None = None
    idempotency_key: str | None = Field(default=None, max_length=200)
    budget: BudgetIn | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    priority: int = Field(default=0, ge=-100, le=100)
    wait_seconds: float = Field(default=0.0, ge=0, le=300, description="Block until done or paused (or timeout).")


class SignalIn(BaseModel):
    payload: Any = None


class ResolveIn(BaseModel):
    value: Any = Field(description='The answer, e.g. {"approved": true}.')


class CancelIn(BaseModel):
    reason: str = "cancelled by user"


class ForkIn(BaseModel):
    step: int | None = Field(default=None, description="Checkpoint to fork from (None = from the start).")
    state_patch: dict[str, Any] | None = None


class StatePatchIn(BaseModel):
    patch: dict[str, Any]
