"""Run budgets: hard limits on spend, tokens, calls, steps and wall-clock time.

Spend is reconstructed from the event log on every activation, so limits hold across crashes and
workers. Concurrent LLM calls inside one step *reserve* their worst-case cost before calling, so parallel
branches cannot jointly overshoot the dollar limit, and each call's `max_tokens` is capped to what the
remaining budget can pay for.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import asdict, dataclass
from typing import Any

from conductor.durable.history import Usage
from conductor.errors import BudgetExceededError


@dataclass
class Budget:
    max_cost_usd: float | None = None
    max_tokens: int | None = None
    max_llm_calls: int | None = None
    max_tool_calls: int | None = None
    max_steps: int | None = None
    max_duration_s: float | None = None
    soft_limit: float = 0.8  # fraction at which agents are told to wrap up

    @classmethod
    def from_json(cls, data: dict[str, Any] | None) -> Budget:
        if not data:
            return cls()
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}

    def merged(self, other: Budget | None) -> Budget:
        if other is None:
            return self
        out = Budget(**asdict(self))
        out.soft_limit = other.soft_limit
        for k, v in asdict(other).items():
            if v is not None and k != "soft_limit":
                mine = getattr(out, k)
                setattr(out, k, v if mine is None else min(mine, v))
        return out


@dataclass
class Reservation:
    cost_usd: float
    tokens: int


class BudgetTracker:
    def __init__(self, budget: Budget, usage: Usage, *, steps_completed: int, started_at: float) -> None:
        self.budget = budget
        self.usage = usage
        self.steps_completed = steps_completed
        self.started_at = started_at
        self._reserved_usd = 0.0
        self._reserved_tokens = 0
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ views
    @property
    def remaining_usd(self) -> float | None:
        if self.budget.max_cost_usd is None:
            return None
        return self.budget.max_cost_usd - self.usage.cost_usd - self._reserved_usd

    @property
    def remaining_tokens(self) -> int | None:
        if self.budget.max_tokens is None:
            return None
        return self.budget.max_tokens - self.usage.input_tokens - self.usage.output_tokens - self._reserved_tokens

    def fraction_used(self) -> float:
        b, u = self.budget, self.usage
        fractions = [0.0]
        if b.max_cost_usd:
            fractions.append(u.cost_usd / b.max_cost_usd)
        if b.max_tokens:
            fractions.append((u.input_tokens + u.output_tokens) / b.max_tokens)
        if b.max_llm_calls:
            fractions.append(u.llm_calls / b.max_llm_calls)
        if b.max_tool_calls:
            fractions.append(u.tool_calls / b.max_tool_calls)
        if b.max_duration_s:
            fractions.append((time.time() - self.started_at) / b.max_duration_s)
        return max(fractions)

    @property
    def wrap_up(self) -> bool:
        """True once any dimension crossed the soft limit: agents should finish with what they have."""
        return self.fraction_used() >= self.budget.soft_limit

    # ------------------------------------------------------------------ checks
    def _fail(self, limit: str, spent: float, maximum: float) -> None:
        raise BudgetExceededError(
            f"budget exceeded: {limit} {spent:g} >= {maximum:g}", limit=limit, spent=spent, maximum=maximum
        )

    def check_time(self) -> None:
        if self.budget.max_duration_s is not None:
            elapsed = time.time() - self.started_at
            if elapsed >= self.budget.max_duration_s:
                self._fail("duration_s", elapsed, self.budget.max_duration_s)

    def check_step(self) -> None:
        self.check_time()
        if self.budget.max_steps is not None and self.steps_completed >= self.budget.max_steps:
            self._fail("steps", self.steps_completed, self.budget.max_steps)

    def check_tool_call(self) -> None:
        self.check_time()
        if self.budget.max_tool_calls is not None and self.usage.tool_calls >= self.budget.max_tool_calls:
            self._fail("tool_calls", self.usage.tool_calls, self.budget.max_tool_calls)

    async def reserve_llm(self, *, min_cost_usd: float, max_cost_usd: float, tokens: int) -> Reservation:
        """Reserve the worst-case cost of one call. Fails if even the minimum (the input) is unaffordable."""
        async with self._lock:
            self.check_time()
            b = self.budget
            if b.max_llm_calls is not None and self.usage.llm_calls >= b.max_llm_calls:
                self._fail("llm_calls", self.usage.llm_calls, b.max_llm_calls)
            rem_usd = self.remaining_usd
            if rem_usd is not None and rem_usd < min_cost_usd:
                self._fail("cost_usd", self.usage.cost_usd + self._reserved_usd, b.max_cost_usd or 0.0)
            rem_tok = self.remaining_tokens
            if rem_tok is not None and rem_tok <= 0:
                self._fail("tokens", self.usage.input_tokens + self.usage.output_tokens, b.max_tokens or 0)
            cost = max_cost_usd if rem_usd is None else min(max_cost_usd, rem_usd)
            tok = tokens if rem_tok is None else min(tokens, rem_tok)
            self._reserved_usd += cost
            self._reserved_tokens += tok
            return Reservation(cost_usd=cost, tokens=tok)

    async def release(self, reservation: Reservation) -> None:
        async with self._lock:
            self._reserved_usd -= reservation.cost_usd
            self._reserved_tokens -= reservation.tokens

    def record(self, usage: dict[str, Any]) -> None:
        self.usage.add(usage)
