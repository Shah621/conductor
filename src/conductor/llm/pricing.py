"""USD prices per million tokens (Claude API first-party rates, December 2026).

Cache writes cost 1.25x input for the 5-minute TTL and 2x for the 1-hour TTL. Override or extend the
table with a YAML file (`CONDUCTOR_PRICING_FILE`) when prices change; budgets read from here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None

    def cache_read_rate(self) -> float:
        return self.cache_read if self.cache_read is not None else self.input * 0.1


DEFAULT_PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.0, 40.0, 0.20),
    "claude-fable-5-1": Price(10.0, 50.0, 0.25),
    "claude-fable-5": Price(10.0, 50.0),
    "claude-opus-5-5": Price(4.0, 20.0, 0.20),
    "claude-opus-5": Price(5.0, 25.0),
    "claude-opus-4-8": Price(5.0, 25.0),
    "claude-opus-4-7": Price(5.0, 25.0),
    "claude-opus-4-6": Price(5.0, 25.0),
    "claude-sonnet-5-5": Price(2.0, 10.0, 0.10),
    "claude-sonnet-5": Price(2.0, 10.0),
    "claude-sonnet-4-6": Price(3.0, 15.0),
    "claude-haiku-5-5": Price(0.10, 0.50),
    "claude-haiku-4-5": Price(1.0, 5.0),
}
FALLBACK_PRICE = Price(4.0, 20.0, 0.20)


class PriceTable:
    def __init__(self, prices: dict[str, Price] | None = None) -> None:
        self.prices = dict(DEFAULT_PRICES if prices is None else prices)

    @classmethod
    def load(cls, path: str | None) -> PriceTable:
        table = cls()
        if path:
            raw: dict[str, Any] = yaml.safe_load(Path(path).read_text()) or {}
            for model, p in raw.items():
                table.prices[model] = Price(float(p["input"]), float(p["output"]), p.get("cache_read"))
        return table

    def get(self, model: str) -> Price:
        if model in self.prices:
            return self.prices[model]
        for name, price in self.prices.items():  # tolerate provider prefixes like "anthropic.claude-..."
            if model.endswith(name):
                return price
        return FALLBACK_PRICE

    def cost(
        self,
        model: str,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        cache_ttl: str = "5m",
    ) -> float:
        p = self.get(model)
        write_mult = 2.0 if cache_ttl == "1h" else 1.25
        return (
            input_tokens * p.input
            + output_tokens * p.output
            + cache_read_tokens * p.cache_read_rate()
            + cache_write_tokens * p.input * write_mult
        ) / 1_000_000

    def max_cost(self, model: str, *, input_tokens: int, max_output_tokens: int) -> float:
        """Worst case for a call: every input token written to cache at the 1h rate (upper bound)."""
        p = self.get(model)
        return (input_tokens * p.input * 2.0 + max_output_tokens * p.output) / 1_000_000

    def affordable_output_tokens(self, model: str, *, budget_usd: float, input_tokens: int) -> int:
        p = self.get(model)
        left = budget_usd - input_tokens * p.input * 2.0 / 1_000_000
        return max(0, int(left * 1_000_000 / p.output))
