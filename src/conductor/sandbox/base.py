from __future__ import annotations

import abc
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    exit_code: int | None
    timed_out: bool = False
    duration_ms: float = 0.0
    files: dict[str, str] = field(default_factory=dict)  # small text files the code wrote to ./out/
    truncated: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


class Sandbox(abc.ABC):
    """Runs untrusted (model-written) Python with time, memory, output and network limits."""

    name: str = "sandbox"

    @abc.abstractmethod
    async def run_python(
        self, code: str, *, files: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult: ...
