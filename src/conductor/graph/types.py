from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Send:
    """Schedule `node` in the next step with `arg` as its input (map / fan-out).

    Each `Send` becomes its own task, so N sends run N copies of the node in parallel.
    """

    node: str
    arg: Any = None


@dataclass
class Command:
    """Return from a node to update state *and* choose the next node(s) dynamically (handoffs)."""

    update: dict[str, Any] | None = None
    goto: str | Send | list[str | Send] | None = None


@dataclass
class TaskSpec:
    """A unit of work in one superstep. Serialised into the event log, so it must stay JSON-able."""

    id: str
    node: str
    arg: Any = None
    has_arg: bool = False
    triggers: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {"id": self.id, "node": self.node, "arg": self.arg, "has_arg": self.has_arg, "triggers": self.triggers}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> TaskSpec:
        return cls(
            id=data["id"],
            node=data["node"],
            arg=data.get("arg"),
            has_arg=bool(data.get("has_arg")),
            triggers=list(data.get("triggers", [])),
        )
