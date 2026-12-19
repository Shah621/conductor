"""State channel reducers.

A field annotated with a reducer combines writes instead of overwriting:

    class State(BaseModel):
        findings: Annotated[list[str], append] = []
        notes: Annotated[dict[str, str], merge] = {}

Within one superstep, writes are applied in task order (sorted by task id), so the result never depends
on which parallel task finished first. Plain fields use `replace`, and two tasks writing different values
to the same plain field in one step is an error rather than a silent race.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Reducer:
    name: str
    fn: Callable[[Any, Any], Any]
    commutative: bool = False

    def __call__(self, current: Any, update: Any) -> Any:
        return self.fn(current, update)


def _replace(_current: Any, update: Any) -> Any:
    return update


def _append(current: Any, update: Any) -> Any:
    items = update if isinstance(update, list) else [update]
    return [*(current or []), *items]


def _merge(current: Any, update: Any) -> Any:
    if not isinstance(update, dict):
        raise TypeError("merge reducer expects a dict update")
    return {**(current or {}), **update}


def _add(current: Any, update: Any) -> Any:
    return (current or 0) + update


def _union(current: Any, update: Any) -> Any:
    items = update if isinstance(update, (list, set, tuple)) else [update]
    out = list(current or [])
    for item in items:
        if item not in out:
            out.append(item)
    return out


def _messages(current: Any, update: Any) -> Any:
    """Append chat messages; a message whose `id` matches an existing one replaces it in place."""
    items = update if isinstance(update, list) else [update]
    out = list(current or [])
    index = {m.get("id"): i for i, m in enumerate(out) if isinstance(m, dict) and m.get("id")}
    for msg in items:
        mid = msg.get("id") if isinstance(msg, dict) else None
        if mid and mid in index:
            out[index[mid]] = msg
        else:
            if mid:
                index[mid] = len(out)
            out.append(msg)
    return out


replace = Reducer("replace", _replace)
append = Reducer("append", _append)
merge = Reducer("merge", _merge)
add = Reducer("add", _add, commutative=True)
union = Reducer("union", _union)
messages = Reducer("messages", _messages)
