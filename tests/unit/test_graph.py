from __future__ import annotations

from typing import Annotated, Any

import pytest
from pydantic import BaseModel, Field

from conductor.errors import GraphError, InvalidUpdateError
from conductor.graph import END, START, Command, Graph, Send, add, append, merge, messages, union
from conductor.graph.workflow import TaskOutcome


class S(BaseModel):
    x: int = 0
    items: Annotated[list[str], append] = Field(default_factory=list)
    notes: Annotated[dict[str, Any], merge] = Field(default_factory=dict)
    total: Annotated[int, add] = 0


def _noop(state: S) -> None:
    return None


def test_reducers() -> None:
    assert append([1], 2) == [1, 2]
    assert append([1], [2, 3]) == [1, 2, 3]
    assert merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}
    assert add(None, 3) == 3
    assert union([1, 2], [2, 3]) == [1, 2, 3]
    out = messages([{"id": "a", "v": 1}, {"v": 2}], [{"id": "a", "v": 9}, {"id": "b"}])
    assert out == [{"id": "a", "v": 9}, {"v": 2}, {"id": "b"}]


def test_apply_writes_reducers_and_conflicts() -> None:
    g = Graph(S, name="t")
    g.add_node("a", _noop)
    g.add_edge(START, "a")
    wf = g.compile()
    state = wf.initial_state({})
    new = wf.apply_writes(state, [("1", {"items": ["p"], "total": 2}), ("2", {"items": ["q"], "total": 3})])
    assert new["items"] == ["p", "q"] and new["total"] == 5
    assert wf.apply_writes(state, [("1", {"x": 1}), ("2", {"x": 1})])["x"] == 1  # same value is fine
    with pytest.raises(InvalidUpdateError, match="conflicting writes"):
        wf.apply_writes(state, [("1", {"x": 1}), ("2", {"x": 2})])
    with pytest.raises(InvalidUpdateError, match="unknown"):
        wf.apply_writes(state, [("1", {"nope": 1})])
    with pytest.raises(InvalidUpdateError):
        wf.apply_writes(state, [("1", {"x": "not-an-int"})])


def test_scheduling_edges_routers_sends_joins() -> None:
    g = Graph(S, name="t")
    for n in ("a", "b", "c", "d", "w"):
        g.add_node(n, _noop)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("a", "c")
    g.add_edge(["b", "c"], "d")
    g.add_conditional_edges("d", lambda s: [Send("w", i) for i in range(s.x)])
    wf = g.compile()
    st = wf.initial_state({"x": 2})
    first = wf.first_tasks(st)
    assert [t.node for t in first] == ["a"]
    tasks, bar = wf.next_tasks(1, st, [(first[0], TaskOutcome())], {})
    assert [t.node for t in tasks] == ["b", "c"]
    # join fires only after both sources completed (possibly in different steps)
    t2, bar = wf.next_tasks(2, st, [(tasks[0], TaskOutcome())], bar)
    assert t2 == [] and bar == {"d": ["b"]}
    t3, bar = wf.next_tasks(3, st, [(tasks[1], TaskOutcome())], bar)
    assert [t.node for t in t3] == ["d"] and bar == {}
    t4, _ = wf.next_tasks(4, st, [(t3[0], TaskOutcome())], bar)
    assert [(t.node, t.arg) for t in t4] == [("w", 0), ("w", 1)]
    assert len({t.id for t in t4}) == 2


def test_command_goto_and_path_map() -> None:
    g = Graph(S, name="t")
    g.add_node("a", _noop)
    g.add_node("b", _noop)
    g.add_edge(START, "a")
    g.add_conditional_edges("a", lambda s: "go" if s.x else "stop", {"go": "b", "stop": END})
    wf = g.compile()
    out = wf.normalise_result("a", Command(update={"x": 1}, goto=["b", Send("b", {"k": 1}), END]))
    assert out.writes == {"x": 1} and out.goto == ["b"] and out.sends == [{"node": "b", "arg": {"k": 1}}]
    a = wf.first_tasks(wf.initial_state({}))[0]
    assert wf.next_tasks(1, wf.initial_state({}), [(a, TaskOutcome())], {})[0] == []
    assert [t.node for t in wf.next_tasks(1, wf.initial_state({"x": 1}), [(a, TaskOutcome())], {})[0]] == ["b"]
    with pytest.raises(InvalidUpdateError):
        wf.normalise_result("a", 42)


def test_validation_and_mermaid() -> None:
    g = Graph(S, name="t")
    g.add_node("a", _noop)
    with pytest.raises(GraphError, match="entry"):
        g.compile()
    g.add_edge(START, "a")
    g.add_edge("a", "missing")
    with pytest.raises(GraphError, match="unknown target"):
        g.compile()
    with pytest.raises(GraphError):
        Graph(S, name="t").add_node(END, _noop)
    g2 = Graph(S, name="t2")
    g2.add_node("a", _noop)
    g2.add_edge(START, "a")
    wf = g2.compile()
    assert "START --> a" in wf.mermaid()
    assert wf.graph_hash == g2.compile().graph_hash
