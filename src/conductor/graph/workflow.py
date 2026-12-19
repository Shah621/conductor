"""Compiled, executable workflow: pure state-transition logic used by the durable engine."""

from __future__ import annotations

import inspect
import typing
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from conductor.errors import GraphError, InvalidUpdateError
from conductor.graph.builder import END, START, JoinSpec, NodeSpec, RouterSpec
from conductor.graph.reducers import Reducer, replace
from conductor.graph.types import Command, Send, TaskSpec
from conductor.serde import stable_hash, to_jsonable


@dataclass
class TaskOutcome:
    """What a finished task contributes to the step barrier."""

    writes: dict[str, Any] = field(default_factory=dict)
    goto: list[str] = field(default_factory=list)
    sends: list[dict[str, Any]] = field(default_factory=list)


def _reducers_for(model: type[BaseModel]) -> dict[str, Reducer]:
    hints = typing.get_type_hints(model, include_extras=True)
    out: dict[str, Reducer] = {}
    for name in model.model_fields:
        reducer: Reducer = replace
        hint = hints.get(name)
        if typing.get_origin(hint) is typing.Annotated:
            for meta in typing.get_args(hint)[1:]:
                if isinstance(meta, Reducer):
                    reducer = meta
        out[name] = reducer
    return out


@dataclass
class Workflow:
    name: str
    version: str
    description: str
    state_model: type[BaseModel]
    nodes: dict[str, NodeSpec]
    edges: dict[str, list[str]]
    routers: dict[str, list[RouterSpec]]
    joins: list[JoinSpec]
    max_steps: int = 50
    output_fn: Callable[[Any], Any] | None = None
    input_schema: type[BaseModel] | None = None
    a2a: bool = False
    tags: list[str] = field(default_factory=list)
    examples: list[dict[str, Any]] = field(default_factory=list)
    interrupt_before: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.reducers = _reducers_for(self.state_model)

    # ------------------------------------------------------------------ identity
    @property
    def key(self) -> str:
        return f"{self.name}@{self.version}"

    @property
    def graph_hash(self) -> str:
        """Structural fingerprint recorded on every run. A changed graph under the same version is flagged."""
        return stable_hash(
            {
                "nodes": sorted(self.nodes),
                "edges": {k: sorted(v) for k, v in sorted(self.edges.items())},
                "routers": {
                    k: [sorted((r.path_map or {}).items()) for r in v] for k, v in sorted(self.routers.items())
                },
                "joins": sorted([[*j.sources, j.target] for j in self.joins]),
                "state": sorted(self.state_model.model_fields),
                "version": self.version,
            }
        )

    # ------------------------------------------------------------------ state
    def initial_state(self, run_input: dict[str, Any]) -> dict[str, Any]:
        data = run_input
        if self.input_schema is not None:
            data = self.input_schema.model_validate(run_input).model_dump(mode="json")
        try:
            return self.state_model.model_validate(data).model_dump(mode="json")
        except ValidationError as exc:
            raise InvalidUpdateError(f"input does not match the state of {self.name!r}: {exc}") from exc

    def typed_state(self, state: dict[str, Any]) -> BaseModel:
        return self.state_model.model_validate(state)

    def input_json_schema(self) -> dict[str, Any]:
        return (self.input_schema or self.state_model).model_json_schema()

    def apply_writes(self, state: dict[str, Any], writes: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
        """Apply the writes of one step in the given (task) order, through each field's reducer."""
        new = dict(state)
        replaced: dict[str, tuple[str, Any]] = {}
        for task_id, update in writes:
            for key, value in update.items():
                if key not in self.reducers:
                    raise InvalidUpdateError(f"task {task_id} wrote unknown state key {key!r}")
                reducer = self.reducers[key]
                if reducer is replace and key in replaced and replaced[key][1] != value:
                    raise InvalidUpdateError(
                        f"conflicting writes to {key!r} in one step from {replaced[key][0]} and {task_id}; "
                        "annotate the field with a reducer (append, merge, ...) to combine parallel writes"
                    )
                replaced[key] = (task_id, value)
                new[key] = reducer(new.get(key), value)
        try:
            return self.state_model.model_validate(new).model_dump(mode="json")
        except ValidationError as exc:
            raise InvalidUpdateError(f"state update produced an invalid state: {exc}") from exc

    def output(self, state: dict[str, Any]) -> Any:
        if self.output_fn is None:
            return state
        return to_jsonable(self.output_fn(self.typed_state(state)))

    # ------------------------------------------------------------------ node results
    def normalise_result(self, node: str, result: Any) -> TaskOutcome:
        if result is None:
            return TaskOutcome()
        if isinstance(result, Command):
            outcome = TaskOutcome(writes=self._writes(node, result.update or {}))
            gotos = result.goto if isinstance(result.goto, list) else ([result.goto] if result.goto else [])
            for g in gotos:
                if isinstance(g, Send):
                    outcome.sends.append({"node": self._check_target(g.node), "arg": to_jsonable(g.arg)})
                elif g != END:
                    outcome.goto.append(self._check_target(g))
            return outcome
        if isinstance(result, BaseModel):
            return TaskOutcome(writes=self._writes(node, result.model_dump(mode="json", exclude_unset=True)))
        if isinstance(result, dict):
            return TaskOutcome(writes=self._writes(node, result))
        raise InvalidUpdateError(f"node {node!r} returned {type(result).__name__}; expected dict, Command or None")

    def _writes(self, node: str, update: dict[str, Any]) -> dict[str, Any]:
        unknown = set(update) - set(self.reducers)
        if unknown:
            raise InvalidUpdateError(f"node {node!r} wrote unknown state keys {sorted(unknown)}")
        return {k: to_jsonable(v) for k, v in update.items()}

    def _check_target(self, node: str) -> str:
        if node not in self.nodes:
            raise GraphError(f"goto/send target {node!r} is not a node of {self.name!r}")
        return node

    # ------------------------------------------------------------------ scheduling
    def first_tasks(self, state: dict[str, Any]) -> list[TaskSpec]:
        tasks, _ = self._schedule(0, state, [(START, TaskOutcome())], {})
        return tasks

    def next_tasks(
        self,
        step: int,
        state: dict[str, Any],
        completed: list[tuple[TaskSpec, TaskOutcome]],
        barriers: dict[str, list[str]],
    ) -> tuple[list[TaskSpec], dict[str, list[str]]]:
        return self._schedule(step, state, [(t.node, o) for t, o in completed], barriers)

    def _schedule(
        self,
        step: int,
        state: dict[str, Any],
        finished: list[tuple[str, TaskOutcome]],
        barriers: dict[str, list[str]],
    ) -> tuple[list[TaskSpec], dict[str, list[str]]]:
        triggers: dict[str, list[str]] = {}
        sends: list[tuple[str, Any]] = []
        barriers = {k: list(v) for k, v in barriers.items()}
        typed: BaseModel | None = None

        def trigger(target: str, source: str) -> None:
            if target == END:
                return
            triggers.setdefault(target, [])
            if source not in triggers[target]:
                triggers[target].append(source)

        for node, outcome in finished:
            for target in self.edges.get(node, []):
                trigger(target, node)
            for target in outcome.goto:
                trigger(target, node)
            for s in outcome.sends:
                sends.append((s["node"], s["arg"]))
            for router in self.routers.get(node, []):
                if typed is None:
                    typed = self.typed_state(state)
                for item in self._route(router, typed):
                    if isinstance(item, Send):
                        sends.append((self._check_target(item.node), to_jsonable(item.arg)))
                    else:
                        trigger(item, node)
            for join in self.joins:
                if node in join.sources:
                    seen = barriers.setdefault(join.target, [])
                    if node not in seen:
                        seen.append(node)
                    if all(src in seen for src in join.sources):
                        barriers.pop(join.target, None)
                        for src in join.sources:
                            trigger(join.target, src)

        tasks = [TaskSpec(id=f"{step}:{node}", node=node, triggers=srcs) for node, srcs in sorted(triggers.items())]
        for i, (node, arg) in enumerate(sends):
            tasks.append(TaskSpec(id=f"{step}:{node}#{i}", node=node, arg=arg, has_arg=True, triggers=["send"]))
        return tasks, barriers

    def _route(self, router: RouterSpec, state: BaseModel) -> list[str | Send]:
        result = router.fn(state)
        if inspect.isawaitable(result):
            raise GraphError("routers must be synchronous and deterministic; do I/O inside nodes instead")
        items = result if isinstance(result, list) else [result]
        out: list[str | Send] = []
        for item in items:
            if item is None or item == END:
                continue
            if isinstance(item, Send):
                out.append(item)
                continue
            key = str(item)
            target = router.path_map.get(key, None) if router.path_map is not None else key
            if target is None:
                raise GraphError(f"router on {router.source!r} returned {key!r}, which is not in its path map")
            if target != END:
                out.append(self._check_target(target))
        return out

    # ------------------------------------------------------------------ introspection
    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "graph_hash": self.graph_hash,
            "nodes": [{"name": n.name, "description": n.description} for n in self.nodes.values()],
            "input_schema": self.input_json_schema(),
            "a2a": self.a2a,
            "tags": self.tags,
            "examples": self.examples,
            "mermaid": self.mermaid(),
        }

    def mermaid(self) -> str:
        def nid(n: str) -> str:
            return {START: "START", END: "END"}.get(n, n.replace("-", "_"))

        lines = ["flowchart TD", "    START([start])", "    END([end])"]
        lines += [f"    {nid(n)}[{n}]" for n in self.nodes]
        for src, targets in self.edges.items():
            lines += [f"    {nid(src)} --> {nid(t)}" for t in targets]
        for src, routers in self.routers.items():
            for r in routers:
                if r.path_map:
                    lines += [f"    {nid(src)} -.{k}.-> {nid(v)}" for k, v in r.path_map.items()]
                else:
                    lines.append(f"    {nid(src)} -.route.-> {nid(src)}_router{{{{router}}}}")
        for j in self.joins:
            lines += [f"    {nid(s)} ==> {nid(j.target)}" for s in j.sources]
        return "\n".join(lines)
