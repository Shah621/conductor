"""Graph builder: declare nodes and edges, then `compile()` into an executable `Workflow`."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

from conductor.errors import GraphError

START = "__start__"
END = "__end__"

S = TypeVar("S", bound=BaseModel)


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff with jitter. `retry_on` filters which exceptions are retried."""

    max_attempts: int = 3
    initial_interval: float = 0.5
    backoff: float = 2.0
    max_interval: float = 30.0
    jitter: float = 0.2
    retry_on: Callable[[BaseException], bool] | tuple[type[BaseException], ...] = (Exception,)

    def should_retry(self, exc: BaseException, attempt: int) -> bool:
        if attempt + 1 >= self.max_attempts:
            return False
        from conductor.errors import ActivityError, BudgetExceededError, NonDeterminismError, NonRetryableError

        if isinstance(exc, (NonRetryableError, BudgetExceededError, NonDeterminismError)):
            return False
        if isinstance(exc, ActivityError) and not exc.retryable:
            return False
        if callable(self.retry_on) and not isinstance(self.retry_on, tuple):
            return bool(self.retry_on(exc))
        return isinstance(exc, self.retry_on)

    def delay(self, attempt: int, rand: float = 0.5) -> float:
        base = min(self.max_interval, self.initial_interval * (self.backoff**attempt))
        return max(0.0, base * (1 + self.jitter * (2 * rand - 1)))


@dataclass
class NodeSpec:
    name: str
    fn: Callable[..., Any]
    retry: RetryPolicy | None = None
    timeout: float | None = None
    description: str = ""
    takes_ctx: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RouterSpec:
    source: str
    fn: Callable[[Any], Any]
    path_map: dict[str, str] | None = None


@dataclass(frozen=True)
class JoinSpec:
    sources: tuple[str, ...]
    target: str


class Graph(Generic[S]):
    """A state graph executed in supersteps (Pregel/BSP).

    Every step runs all triggered nodes concurrently; their writes are merged through the state's reducers
    at the step barrier, and the edges then decide the next step's nodes. The durable engine checkpoints
    every barrier and records every side effect inside a node, so a run survives process crashes.
    """

    def __init__(
        self,
        state: type[S],
        *,
        name: str,
        version: str = "1",
        description: str = "",
        max_steps: int = 50,
    ) -> None:
        if not (isinstance(state, type) and issubclass(state, BaseModel)):
            raise GraphError("state must be a pydantic BaseModel subclass")
        self.state = state
        self.name = name
        self.version = version
        self.description = description
        self.max_steps = max_steps
        self.nodes: dict[str, NodeSpec] = {}
        self.edges: dict[str, list[str]] = {}
        self.routers: dict[str, list[RouterSpec]] = {}
        self.joins: list[JoinSpec] = []

    # ------------------------------------------------------------------ declaration
    def add_node(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        retry: RetryPolicy | None = None,
        timeout: float | None = None,
        description: str = "",
        **metadata: Any,
    ) -> Graph[S]:
        if name in (START, END):
            raise GraphError(f"{name!r} is reserved")
        if name in self.nodes:
            raise GraphError(f"node {name!r} already exists")
        params = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        if not params:
            raise GraphError(f"node {name!r} must accept the state as its first argument")
        self.nodes[name] = NodeSpec(
            name=name,
            fn=fn,
            retry=retry,
            timeout=timeout,
            description=description or (inspect.getdoc(fn) or "").split("\n")[0],
            takes_ctx=len(params) >= 2,
            metadata=metadata,
        )
        return self

    def add_edge(self, source: str | Sequence[str], target: str) -> Graph[S]:
        if isinstance(source, str):
            self.edges.setdefault(source, [])
            if target not in self.edges[source]:
                self.edges[source].append(target)
        else:
            sources = tuple(source)
            if len(sources) < 2:
                raise GraphError("a join edge needs at least two sources")
            self.joins.append(JoinSpec(sources=sources, target=target))
        return self

    def add_conditional_edges(
        self,
        source: str,
        router: Callable[[Any], Any],
        path_map: dict[str, str] | Sequence[str] | None = None,
    ) -> Graph[S]:
        mapping: dict[str, str] | None
        if path_map is None:
            mapping = None
        elif isinstance(path_map, dict):
            mapping = dict(path_map)
        else:
            mapping = {p: p for p in path_map}
        self.routers.setdefault(source, []).append(RouterSpec(source=source, fn=router, path_map=mapping))
        return self

    def set_entry_point(self, node: str) -> Graph[S]:
        return self.add_edge(START, node)

    def set_finish_point(self, node: str) -> Graph[S]:
        return self.add_edge(node, END)

    # ------------------------------------------------------------------ compile
    def compile(
        self,
        *,
        output: Callable[[S], Any] | None = None,
        input_schema: type[BaseModel] | None = None,
        a2a: bool = False,
        tags: Sequence[str] = (),
        examples: Sequence[dict[str, Any]] = (),
        interrupt_before: Sequence[str] = (),
    ) -> Any:
        from conductor.graph.workflow import Workflow

        self._validate()
        return Workflow(
            name=self.name,
            version=self.version,
            description=self.description,
            state_model=self.state,
            nodes=dict(self.nodes),
            edges={k: list(v) for k, v in self.edges.items()},
            routers={k: list(v) for k, v in self.routers.items()},
            joins=list(self.joins),
            max_steps=self.max_steps,
            output_fn=output,
            input_schema=input_schema,
            a2a=a2a,
            tags=list(tags),
            examples=[dict(e) for e in examples],
            interrupt_before=set(interrupt_before),
        )

    def _validate(self) -> None:
        if START not in self.edges and START not in self.routers:
            raise GraphError(f"graph {self.name!r} has no entry point (add_edge(START, node))")
        known = set(self.nodes) | {END}
        for src, targets in self.edges.items():
            if src != START and src not in self.nodes:
                raise GraphError(f"edge source {src!r} is not a node")
            for t in targets:
                if t not in known:
                    raise GraphError(f"edge {src!r} -> {t!r}: unknown target")
        for src, routers in self.routers.items():
            if src != START and src not in self.nodes:
                raise GraphError(f"router source {src!r} is not a node")
            for r in routers:
                for t in (r.path_map or {}).values():
                    if t not in known:
                        raise GraphError(f"router on {src!r} maps to unknown node {t!r}")
        for j in self.joins:
            for s in j.sources:
                if s not in self.nodes:
                    raise GraphError(f"join source {s!r} is not a node")
            if j.target not in known:
                raise GraphError(f"join target {j.target!r} is not a node")
