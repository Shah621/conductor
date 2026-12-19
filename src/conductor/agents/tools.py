"""Function tools: typed Python callables exposed to Claude.

`@tool` derives the JSON schema from the signature and docstring and validates every model-supplied input
with pydantic before the function runs. This matters because with eager input streaming the API no longer
validates tool inputs server-side.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, get_type_hints

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from conductor.errors import ToolInputError
from conductor.graph.builder import RetryPolicy

if TYPE_CHECKING:
    from conductor.durable.context import NodeContext
    from conductor.runtime import Services


@dataclass
class ToolContext:
    """Passed to tools that declare a `ToolContext` parameter."""

    node: NodeContext
    agent: str
    tool_use_id: str
    idempotency_key: str

    @property
    def services(self) -> Services:
        return self.node.services

    @property
    def run_id(self) -> str:
        return self.node.run_id


ApprovalRule = bool | Callable[[dict[str, Any]], bool]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Awaitable[Any] | Any]
    input_model: type[BaseModel] | None = None
    takes_ctx: str | None = None  # parameter name that receives the ToolContext
    requires_approval: ApprovalRule = False
    at_most_once: bool = False
    timeout: float | None = 120.0
    strict: bool = False
    max_result_chars: int = 20000
    retry: RetryPolicy | None = None
    kind: str = "function"
    metadata: dict[str, Any] = field(default_factory=dict)

    def definition(self) -> dict[str, Any]:
        d: dict[str, Any] = {"name": self.name, "description": self.description, "input_schema": self.input_schema}
        if self.strict:
            d["strict"] = True
        return d

    def validate(self, raw: Any) -> dict[str, Any]:
        if not isinstance(raw, dict):
            raise ToolInputError(f"tool input must be a JSON object, got {type(raw).__name__}")
        if self.input_model is None:
            import jsonschema

            errors = sorted(jsonschema.Draft202012Validator(self.input_schema).iter_errors(raw), key=str)
            if errors:
                raise ToolInputError(
                    "; ".join(f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in errors[:5])
                )
            return raw
        try:
            return self.input_model.model_validate(raw).model_dump(mode="python")
        except ValidationError as exc:
            raise ToolInputError(exc.json(include_url=False, include_context=False)) from exc

    def needs_approval(self, args: dict[str, Any]) -> bool:
        rule = self.requires_approval
        return bool(rule(args)) if callable(rule) else bool(rule)

    async def invoke(self, args: dict[str, Any], tctx: ToolContext) -> Any:
        kwargs = dict(args)
        if self.takes_ctx:
            kwargs[self.takes_ctx] = tctx
        result = self.fn(**kwargs)
        if inspect.isawaitable(result):
            result = await result
        return result


def _doc_params(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {param: description})."""
    if not doc:
        return "", {}
    parts = re.split(r"\n\s*(?:Args|Arguments|Parameters):\s*\n", doc, maxsplit=1)
    summary = parts[0].strip()
    params: dict[str, str] = {}
    if len(parts) > 1:
        current = None
        for line in parts[1].splitlines():
            if re.match(r"^\s*(Returns|Raises|Yields|Examples?):", line):
                break
            m = re.match(r"^\s*(\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$", line)
            if m:
                current = m.group(1)
                params[current] = m.group(2).strip()
            elif current and line.strip():
                params[current] += " " + line.strip()
    return summary, params


def _clean_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Drop pydantic's titles: tokens the model doesn't need."""
    if isinstance(schema, dict):
        return {k: _clean_schema(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_clean_schema(v) for v in schema]
    return schema


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Make a JSON schema compatible with strict tool use / structured outputs."""
    schema = _clean_schema(schema)

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            node = {k: walk(v) for k, v in node.items()}
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            node.pop("default", None)
            return node
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: ApprovalRule = False,
    at_most_once: bool = False,
    timeout: float | None = 120.0,
    strict: bool = False,
    max_result_chars: int = 20000,
    retry: RetryPolicy | None = None,
) -> Any:
    """Decorator turning a typed function into a `Tool`.

    @tool(requires_approval=lambda a: a["amount"] > 100)
    async def refund(order_id: str, amount: float, ctx: ToolContext) -> dict:
        '''Refund an order.

        Args:
            order_id: The order to refund.
            amount: Amount in USD.
        '''
    """

    def wrap(f: Callable[..., Any]) -> Tool:
        hints = get_type_hints(f)
        summary, docs = _doc_params(inspect.getdoc(f) or "")
        fields: dict[str, Any] = {}
        ctx_param = None
        for pname, param in inspect.signature(f).parameters.items():
            ann = hints.get(pname, Any)
            if ann is ToolContext or (isinstance(ann, type) and issubclass(ann, ToolContext)):
                ctx_param = pname
                continue
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[pname] = (ann, Field(default, description=docs.get(pname)))
        model = create_model(f"{f.__name__}_input", __config__=ConfigDict(extra="forbid"), **fields)
        schema = model.model_json_schema()
        schema = strict_schema(schema) if strict else _clean_schema(schema)
        schema.setdefault("properties", {})
        return Tool(
            name=name or f.__name__,
            description=description or summary or f.__name__,
            input_schema=schema,
            fn=f,
            input_model=model,
            takes_ctx=ctx_param,
            requires_approval=requires_approval,
            at_most_once=at_most_once,
            timeout=timeout,
            strict=strict,
            max_result_chars=max_result_chars,
            retry=retry,
        )

    return wrap(fn) if fn is not None else wrap
