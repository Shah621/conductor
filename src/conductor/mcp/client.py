"""MCP servers as agent toolsets (Model Context Protocol, official Python SDK).

Tool *listings* are recorded through `ctx.activity`, so a replay sees exactly the tools the model saw;
tool *calls* are recorded activities like any other tool. Connections are per worker process, opened
lazily and re-opened once if a call fails on a dropped connection.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from mcp import Client, StdioServerParameters

from conductor.agents.tools import Tool, ToolContext
from conductor.errors import ConductorError

if TYPE_CHECKING:
    from conductor.durable.context import NodeContext

log = logging.getLogger(__name__)


class MCPToolError(ConductorError):
    pass


def _safe(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:64]


class MCPToolset:
    def __init__(
        self,
        name: str,
        target: Any,
        *,
        allowed_tools: list[str] | None = None,
        require_approval: list[str] | bool = False,
        prefix: bool = True,
        timeout: float = 60.0,
    ) -> None:
        """`target`: a URL (Streamable HTTP), `StdioServerParameters`, or an in-process `MCPServer`."""
        self.name = name
        self.target = target
        self.allowed = set(allowed_tools) if allowed_tools else None
        self.require_approval = require_approval
        self.prefix = prefix
        self.timeout = timeout
        self._client: Client | None = None
        self._stack: contextlib.AsyncExitStack | None = None
        self._lock = asyncio.Lock()

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> MCPToolset:
        if "url" in cfg:
            target: Any = cfg["url"]
        elif "command" in cfg:
            target = StdioServerParameters(command=cfg["command"], args=list(cfg.get("args", [])), env=cfg.get("env"))
        else:
            raise ValueError(f"MCP server {cfg.get('name')!r} needs 'url' or 'command'")
        return cls(
            cfg["name"],
            target,
            allowed_tools=cfg.get("allowed_tools"),
            require_approval=cfg.get("require_approval", False),
            timeout=float(cfg.get("timeout", 60)),
        )

    async def _connect(self) -> Client:
        async with self._lock:
            if self._client is None:
                stack = contextlib.AsyncExitStack()
                client = await stack.enter_async_context(Client(self.target, read_timeout_seconds=self.timeout))
                self._stack, self._client = stack, client
            return self._client

    async def aclose(self) -> None:
        async with self._lock:
            if self._stack is not None:
                with contextlib.suppress(Exception):
                    await self._stack.aclose()
            self._stack, self._client = None, None

    async def list_definitions(self) -> list[dict[str, Any]]:
        client = await self._connect()
        result = await client.list_tools()
        out = []
        for t in result.tools:
            if self.allowed is not None and t.name not in self.allowed:
                continue
            out.append(
                {
                    "name": t.name,
                    "description": t.description or t.name,
                    "input_schema": t.input_schema or {"type": "object", "properties": {}},
                }
            )
        return out

    async def call(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        for attempt in range(2):
            try:
                client = await self._connect()
                result = await client.call_tool(tool_name, arguments)
                break
            except Exception as exc:
                if attempt == 1:
                    raise
                log.warning("MCP %s call failed (%s); reconnecting", self.name, exc)
                await self.aclose()
        if getattr(result, "is_error", False):
            raise MCPToolError(_content_text(result) or f"{tool_name} failed")
        structured = getattr(result, "structured_content", None)
        if structured is not None:
            return structured
        return _content_text(result)

    async def resolve(self, ctx: NodeContext) -> list[Tool]:
        defs = await ctx.activity(f"mcp:list:{self.name}", self.list_definitions, kind="mcp_list")
        tools = []
        for d in defs:
            exposed = f"{_safe(self.name)}__{_safe(d['name'])}" if self.prefix else _safe(d["name"])
            approval = (
                self.require_approval if isinstance(self.require_approval, bool) else d["name"] in self.require_approval
            )
            tools.append(
                Tool(
                    name=exposed,
                    description=d["description"],
                    input_schema=d["input_schema"],
                    fn=self._bound(d["name"]),
                    takes_ctx="ctx",
                    requires_approval=approval,
                    timeout=self.timeout,
                    kind="mcp",
                    metadata={"server": self.name, "tool": d["name"]},
                )
            )
        return tools

    def _bound(self, tool_name: str) -> Any:
        async def call(ctx: ToolContext, **arguments: Any) -> Any:
            return await self.call(tool_name, arguments)

        return call


def _content_text(result: Any) -> str:
    parts = []
    for item in getattr(result, "content", None) or []:
        if getattr(item, "type", None) == "text":
            parts.append(item.text)
        else:
            parts.append(f"[{getattr(item, 'type', 'content')} omitted]")
    return "\n".join(parts)


class MCPManager:
    """MCP toolsets configured for this deployment (`CONDUCTOR_MCP_CONFIG=configs/mcp.yaml`)."""

    def __init__(self, toolsets: list[MCPToolset] | None = None) -> None:
        self.toolsets = {t.name: t for t in toolsets or []}

    @classmethod
    def from_file(cls, path: str) -> MCPManager:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        return cls([MCPToolset.from_config(c) for c in raw.get("mcp_servers", [])])

    def get(self, name: str) -> MCPToolset | None:
        return self.toolsets.get(name)

    async def aclose(self) -> None:
        for t in self.toolsets.values():
            await t.aclose()
