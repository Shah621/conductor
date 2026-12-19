"""`run_python`: the sandbox exposed as an agent tool."""

from __future__ import annotations

from conductor.agents.tools import Tool, ToolContext, tool


def python_tool(*, requires_approval: bool = False, timeout: float | None = None) -> Tool:
    @tool(name="run_python", requires_approval=requires_approval, timeout=(timeout or 30.0) + 30.0)
    async def run_python(code: str, ctx: ToolContext) -> dict[str, object]:
        """Run a Python 3.12 program in an isolated sandbox (no network, limited CPU, memory and time).

        Print results to stdout; files written to ./out/ are returned. Only the standard library is guaranteed.

        Args:
            code: A complete Python program.
        """
        sandbox = ctx.services.sandbox
        if sandbox is None:
            return {"error": "no sandbox configured"}
        result = await sandbox.run_python(code, timeout=timeout)
        return result.to_json()

    return run_python
