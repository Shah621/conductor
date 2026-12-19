"""Remote A2A agents as a toolset: `ask_<agent>` sends a message to another organisation's agent.

The agent card fetch is recorded (replays see the same tool), and each exchange is a recorded activity.
If the remote task needs input, the tool returns its question plus the task id; the model can answer by
calling the tool again with that `task_id`.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import httpx
from a2a.client.client import ClientConfig
from a2a.client.client_factory import ClientFactory
from a2a.helpers.proto_helpers import get_stream_response_text, new_text_message
from a2a.types import Role, SendMessageRequest, TaskState
from google.protobuf.json_format import MessageToDict

from conductor.agents.tools import Tool, ToolContext

if TYPE_CHECKING:
    from conductor.durable.context import NodeContext


class RemoteAgentToolset:
    def __init__(
        self,
        name: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 600.0,
        transport: httpx.AsyncBaseTransport | None = None,
        require_approval: bool = False,
    ) -> None:
        self.name = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
        self.url = url.rstrip("/")
        self.headers = headers or {}
        self.timeout = timeout
        self.transport = transport
        self.require_approval = require_approval

    def _http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            headers=self.headers, timeout=self.timeout, transport=self.transport, base_url=self.url
        )

    async def fetch_card(self) -> dict[str, Any]:
        async with self._http() as http:
            r = await http.get(self.url + "/.well-known/agent-card.json")
            r.raise_for_status()
            card = r.json()
        return {
            "name": card.get("name", self.name),
            "description": card.get("description", ""),
            "skills": [{"id": s.get("id"), "description": s.get("description", "")} for s in card.get("skills", [])],
        }

    async def send(self, message: str, task_id: str | None = None, context_id: str | None = None) -> dict[str, Any]:
        async with self._http() as http:
            client = await ClientFactory(ClientConfig(httpx_client=http, streaming=False)).create_from_url(self.url)
            msg = new_text_message(message, role=Role.ROLE_USER, task_id=task_id, context_id=context_id)
            final: dict[str, Any] = {"text": ""}
            async for resp in client.send_message(SendMessageRequest(message=msg)):
                text = get_stream_response_text(resp)
                if resp.HasField("task"):
                    t = resp.task
                    status_text = ""
                    if t.status.HasField("message"):
                        status_text = " ".join(p.text for p in t.status.message.parts if p.text)
                    final = {
                        "task_id": t.id,
                        "context_id": t.context_id,
                        "state": TaskState.Name(t.status.state),
                        "text": text or status_text,
                        "needs_input": t.status.state == TaskState.TASK_STATE_INPUT_REQUIRED,
                    }
                elif resp.HasField("message"):
                    final = {"text": text, "message": MessageToDict(resp.message)}
            return final

    async def resolve(self, ctx: NodeContext) -> list[Tool]:
        card = await ctx.activity(f"a2a:card:{self.name}", self.fetch_card, kind="a2a_card")
        skills = "; ".join(f"{s['id']}: {s['description']}" for s in card["skills"][:8])

        async def ask(
            message: str, ctx: ToolContext, task_id: str | None = None, context_id: str | None = None
        ) -> dict[str, Any]:
            return await self.send(message, task_id, context_id)

        return [
            Tool(
                name=f"ask_{self.name}"[:64],
                description=f"Send a message to the remote agent '{card['name']}' ({card['description']}). "
                f"Skills: {skills}. If it replies with needs_input, answer by calling again with its task_id.",
                input_schema={
                    "type": "object",
                    "properties": {
                        "message": {"type": "string"},
                        "task_id": {"type": "string", "description": "Continue an existing remote task."},
                        "context_id": {"type": "string"},
                    },
                    "required": ["message"],
                },
                fn=ask,
                takes_ctx="ctx",
                requires_approval=self.require_approval,
                timeout=self.timeout,
                kind="a2a",
            )
        ]
