"""conductor as an A2A (Agent2Agent protocol v1.0) agent, via the official `a2a-sdk`.

Every workflow compiled with `a2a=True` becomes a *skill* on the agent card. An A2A task maps 1:1 onto
a durable run (idempotency key `a2a:<task id>`):

* the first message starts the run; progress becomes `working` status updates;
* a run waiting for a human becomes `input-required`; the client's next message on the same task
  resolves the interrupt and the run continues;
* completion publishes the output as an artifact. Cancelling the task cancels the run.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from a2a.helpers.proto_helpers import get_data_parts, new_task_from_user_message, new_text_message, new_text_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events.event_queue_v2 import EventQueue
from a2a.server.request_handlers.default_request_handler_v2 import DefaultRequestHandlerV2
from a2a.server.routes.agent_card_routes import create_agent_card_routes
from a2a.server.routes.jsonrpc_routes import create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from a2a.types import AgentCapabilities, AgentCard, AgentInterface, AgentSkill, TaskState
from starlette.routing import BaseRoute

from conductor import serde
from conductor.durable import events as ev
from conductor.durable.engine import Engine
from conductor.durable.store.base import RunRecord

log = logging.getLogger(__name__)

_YES = re.compile(r"^\s*(y|yes|approve|approved|ok|okay|go|go ahead|confirm|confirmed|lgtm)\b", re.I)


def build_agent_card(engine: Engine, public_url: str) -> AgentCard:
    skills = [
        AgentSkill(
            id=wf.name,
            name=wf.name,
            description=wf.description or wf.name,
            tags=list(wf.tags) or ["workflow"],
            examples=[serde.dumps(e) for e in wf.examples[:3]],
        )
        for wf in engine.registry.latest()
        if wf.a2a
    ]
    return AgentCard(
        name="conductor",
        description="Durable multi-agent workflows. Each skill is a workflow; long tasks survive restarts and "
        "may ask for input (human approval) before continuing.",
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(protocol_binding="JSONRPC", url=public_url.rstrip("/") + "/a2a", protocol_version="1.0")
        ],
        capabilities=AgentCapabilities(streaming=True),
        default_input_modes=["text/plain", "application/json"],
        default_output_modes=["text/plain", "application/json"],
        skills=skills,
    )


def output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("answer", "output", "report", "draft", "reply", "result"):
            value = output.get(key)
            if isinstance(value, str) and value:
                return value
    return serde.dumps(output)


def interrupt_text(rec: RunRecord) -> str:
    lines = ["The workflow needs your input before it can continue."]
    for i in rec.pending_interrupts[:3]:
        value = i.get("value") or {}
        if isinstance(value, dict) and value.get("type") == "tool_approval":
            for call in value.get("calls", []):
                lines.append(
                    f"Approve {call['tool']} with {serde.dumps(call['input'])}? Reply 'yes' or explain why not."
                )
        else:
            lines.append(serde.dumps(value)[:1000])
    return "\n".join(lines)


class ConductorAgentExecutor(AgentExecutor):
    def __init__(
        self, engine: Engine, *, tenant: str = "default", default_skill: str | None = None, max_wait: float = 3600.0
    ) -> None:
        self.engine = engine
        self.tenant = tenant
        self.default_skill = default_skill
        self.max_wait = max_wait

    def _input_for(self, workflow: str, text: str, data: list[Any]) -> dict[str, Any]:
        if data and isinstance(data[0], dict):
            return data[0]
        fields = self.engine.registry.get(workflow).state_model.model_fields
        if "messages" in fields:
            return {"messages": [{"role": "user", "content": text}]}
        for key in ("task", "question", "request", "topic", "message"):
            if key in fields:
                return {key: text}
        raise ValueError(f"workflow {workflow!r} needs structured input; send a data part")

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        msg = context.message
        assert msg is not None
        task = context.current_task
        if task is None:
            task = new_task_from_user_message(msg)
            await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        text = context.get_user_input()
        data = get_data_parts(list(msg.parts))
        key = f"a2a:{task.id}"
        run = await self.engine.store.find_run(self.tenant, key)
        try:
            if run is None:
                skill = str(context.metadata.get("skill") or self.default_skill or "")
                if not skill:
                    a2a_flows = [w for w in self.engine.registry.latest() if w.a2a]
                    skill = a2a_flows[0].name if a2a_flows else ""
                run = await self.engine.start_run(
                    skill,
                    self._input_for(skill, text, data),
                    idempotency_key=key,
                    tenant=self.tenant,
                    labels={"source": "a2a", "a2a_task": task.id},
                )
            elif run.status == ev.WAITING and run.pending_interrupts:
                interrupt = run.pending_interrupts[0]
                value = interrupt.get("value") or {}
                if data and isinstance(data[0], dict):
                    answer: Any = data[0]
                elif isinstance(value, dict) and value.get("type") == "tool_approval":
                    answer = {"approved": True} if _YES.match(text) else {"approved": False, "reason": text}
                else:
                    answer = {"response": text}
                await self.engine.resolve_interrupt(run.id, interrupt["interrupt_id"], answer, self.tenant)
        except Exception as exc:
            await updater.failed(
                new_text_message(f"could not start the workflow: {exc}", task_id=task.id, context_id=task.context_id)
            )
            return
        await updater.start_work(new_text_message(f"run {run.id} started", task_id=task.id, context_id=task.context_id))
        await self._follow(run.id, updater, task.id, task.context_id)

    async def _follow(self, run_id: str, updater: TaskUpdater, task_id: str, context_id: str) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.max_wait
        last_step = -1
        seen_seq = 0
        while True:
            rec = await self.engine.store.get_run(run_id)
            assert rec is not None
            if rec.status == ev.COMPLETED:
                await updater.add_artifact([new_text_part(output_text(rec.output))], name="result")
                await updater.complete()
                return
            if rec.status in (ev.FAILED, ev.CANCELLED):
                reason = (rec.error or {}).get("message", rec.status)
                msg = new_text_message(f"run {rec.status}: {reason}", task_id=task_id, context_id=context_id)
                await (updater.cancel(msg) if rec.status == ev.CANCELLED else updater.failed(msg))
                return
            if rec.status == ev.WAITING and rec.pending_interrupts and rec.last_seq > seen_seq:
                await updater.requires_input(
                    new_text_message(interrupt_text(rec), task_id=task_id, context_id=context_id)
                )
                return
            step = int((rec.usage or {}).get("llm_calls", 0))
            if step != last_step:
                last_step = step
                await updater.update_status(
                    TaskState.TASK_STATE_WORKING,
                    new_text_message(f"working ({step} model calls so far)", task_id=task_id, context_id=context_id),
                )
            seen_seq = rec.last_seq
            remaining = deadline - loop.time()
            if remaining <= 0:
                await updater.update_status(
                    TaskState.TASK_STATE_WORKING,
                    new_text_message(
                        f"still running as {run_id}; poll the task later", task_id=task_id, context_id=context_id
                    ),
                )
                return
            await self.engine.store.wait_for_run_change(run_id, rec.last_seq, timeout=min(remaining, 5.0))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        task = context.current_task
        if task is None:
            return
        run = await self.engine.store.find_run(self.tenant, f"a2a:{task.id}")
        if run is not None and run.status not in ev.TERMINAL:
            await self.engine.cancel(run.id, "cancelled via A2A", self.tenant)
        await TaskUpdater(event_queue, task.id, task.context_id).cancel()


def build_a2a_routes(engine: Engine, public_url: str, *, tenant: str = "default") -> list[BaseRoute]:
    card = build_agent_card(engine, public_url)
    handler = DefaultRequestHandlerV2(
        agent_executor=ConductorAgentExecutor(engine, tenant=tenant), task_store=InMemoryTaskStore(), agent_card=card
    )
    return [*create_agent_card_routes(card), *create_jsonrpc_routes(handler, "/a2a")]
