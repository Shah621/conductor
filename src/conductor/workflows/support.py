"""Customer support: a triage agent hands off to billing or shipping specialists.

Shows handoffs between agents with isolated context windows, tools over a real database, human approval
for large refunds, idempotent side effects (a refund retried after a crash happens once), and a durable
multi-turn chat: between customer messages the run *waits in the database* for the next one, or, in
evaluations, talks to a simulated customer (tau-bench style).
"""

from __future__ import annotations

import os
import re
from typing import Annotated, Any

from pydantic import BaseModel, Field

from conductor.agents import Agent, ToolContext, run_agent, tool
from conductor.agents.agent import transcript_view
from conductor.durable.context import NodeContext
from conductor.evals.envs.helpdesk import POLICY, HelpdeskEnv
from conductor.graph import END, START, Command, Graph, messages
from conductor.graph.workflow import Workflow
from conductor.llm import LLMRequest
from conductor.llm import scripted as s

STOP = "###STOP###"


def helpdesk(ctx: ToolContext | NodeContext) -> HelpdeskEnv:
    services = ctx.services
    env = services.resources.get("helpdesk")
    if env is None:
        env = HelpdeskEnv(os.environ.get("CONDUCTOR_HELPDESK_DB", "conductor-helpdesk.db"))
        services.resources["helpdesk"] = env
    return env


# --------------------------------------------------------------------------- tools
@tool
def lookup_customer(ctx: ToolContext, email: str | None = None, customer_id: str | None = None) -> dict[str, Any]:
    """Find a customer by email or customer id, with their orders.

    Args:
        email: Customer email address.
        customer_id: Customer id such as C-1001.
    """
    return helpdesk(ctx).find_customer(email=email, customer_id=customer_id)


@tool
def get_order(order_id: str, ctx: ToolContext) -> dict[str, Any]:
    """Get an order's status, total, address, shipment and refunds.

    Args:
        order_id: Order id such as O-5001.
    """
    return helpdesk(ctx).get_order(order_id)


@tool(requires_approval=lambda a: float(a.get("amount", 0)) > 100)
def issue_refund(order_id: str, amount: float, reason: str, ctx: ToolContext) -> dict[str, Any]:
    """Refund a delivered order (at most its total, once). Refunds over $100 wait for human approval.

    Args:
        order_id: The order to refund.
        amount: Amount in USD.
        reason: Why the customer is refunded.
    """
    return helpdesk(ctx).issue_refund(order_id, amount, reason, idempotency_key=ctx.idempotency_key)


@tool
def update_shipping_address(order_id: str, address: str, ctx: ToolContext) -> dict[str, Any]:
    """Change the shipping address of an order that is still processing.

    Args:
        order_id: The order to change.
        address: The full new address.
    """
    return helpdesk(ctx).update_address(order_id, address, idempotency_key=ctx.idempotency_key)


@tool
def add_note(customer_id: str, text: str, ctx: ToolContext) -> dict[str, Any]:
    """Add an internal note to a customer's account.

    Args:
        customer_id: The customer.
        text: The note.
    """
    return helpdesk(ctx).add_note(customer_id, text, idempotency_key=ctx.idempotency_key)


# --------------------------------------------------------------------------- agents
TRIAGE = Agent(
    name="support_triage",
    description="Front-line support: identifies the customer and routes to a specialist.",
    instructions="You are the first-line support agent of an online store. Greet briefly, work out what the "
    "customer needs, and hand billing questions (refunds, charges) to support_billing and delivery questions "
    "(tracking, address changes) to support_shipping. Answer simple questions yourself.\n\n" + POLICY,
    tools=[lookup_customer],
    handoffs=["support_billing", "support_shipping"],
    effort="low",
)
BILLING = Agent(
    name="support_billing",
    description="Billing specialist: refunds and charges.",
    instructions="You are the billing specialist. Verify the customer, look up the order, and resolve refund "
    "requests within policy. Confirm what you did in one or two sentences.\n\n" + POLICY,
    tools=[lookup_customer, get_order, issue_refund, add_note],
    handoffs=["support_shipping", "support_triage"],
    effort="medium",
)
SHIPPING = Agent(
    name="support_shipping",
    description="Shipping specialist: tracking and address changes.",
    instructions="You are the shipping specialist. Verify the customer, look up the order, give tracking "
    "details or change the address when policy allows. Be concise.\n\n" + POLICY,
    tools=[lookup_customer, get_order, update_shipping_address, add_note],
    handoffs=["support_billing", "support_triage"],
    effort="medium",
)
CUSTOMER_SIM = Agent(
    name="support_customer",
    description="Simulated customer for evaluations.",
    instructions="You are role-playing a customer chatting with an online store's support. Follow your goal "
    "below, reveal details only when asked, and keep messages short. When your goal is achieved, or clearly "
    f"cannot be, end with {STOP}.",
    effort="low",
    max_turns=1,
)
AGENTS = {a.name: a for a in (TRIAGE, BILLING, SHIPPING)}


class SupportState(BaseModel):
    messages: Annotated[list[dict[str, Any]], messages] = Field(default_factory=list)
    active_agent: str = "support_triage"
    user_goal: str | None = None  # set => simulated customer (evaluations)
    max_user_turns: int = 0  # >0 keeps the chat open for that many more customer messages
    user_turns: int = 0
    idle_timeout_s: float = 1800.0
    closed: bool = False


def _agent_node(agent: Agent) -> Any:
    async def node(state: SupportState, ctx: NodeContext) -> Any:
        result = await run_agent(ctx, agent, transcript_view(state.messages))
        update: dict[str, Any] = {"messages": result.new_messages, "active_agent": agent.name}
        if result.handoff:
            note = {"role": "user", "content": f"[{agent.name} -> {result.handoff}] {result.handoff_message or ''}"}
            return Command(update={**update, "messages": [*result.new_messages, note]}, goto=result.handoff)
        return Command(update=update, goto="customer")

    node.__name__ = agent.name
    return node


def simulator_view(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation from the simulated customer's side: only what the customer saw, roles flipped."""
    out: list[dict[str, Any]] = []
    for m in history:
        content = m.get("content")
        if m.get("role") == "user" and isinstance(content, str) and not content.startswith("[support_"):
            role, text = "assistant", content  # the customer's own earlier messages
        elif m.get("role") == "assistant":
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
            role, text = "user", "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        else:
            continue
        if not text.strip():
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n" + text
        else:
            out.append({"role": role, "content": text})
    while out and out[0]["role"] == "assistant":
        out.pop(0)
    return out or [{"role": "user", "content": "Hello, how can I help?"}]


async def customer(state: SupportState, ctx: NodeContext) -> Any:
    """The customer's next message: simulated in evaluations, otherwise a durable wait for a real reply."""
    if state.user_turns >= state.max_user_turns:
        return Command(update={"closed": True}, goto=END)
    if state.user_goal is not None:
        prompt = f"Your goal: {state.user_goal}"
        sim = Agent(**{**CUSTOMER_SIM.__dict__, "instructions": CUSTOMER_SIM.instructions + "\n\n" + prompt})
        res = await run_agent(ctx, sim, simulator_view(state.messages))
        reply = res.text
    else:
        payload = await ctx.wait_for_signal("user_message", timeout=state.idle_timeout_s)
        if payload is None:
            return Command(update={"closed": True}, goto=END)
        reply = payload.get("text", "") if isinstance(payload, dict) else str(payload)
    done = STOP in reply or not reply.strip()
    msg = {"role": "user", "content": reply.replace(STOP, "").strip() or "Thanks, bye."}
    update = {"messages": [msg], "user_turns": state.user_turns + 1, "closed": done}
    return Command(update=update, goto=END if done else state.active_agent)


def _text_of(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    return "".join(b.get("text", "") for b in content or [] if b.get("type") == "text")


def support_output(st: SupportState) -> dict[str, Any]:
    reply = next((t for m in reversed(st.messages) if m["role"] == "assistant" and (t := _text_of(m))), "")
    return {"reply": reply, "agent": st.active_agent, "turns": st.user_turns, "closed": st.closed}


def workflows() -> list[Workflow]:
    g = Graph(
        SupportState,
        name="customer_support",
        version="1",
        description="Triage + billing + shipping agents over the helpdesk database, with approvals.",
    )
    for a in AGENTS.values():
        g.add_node(a.name, _agent_node(a))
    g.add_node("customer", customer)
    g.add_edge(START, "support_triage")
    wf = g.compile(
        a2a=True,
        tags=["support", "handoffs", "human-in-the-loop"],
        output=support_output,
        examples=[
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "Hi, I'm ada@example.com. My headphones (O-5001) "
                        "stopped working, I'd like a refund.",
                    }
                ]
            }
        ],
    )
    return [wf]


# --------------------------------------------------------------------------- offline scripted policies
_ORDER = re.compile(r"\bO-\d{4}\b")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def _conversation_text(req: LLMRequest) -> str:
    return "\n".join(
        m["content"]
        if isinstance(m["content"], str)
        else " ".join(b.get("text", "") for b in m["content"] if isinstance(b, dict))
        for m in req.messages
        if m.get("role") == "user"
    )


def _triage(req: LLMRequest) -> Any:
    text = _conversation_text(req).lower()
    if any(w in text for w in ("refund", "charge", "money back", "broken", "stopped working")):
        return s.tool_call("transfer_to_support_billing", {"message": "Customer wants a refund."})
    if any(w in text for w in ("address", "track", "where is", "shipping", "deliver")):
        return s.tool_call("transfer_to_support_shipping", {"message": "Delivery question."})
    return "Hello! How can I help you today?"


def _specialist(kind: str) -> Any:
    def policy(req: LLMRequest) -> Any:
        text = _conversation_text(req)
        results = s.tool_results(req)
        done = s.called_tools(req)
        order = _ORDER.search(text)
        if results and results[-1]["is_error"]:
            return f"I'm sorry, I couldn't complete that: {str(results[-1]['content'])[:200]}"
        if order is None:
            return "Could you share your order number (it looks like O-1234)?"
        if "get_order" not in done:
            return s.tool_call("get_order", {"order_id": order.group(0)})
        info = s.parse_json_result(
            next((r["content"] for r in s.all_tool_results(req) if r["name"] == "get_order"), "{}")
        )
        if kind == "billing":
            if "issue_refund" not in done:
                return s.tool_call(
                    "issue_refund",
                    {
                        "order_id": order.group(0),
                        "amount": info.get("total", 0),
                        "reason": "customer reported a problem",
                    },
                )
            return f"Done: I refunded ${info.get('total', 0):.2f} for order {order.group(0)}."
        new_addr = re.search(r"(?:to|address is)\s+(\d+[^.?!]*)", text)
        if new_addr and "update_shipping_address" not in done:
            return s.tool_call(
                "update_shipping_address", {"order_id": order.group(0), "address": new_addr.group(1).strip()}
            )
        if "update_shipping_address" in done:
            return f"Your shipping address for {order.group(0)} is updated."
        return (
            f"Order {order.group(0)} is {info.get('status')}; carrier {info.get('carrier') or 'n/a'}, "
            f"tracking {info.get('tracking') or 'n/a'}."
        )

    return policy


def _customer(req: LLMRequest) -> Any:
    return f"Great, thank you! {STOP}"


def scripted_policies() -> dict[str, Any]:
    return {
        "support_triage": _triage,
        "support_billing": _specialist("billing"),
        "support_shipping": _specialist("shipping"),
        "support_customer": _customer,
    }
