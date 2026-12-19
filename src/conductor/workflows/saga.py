"""Order fulfilment saga: the classic durable-execution example, no LLM involved.

reserve inventory -> charge payment -> (approval above a threshold) -> wait for the warehouse to confirm
the shipment (a signal, with a durable timeout) -> done. When a step fails or the warehouse never
confirms, completed steps are compensated in reverse order (refund, then release the stock). Every
external call carries an idempotency key, so retries and crash recovery never double-charge.
"""

from __future__ import annotations

import hashlib
from typing import Annotated, Any

from pydantic import BaseModel, Field

from conductor.durable.context import NodeContext
from conductor.errors import NonRetryableError
from conductor.graph import END, START, Graph, append
from conductor.graph.workflow import Workflow


class FakePayments:
    """Stands in for inventory and payment services; dedupes on idempotency keys like real ones should."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, Any]] = []
        self._seen: dict[str, Any] = {}

    def _once(self, op: str, key: str, value: Any) -> Any:
        if key in self._seen:
            return self._seen[key]
        self.calls.append((op, key, value))
        self._seen[key] = value
        return value

    def reserve(self, sku: str, qty: int, key: str) -> dict[str, Any]:
        if qty > 100:
            raise NonRetryableError(f"insufficient stock for {sku}")
        return self._once(
            "reserve",
            key,
            {
                "reservation": "R-" + hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:8],
                "sku": sku,
                "qty": qty,
            },
        )

    def charge(self, amount: float, card: str, key: str) -> dict[str, Any]:
        if card.endswith("0000"):
            raise NonRetryableError("card declined")
        return self._once(
            "charge",
            key,
            {"charge": "CH-" + hashlib.sha1(key.encode(), usedforsecurity=False).hexdigest()[:8], "amount": amount},
        )

    def refund(self, charge_id: str, key: str) -> dict[str, Any]:
        return self._once("refund", key, {"refunded": charge_id})

    def release(self, reservation: str, key: str) -> dict[str, Any]:
        return self._once("release", key, {"released": reservation})


def payments(ctx: NodeContext) -> FakePayments:
    return ctx.services.resources.setdefault("payments", FakePayments())


class OrderState(BaseModel):
    order_id: str
    sku: str
    qty: int = 1
    amount: float
    card: str = "4242424242424242"
    approval_threshold: float = 500.0
    ship_timeout_s: float = 3 * 24 * 3600
    reservation: str | None = None
    charge: str | None = None
    status: str = "new"
    log: Annotated[list[str], append] = Field(default_factory=list)


async def reserve(state: OrderState, ctx: NodeContext) -> dict[str, Any]:
    try:
        r = await ctx.activity(
            "reserve_inventory", lambda: payments(ctx).reserve(state.sku, state.qty, ctx.idempotency_key())
        )
    except Exception as exc:
        return {"status": "failed", "log": [f"reserve failed: {exc}"]}
    return {"reservation": r["reservation"], "log": [f"reserved {state.qty} x {state.sku}"]}


async def charge(state: OrderState, ctx: NodeContext) -> dict[str, Any]:
    if state.amount >= state.approval_threshold:
        decision = await ctx.interrupt(
            {"type": "order_approval", "order_id": state.order_id, "amount": state.amount}, kind="approval"
        )
        if not (decision.get("approved") if isinstance(decision, dict) else decision):
            return {"status": "compensate", "log": ["charge rejected by reviewer"]}
    try:
        c = await ctx.activity(
            "charge_payment", lambda: payments(ctx).charge(state.amount, state.card, ctx.idempotency_key())
        )
    except Exception as exc:
        return {"status": "compensate", "log": [f"charge failed: {exc}"]}
    return {"charge": c["charge"], "log": [f"charged {state.amount:.2f}"]}


async def await_shipment(state: OrderState, ctx: NodeContext) -> dict[str, Any]:
    confirmation = await ctx.wait_for_signal("shipped", timeout=state.ship_timeout_s)
    if confirmation is None:
        return {"status": "compensate", "log": ["warehouse did not confirm shipment in time"]}
    return {"status": "completed", "log": [f"shipped: {confirmation}"]}


async def compensate(state: OrderState, ctx: NodeContext) -> dict[str, Any]:
    notes = []
    if state.charge:
        await ctx.activity("refund_payment", lambda: payments(ctx).refund(state.charge or "", ctx.idempotency_key()))
        notes.append(f"refunded {state.charge}")
    if state.reservation:
        await ctx.activity(
            "release_inventory", lambda: payments(ctx).release(state.reservation or "", ctx.idempotency_key())
        )
        notes.append(f"released {state.reservation}")
    return {"status": "compensated", "log": notes}


def next_after(step: str) -> Any:
    def route(state: OrderState) -> str:
        if state.status in ("failed",):
            return END
        if state.status == "compensate":
            return "compensate"
        return step

    return route


def workflows() -> list[Workflow]:
    g = Graph(
        OrderState,
        name="order_saga",
        version="1",
        description="Reserve, charge (with approval), await shipment; compensate in reverse on failure.",
    )
    g.add_node("reserve", reserve)
    g.add_node("charge", charge)
    g.add_node("await_shipment", await_shipment)
    g.add_node("compensate", compensate)
    g.add_edge(START, "reserve")
    g.add_conditional_edges("reserve", next_after("charge"), ["charge", "compensate", END])
    g.add_conditional_edges("charge", next_after("await_shipment"), ["await_shipment", "compensate", END])
    g.add_conditional_edges(
        "await_shipment", lambda st: "compensate" if st.status == "compensate" else END, ["compensate", END]
    )
    g.add_edge("compensate", END)
    return [
        g.compile(
            tags=["saga", "signals", "timers"],
            output=lambda st: {"status": st.status, "log": st.log, "charge": st.charge},
            examples=[{"order_id": "A-1", "sku": "KB-01", "qty": 1, "amount": 129.0}],
        )
    ]
