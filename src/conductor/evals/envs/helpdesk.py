"""A small customer-support world (customers, orders, refunds, shipments), in the spirit of tau-bench.

Tool calls mutate a SQLite database; evaluations compare the database's final state with the expected
state, which grades *outcomes* rather than wording. Every mutating call takes an idempotency key and
records it, so a refund retried after a worker crash happens once.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from copy import deepcopy
from typing import Any

SEED: dict[str, Any] = {
    "customers": [
        {"id": "C-1001", "name": "Ada Park", "email": "ada@example.com", "tier": "gold"},
        {"id": "C-1002", "name": "Ben Ortiz", "email": "ben@example.com", "tier": "standard"},
        {"id": "C-1003", "name": "Chen Wu", "email": "chen@example.com", "tier": "standard"},
    ],
    "orders": [
        {
            "id": "O-5001",
            "customer_id": "C-1001",
            "item": "Noise-cancelling headphones",
            "total": 249.0,
            "status": "delivered",
            "address": "12 Elm St, Springfield",
            "carrier": "UPS",
            "tracking": "1Z999",
        },
        {
            "id": "O-5002",
            "customer_id": "C-1002",
            "item": "USB-C cable",
            "total": 19.0,
            "status": "delivered",
            "address": "4 Oak Ave, Portland",
            "carrier": "USPS",
            "tracking": "9400111",
        },
        {
            "id": "O-5003",
            "customer_id": "C-1002",
            "item": "Mechanical keyboard",
            "total": 129.0,
            "status": "processing",
            "address": "4 Oak Ave, Portland",
            "carrier": None,
            "tracking": None,
        },
        {
            "id": "O-5004",
            "customer_id": "C-1003",
            "item": "Desk lamp",
            "total": 45.0,
            "status": "shipped",
            "address": "9 Pine Rd, Austin",
            "carrier": "FedEx",
            "tracking": "7720001",
        },
    ],
}

POLICY = """Support policy:
- Verify the customer by email or customer id before discussing an order.
- Refunds: only for delivered orders, at most the order total, once per order. Refunds over $100 need
  human approval (the tool asks automatically).
- Shipping addresses can change only while an order is 'processing'.
- Never invent order details: look them up."""


class HelpdeskError(Exception):
    pass


class HelpdeskEnv:
    def __init__(self, path: str = ":memory:", seed: dict[str, Any] | None = None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS customers (id TEXT PRIMARY KEY, name TEXT, email TEXT, tier TEXT);
            CREATE TABLE IF NOT EXISTS orders (id TEXT PRIMARY KEY, customer_id TEXT, item TEXT, total REAL,
                status TEXT, address TEXT, carrier TEXT, tracking TEXT);
            CREATE TABLE IF NOT EXISTS refunds (id INTEGER PRIMARY KEY AUTOINCREMENT, order_id TEXT, amount REAL,
                reason TEXT, idempotency_key TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT, text TEXT,
                idempotency_key TEXT UNIQUE);
            """
        )
        if self.db.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 0:
            self.load(seed or SEED)

    def load(self, data: dict[str, Any]) -> None:
        data = deepcopy(data)
        with self._lock:
            self.db.execute("BEGIN")
            for c in data.get("customers", []):
                self.db.execute("INSERT OR REPLACE INTO customers VALUES (:id, :name, :email, :tier)", c)
            for o in data.get("orders", []):
                self.db.execute(
                    "INSERT OR REPLACE INTO orders VALUES (:id, :customer_id, :item, :total, :status, :address,"
                    " :carrier, :tracking)",
                    o,
                )
            self.db.execute("COMMIT")

    # ------------------------------------------------------------------ reads
    def find_customer(self, email: str | None = None, customer_id: str | None = None) -> dict[str, Any]:
        row = None
        if customer_id:
            row = self.db.execute("SELECT * FROM customers WHERE id = ?", [customer_id]).fetchone()
        elif email:
            row = self.db.execute("SELECT * FROM customers WHERE lower(email) = lower(?)", [email]).fetchone()
        if row is None:
            raise HelpdeskError("customer not found")
        orders = self.db.execute(
            "SELECT id, item, status, total FROM orders WHERE customer_id = ?", [row["id"]]
        ).fetchall()
        return {**dict(row), "orders": [dict(o) for o in orders]}

    def get_order(self, order_id: str) -> dict[str, Any]:
        row = self.db.execute("SELECT * FROM orders WHERE id = ?", [order_id]).fetchone()
        if row is None:
            raise HelpdeskError(f"order {order_id} not found")
        refunded = self.db.execute(
            "SELECT COALESCE(SUM(amount), 0) FROM refunds WHERE order_id = ?", [order_id]
        ).fetchone()[0]
        return {**dict(row), "refunded": refunded}

    # ------------------------------------------------------------------ writes (idempotent)
    def issue_refund(self, order_id: str, amount: float, reason: str, idempotency_key: str) -> dict[str, Any]:
        with self._lock:
            dup = self.db.execute("SELECT * FROM refunds WHERE idempotency_key = ?", [idempotency_key]).fetchone()
            if dup is not None:
                return {"refund_id": dup["id"], "order_id": order_id, "amount": dup["amount"], "duplicate": True}
            order = self.get_order(order_id)
            if order["status"] != "delivered":
                raise HelpdeskError(f"order {order_id} is {order['status']}; only delivered orders can be refunded")
            if order["refunded"] > 0:
                raise HelpdeskError(f"order {order_id} was already refunded")
            if amount <= 0 or amount > order["total"] + 1e-9:
                raise HelpdeskError(f"refund amount must be between 0 and {order['total']}")
            cur = self.db.execute(
                "INSERT INTO refunds (order_id, amount, reason, idempotency_key) VALUES (?, ?, ?, ?)",
                [order_id, amount, reason, idempotency_key],
            )
            return {"refund_id": cur.lastrowid, "order_id": order_id, "amount": amount, "status": "refunded"}

    def update_address(self, order_id: str, address: str, idempotency_key: str) -> dict[str, Any]:
        with self._lock:
            order = self.get_order(order_id)
            if order["address"] == address:
                return {"order_id": order_id, "address": address, "unchanged": True}
            if order["status"] != "processing":
                raise HelpdeskError(f"order {order_id} is {order['status']}; the address can no longer change")
            self.db.execute("UPDATE orders SET address = ? WHERE id = ?", [address, order_id])
            return {"order_id": order_id, "address": address, "status": "updated"}

    def add_note(self, customer_id: str, text: str, idempotency_key: str) -> dict[str, Any]:
        with self._lock:
            self.db.execute(
                "INSERT OR IGNORE INTO notes (customer_id, text, idempotency_key) VALUES (?, ?, ?)",
                [customer_id, text, idempotency_key],
            )
        return {"ok": True}

    # ------------------------------------------------------------------ grading
    def snapshot(self) -> dict[str, Any]:
        orders = {
            r["id"]: {"status": r["status"], "address": r["address"]}
            for r in self.db.execute("SELECT * FROM orders ORDER BY id")
        }
        refunds: dict[str, float] = {}
        for r in self.db.execute("SELECT order_id, SUM(amount) AS amount FROM refunds GROUP BY order_id"):
            refunds[r["order_id"]] = round(float(r["amount"]), 2)
        return {"orders": orders, "refunds": refunds}

    def dumps(self) -> str:
        return json.dumps(self.snapshot(), sort_keys=True)
