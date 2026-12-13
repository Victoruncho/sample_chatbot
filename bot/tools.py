from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

# A fake order database. In real life: a SQL query or an API call.
FAKE_ORDERS = {
    "TN-1042": {"status": "shipped", "courier": "Speedy", "eta": "tomorrow", "items": ["Logitech MX Master 3S"]},
    "TN-1043": {"status": "processing", "courier": None, "eta": "ships today before 18:00", "items": ["Lenovo ThinkPad E14"]},
    "TN-1044": {"status": "delivered", "courier": "Econt", "eta": None, "items": ["Sony WH-1000XM5"]},
}

CALLBACKS_FILE = Path(__file__).resolve().parent.parent / "callbacks.jsonl"


def get_order_status(order_id: str) -> dict:
    order_id = order_id.strip().upper().replace(" ", "")
    if not order_id.startswith("TN-") and order_id.startswith("TN"):
        order_id = "TN-" + order_id[2:]
    order = FAKE_ORDERS.get(order_id)
    if order is None:
        return {"found": False, "order_id": order_id}
    return {"found": True, "order_id": order_id, **order}


def request_callback(name: str, phone: str, reason: str) -> dict:
    """Save a request for a human agent to call the customer back."""
    ticket = {
        "ticket_id": "CB-" + uuid.uuid4().hex[:6].upper(),
        "name": name,
        "phone": phone,
        "reason": reason,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with CALLBACKS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    return {"created": True, "ticket_id": ticket["ticket_id"]}


# The descriptions the LLM sees. Good descriptions = the model calls tools correctly.
TOOLS = [
    {
        "name": "get_order_status",
        "description": "Look up the current status of a customer's order by its order number (format TN-1234).",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "description": "Order number, e.g. TN-1042"}},
            "required": ["order_id"],
        },
    },
    {
        "name": "request_callback",
        "description": (
            "Create a request for a human support agent to call the customer back. "
            "Use it when the customer asks to talk to a person, or when you cannot answer. "
            "Ask the customer for their name, phone number and reason first — never invent them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "phone": {"type": "string"},
                "reason": {"type": "string", "description": "Short summary of what the customer needs"},
            },
            "required": ["name", "phone", "reason"],
        },
    },
]

_FUNCTIONS = {"get_order_status": get_order_status, "request_callback": request_callback}


def run_tool(name: str, arguments: dict) -> dict:
    func = _FUNCTIONS.get(name)
    if func is None:
        return {"error": f"unknown tool {name}"}
    try:
        return func(**arguments)
    except TypeError as e:  # the model sent wrong/missing arguments
        return {"error": str(e)}
