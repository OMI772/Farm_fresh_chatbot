"""Order lookup. A mock backend today; swap `_ORDERS` for a real API client later."""

from __future__ import annotations

import re

ORDER_ID_RE = re.compile(r"\bFF-?\d{4,}\b", re.IGNORECASE)

_ORDERS: dict[str, dict] = {
    "FF1001": {
        "status": "OUT_FOR_DELIVERY",
        "estimated_delivery": "Today",
        "items": ["Organic tomatoes 2kg", "Compost 10kg"],
    },
    "FF1002": {
        "status": "DELIVERED",
        "estimated_delivery": "Delivered yesterday",
        "items": ["Seedling tray"],
    },
    "FF1003": {
        "status": "PROCESSING",
        "estimated_delivery": "Tomorrow",
        "items": ["Drip irrigation kit"],
    },
}


def normalize_order_id(raw: str) -> str:
    return raw.strip().upper().replace("-", "")


def extract_order_id(text: str) -> str | None:
    match = ORDER_ID_RE.search(text)
    return normalize_order_id(match.group(0)) if match else None


def get_order_status(order_id: str) -> dict:
    """Status for one order, or `{"error": ...}` when it does not exist."""
    order_id = normalize_order_id(order_id)
    order = _ORDERS.get(order_id)
    if order is None:
        return {"order_id": order_id, "error": "Order not found"}
    return {"order_id": order_id, **order}
