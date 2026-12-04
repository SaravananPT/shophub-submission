"""Deterministic order skills. No LLM. Every skill calls the Store API with the
*forwarded* bearer token and returns an allowlisted, PII-free, injection-defanged
result. Business failures (incl. the legacy 200+status:false envelope) are
returned as data, never raised.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from common.sanitize import sanitize_order

READ_SKILLS = ("lookup_order", "search_orders", "customer_history")


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class StoreError(Exception):
    """Unexpected Store API/transport failure (mapped to a JSON-RPC error)."""


class OrdersAgent:
    """Owns the order tools. Constructed with a Store base URL + shared client
    (no default auth header; bearer is attached per request)."""

    def __init__(self, store_url: str, http: httpx.AsyncClient, *, timeout: float = 10.0):
        self._store_url = store_url.rstrip("/")
        self._http = http
        self._timeout = timeout

    # -- Store calls -------------------------------------------------------- #
    def _headers(self, bearer: str, correlation_id: str | None) -> dict:
        headers = {"Authorization": f"Bearer {bearer}"}
        if correlation_id:
            headers["X-Correlation-Id"] = correlation_id
        return headers

    async def _get(self, path: str, *, bearer: str, params: dict | None,
                   correlation_id: str | None) -> httpx.Response:
        try:
            return await self._http.get(
                self._store_url + path, params=params,
                headers=self._headers(bearer, correlation_id), timeout=self._timeout,
            )
        except httpx.HTTPError as e:  # network/timeout
            raise StoreError(f"store request failed: {e}") from e

    # -- Skills ------------------------------------------------------------- #
    async def lookup_order(self, args: dict, *, bearer: str, correlation_id=None) -> dict:
        order_id = args.get("id") or args.get("order_id")
        if order_id is None:
            return {"ok": False, "error": "missing 'id'"}
        resp = await self._get("/orders/lookup", bearer=bearer,
                               params={"id": order_id}, correlation_id=correlation_id)
        if resp.status_code in (401, 403):
            return {"ok": False, "error": "unauthorized"}
        if resp.status_code != 200:
            raise StoreError(f"lookup returned HTTP {resp.status_code}")
        body = resp.json()
        # Legacy envelope: 200 + status:false means NOT FOUND (or foreign).
        if not body.get("status"):
            return {"ok": False, "reason": "not_found",
                    "message": body.get("message", "Order not found")}
        return {"ok": True, "order": sanitize_order(body["order"])}

    async def search_orders(self, args: dict, *, bearer: str, correlation_id=None) -> dict:
        status = args.get("status")
        paid_older_than_days = args.get("paid_older_than_days")
        params = {"status": status} if status else None
        resp = await self._get("/orders", bearer=bearer, params=params,
                               correlation_id=correlation_id)
        if resp.status_code in (401, 403):
            return {"ok": False, "error": "unauthorized"}
        if resp.status_code != 200:
            raise StoreError(f"orders returned HTTP {resp.status_code}")
        orders = resp.json()
        if paid_older_than_days is not None:
            cutoff = datetime.now(timezone.utc) - timedelta(days=int(paid_older_than_days))
            orders = [o for o in orders
                      if o.get("status") == "PAID" and _parse_dt(o["placed_at"]) < cutoff]
        return {"ok": True, "count": len(orders),
                "orders": [sanitize_order(o) for o in orders]}

    async def customer_history(self, args: dict, *, bearer: str, correlation_id=None) -> dict:
        name = (args.get("customer_name") or "").strip().lower()
        if not name:
            return {"ok": False, "error": "missing 'customer_name'"}
        resp = await self._get("/orders", bearer=bearer, params=None,
                               correlation_id=correlation_id)
        if resp.status_code in (401, 403):
            return {"ok": False, "error": "unauthorized"}
        if resp.status_code != 200:
            raise StoreError(f"orders returned HTTP {resp.status_code}")
        matched = [o for o in resp.json() if name in o.get("customer_name", "").lower()]
        matched.sort(key=lambda o: o["placed_at"], reverse=True)
        return {"ok": True, "count": len(matched),
                "orders": [sanitize_order(o) for o in matched]}

    # -- Dispatch ----------------------------------------------------------- #
    async def handle(self, skill: str, args: dict, *, bearer: str,
                     correlation_id: str | None = None) -> dict:
        handler = {
            "lookup_order": self.lookup_order,
            "search_orders": self.search_orders,
            "customer_history": self.customer_history,
        }.get(skill)
        if handler is None:
            return {"ok": False, "error": f"unknown skill '{skill}'"}
        return await handler(args, bearer=bearer, correlation_id=correlation_id)
