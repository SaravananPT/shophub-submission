"""Deterministic order skills. No LLM. Every skill calls the Store API with the
*forwarded* bearer token and returns an allowlisted, PII-free, injection-defanged
result. Business failures (incl. the legacy 200+status:false envelope) are
returned as data, never raised.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx

from common.sanitize import sanitize_order
from common.security import GrantError, verify_grant

READ_SKILLS = ("lookup_order", "search_orders", "customer_history")
MUTATION_SKILLS = ("execute_mutation",)


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _paid_before(order: dict, cutoff: datetime) -> bool:
    """True if the order is PAID and its payment was captured before `cutoff`.

    Payment age is measured from `paid_at` (the actual payment time), NOT from
    `placed_at`. An order whose payment time is unknown (`paid_at` missing/null)
    is EXCLUDED — we never invent a payment date — as is any non-PAID order.
    The comparison is strict (`<`), so an order paid exactly at the threshold is
    not yet counted as delayed.
    """
    if order.get("status") != "PAID":
        return False
    paid_at = order.get("paid_at")
    if not paid_at:
        return False
    return _parse_dt(paid_at) < cutoff


class StoreError(Exception):
    """Unexpected Store API/transport failure (mapped to a JSON-RPC error)."""


class OrdersAgent:
    """Owns the order tools. Constructed with a Store base URL + shared client
    (no default auth header; bearer is attached per request)."""

    def __init__(self, store_url: str, http: httpx.AsyncClient, *,
                 signing_key: str = "", timeout: float = 10.0):
        self._store_url = store_url.rstrip("/")
        self._http = http
        self._signing_key = signing_key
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

    async def _post(self, path: str, body: dict, *, bearer: str,
                    correlation_id: str | None, idempotency_key: str | None,
                    approval_grant: str | None = None) -> httpx.Response:
        headers = self._headers(bearer, correlation_id)
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        # Defence-in-depth: forward the approval grant so the store can
        # independently authorize the mutation (enforced only when the store
        # opts in; otherwise ignored). The grant is already verified here.
        if approval_grant:
            headers["X-Approval-Grant"] = approval_grant
        try:
            return await self._http.post(self._store_url + path, json=body,
                                         headers=headers, timeout=self._timeout)
        except httpx.HTTPError as e:
            raise StoreError(f"store request failed: {e}") from e

    async def resolve_identity(self, *, bearer: str,
                               correlation_id: str | None = None) -> dict | None:
        """Resolve the caller's {user, merchant} via /auth/me, or None if the
        token is invalid. Used to record task ownership WITHOUT retaining the
        raw bearer, and to revalidate the caller on tasks/get."""
        resp = await self._get("/auth/me", bearer=bearer, params=None,
                               correlation_id=correlation_id)
        if resp.status_code != 200:
            return None
        data = resp.json()
        return {"user": data.get("user"), "merchant": data.get("merchant")}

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
            # "PAID and not shipped for N days" = status == PAID AND payment
            # captured (paid_at) more than N days ago. Measured from the actual
            # payment time, so an order placed long ago but paid recently is not
            # flagged; an order whose paid_at is unknown is excluded (never
            # guessed). See DESIGN.md "delayed-order filtering".
            cutoff = datetime.now(timezone.utc) - timedelta(days=int(paid_older_than_days))
            orders = [o for o in orders if _paid_before(o, cutoff)]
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

    async def execute_mutation(self, args: dict, *, bearer: str, correlation_id=None) -> dict:
        """Grant-gated refund/cancel. This is the only mutation entry point
        exposed by the Orders Agent's A2A workflow: a valid, bound, unexpired
        HMAC grant is required, so a caller cannot mutate via the agent by
        bypassing approval. At execution time we re-resolve the caller's
        merchant, re-read the order, and revalidate state and amount.

        DEFENCE IN DEPTH: the agent also FORWARDS this grant to the Store API as
        the X-Approval-Grant header. When the store runs with
        REQUIRE_APPROVAL_GRANT enabled (the hardened docker-compose default), the
        store independently verifies the grant is bound to the caller's merchant,
        the order and the action — so a direct internal call to POST
        /orders/refund / /orders/cancel cannot bypass the approved workflow even
        with a valid bearer. The network boundary (store published to no host;
        only the orchestrator port exposed) remains the first line of defence;
        grant verification at the store is the second. See store_api/app.py
        (`_authorize_grant`) and tests/test_mutation_authz.py.
        """
        token = args.get("grant")
        if not token:
            return {"ok": False, "error": "missing grant"}
        try:
            grant = verify_grant(token, self._signing_key)
        except GrantError as e:
            return {"ok": False, "error": f"invalid grant: {e}"}

        # Action <-> target_status consistency (defence in depth: the grant is
        # signed, but we still refuse a grant whose target doesn't match action).
        expected_target = {"refund": "REFUNDED", "cancel": "CANCELLED"}.get(grant["action"])
        if expected_target is None or grant.get("target_status") != expected_target:
            return {"ok": False, "error": "grant action/target_status mismatch"}

        # Re-resolve the caller from the forwarded token and bind to the grant.
        me = await self._get("/auth/me", bearer=bearer, params=None,
                             correlation_id=correlation_id)
        if me.status_code != 200:
            return {"ok": False, "error": "unauthorized"}
        if me.json().get("merchant") != grant["merchant_id"]:
            return {"ok": False, "error": "grant/merchant mismatch"}

        # Revalidate order existence, ownership, state and amount NOW.
        look = await self._get("/orders/lookup", bearer=bearer,
                              params={"id": grant["order_id"]}, correlation_id=correlation_id)
        if look.status_code != 200:
            raise StoreError(f"lookup returned HTTP {look.status_code}")
        body = look.json()
        if not body.get("status"):
            return {"ok": False, "error": "order not found at execution"}
        order = body["order"]
        if abs(float(order["total"]) - float(grant["amount"])) > 1e-6:
            return {"ok": False, "error": "order amount changed since proposal"}

        action = grant["action"]
        path = "/orders/refund" if action == "refund" else "/orders/cancel"
        # Idempotency-Key = grant nonce -> duplicate/retried mutations dedupe.
        # expected_status = the signed prior status -> atomic TOCTOU-free check
        # at the store (idempotent replay still short-circuits before it).
        resp = await self._post(path,
                                {"id": grant["order_id"],
                                 "expected_status": grant.get("current_status")},
                                bearer=bearer, correlation_id=correlation_id,
                                idempotency_key=grant["nonce"],
                                approval_grant=token)
        if resp.status_code == 200:
            return {"ok": True, "status": "executed", "action": action,
                    "nonce": grant["nonce"],
                    "order": sanitize_order(resp.json()["order"])}
        if resp.status_code == 409:
            return {"ok": False, "status": "invalid_state",
                    "error": "invalid state transition",
                    "detail": resp.json().get("detail")}
        if resp.status_code in (401, 403):
            return {"ok": False, "error": "unauthorized"}
        if resp.status_code == 404:
            return {"ok": False, "error": "order not found"}
        raise StoreError(f"mutation returned HTTP {resp.status_code}")

    # -- Dispatch ----------------------------------------------------------- #
    async def handle(self, skill: str, args: dict, *, bearer: str,
                     correlation_id: str | None = None) -> dict:
        handler = {
            "lookup_order": self.lookup_order,
            "search_orders": self.search_orders,
            "customer_history": self.customer_history,
            "execute_mutation": self.execute_mutation,
        }.get(skill)
        if handler is None:
            return {"ok": False, "error": f"unknown skill '{skill}'"}
        return await handler(args, bearer=bearer, correlation_id=correlation_id)
