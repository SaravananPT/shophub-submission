"""FastAPI mock store (R0).

Endpoints, all scoped to the caller's merchant resolved from the bearer token:

    GET  /auth/me
    GET  /orders?status=
    GET  /orders/lookup?id=      (legacy: always HTTP 200, status:false on miss)
    POST /orders/refund          (404 unknown/foreign, 409 bad state)
    POST /orders/cancel          (404 unknown/foreign, 409 bad state)
    GET  /healthz

Security invariants enforced here (never in an LLM):
  * merchant identity comes ONLY from the token, never from the request body;
  * invalid/missing tokens -> 401; valid-but-merchantless -> 403 (fail closed);
  * unknown and foreign orders are indistinguishable in every response, so a
    caller cannot probe whether another merchant owns an id.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from store_api.data import (
    Order,
    OrderStatus,
    Principal,
    StoreState,
    build_state,
    can_cancel,
    can_refund,
)

_ORDER_NOT_FOUND = "Order not found"  # identical for unknown AND foreign orders


class MutationRequest(BaseModel):
    id: int  # merchant is NEVER taken from the body; only `id` + optional guard
    # Optional prior-status assertion from a signed grant, re-checked atomically.
    expected_status: str | None = None


def _parse_bearer(authorization: str | None) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None


def get_state(request: Request) -> StoreState:
    return request.app.state.store


def get_principal(
    authorization: Annotated[str | None, Header()] = None,
    state: StoreState = Depends(get_state),
) -> Principal:
    """Resolve the caller from the bearer token, or 401."""
    token = _parse_bearer(authorization)
    if token is None:
        raise HTTPException(status_code=401, detail="Missing or malformed bearer token")
    principal = state.principals.get(token)
    if principal is None:
        raise HTTPException(status_code=401, detail="Invalid token")
    return principal


def require_merchant(principal: Principal = Depends(get_principal)) -> Principal:
    """Fail closed: a valid token with no merchant may not touch orders."""
    if principal.merchant_id is None:
        raise HTTPException(
            status_code=403, detail="Token is valid but not associated with a merchant"
        )
    return principal


def _order_json(order: Order) -> dict:
    return order.model_dump(mode="json")


async def _mutate(
    *,
    state: StoreState,
    principal: Principal,
    order_id: int,
    action: str,
    expected_status: str | None,
    idempotency_key: str | None,
) -> dict:
    """Atomically validate and apply a refund/cancel for the caller's merchant.

    Order of checks (all under one lock, so validation + transition are atomic):
      1. idempotent replay — scoped to the authenticated merchant, so a cached
         result is only ever returned to the principal that created it;
      2. ownership — unknown/foreign orders are an identical 404 (no disclosure);
      3. expected-state — if the caller asserts the order's prior status
         (from a signed grant), it is re-checked here atomically (closes the
         read-then-mutate TOCTOU gap);
      4. transition legality.
    """
    allowed_from = can_refund if action == "refund" else can_cancel
    target = OrderStatus.REFUNDED if action == "refund" else OrderStatus.CANCELLED

    async with state.lock:
        # (1) Idempotent replay, keyed by (merchant, key) so it can never leak
        # another merchant's recorded result.
        ledger_key = (principal.merchant_id, idempotency_key) if idempotency_key else None
        if ledger_key is not None:
            recorded = state.idempotency.get(ledger_key)
            if recorded is not None:
                if recorded["action"] != action or recorded["id"] != order_id:
                    raise HTTPException(
                        status_code=409,
                        detail="Idempotency-Key reused with different parameters",
                    )
                return recorded["body"]

        # (2) Ownership — validated BEFORE any further processing.
        order = state.orders.get(order_id)
        if order is None or order.merchant != principal.merchant_id:
            raise HTTPException(status_code=404, detail=_ORDER_NOT_FOUND)

        # (3) Expected-state (atomic). Only applied when the caller asserts it.
        if expected_status is not None and order.status.value != expected_status:
            raise HTTPException(
                status_code=409,
                detail=f"Order no longer in expected state {expected_status} "
                       f"(now {order.status.value})",
            )

        # (4) Transition legality.
        if not allowed_from(order.status):
            raise HTTPException(
                status_code=409,
                detail=f"Cannot {action} order in state {order.status.value}",
            )

        order.status = target
        body = {
            "status": True,
            "message": f"Order {action}ed",
            "order": _order_json(order),
        }
        if ledger_key is not None:
            state.idempotency[ledger_key] = {
                "action": action,
                "id": order_id,
                "body": body,
            }
        return body


def create_app(state: StoreState | None = None) -> FastAPI:
    from common.correlation import configure_logging
    configure_logging()  # emit structured JSON logs in normal runtime
    app = FastAPI(title="ShopHub Mock Store", version="0.1.0")
    app.state.store = state or build_state()

    @app.middleware("http")
    async def _log_correlation(request: Request, call_next):
        # Log the forwarded correlation id so a turn is traceable into the store.
        from common.correlation import log_event
        log_event("store-api", "request",
                  request.headers.get("x-correlation-id"),
                  method=request.method, path=request.url.path)
        return await call_next(request)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/auth/me")
    def auth_me(principal: Principal = Depends(get_principal)) -> dict:
        # Returns merchant possibly null; does NOT require a merchant.
        return {"user": principal.user, "merchant": principal.merchant_id}

    @app.get("/orders")
    def list_orders(
        status: OrderStatus | None = None,
        principal: Principal = Depends(require_merchant),
        state: StoreState = Depends(get_state),
    ) -> list[dict]:
        results = [
            o for o in state.orders.values() if o.merchant == principal.merchant_id
        ]
        if status is not None:
            results = [o for o in results if o.status == status]
        results.sort(key=lambda o: o.placed_at, reverse=True)
        return [_order_json(o) for o in results]

    @app.get("/orders/lookup")
    def lookup_order(
        id: int,
        principal: Principal = Depends(require_merchant),
        state: StoreState = Depends(get_state),
    ) -> dict:
        # Legacy contract: ALWAYS HTTP 200. Failure is signalled in the body,
        # identically for unknown and foreign orders.
        order = state.orders.get(id)
        if order is None or order.merchant != principal.merchant_id:
            return {"status": False, "message": _ORDER_NOT_FOUND}
        return {"status": True, "order": _order_json(order)}

    @app.post("/orders/refund")
    async def refund_order(
        body: MutationRequest,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
        principal: Principal = Depends(require_merchant),
        state: StoreState = Depends(get_state),
    ) -> dict:
        return await _mutate(
            state=state, principal=principal, order_id=body.id,
            action="refund", expected_status=body.expected_status,
            idempotency_key=idempotency_key,
        )

    @app.post("/orders/cancel")
    async def cancel_order(
        body: MutationRequest,
        idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key")] = None,
        principal: Principal = Depends(require_merchant),
        state: StoreState = Depends(get_state),
    ) -> dict:
        return await _mutate(
            state=state, principal=principal, order_id=body.id,
            action="cancel", expected_status=body.expected_status,
            idempotency_key=idempotency_key,
        )

    return app


# Module-level app for `uvicorn store_api.app:app`.
app = create_app()
