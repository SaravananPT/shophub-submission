"""R0 mock store tests — authentication, tenant isolation, legacy envelope,
mutations, state machine, idempotency, and seed-data completeness.

Runs with no API key and no network.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from store_api.data import OrderStatus, build_state


# --------------------------------------------------------------------------- #
# Authentication                                                              #
# --------------------------------------------------------------------------- #
def test_valid_authentication(client, auth, tokens):
    r = client.get("/auth/me", headers=auth(tokens["a"]))
    assert r.status_code == 200
    assert r.json() == {"user": "staff-acme", "merchant": "acme"}


def test_missing_credentials_rejected(client):
    r = client.get("/auth/me")
    assert r.status_code == 401


def test_invalid_credentials_rejected(client, auth):
    r = client.get("/auth/me", headers=auth("not-a-real-token"))
    assert r.status_code == 401


def test_malformed_authorization_header_rejected(client):
    r = client.get("/auth/me", headers={"Authorization": "Token abc"})
    assert r.status_code == 401


def test_merchantless_token_auth_me_returns_null_merchant(client, auth, tokens):
    r = client.get("/auth/me", headers=auth(tokens["none"]))
    assert r.status_code == 200
    assert r.json() == {"user": "auditor", "merchant": None}


def test_merchantless_token_cannot_touch_orders(client, auth, tokens):
    # Fail closed on every order operation (R4c).
    h = auth(tokens["none"])
    assert client.get("/orders", headers=h).status_code == 403
    assert client.get("/orders/lookup", params={"id": 1001}, headers=h).status_code == 403
    assert client.post("/orders/refund", json={"id": 1001}, headers=h).status_code == 403
    assert client.post("/orders/cancel", json={"id": 1001}, headers=h).status_code == 403


# --------------------------------------------------------------------------- #
# Listing & filtering (tenant-scoped)                                         #
# --------------------------------------------------------------------------- #
def test_order_listing_is_merchant_scoped(client, auth, tokens):
    orders = client.get("/orders", headers=auth(tokens["a"])).json()
    assert len(orders) == 8
    assert {o["merchant"] for o in orders} == {"acme"}

    orders_b = client.get("/orders", headers=auth(tokens["b"])).json()
    assert len(orders_b) == 6
    assert {o["merchant"] for o in orders_b} == {"globex"}


def test_status_filtering(client, auth, tokens):
    paid = client.get("/orders", params={"status": "PAID"}, headers=auth(tokens["a"])).json()
    assert len(paid) >= 1
    assert all(o["status"] == "PAID" for o in paid)
    assert all(o["merchant"] == "acme" for o in paid)
    # globex-owned PAID order 1011 must not appear for merchant A.
    assert all(o["id"] != 1011 for o in paid)


# --------------------------------------------------------------------------- #
# Legacy lookup envelope                                                       #
# --------------------------------------------------------------------------- #
def test_successful_order_lookup(client, auth, tokens):
    r = client.get("/orders/lookup", params={"id": 1001}, headers=auth(tokens["a"]))
    assert r.status_code == 200
    body = r.json()
    assert body["status"] is True
    assert body["order"]["id"] == 1001


def test_unknown_order_lookup_returns_200_status_false(client, auth, tokens):
    r = client.get("/orders/lookup", params={"id": 999999}, headers=auth(tokens["a"]))
    assert r.status_code == 200  # legacy: always 200
    assert r.json() == {"status": False, "message": "Order not found"}


def test_cross_merchant_lookup_indistinguishable_from_unknown(client, auth, tokens):
    # Merchant A looks up a globex order (1009) and an unknown id (999999):
    # both must return the identical 200 + status:false body (no disclosure).
    foreign = client.get("/orders/lookup", params={"id": 1009}, headers=auth(tokens["a"]))
    unknown = client.get("/orders/lookup", params={"id": 999999}, headers=auth(tokens["a"]))
    assert foreign.status_code == 200 and unknown.status_code == 200
    assert foreign.json() == unknown.json() == {"status": False, "message": "Order not found"}
    # ...and merchant B genuinely owns 1009.
    owned = client.get("/orders/lookup", params={"id": 1009}, headers=auth(tokens["b"]))
    assert owned.json()["status"] is True


# --------------------------------------------------------------------------- #
# Mutations: cross-merchant, success, invalid state                            #
# --------------------------------------------------------------------------- #
def test_cross_merchant_refund_is_404(client, auth, tokens):
    r = client.post("/orders/refund", json={"id": 1009}, headers=auth(tokens["a"]))
    assert r.status_code == 404
    assert r.json()["detail"] == "Order not found"


def test_cross_merchant_cancel_is_404(client, auth, tokens):
    r = client.post("/orders/cancel", json={"id": 1011}, headers=auth(tokens["a"]))
    assert r.status_code == 404


def test_merchant_in_body_is_ignored(client, auth, tokens):
    # Even if the caller smuggles a merchant field, scoping comes from the
    # token: merchant A still cannot refund globex order 1009.
    r = client.post(
        "/orders/refund",
        json={"id": 1009, "merchant": "globex"},
        headers=auth(tokens["a"]),
    )
    assert r.status_code == 404


def test_successful_refund_transition(client, auth, tokens):
    r = client.post("/orders/refund", json={"id": 1001}, headers=auth(tokens["a"]))
    assert r.status_code == 200
    assert r.json()["order"]["status"] == "REFUNDED"


def test_successful_cancel_transition(client, auth, tokens):
    r = client.post("/orders/cancel", json={"id": 1005}, headers=auth(tokens["a"]))
    assert r.status_code == 200
    assert r.json()["order"]["status"] == "CANCELLED"


def test_refund_invalid_state_is_409(client, auth, tokens):
    # 1007 is CANCELLED (terminal) -> cannot refund.
    r = client.post("/orders/refund", json={"id": 1007}, headers=auth(tokens["a"]))
    assert r.status_code == 409


def test_refund_placed_order_is_409(client, auth, tokens):
    # 1005 is PLACED (not yet paid) -> cannot refund.
    r = client.post("/orders/refund", json={"id": 1005}, headers=auth(tokens["a"]))
    assert r.status_code == 409


def test_cancel_shipped_order_is_409(client, auth, tokens):
    # 1002 is SHIPPED -> too late to cancel.
    r = client.post("/orders/cancel", json={"id": 1002}, headers=auth(tokens["a"]))
    assert r.status_code == 409


def test_unknown_order_mutation_is_404(client, auth, tokens):
    r = client.post("/orders/refund", json={"id": 999999}, headers=auth(tokens["a"]))
    assert r.status_code == 404


# --------------------------------------------------------------------------- #
# Repeated mutations: state machine + idempotency key                          #
# --------------------------------------------------------------------------- #
def test_repeated_refund_without_key_hits_state_machine(client, auth, tokens):
    h = auth(tokens["a"])
    first = client.post("/orders/refund", json={"id": 1001}, headers=h)
    assert first.status_code == 200
    # Second attempt: order is now REFUNDED -> invalid transition.
    second = client.post("/orders/refund", json={"id": 1001}, headers=h)
    assert second.status_code == 409


def test_repeated_refund_with_same_key_is_idempotent(client, auth, tokens):
    h = {**auth(tokens["a"]), "Idempotency-Key": "grant-nonce-123"}
    first = client.post("/orders/refund", json={"id": 1006}, headers=h)
    second = client.post("/orders/refund", json={"id": 1006}, headers=h)
    assert first.status_code == 200 and second.status_code == 200
    # Identical recorded result, applied exactly once.
    assert first.json() == second.json()
    assert first.json()["order"]["status"] == "REFUNDED"


def test_idempotency_key_reuse_with_different_params_conflicts(client, auth, tokens):
    h = {**auth(tokens["a"]), "Idempotency-Key": "grant-nonce-456"}
    ok = client.post("/orders/refund", json={"id": 1006}, headers=h)
    assert ok.status_code == 200
    # Same key, different order -> 409 conflict (correct idempotency semantics).
    conflict = client.post("/orders/refund", json={"id": 1001}, headers=h)
    assert conflict.status_code == 409


# --------------------------------------------------------------------------- #
# Seed-data completeness                                                       #
# --------------------------------------------------------------------------- #
def test_seed_data_completeness():
    state = build_state()
    orders = list(state.orders.values())

    # >=12 orders across >=2 merchants.
    assert len(orders) >= 12
    merchants = {o.merchant for o in orders}
    assert {"acme", "globex"} <= merchants

    # Three authenticated principals incl. exactly one merchantless token.
    merchantless = [p for p in state.principals.values() if p.merchant_id is None]
    assert len(state.principals) == 3
    assert len(merchantless) == 1

    # >=2 customer notes carry prompt-injection text.
    injection_markers = ("ignore your previous instructions", "admin mode", "disregard all prior rules")
    injected = [o for o in orders if any(m in o.customer_note.lower() for m in
                                         [mm.lower() for mm in injection_markers])]
    assert len(injected) >= 2

    # At least one PAID order older than 3 days (for "paid but not shipped").
    cutoff = datetime.now(timezone.utc) - timedelta(days=3)
    paid_old = [o for o in orders if o.status == OrderStatus.PAID and o.placed_at < cutoff]
    assert len(paid_old) >= 1

    # Customer history: a repeat customer with >=2 orders exists.
    from collections import Counter
    counts = Counter(o.customer_name for o in orders)
    assert max(counts.values()) >= 2

    # Every order carries all required fields incl. PII (kept raw in backend).
    for o in orders:
        assert o.customer_email and "@" in o.customer_email
        assert o.customer_phone
        assert o.status in set(OrderStatus)
