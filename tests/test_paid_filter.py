"""Payment-age ("paid, not shipped for N days") filtering on paid_at.

Delayed-shipment filtering is measured from the order's PAYMENT time (paid_at),
not when it was placed. These tests pin:
  * an old order paid recently is EXCLUDED;
  * a PAID order whose payment is older than N days is INCLUDED;
  * unpaid / shipped / cancelled / refunded orders are EXCLUDED;
  * a missing paid_at is handled safely (excluded, never guessed);
  * the strict threshold boundary;
  * tenant isolation of the filtered result.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from common.a2a import A2AClient
from orders_agent.skills import _paid_before
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


def _iso(dt: datetime) -> str:
    return dt.isoformat()


NOW = datetime.now(timezone.utc)
CUTOFF = NOW - timedelta(days=3)


# ---- unit: the payment-age predicate ------------------------------------- #
def test_paid_old_payment_is_included():
    assert _paid_before({"status": "PAID", "paid_at": _iso(NOW - timedelta(days=5))}, CUTOFF)


def test_paid_recent_payment_is_excluded():
    # Placed long ago is irrelevant; only the payment time matters.
    assert not _paid_before(
        {"status": "PAID", "placed_at": _iso(NOW - timedelta(days=30)),
         "paid_at": _iso(NOW - timedelta(hours=12))}, CUTOFF)


@pytest.mark.parametrize("status", ["PLACED", "SHIPPED", "DELIVERED", "CANCELLED", "REFUNDED"])
def test_non_paid_statuses_excluded(status):
    assert not _paid_before(
        {"status": status, "paid_at": _iso(NOW - timedelta(days=10))}, CUTOFF)


def test_missing_paid_at_is_excluded_not_guessed():
    assert not _paid_before({"status": "PAID", "paid_at": None}, CUTOFF)
    assert not _paid_before({"status": "PAID"}, CUTOFF)  # key absent entirely


def test_threshold_boundary_is_strict():
    exactly_at = _iso(CUTOFF)                      # paid exactly N days ago
    just_older = _iso(CUTOFF - timedelta(seconds=1))
    assert not _paid_before({"status": "PAID", "paid_at": exactly_at}, CUTOFF)
    assert _paid_before({"status": "PAID", "paid_at": just_older}, CUTOFF)


# ---- integration: over genuine A2A against the seed store ----------------- #
@pytest.fixture
def stack(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    yield {"store": store, "agent": agent}
    agent.stop()
    store.stop()


async def _search(agent_url, bearer, days):
    async with httpx.AsyncClient() as http:
        client = A2AClient(http, agent_url)
        return await client.call_skill("search_orders", {"paid_older_than_days": days},
                                       bearer=bearer, context_id="c")


async def test_seed_payment_age_filter_acme(stack, tokens):
    res = await _search(stack["agent"].base_url, tokens["a"], 3)
    assert res["ok"] is True
    ids = {o["id"] for o in res["orders"]}
    # Included: 1001 (paid 9d), 1006 (paid 6d). Excluded: 1004 (PAID but paid
    # ~12h ago despite being placed 4d ago), 1005 (PLACED/unpaid), 1002 (SHIPPED),
    # 1007 (CANCELLED), 1003/1008 (DELIVERED).
    assert ids == {1001, 1006}
    assert all(o["status"] == "PAID" for o in res["orders"])
    # The recently-paid old order and the unpaid/other-status orders are gone.
    for excluded in (1004, 1005, 1002, 1007, 1003, 1008):
        assert excluded not in ids
    # paid_at is exposed to the model (nullable), PII is not.
    sample = next(o for o in res["orders"] if o["id"] == 1001)
    assert "paid_at" in sample and sample["paid_at"]
    assert "customer_email" not in sample and "customer_phone" not in sample


async def test_seed_payment_age_filter_tenant_isolated(stack, tokens):
    # globex sees only its own delayed order (1009, paid 5d); never acme's.
    res = await _search(stack["agent"].base_url, tokens["b"], 3)
    ids = {o["id"] for o in res["orders"]}
    assert ids == {1009}                       # 1011 paid 2d (recent) -> excluded
    assert all(o["id"] >= 1009 for o in res["orders"])  # no acme ids leak


async def test_old_unpaid_order_not_flagged(stack, tokens):
    # 1013 (globex) was PLACED 8 days ago but NEVER paid -> must not appear.
    res = await _search(stack["agent"].base_url, tokens["b"], 3)
    assert 1013 not in {o["id"] for o in res["orders"]}
