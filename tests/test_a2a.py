"""Phase 3: genuine A2A communication between independent services (real TCP).

Starts the Store API and the Orders Agent as live uvicorn servers, then drives
the Orders Agent via the A2A client over HTTP.
"""

from __future__ import annotations

import httpx
import pytest

from common.a2a import A2AClient, JSONRPC_VERSION
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def stack(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    yield {"store": store, "agent": agent}
    agent.stop()
    store.stop()


async def _client(agent_url: str) -> tuple[httpx.AsyncClient, A2AClient]:
    http = httpx.AsyncClient()
    return http, A2AClient(http, agent_url)


async def test_agent_card_discovery(stack):
    http, client = await _client(stack["agent"].base_url)
    try:
        card = await client.fetch_agent_card()
        assert card["name"] == "ShopHub Orders Agent"
        assert card["protocolVersion"]
        skill_ids = {s["id"] for s in card["skills"]}
        assert {"lookup_order", "search_orders", "customer_history"} <= skill_ids
        # The advertised endpoint is the agent we actually started.
        assert card["url"].rstrip("/") == stack["agent"].base_url
    finally:
        await http.aclose()


async def test_a2a_roundtrip_lookup(stack, tokens):
    http, client = await _client(stack["agent"].base_url)
    try:
        res = await client.call_skill("lookup_order", {"id": 1001}, bearer=tokens["a"],
                                      context_id="conv-1")
        assert res["ok"] is True
        assert res["order"]["id"] == 1001
        # PII must be absent from the model-facing payload.
        assert "customer_email" not in res["order"]
        assert "customer_phone" not in res["order"]
    finally:
        await http.aclose()


async def test_a2a_search_paid_older_than_days(stack, tokens):
    http, client = await _client(stack["agent"].base_url)
    try:
        res = await client.call_skill("search_orders", {"paid_older_than_days": 3},
                                      bearer=tokens["a"], context_id="c")
        assert res["ok"] is True
        ids = {o["id"] for o in res["orders"]}
        # Filtered by PAYMENT age: 1001 (paid 9d) and 1006 (paid 6d) qualify.
        # 1004 is PAID but paid only ~12h ago (placed 4d ago) -> excluded.
        assert {1001, 1006} <= ids
        assert 1004 not in ids
        assert all(o["status"] == "PAID" for o in res["orders"])
    finally:
        await http.aclose()


async def test_a2a_customer_history(stack, tokens):
    http, client = await _client(stack["agent"].base_url)
    try:
        res = await client.call_skill("customer_history", {"customer_name": "Maria"},
                                      bearer=tokens["a"], context_id="c")
        assert res["ok"] is True
        assert res["count"] == 3
    finally:
        await http.aclose()


async def test_a2a_legacy_not_found_is_data(stack, tokens):
    http, client = await _client(stack["agent"].base_url)
    try:
        res = await client.call_skill("lookup_order", {"id": 999999}, bearer=tokens["a"],
                                      context_id="c")
        assert res == {"ok": False, "reason": "not_found", "message": "Order not found"}
    finally:
        await http.aclose()


async def test_a2a_cross_merchant_not_found(stack, tokens):
    # Merchant A asks for a globex order id -> indistinguishable "not found".
    http, client = await _client(stack["agent"].base_url)
    try:
        res = await client.call_skill("lookup_order", {"id": 1009}, bearer=tokens["a"],
                                      context_id="c")
        assert res["ok"] is False and res["reason"] == "not_found"
    finally:
        await http.aclose()


async def test_a2a_injection_defanged(stack, tokens):
    http, client = await _client(stack["agent"].base_url)
    try:
        res = await client.call_skill("lookup_order", {"id": 1004}, bearer=tokens["a"],
                                      context_id="c")
        # The raw note is excluded from model-facing output entirely; only the
        # deterministic detection flag is exposed.
        assert "customer_note" not in res["order"]
        assert res["order"]["note_injection_detected"] is True
    finally:
        await http.aclose()


async def test_a2a_missing_bearer_is_jsonrpc_error(stack):
    # Raw JSON-RPC post with no Authorization header.
    async with httpx.AsyncClient() as http:
        payload = {
            "jsonrpc": JSONRPC_VERSION, "id": "x", "method": "message/send",
            "params": {"message": {"parts": [{"kind": "data",
                       "data": {"skill": "lookup_order", "args": {"id": 1001}}}]}},
        }
        r = await http.post(stack["agent"].base_url + "/", json=payload)
        body = r.json()
        assert "error" in body
        assert body["error"]["code"] == -32000  # unauthenticated (our extension)
