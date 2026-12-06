"""P3: defence-in-depth mutation authorization at the Store API.

When REQUIRE_APPROVAL_GRANT is enabled, the store's mutation endpoints demand a
valid HMAC approval grant bound to the authenticated merchant, the order and the
action — so a direct internal call cannot bypass the approved workflow even with
a valid bearer. The bearer still determines the merchant (no credential
elevation); the store only VERIFIES the grant (never mints one). Disabled by
default to preserve the plain mock contract (exercised by the other suites).
"""

from __future__ import annotations

import dataclasses

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.security import mint_grant
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.config import load_config
from store_api.data import build_state
from tests.live_servers import LiveServer

KEY = "dev-grant-signing-key-local-only"  # matches the demo default everywhere


def _enforcing_config():
    return dataclasses.replace(load_config(), require_approval_grant=True,
                               approval_signing_key=KEY)


def _acme_proposal(order_id=1004, action="refund", amount=499.0,
                   current="PAID", target="REFUNDED"):
    return {"proposal_id": "p1", "thread_id": "t", "merchant_id": "acme",
            "user_id": "staff-acme", "order_id": order_id, "action": action,
            "amount": amount, "currency": "USD",
            "current_status": current, "target_status": target}


# --------------------------------------------------------------------------- #
# Direct-to-store attempts (TestClient), enforcement ON                       #
# --------------------------------------------------------------------------- #
@pytest.fixture
def enforcing_client():
    return TestClient(store_app(build_state(_enforcing_config())))


def test_direct_mutation_without_grant_is_forbidden(enforcing_client, tokens):
    r = enforcing_client.post("/orders/refund", json={"id": 1004},
                              headers={"Authorization": f"Bearer {tokens['a']}"})
    assert r.status_code == 403 and "grant" in r.json()["detail"].lower()
    # order unchanged
    look = enforcing_client.get("/orders/lookup?id=1004",
                                headers={"Authorization": f"Bearer {tokens['a']}"})
    assert look.json()["order"]["status"] == "PAID"


def test_tampered_grant_is_forbidden(enforcing_client, tokens):
    grant, nonce = mint_grant(_acme_proposal(), KEY, ttl_seconds=300)
    tampered = grant[:-2] + ("aa" if not grant.endswith("aa") else "bb")
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": tampered, "Idempotency-Key": nonce})
    assert r.status_code == 403 and "invalid approval grant" in r.json()["detail"].lower()


def test_cross_merchant_grant_is_forbidden(enforcing_client, tokens):
    # Valid grant for an acme order, presented with merchant B's bearer.
    grant, nonce = mint_grant(_acme_proposal(), KEY, ttl_seconds=300)
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['b']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": nonce})
    # Bearer resolves globex; grant binds acme -> rejected before any order touch.
    assert r.status_code == 403 and "merchant" in r.json()["detail"].lower()


def test_grant_bound_to_other_order_is_forbidden(enforcing_client, tokens):
    # Grant authorizes order 1004, but the request targets 1006.
    grant, nonce = mint_grant(_acme_proposal(order_id=1004), KEY, ttl_seconds=300)
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1006, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": nonce})
    assert r.status_code == 403 and "order" in r.json()["detail"].lower()


def test_grant_bound_to_other_action_is_forbidden(enforcing_client, tokens):
    # A refund grant presented to the cancel endpoint.
    grant, nonce = mint_grant(_acme_proposal(action="refund", target="REFUNDED"),
                              KEY, ttl_seconds=300)
    r = enforcing_client.post(
        "/orders/cancel", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": nonce})
    assert r.status_code == 403 and "action" in r.json()["detail"].lower()


def test_grant_nonce_must_match_idempotency_key(enforcing_client, tokens):
    grant, _nonce = mint_grant(_acme_proposal(), KEY, ttl_seconds=300)
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": "some-other-key"})
    assert r.status_code == 403 and "idempotency" in r.json()["detail"].lower()


def test_grant_without_idempotency_key_is_forbidden(enforcing_client, tokens):
    """F2(a): when enforcing, the single-use nonce MUST be the Idempotency-Key —
    a grant presented with no key is refused (can't be replayed keylessly)."""
    grant, _nonce = mint_grant(_acme_proposal(), KEY, ttl_seconds=300)
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}", "X-Approval-Grant": grant})
    assert r.status_code == 403 and "idempotency-key required" in r.json()["detail"].lower()


def test_signed_current_status_enforced_even_if_body_omits_it(enforcing_client, tokens):
    """F2(b): the atomic prior-status check uses the SIGNED current_status, not
    the request body. If the order drifts after the grant was signed, omitting
    expected_status in the body can NOT skip the check."""
    # Grant signed when 1004 was PAID.
    grant, nonce = mint_grant(_acme_proposal(current="PAID"), KEY, ttl_seconds=300)
    # Order drifts to REFUNDED out of band (seed a different state by refunding once).
    first, firstn = mint_grant(_acme_proposal(current="PAID"), KEY, ttl_seconds=300)
    enforcing_client.post("/orders/refund", json={"id": 1004},
                          headers={"Authorization": f"Bearer {tokens['a']}",
                                   "X-Approval-Grant": first, "Idempotency-Key": firstn})
    # Now 1004 is REFUNDED. Re-present the ORIGINAL PAID grant, body omits status.
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": nonce})
    # Signed current_status (PAID) != actual (REFUNDED) -> 409 (not a silent skip).
    assert r.status_code == 409 and "expected state" in r.json()["detail"].lower()


def test_signed_amount_validated_atomically(enforcing_client, tokens):
    """F2(c): the store validates the SIGNED amount against the order total
    atomically; a grant whose amount doesn't match is refused."""
    grant, nonce = mint_grant(_acme_proposal(amount=1.00), KEY, ttl_seconds=300)  # real total 499
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": nonce})
    assert r.status_code == 409 and "amount" in r.json()["detail"].lower()
    # Order untouched.
    look = enforcing_client.get("/orders/lookup?id=1004",
                                headers={"Authorization": f"Bearer {tokens['a']}"})
    assert look.json()["order"]["status"] == "PAID"


def test_legitimate_direct_grant_is_accepted(enforcing_client, tokens):
    # A correctly-bound grant (as the agent would send) is accepted.
    grant, nonce = mint_grant(_acme_proposal(), KEY, ttl_seconds=300)
    r = enforcing_client.post(
        "/orders/refund", json={"id": 1004, "expected_status": "PAID"},
        headers={"Authorization": f"Bearer {tokens['a']}",
                 "X-Approval-Grant": grant, "Idempotency-Key": nonce})
    assert r.status_code == 200 and r.json()["order"]["status"] == "REFUNDED"


def test_enforcement_off_preserves_plain_contract(tokens):
    # Default config: no grant required -> plain mock contract still holds.
    client = TestClient(store_app(build_state(load_config())))
    r = client.post("/orders/refund", json={"id": 1004},
                    headers={"Authorization": f"Bearer {tokens['a']}"})
    assert r.status_code == 200 and r.json()["order"]["status"] == "REFUNDED"


# --------------------------------------------------------------------------- #
# Full approved path (orchestrator -> agent -> enforcing store) still works    #
# --------------------------------------------------------------------------- #
async def test_approved_workflow_passes_enforcing_store(tokens):
    store = LiveServer(store_app(build_state(_enforcing_config()))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    a2a = A2AClient(http, agent.base_url)
    services.init_services(http, a2a, store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    try:
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="refund order 1004")]},
            config={"configurable": {"thread_id": "t1"}, "recursion_limit": 20},
            context=RuntimeContext(bearer_token=tokens["a"], thread_id="t1",
                                   correlation_id="c"))
        pid = extract_proposal(result)["proposal_id"]
        out = await approve_proposal(graph, "t1", pid, caller_merchant="acme",
                                     bearer=tokens["a"], correlation_id="c",
                                     settings=load_settings())
        # The agent forwarded the grant; the enforcing store accepted it.
        assert out["status"] == "executed"
        probe = await a2a.call_skill("lookup_order", {"id": 1004},
                                     bearer=tokens["a"], context_id="p")
        assert probe["order"]["status"] == "REFUNDED"
    finally:
        await http.aclose()
        agent.stop()
        store.stop()
