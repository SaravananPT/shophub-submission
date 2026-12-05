"""Phase 7: human-in-the-loop refund/cancel with HMAC grants (R5 + security 11-15).

Covers: proposal-without-mutation, approve-executes, reject-no-mutation,
unauthorized approval, idempotent/concurrent approval, direct-mutation bypass,
tampered/expired grants, and order-state change before approval (revalidation).
"""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.security import mint_grant
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import (
    ApprovalError,
    approve_proposal,
    extract_proposal,
    reject_proposal,
)
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def hitl(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    a2a = A2AClient(http, agent.base_url)
    services.init_services(http, a2a, store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    yield {"graph": graph, "a2a": a2a, "http": http, "settings": load_settings()}
    agent.stop()
    store.stop()


def _ctx(bearer, thread):
    return RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c")


async def _start(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
        context=_ctx(bearer, thread))


async def _order_status(a2a, order_id, bearer):
    res = await a2a.call_skill("lookup_order", {"id": order_id}, bearer=bearer,
                               context_id="probe")
    return res["order"]["status"] if res.get("ok") else None


def test_all_mutation_tools_are_gated_by_hitl():
    """Safety net: any mutation-capable tool MUST be gated (routed to approval),
    never runnable as a read tool. Fails loudly if a future tool drifts out of
    the HITL set, so a new irreversible/financial action can't skip approval.
    """
    import re

    from orchestrator.tools import (
        ALL_TOOLS,
        MUTATION_TOOLS,
        PROPOSE_TOOLS,
        READ_TOOLS,
    )

    propose_names = {t.name for t in PROPOSE_TOOLS}
    read_names = {t.name for t in READ_TOOLS}

    # 1. The proposal tools and the gated set must match exactly (no drift).
    assert propose_names == MUTATION_TOOLS, (
        f"PROPOSE_TOOLS {propose_names} != MUTATION_TOOLS {MUTATION_TOOLS} — "
        "a proposal tool is not gated (or vice versa)")

    # 2. A gated tool must NEVER also be a read tool (ToolNode runs READ_TOOLS,
    #    which would auto-execute it without approval).
    assert MUTATION_TOOLS.isdisjoint(read_names), (
        f"mutation tool(s) {MUTATION_TOOLS & read_names} are in READ_TOOLS and "
        "would execute without human approval")

    # 3. Naming convention: anything that looks like a mutation must be gated —
    #    catches a dev adding e.g. refund_order/execute_* as a read tool.
    mutating = re.compile(r"(refund|cancel|execute|delete|mutate|charge)", re.I)
    for t in ALL_TOOLS:
        if mutating.search(t.name) and t.name not in MUTATION_TOOLS:
            raise AssertionError(
                f"tool {t.name!r} looks mutating but is not in MUTATION_TOOLS — "
                "gate it through the human-in-the-loop path")


async def test_refund_proposal_raises_without_mutation(hitl, tokens):
    g, a2a = hitl["graph"], hitl["a2a"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    proposal = extract_proposal(result)
    assert proposal is not None
    assert proposal["order_id"] == 1004 and proposal["action"] == "refund"
    assert proposal["amount"] == 499.00
    # No mutation yet: order 1004 is still PAID.
    assert await _order_status(a2a, 1004, tokens["a"]) == "PAID"


async def test_approve_executes_mutation(hitl, tokens):
    g, a2a = hitl["graph"], hitl["a2a"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]
    out = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=hitl["settings"])
    assert out["status"] == "executed"
    assert await _order_status(a2a, 1004, tokens["a"]) == "REFUNDED"


async def test_reject_leaves_order_unchanged(hitl, tokens):
    g, a2a = hitl["graph"], hitl["a2a"]
    result = await _start(g, "cancel order 1005", tokens["a"], "t1")
    proposal = extract_proposal(result)
    assert proposal["action"] == "cancel" and proposal["order_id"] == 1005
    await reject_proposal(g, "t1", proposal["proposal_id"], caller_merchant="acme",
                          bearer=tokens["a"], correlation_id="c")
    assert await _order_status(a2a, 1005, tokens["a"]) == "PLACED"  # unchanged


async def test_unauthorized_approval_rejected(hitl, tokens):
    g, a2a = hitl["graph"], hitl["a2a"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]
    # A globex staffer tries to approve an acme proposal.
    with pytest.raises(ApprovalError):
        await approve_proposal(g, "t1", pid, caller_merchant="globex",
                               bearer=tokens["b"], correlation_id="c",
                               settings=hitl["settings"])
    assert await _order_status(a2a, 1004, tokens["a"]) == "PAID"  # no mutation


async def test_repeated_approval_is_idempotent(hitl, tokens):
    g = hitl["graph"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]
    first = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                   bearer=tokens["a"], correlation_id="c",
                                   settings=hitl["settings"])
    second = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                    bearer=tokens["a"], correlation_id="c",
                                    settings=hitl["settings"])
    assert first["status"] == "executed" and not first.get("replayed")
    # Replay returns the real outcome again, flagged as a replay (not re-executed).
    assert second["status"] == "executed" and second["replayed"] is True


async def test_concurrent_approvals_execute_once(hitl, tokens):
    g, a2a = hitl["graph"], hitl["a2a"]
    result = await _start(g, "refund order 1006", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]
    outs = await asyncio.gather(
        approve_proposal(g, "t1", pid, caller_merchant="acme", bearer=tokens["a"],
                         correlation_id="c", settings=hitl["settings"]),
        approve_proposal(g, "t1", pid, caller_merchant="acme", bearer=tokens["a"],
                         correlation_id="c", settings=hitl["settings"]),
    )
    assert all(o["status"] == "executed" for o in outs)
    # Exactly one actually executed; the other was an idempotent replay.
    assert sum(1 for o in outs if o.get("replayed")) == 1
    assert await _order_status(a2a, 1006, tokens["a"]) == "REFUNDED"


async def test_direct_mutation_bypass_rejected(hitl, tokens):
    # Calling execute_mutation directly (no approval) must not mutate.
    a2a = hitl["a2a"]
    no_grant = await a2a.call_skill("execute_mutation", {}, bearer=tokens["a"],
                                    context_id="x")
    assert no_grant["ok"] is False
    bad = await a2a.call_skill("execute_mutation", {"grant": "garbage.sig"},
                               bearer=tokens["a"], context_id="x")
    assert bad["ok"] is False
    assert await _order_status(a2a, 1004, tokens["a"]) == "PAID"  # untouched


async def test_tampered_grant_rejected(hitl, tokens):
    a2a, settings = hitl["a2a"], hitl["settings"]
    proposal = {"proposal_id": "p", "thread_id": "t", "merchant_id": "acme",
                "user_id": "staff-acme", "order_id": 1004, "action": "refund",
                "amount": 499.0, "currency": "USD", "current_status": "PAID", "target_status": "REFUNDED"}
    grant, _ = mint_grant(proposal, settings.approval_signing_key, ttl_seconds=300)
    tampered = grant[:-2] + ("aa" if not grant.endswith("aa") else "bb")
    res = await a2a.call_skill("execute_mutation", {"grant": tampered},
                               bearer=tokens["a"], context_id="x")
    assert res["ok"] is False and "invalid grant" in res["error"]
    assert await _order_status(a2a, 1004, tokens["a"]) == "PAID"


async def test_expired_grant_rejected(hitl, tokens):
    a2a, settings = hitl["a2a"], hitl["settings"]
    proposal = {"proposal_id": "p", "thread_id": "t", "merchant_id": "acme",
                "user_id": "staff-acme", "order_id": 1004, "action": "refund",
                "amount": 499.0, "currency": "USD", "current_status": "PAID", "target_status": "REFUNDED"}
    grant, _ = mint_grant(proposal, settings.approval_signing_key, ttl_seconds=-1)
    res = await a2a.call_skill("execute_mutation", {"grant": grant},
                               bearer=tokens["a"], context_id="x")
    assert res["ok"] is False and "expired" in res["error"]


async def test_grant_bound_to_merchant(hitl, tokens):
    # A valid grant for an acme order, presented with merchant B's token, fails.
    a2a, settings = hitl["a2a"], hitl["settings"]
    proposal = {"proposal_id": "p", "thread_id": "t", "merchant_id": "acme",
                "user_id": "staff-acme", "order_id": 1004, "action": "refund",
                "amount": 499.0, "currency": "USD", "current_status": "PAID", "target_status": "REFUNDED"}
    grant, _ = mint_grant(proposal, settings.approval_signing_key, ttl_seconds=300)
    res = await a2a.call_skill("execute_mutation", {"grant": grant},
                               bearer=tokens["b"], context_id="x")
    assert res["ok"] is False and "mismatch" in res["error"]


async def test_order_state_change_before_approval(hitl, tokens):
    # Propose refund of 1004, then externally refund it, then approve:
    # execution must revalidate and refuse (no double mutation).
    g, a2a = hitl["graph"], hitl["a2a"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]
    # External change: refund 1004 directly at the store.
    async with httpx.AsyncClient() as raw:
        store_url = services.get_services().store_url
        r = await raw.post(store_url + "/orders/refund", json={"id": 1004},
                           headers={"Authorization": f"Bearer {tokens['a']}"})
        assert r.status_code == 200
    out = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=hitl["settings"])
    # The approved execution revalidated atomically at the store and refused:
    # the outcome is 'failed' (NOT 'executed') and the order was not changed twice.
    assert out["status"] == "failed"
    assert "state" in out["error"].lower()
    assert await _order_status(a2a, 1004, tokens["a"]) == "REFUNDED"
