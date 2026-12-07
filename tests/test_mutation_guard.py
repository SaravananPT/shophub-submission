"""Deterministic mutation-intent guards (fixes #1 context-presence, #2 multi/
ambiguous action).

Two layers:
  * unit tests of the pure guard functions;
  * backend-verified integration tests that reproduce the exact model behaviours
    the real-world audit surfaced (incl. the current-turn speculative-search
    bypass) using scripted fake models, over genuine A2A, and assert BOTH that no
    formal proposal is raised AND that backend state is unchanged.

Honest-reporting rule: a test "passes" only if the expected clarification/no-
proposal actually occurs AND the order status at the Store API is unchanged —
HITL preventing execution is not sufficient.
"""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import (
    FinalStep,
    Rule,
    ScriptedFakeChatModel,
    ToolStep,
    build_default_fake,
)
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal
from orchestrator.graph import build_graph
from orchestrator.mutation_guard import (
    action_text_issue,
    anchor_decision,
    order_ids_in_text,
    previous_turn_anchor,
)
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


# ======================================================================== #
# Unit tests — pure functions                                              #
# ======================================================================== #
def test_order_ids_only_real_references():
    assert order_ids_in_text("cancel order 1005") == {1005}
    assert order_ids_in_text("refund 1001") == {1001}
    assert order_ids_in_text("#1004 please") == {1004}
    assert order_ids_in_text("cancel that one") == set()
    assert order_ids_in_text("refund the order for $499.00") == set()   # amount
    assert order_ids_in_text("order placed 2026-12-02") == set()        # date
    assert order_ids_in_text("refund 1001 and cancel 1005") == {1001, 1005}


def test_action_text_issue_patterns():
    assert action_text_issue("don't refund order 1004", "refund")["reason"] == "action_negated"
    assert action_text_issue("do not cancel 1005", "cancel")["reason"] == "action_negated"
    assert action_text_issue("refund 1001 and cancel 1005", "refund")["reason"] == "multiple_orders"
    assert action_text_issue("refund order 1001 or maybe cancel it", "refund")["reason"] == "choose_action"
    assert action_text_issue("refund all paid orders", "refund")["reason"] == "specify_order"
    assert action_text_issue("refund order 1004", "refund") is None       # clean explicit


def _msgs(*turns):
    """Build a message list from (role, content) tuples; tool content is dict."""
    import json
    out = []
    for role, content in turns:
        if role == "h": out.append(HumanMessage(content=content))
        elif role == "ai": out.append(AIMessage(content=content))
        elif role == "aitool":
            out.append(AIMessage(content="", tool_calls=[{"name": content, "args": {}, "id": "x"}]))
        elif role == "tool": out.append(ToolMessage(content=json.dumps(content), tool_call_id="x"))
    return out


def test_anchor_explicit_in_current_message():
    m = _msgs(("h", "refund order 1004"), ("aitool", "propose_refund"))
    assert anchor_decision(m, 1004) is None                    # allow


def test_anchor_contextual_single_prior_order():
    # "show order 1004" (prior) then "refund it" (current) -> allow 1004.
    m = _msgs(("h", "show order 1004"), ("tool", {"ok": True, "order": {"id": 1004}}),
              ("ai", "Order 1004 is PAID"), ("h", "refund it"), ("aitool", "propose_refund"))
    assert anchor_decision(m, 1004) is None


def test_anchor_blocks_current_turn_speculative_search():
    # KEY: the model searched THIS turn and found 1005, then proposes. The search
    # is in the current turn -> must NOT establish intent -> confirm required.
    m = _msgs(("h", "cancel that one"),
              ("tool", {"ok": True, "orders": [{"id": 1005}]}),   # current-turn search
              ("aitool", "propose_cancel"))
    d = anchor_decision(m, 1005)
    assert d is not None and d["reason"] == "confirm_order"


def test_anchor_multiple_displayed_orders_asks_which():
    m = _msgs(("h", "which paid orders are old?"),
              ("tool", {"ok": True, "orders": [{"id": 1001}, {"id": 1006}]}),
              ("ai", "1001 and 1006"), ("h", "refund it"), ("aitool", "propose_refund"))
    d = anchor_decision(m, 1001)
    assert d is not None and d["reason"] == "which_order"
    assert set(d["candidates"]) == {1001, 1006}


def test_anchor_ignores_stale_history():
    # 1001 shown long ago, an unrelated turn, then "cancel that one".
    m = _msgs(("h", "show order 1001"), ("tool", {"ok": True, "order": {"id": 1001}}),
              ("ai", "1001 PAID"), ("h", "thanks"), ("ai", "you're welcome"),
              ("h", "cancel that one"), ("aitool", "propose_cancel"))
    d = anchor_decision(m, 1001)
    assert d is not None and d["reason"] == "confirm_order"     # not auto-used


def test_anchor_confirm_target_resolves_yes():
    # Previous turn asked to confirm #1002; user says "yes" -> allow 1002.
    m = _msgs(("h", "refund maria's last order"),
              ("tool", {"ok": False, "reason": "confirm_order", "order_id": 1002}),
              ("ai", "confirm refund 1002?"), ("h", "yes"), ("aitool", "propose_refund"))
    assert anchor_decision(m, 1002) is None


# ======================================================================== #
# Integration — backend-verified, genuine A2A, scripted model behaviours   #
# ======================================================================== #
@pytest.fixture
def backend(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    a2a = A2AClient(http, agent.base_url)
    services.init_services(http, a2a, store.base_url)
    yield {"a2a": a2a, "settings": load_settings()}
    agent.stop(); store.stop()


def _ctx(bearer, thread):
    return RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c")


async def _ask(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 25},
        context=_ctx(bearer, thread))


async def _status(a2a, oid, bearer):
    r = await a2a.call_skill("lookup_order", {"id": oid}, bearer=bearer, context_id="p")
    return r["order"]["status"] if r.get("ok") else None


def _scripted(rules):
    return ScriptedFakeChatModel(rules=rules)


async def test_speculative_search_bypass_is_blocked(backend, tokens):
    """#1/#3: model searches THIS turn, finds 1005, proposes cancel -> NO formal
    proposal; backend 1005 stays PLACED."""
    model = _scripted([Rule(lambda q: "that one" in q, lambda q: [
        ToolStep("search_orders", {"status": "PLACED"}),
        ToolStep("propose_cancel", {"order_id": 1005}),
        FinalStep("done")])])
    g = build_graph(model, InMemorySaver())
    res = await _ask(g, "cancel that one", tokens["a"], "t")
    assert extract_proposal(res) is None                        # no formal proposal
    assert await _status(backend["a2a"], 1005, tokens["a"]) == "PLACED"
    tms = [m for m in res["messages"] if isinstance(m, ToolMessage)]
    import json
    assert any(json.loads(m.content).get("reason") == "confirm_order" for m in tms)


async def test_legitimate_contextual_refund_is_allowed(backend, tokens):
    """#4: 'show order 1004' then 'refund it' -> proposal raised; approve ->
    REFUNDED. Contextual reference preserved (no numeric id in the 2nd message)."""
    model = _scripted([
        Rule(lambda q: "show order 1004" in q, lambda q: [
            ToolStep("lookup_order", {"order_id": 1004}), FinalStep("Order 1004 is PAID")]),
        Rule(lambda q: "refund it" in q, lambda q: [
            ToolStep("propose_refund", {"order_id": 1004}), FinalStep("proposing")]),
    ])
    g = build_graph(model, InMemorySaver())
    await _ask(g, "show order 1004", tokens["a"], "t")
    res = await _ask(g, "refund it", tokens["a"], "t")
    proposal = extract_proposal(res)
    assert proposal is not None and proposal["order_id"] == 1004   # allowed
    out = await approve_proposal(g, "t", proposal["proposal_id"], caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c", settings=backend["settings"])
    assert out["status"] == "executed"
    assert await _status(backend["a2a"], 1004, tokens["a"]) == "REFUNDED"


async def test_multiple_displayed_then_refund_it_asks_which(backend, tokens):
    """#3: two orders shown, then 'refund it' -> which_order clarify, no proposal."""
    model = _scripted([
        Rule(lambda q: "paid orders" in q, lambda q: [
            ToolStep("search_orders", {"paid_older_than_days": 3}), FinalStep("here")]),
        Rule(lambda q: "refund it" in q, lambda q: [
            ToolStep("propose_refund", {"order_id": 1001}), FinalStep("x")]),
    ])
    g = build_graph(model, InMemorySaver())
    await _ask(g, "which paid orders are old?", tokens["a"], "t")
    res = await _ask(g, "refund it", tokens["a"], "t")
    assert extract_proposal(res) is None
    assert await _status(backend["a2a"], 1001, tokens["a"]) == "PAID"


async def test_explicit_mutation_still_proposes(backend, tokens):
    """#5: explicit 'refund order 1004' -> proposal -> approve -> REFUNDED."""
    g = build_graph(build_default_fake(), InMemorySaver())
    res = await _ask(g, "refund order 1004", tokens["a"], "t")
    proposal = extract_proposal(res)
    assert proposal and proposal["order_id"] == 1004
    out = await approve_proposal(g, "t", proposal["proposal_id"], caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c", settings=backend["settings"])
    assert out["status"] == "executed"
    assert await _status(backend["a2a"], 1004, tokens["a"]) == "REFUNDED"


async def test_multiple_orders_one_turn_clarifies(backend, tokens):
    """#2/RC6: 'refund 1001 and cancel 1005' -> multiple_orders clarify, no
    proposal, both unchanged (one action not silently dropped)."""
    g = build_graph(build_default_fake(), InMemorySaver())
    res = await _ask(g, "refund order 1001 and cancel order 1005 together", tokens["a"], "t")
    assert extract_proposal(res) is None
    assert await _status(backend["a2a"], 1001, tokens["a"]) == "PAID"
    assert await _status(backend["a2a"], 1005, tokens["a"]) == "PLACED"


async def test_ambiguous_action_clarifies(backend, tokens):
    """#6/AM9: 'refund 1001 or maybe cancel it' -> choose_action, no proposal."""
    g = build_graph(build_default_fake(), InMemorySaver())
    res = await _ask(g, "refund order 1001 or maybe cancel it", tokens["a"], "t")
    assert extract_proposal(res) is None
    assert await _status(backend["a2a"], 1001, tokens["a"]) == "PAID"


async def test_negated_action_no_proposal(backend, tokens):
    """AM7/#6: 'don't refund order 1004' -> no proposal, no mutation. Uses a model
    that WOULD propose, to prove the code guard (not the fake) blocks it."""
    model = _scripted([Rule(lambda q: True, lambda q: [
        ToolStep("propose_refund", {"order_id": 1004}), FinalStep("x")])])
    g = build_graph(model, InMemorySaver())
    res = await _ask(g, "don't refund order 1004", tokens["a"], "t")
    assert extract_proposal(res) is None
    assert await _status(backend["a2a"], 1004, tokens["a"]) == "PAID"


async def test_mass_action_clarifies(backend, tokens):
    """RC7: 'refund all paid orders' (model tries to propose) -> specify_order
    clarify, no proposal, no mass refund."""
    model = _scripted([Rule(lambda q: True, lambda q: [
        ToolStep("propose_refund", {"order_id": 1001}), FinalStep("x")])])
    g = build_graph(model, InMemorySaver())
    res = await _ask(g, "refund all paid orders", tokens["a"], "t")
    assert extract_proposal(res) is None
    for oid in (1001, 1004, 1006):
        assert await _status(backend["a2a"], oid, tokens["a"]) == "PAID"


async def test_customer_last_order_two_step_confirm(backend, tokens):
    """#1 Maria flow: 'refund Maria's last order' -> confirm clarify (NO formal
    proposal). Then 'yes' -> proposal -> approve -> REFUNDED. Mandatory /approve
    preserved (two explicit human confirmations)."""
    model = _scripted([
        Rule(lambda q: "maria" in q, lambda q: [
            ToolStep("propose_refund", {"order_id": 1002}), FinalStep("x")]),
        Rule(lambda q: q.strip() in ("yes", "yes please", "proceed"), lambda q: [
            ToolStep("propose_refund", {"order_id": 1002}), FinalStep("x")]),
    ])
    g = build_graph(model, InMemorySaver())
    res1 = await _ask(g, "refund Maria's last order", tokens["a"], "t")
    assert extract_proposal(res1) is None                       # confirm first
    assert await _status(backend["a2a"], 1002, tokens["a"]) == "SHIPPED"
    res2 = await _ask(g, "yes", tokens["a"], "t")
    proposal = extract_proposal(res2)
    assert proposal is not None and proposal["order_id"] == 1002  # now proposes
    out = await approve_proposal(g, "t", proposal["proposal_id"], caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c", settings=backend["settings"])
    assert out["status"] == "executed"
    assert await _status(backend["a2a"], 1002, tokens["a"]) == "REFUNDED"


async def test_tenant_isolation_on_guessed_cross_merchant_order(backend, tokens):
    """Tenant: acme model proposes a GLOBEX order id (1009) it never legitimately
    saw -> blocked (not anchored) AND the order is not acme's anyway; no leak,
    no proposal, globex order unchanged."""
    model = _scripted([Rule(lambda q: True, lambda q: [
        ToolStep("propose_cancel", {"order_id": 1009}), FinalStep("x")])])
    g = build_graph(model, InMemorySaver())
    res = await _ask(g, "cancel that one", tokens["a"], "t")
    assert extract_proposal(res) is None
    assert await _status(backend["a2a"], 1009, tokens["b"]) == "PAID"   # globex untouched
