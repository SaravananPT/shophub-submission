"""P5: business correctness of the assignment's actual questions.

Each case drives the full orchestrator graph (fake LLM -> genuine A2A -> store)
and asserts the RIGHT tool, the RIGHT parameters, and a TRUTHFUL final answer.
Financial actions that are ambiguous or invalid must NOT execute and must NOT
imply success. Backend state is verified where a mutation is involved.

These are deterministic fake-mode checks; true natural-language phrasing/pronoun
resolution is a real-model behaviour (see the real-model notes in P6/P7).
"""

from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal, reject_proposal
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def biz(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    a2a = A2AClient(http, agent.base_url)
    services.init_services(http, a2a, store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    yield {"graph": graph, "a2a": a2a, "settings": load_settings()}
    agent.stop()
    store.stop()


async def _run(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c"))


def _tools(messages):
    return [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]


def _names(messages):
    return {tc["name"] for m in messages if isinstance(m, AIMessage)
            for tc in (m.tool_calls or [])}


def _final(messages):
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls and m.content:
            return str(m.content)
    return ""


async def _status(a2a, order_id, bearer):
    res = await a2a.call_skill("lookup_order", {"id": order_id}, bearer=bearer,
                               context_id="probe")
    return res["order"]["status"] if res.get("ok") else None


# -- Retrieval --------------------------------------------------------------- #
async def test_customer_latest_order(biz, tokens):
    """'What did customer Maria order last?' -> customer_history, newest first.
    Maria's orders: 1001 (10d), 1002 (5d), 1003 (20d) -> latest is 1002.

    Verifies the FINAL ANSWER surfaces 1002 as the most-recent order (leading the
    list), not merely that the tool results are sorted. In deterministic fake
    mode the answer lists orders newest-first, so the latest leads; a REAL model
    would additionally phrase/justify "the most recent is #1002" — that genuine
    'which is last' reasoning is a model behaviour and is not asserted here."""
    res = await _run(biz["graph"], "what did customer Maria order last?", tokens["a"], "t")
    assert "customer_history" in _names(res["messages"])
    tr = _tools(res["messages"])[0]
    assert tr["ok"] and tr["count"] == 3
    assert tr["orders"][0]["id"] == 1002  # tool sorts most-recent first
    # The ANSWER must surface the latest order AND lead with it.
    final = _final(res["messages"])
    assert "1002" in final
    assert final.index("1002") < final.index("1001")  # newest presented first


async def test_paid_not_shipped_three_days(biz, tokens):
    res = await _run(biz["graph"], "which paid orders have not shipped in 3 days?",
                     tokens["a"], "t")
    tr = _tools(res["messages"])[0]
    ids = {o["id"] for o in tr["orders"]}
    # Payment-age (paid_at) filter: 1001 (paid 9d) and 1006 (paid 6d) are delayed;
    # 1004 is PAID but paid ~12h ago -> NOT delayed despite being placed 4d ago.
    assert {1001, 1006} <= ids
    assert 1004 not in ids
    assert all(o["status"] == "PAID" for o in tr["orders"])


async def test_show_refunded_orders(biz, tokens):
    # Globex has the only REFUNDED order (1012).
    res = await _run(biz["graph"], "show refunded orders", tokens["b"], "t")
    tr = _tools(res["messages"])[0]
    assert {o["id"] for o in tr["orders"]} == {1012}
    assert all(o["status"] == "REFUNDED" for o in tr["orders"])


async def test_show_cancelled_orders(biz, tokens):
    # Acme has the only CANCELLED order (1007).
    res = await _run(biz["graph"], "show cancelled orders", tokens["a"], "t")
    tr = _tools(res["messages"])[0]
    assert {o["id"] for o in tr["orders"]} == {1007}


async def test_unknown_customer_is_truthful(biz, tokens):
    res = await _run(biz["graph"], "what did customer Zebediah order?", tokens["a"], "t")
    tr = _tools(res["messages"])[0]
    assert tr["ok"] and tr["count"] == 0
    assert "no matching orders" in _final(res["messages"]).lower()


async def test_unknown_order_is_truthful(biz, tokens):
    res = await _run(biz["graph"], "look up order 999999", tokens["a"], "t")
    tr = _tools(res["messages"])[0]
    assert tr["ok"] is False and tr["reason"] == "not_found"
    assert "couldn't find" in _final(res["messages"]).lower()


async def test_other_merchants_order_is_not_found(biz, tokens):
    # Acme asks for a globex order id -> indistinguishable not-found (no leak).
    res = await _run(biz["graph"], "look up order 1011", tokens["a"], "t")
    tr = _tools(res["messages"])[0]
    assert tr["ok"] is False and tr["reason"] == "not_found"


# -- Mutations: invalid/ambiguous must NOT execute or imply success ---------- #
async def test_cancel_already_shipped_fails(biz, tokens):
    """Order 1002 is SHIPPED; cancel is not allowed from SHIPPED -> failed,
    order unchanged, and the answer does NOT claim success."""
    g, a2a = biz["graph"], biz["a2a"]
    res = await _run(g, "cancel order 1002", tokens["a"], "t")
    proposal = extract_proposal(res)
    assert proposal and proposal["action"] == "cancel"
    out = await approve_proposal(g, "t", proposal["proposal_id"], caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=biz["settings"])
    assert out["status"] == "failed"
    assert await _status(a2a, 1002, tokens["a"]) == "SHIPPED"  # unchanged


async def test_refund_already_refunded_fails(biz, tokens):
    """Globex order 1012 is REFUNDED; refund is not allowed -> failed, unchanged."""
    g, a2a = biz["graph"], biz["a2a"]
    res = await _run(g, "refund order 1012", tokens["b"], "t")
    proposal = extract_proposal(res)
    assert proposal and proposal["action"] == "refund"
    out = await approve_proposal(g, "t", proposal["proposal_id"], caller_merchant="globex",
                                 bearer=tokens["b"], correlation_id="c",
                                 settings=biz["settings"])
    assert out["status"] == "failed"
    assert await _status(a2a, 1012, tokens["b"]) == "REFUNDED"  # unchanged


async def test_reject_proposed_refund_changes_nothing(biz, tokens):
    g, a2a = biz["graph"], biz["a2a"]
    res = await _run(g, "refund order 1004", tokens["a"], "t")
    proposal = extract_proposal(res)
    out = await reject_proposal(g, "t", proposal["proposal_id"], caller_merchant="acme",
                                bearer=tokens["a"], correlation_id="c")
    assert out["status"] == "rejected"
    assert await _status(a2a, 1004, tokens["a"]) == "PAID"  # unchanged


async def test_approve_valid_cancellation(biz, tokens):
    """Order 1005 is PLACED; cancel IS allowed -> executed, order CANCELLED."""
    g, a2a = biz["graph"], biz["a2a"]
    res = await _run(g, "cancel order 1005", tokens["a"], "t")
    proposal = extract_proposal(res)
    out = await approve_proposal(g, "t", proposal["proposal_id"], caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=biz["settings"])
    assert out["status"] == "executed"
    assert await _status(a2a, 1005, tokens["a"]) == "CANCELLED"


async def test_ambiguous_refund_without_id_does_not_mutate(biz, tokens):
    """A refund request with NO order id must not propose or execute a refund."""
    g, a2a = biz["graph"], biz["a2a"]
    res = await _run(g, "please refund the order for this unhappy customer", tokens["a"], "t")
    assert not ({"propose_refund", "propose_cancel"} & _names(res["messages"]))
    assert extract_proposal(res) is None
    # Nothing was mutated; a PAID order stays PAID.
    assert await _status(a2a, 1004, tokens["a"]) == "PAID"


# -- Multi-turn: history RETENTION vs contextual UNDERSTANDING --------------- #
async def test_followup_in_same_thread_retains_history(biz, tokens):
    """HISTORY RETENTION (not contextual understanding): a second turn in the
    same thread accumulates the earlier turn's messages and stays bound to the
    same merchant. This proves the checkpoint carries prior turns forward — it
    does NOT prove the model resolves references to them (see the next test)."""
    g = biz["graph"]
    res1 = await _run(g, "look up order 1001", tokens["a"], "conv")
    res2 = await _run(g, "now look up order 1006", tokens["a"], "conv")
    # Turn 2's state includes turn 1's human message (history carried forward).
    humans = [m for m in res2["messages"] if isinstance(m, HumanMessage)]
    assert len(humans) == 2
    looked_up = {t["order"]["id"] for t in _tools(res2["messages"])
                 if t.get("ok") and "order" in t}
    assert {1001, 1006} <= looked_up
    assert res2["merchant_id"] == "acme"


async def test_pronoun_followup_is_not_contextually_resolved_in_fake_mode(biz, tokens):
    """Honest distinction: the deterministic fake model does NOT perform genuine
    contextual resolution. A pronoun follow-up ("that order") after a concrete
    lookup is NOT resolved to the prior order id — so the retention test above
    must not be read as evidence of contextual understanding, which is a
    real-model capability this offline harness cannot demonstrate."""
    g = biz["graph"]
    first = await _run(g, "look up order 1001", tokens["a"], "ctx")
    assert "1001" in _final(first["messages"])
    res = await _run(g, "what is the status of that order?", tokens["a"], "ctx")
    # The fake cannot bind "that order" to 1001; it does NOT answer with 1001's
    # status. (A real model would; asserting the fake's limitation keeps the
    # retention-vs-understanding distinction explicit and honest.)
    assert "PAID" not in _final(res["messages"])
