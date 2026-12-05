"""Regression tests for the SECOND independent audit (final targeted fixes).

Covers: (1) A2A task store holds ownership not the raw bearer + tasks/get
revalidates the current caller; (2) chat is refused while a proposal is
pending; (3) proposals carry an explicit target_status consistent with action.
"""

from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.security import mint_grant
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import extract_proposal
from orchestrator.graph import build_graph, target_status_for
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def orch_stack(config, monkeypatch):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    monkeypatch.setenv("STORE_API_URL", store.base_url)
    monkeypatch.setenv("ORDERS_AGENT_URL", agent.base_url)
    monkeypatch.setenv("DATABASE_URL", "memory://audit2")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    from orchestrator.chat_api import create_app as orch_app
    orch = LiveServer(orch_app()).start()
    yield {"orch": orch.base_url, "store": store, "agent": agent}
    orch.stop(); agent.stop(); store.stop()


@pytest.fixture
def graph_stack(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    yield {"store": store, "agent": agent, "http": http}
    agent.stop(); store.stop()


async def _collect(url, body, bearer, *, stop="done"):
    events = []
    async with httpx.AsyncClient(timeout=30) as client:
        async with client.stream("POST", url, json=body,
                                 headers={"Authorization": f"Bearer {bearer}"}) as r:
            if r.status_code != 200:
                return r.status_code, []
            event = None
            async for line in r.aiter_lines():
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    events.append((event, json.loads(line.split(":", 1)[1])))
                    if event == stop:
                        break
    return 200, events


# --------------------------------------------------------------------------- #
# Finding 1 — task store keeps OWNERSHIP, not the raw bearer; tasks/get        #
#             revalidates the current caller via /auth/me.                     #
# --------------------------------------------------------------------------- #
async def test_task_store_holds_no_raw_bearer(graph_stack, tokens):
    url = graph_stack["agent"].base_url + "/"
    async with httpx.AsyncClient() as c:
        send = await c.post(url, headers={"Authorization": f"Bearer {tokens['a']}"},
                            json={"jsonrpc": "2.0", "id": "1", "method": "message/send",
                                  "params": {"message": {"parts": [{"kind": "data",
                                   "data": {"skill": "lookup_order", "args": {"id": 1001}}}]}}})
        task_id = send.json()["result"]["id"]

    # Inspect the agent's in-process task store: it must store ownership
    # (merchant/user), and must NOT retain the raw bearer token anywhere.
    entry = graph_stack["agent"].server.config.app.state.tasks[task_id]
    assert "bearer" not in entry
    assert entry["owner"]["merchant"] == "acme"
    assert tokens["a"] not in json.dumps(entry)


async def test_tasks_get_revalidates_current_caller(graph_stack, tokens):
    url = graph_stack["agent"].base_url + "/"
    async with httpx.AsyncClient() as c:
        send = await c.post(url, headers={"Authorization": f"Bearer {tokens['a']}"},
                            json={"jsonrpc": "2.0", "id": "1", "method": "message/send",
                                  "params": {"message": {"parts": [{"kind": "data",
                                   "data": {"skill": "lookup_order", "args": {"id": 1001}}}]}}})
        task_id = send.json()["result"]["id"]
        # Owner (acme) can retrieve.
        ok = await c.post(url, headers={"Authorization": f"Bearer {tokens['a']}"},
                          json={"jsonrpc": "2.0", "id": "2", "method": "tasks/get",
                                "params": {"id": task_id}})
        assert ok.json()["result"]["id"] == task_id
        # Another merchant is revalidated and refused.
        other = await c.post(url, headers={"Authorization": f"Bearer {tokens['b']}"},
                             json={"jsonrpc": "2.0", "id": "3", "method": "tasks/get",
                                   "params": {"id": task_id}})
        assert other.json()["error"]["code"] == -32001
        # An invalid/revoked token is revalidated and refused (no stale bearer).
        bad = await c.post(url, headers={"Authorization": "Bearer not-a-token"},
                           json={"jsonrpc": "2.0", "id": "4", "method": "tasks/get",
                                 "params": {"id": task_id}})
        assert bad.json()["error"]["code"] == -32001


# --------------------------------------------------------------------------- #
# Finding 2 — chat refused while a proposal is pending                         #
# --------------------------------------------------------------------------- #
async def test_oversized_message_rejected(orch_stack, tokens):
    """Oversized input is rejected with 413 before any model work."""
    orch = orch_stack["orch"]
    async with httpx.AsyncClient() as c:
        r = await c.post(orch + "/chat", json={"message": "x" * 9000},
                         headers={"Authorization": f"Bearer {tokens['a']}"})
        assert r.status_code == 413
        # a normal-sized message still works
        r2 = await c.post(orch + "/chat", json={"message": "look up order 1001"},
                          headers={"Authorization": f"Bearer {tokens['a']}"})
        assert r2.status_code == 200


async def test_chat_refused_while_proposal_pending(orch_stack, tokens):
    orch = orch_stack["orch"]
    _, events = await _collect(orch + "/chat", {"message": "refund order 1004"}, tokens["a"])
    conv = next(d for e, d in events if e == "conversation")["conversation_id"]
    pid = next(d for e, d in events if e == "approval_required")["proposal_id"]

    # A new chat turn on the same conversation is refused with an error event.
    _, events2 = await _collect(orch + "/chat",
                                {"message": "look up order 1001", "conversation_id": conv},
                                tokens["a"])
    kinds = [e for e, _ in events2]
    assert "error" in kinds
    err = next(d for e, d in events2 if e == "error")
    assert err["pending_proposal_id"] == pid
    # No tool ran for the blocked turn.
    assert "tool_finished" not in kinds

    # After rejecting, chat works again.
    async with httpx.AsyncClient() as c:
        rj = await c.post(f"{orch}/chat/{conv}/reject", json={"proposal_id": pid},
                          headers={"Authorization": f"Bearer {tokens['a']}"})
        assert rj.json()["status"] == "rejected"
    code, events3 = await _collect(orch + "/chat",
                                   {"message": "look up order 1001", "conversation_id": conv},
                                   tokens["a"])
    assert code == 200 and any(e == "tool_finished" for e, _ in events3)


# --------------------------------------------------------------------------- #
# Finding 3 — explicit target_status consistent with action                    #
# --------------------------------------------------------------------------- #
async def test_proposal_has_consistent_target_status(graph_stack, tokens):
    graph = build_graph(build_default_fake(), InMemorySaver())
    r = await graph.ainvoke(
        {"messages": [HumanMessage(content="refund order 1004")]},
        config={"configurable": {"thread_id": "ts1"}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=tokens["a"], thread_id="ts1", correlation_id="c"))
    proposal = extract_proposal(r)
    assert proposal["action"] == "refund"
    assert proposal["target_status"] == "REFUNDED" == target_status_for("refund")

    r2 = await graph.ainvoke(
        {"messages": [HumanMessage(content="cancel order 1005")]},
        config={"configurable": {"thread_id": "ts2"}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=tokens["a"], thread_id="ts2", correlation_id="c"))
    p2 = extract_proposal(r2)
    assert p2["action"] == "cancel" and p2["target_status"] == "CANCELLED"


async def test_grant_with_mismatched_target_status_refused(graph_stack, tokens):
    # A grant whose target_status is inconsistent with its action is refused at
    # the execute boundary (defence in depth even though the grant is signed).
    a2a = A2AClient(graph_stack["http"], graph_stack["agent"].base_url)
    settings = load_settings()
    proposal = {"proposal_id": "p", "thread_id": "t", "merchant_id": "acme",
                "user_id": "staff-acme", "order_id": 1004, "action": "refund",
                "amount": 499.0, "currency": "USD", "current_status": "PAID",
                "target_status": "CANCELLED"}  # inconsistent with refund
    grant, _ = mint_grant(proposal, settings.approval_signing_key, ttl_seconds=300)
    res = await a2a.call_skill("execute_mutation", {"grant": grant},
                               bearer=tokens["a"], context_id="x")
    assert res["ok"] is False and "mismatch" in res["error"]
