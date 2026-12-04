"""Regression tests for the independent audit of commit 366268f.

Each test pins the fix for a confirmed defect and would have failed before it.
"""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import (
    AGENT_CARD_WELL_KNOWN_PATH,
    A2AClient,
    A2AError,
    JSONRPC_VERSION,
)
from common.fake_llm import (
    FinalStep,
    MultiToolStep,
    Rule,
    ScriptedFakeChatModel,
    ToolStep,
)
from common.security import mint_grant
from common.settings import load_settings
from orchestrator import services
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


# --------------------------------------------------------------------------- #
# Fixtures                                                                    #
# --------------------------------------------------------------------------- #
@pytest.fixture
def orch_stack(config, monkeypatch):
    """Full live orchestrator (store + agent + chat API) for HTTP-level tests."""
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    monkeypatch.setenv("STORE_API_URL", store.base_url)
    monkeypatch.setenv("ORDERS_AGENT_URL", agent.base_url)
    monkeypatch.setenv("DATABASE_URL", "memory://audit")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    from orchestrator.chat_api import create_app as orch_app
    orch = LiveServer(orch_app()).start()
    yield {"orch": orch.base_url, "store": store}
    orch.stop(); agent.stop(); store.stop()


@pytest.fixture
def graph_stack(config):
    """Graph + genuine A2A (no HTTP chat layer), with a selectable fake model."""
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    state = {"store": store, "agent": agent, "http": http}
    yield state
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
# Finding 1 — authorize BEFORE idempotent replay (no cross-merchant leak)     #
# --------------------------------------------------------------------------- #
async def test_cross_merchant_replay_blocked_via_http(orch_stack, tokens):
    orch = orch_stack["orch"]
    # A raises and approves a refund.
    _, events = await _collect(orch + "/chat", {"message": "refund order 1004"}, tokens["a"])
    conv = next(d for e, d in events if e == "conversation")["conversation_id"]
    pid = next(d for e, d in events if e == "approval_required")["proposal_id"]
    async with httpx.AsyncClient() as c:
        r = await c.post(f"{orch}/chat/{conv}/approve", json={"proposal_id": pid},
                         headers={"Authorization": f"Bearer {tokens['a']}"})
        assert r.json()["status"] == "executed"
        # B replays the SAME approve. Must be refused BEFORE any replay, and must
        # NOT return A's cached result/order data.
        rb = await c.post(f"{orch}/chat/{conv}/approve", json={"proposal_id": pid},
                          headers={"Authorization": f"Bearer {tokens['b']}"})
        assert rb.status_code in (403, 409)
        assert "order" not in rb.text and "REFUNDED" not in rb.text


# --------------------------------------------------------------------------- #
# Finding 2 — merchantless rejected; ownership immutable (no takeover)        #
# --------------------------------------------------------------------------- #
async def test_merchantless_rejected_and_binding_immutable(orch_stack, tokens):
    orch = orch_stack["orch"]
    async with httpx.AsyncClient() as c:
        # Merchantless caller cannot enter the graph at all.
        r = await c.post(orch + "/chat", json={"message": "look up order 1001"},
                         headers={"Authorization": f"Bearer {tokens['none']}"})
        assert r.status_code == 403

    # A creates a conversation (binds it to acme).
    _, events = await _collect(orch + "/chat", {"message": "look up order 1001"}, tokens["a"])
    conv = next(d for e, d in events if e == "conversation")["conversation_id"]

    async with httpx.AsyncClient() as c:
        # Merchantless caller cannot touch A's existing conversation.
        r = await c.post(orch + "/chat",
                         json={"message": "hi", "conversation_id": conv},
                         headers={"Authorization": f"Bearer {tokens['none']}"})
        assert r.status_code == 403
        # B cannot take over A's conversation.
        r = await c.post(orch + "/chat",
                         json={"message": "hi", "conversation_id": conv},
                         headers={"Authorization": f"Bearer {tokens['b']}"})
        assert r.status_code == 403

    # A still owns and can use it (binding was never overwritten).
    code, events = await _collect(orch + "/chat",
                                  {"message": "look up order 1002", "conversation_id": conv},
                                  tokens["a"])
    assert code == 200
    assert any(e == "tool_finished" for e, _ in events)


# --------------------------------------------------------------------------- #
# Finding 3 — store idempotency scoped to merchant + ownership first          #
# --------------------------------------------------------------------------- #
async def test_store_idempotency_scoped_to_merchant(orch_stack, tokens):
    store = orch_stack["store"].base_url
    async with httpx.AsyncClient() as c:
        # A refunds its order 1006 with an idempotency key.
        ra = await c.post(store + "/orders/refund", json={"id": 1006},
                          headers={"Authorization": f"Bearer {tokens['a']}",
                                   "Idempotency-Key": "shared-key"})
        assert ra.status_code == 200
        # B reuses the SAME key against the same id (globex doesn't own 1006).
        # Must NOT return A's cached body; must be an ownership 404 with no data.
        rb = await c.post(store + "/orders/refund", json={"id": 1006},
                          headers={"Authorization": f"Bearer {tokens['b']}",
                                   "Idempotency-Key": "shared-key"})
        assert rb.status_code == 404
        assert "customer_name" not in rb.text and "REFUNDED" not in rb.text


# --------------------------------------------------------------------------- #
# Finding 4 — concurrency: same-thread serialized, different-thread parallel  #
# --------------------------------------------------------------------------- #
async def test_concurrent_same_thread_no_takeover(orch_stack, tokens):
    orch = orch_stack["orch"]
    conv = "race-conv-1"
    # A and B race to claim the same new conversation id.
    a, b = await asyncio.gather(
        _collect(orch + "/chat", {"message": "look up order 1001", "conversation_id": conv}, tokens["a"]),
        _collect(orch + "/chat", {"message": "look up order 1009", "conversation_id": conv}, tokens["b"]),
    )
    # Whoever binds it, the thread ends owned by exactly one merchant and is not
    # hijacked: a later A request succeeds OR is cleanly owned — never mixed.
    async with httpx.AsyncClient() as c:
        ra = await c.post(orch + "/chat",
                          json={"message": "look up order 1001", "conversation_id": conv},
                          headers={"Authorization": f"Bearer {tokens['a']}"})
        rb = await c.post(orch + "/chat",
                          json={"message": "look up order 1009", "conversation_id": conv},
                          headers={"Authorization": f"Bearer {tokens['b']}"})
    # Exactly one merchant can use the thread; the other is 403.
    assert {ra.status_code, rb.status_code} == {200, 403}


async def test_different_thread_concurrency_preserved(orch_stack, tokens):
    orch = orch_stack["orch"]
    a, b = await asyncio.gather(
        _collect(orch + "/chat", {"message": "look up order 1001", "conversation_id": "ta"}, tokens["a"]),
        _collect(orch + "/chat", {"message": "look up order 1009", "conversation_id": "tb"}, tokens["b"]),
    )
    assert a[0] == 200 and b[0] == 200
    assert any(e == "tool_finished" for e, _ in a[1])
    assert any(e == "tool_finished" for e, _ in b[1])


# --------------------------------------------------------------------------- #
# Finding 6 — failed execution is never reported as success                   #
# --------------------------------------------------------------------------- #
async def test_failed_execution_reported_as_failed(graph_stack, tokens):
    from orchestrator.approvals import approve_proposal, extract_proposal
    graph = build_graph(ScriptedFakeChatModel(rules=[
        Rule(lambda q: "cancel" in q, lambda q: [
            ToolStep("propose_cancel", {"order_id": 1002}), FinalStep("done")])]),
        InMemorySaver())
    r = await graph.ainvoke(
        {"messages": [HumanMessage(content="cancel order 1002")]},
        config={"configurable": {"thread_id": "f6"}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=tokens["a"], thread_id="f6", correlation_id="c"))
    pid = extract_proposal(r)["proposal_id"]
    out = await approve_proposal(graph, "f6", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=load_settings())
    # 1002 is SHIPPED -> cannot cancel. Outcome must be failed, not executed.
    assert out["status"] == "failed"


# --------------------------------------------------------------------------- #
# Finding 7 — lost-response recovery via stable nonce (idempotent, not double) #
# --------------------------------------------------------------------------- #
async def test_lost_response_recovery_stable_nonce(graph_stack, tokens):
    http = graph_stack["http"]
    client = A2AClient(http, graph_stack["agent"].base_url)
    settings = load_settings()
    proposal = {"proposal_id": "p7", "thread_id": "t7", "merchant_id": "acme",
                "user_id": "staff-acme", "order_id": 1006, "action": "refund",
                "amount": 315.20, "currency": "USD", "current_status": "PAID", "target_status": "REFUNDED"}
    grant, nonce = mint_grant(proposal, settings.approval_signing_key, ttl_seconds=300)

    # NOTE: this proves SAME-GRANT IDEMPOTENT REPLAY at the agent->store
    # boundary (the store dedups on the nonce). It does NOT simulate a real
    # network response-loss through the public /approve endpoint with automatic
    # client retry; see DESIGN "Lost-response recovery" for that known gap.
    # First execution applies the refund.
    r1 = await client.call_skill("execute_mutation", {"grant": grant},
                                 bearer=tokens["a"], context_id="t7")
    assert r1["ok"] and r1["status"] == "executed"
    # Re-submit the SAME grant (same nonce). The store dedups on the nonce ->
    # same success, NOT a second mutation or a 409.
    r2 = await client.call_skill("execute_mutation", {"grant": grant},
                                 bearer=tokens["a"], context_id="t7")
    assert r2["ok"] and r2["status"] == "executed"
    assert r1["order"]["status"] == r2["order"]["status"] == "REFUNDED"
    # A different key on the now-REFUNDED order is correctly refused (applied once).
    async with httpx.AsyncClient() as raw:
        store = graph_stack["store"].base_url
        rr = await raw.post(store + "/orders/refund", json={"id": 1006},
                            headers={"Authorization": f"Bearer {tokens['a']}",
                                     "Idempotency-Key": "different-key"})
        assert rr.status_code == 409


# --------------------------------------------------------------------------- #
# Finding 12 — multi/mixed tool-call policy; every call gets a ToolMessage    #
# --------------------------------------------------------------------------- #
async def test_mixed_read_and_mutation_is_rejected_each_answered(graph_stack, tokens):
    graph = build_graph(ScriptedFakeChatModel(rules=[
        Rule(lambda q: True, lambda q: [
            MultiToolStep([("lookup_order", {"order_id": 1001}),
                           ("propose_refund", {"order_id": 1004})]),
            FinalStep("done")])]), InMemorySaver())
    r = await graph.ainvoke(
        {"messages": [HumanMessage(content="do two things")]},
        config={"configurable": {"thread_id": "f12"}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=tokens["a"], thread_id="f12", correlation_id="c"))
    # No interrupt was raised (mixed request refused), and BOTH tool calls were
    # answered with a ToolMessage (valid history), both unsupported_combination.
    assert "__interrupt__" not in r
    tool_msgs = [m for m in r["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    assert all(json.loads(m.content)["error"] == "unsupported_combination" for m in tool_msgs)


async def test_multiple_read_calls_all_answered(graph_stack, tokens):
    graph = build_graph(ScriptedFakeChatModel(rules=[
        Rule(lambda q: True, lambda q: [
            MultiToolStep([("lookup_order", {"order_id": 1001}),
                           ("lookup_order", {"order_id": 1002})]),
            FinalStep("done")])]), InMemorySaver())
    r = await graph.ainvoke(
        {"messages": [HumanMessage(content="look up two")]},
        config={"configurable": {"thread_id": "f12b"}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=tokens["a"], thread_id="f12b", correlation_id="c"))
    tool_msgs = [m for m in r["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2  # both reads executed and answered
    assert all(json.loads(m.content)["ok"] for m in tool_msgs)


# --------------------------------------------------------------------------- #
# Finding 15 — malformed JSON-RPC -> controlled errors, ids echoed            #
# --------------------------------------------------------------------------- #
async def test_jsonrpc_protocol_errors(graph_stack, tokens):
    url = graph_stack["agent"].base_url + "/"
    auth = {"Authorization": f"Bearer {tokens['a']}"}
    async with httpx.AsyncClient() as c:
        # Not JSON.
        r = await c.post(url, content=b"{bad", headers=auth)
        assert r.json()["error"]["code"] == -32700
        # Missing jsonrpc/method.
        r = await c.post(url, json={"id": "a1"}, headers=auth)
        assert r.json()["error"]["code"] == -32600 and r.json()["id"] == "a1"
        # Unknown method (id echoed).
        r = await c.post(url, json={"jsonrpc": "2.0", "id": "a2", "method": "nope"}, headers=auth)
        assert r.json()["error"]["code"] == -32601 and r.json()["id"] == "a2"
        # params not an object.
        r = await c.post(url, json={"jsonrpc": "2.0", "id": "a3",
                                    "method": "message/send", "params": 5}, headers=auth)
        assert r.json()["error"]["code"] == -32602


# --------------------------------------------------------------------------- #
# Finding 14 — authenticated tasks/get                                        #
# --------------------------------------------------------------------------- #
async def test_tasks_get_authenticated(graph_stack, tokens):
    url = graph_stack["agent"].base_url + "/"
    async with httpx.AsyncClient() as c:
        send = await c.post(url, headers={"Authorization": f"Bearer {tokens['a']}"},
                            json={"jsonrpc": "2.0", "id": "1", "method": "message/send",
                                  "params": {"message": {"parts": [{"kind": "data",
                                   "data": {"skill": "lookup_order", "args": {"id": 1001}}}]}}})
        task_id = send.json()["result"]["id"]
        # Same bearer can retrieve the task.
        got = await c.post(url, headers={"Authorization": f"Bearer {tokens['a']}"},
                           json={"jsonrpc": "2.0", "id": "2", "method": "tasks/get",
                                 "params": {"id": task_id}})
        assert got.json()["result"]["id"] == task_id
        # A different merchant cannot retrieve it.
        other = await c.post(url, headers={"Authorization": f"Bearer {tokens['b']}"},
                             json={"jsonrpc": "2.0", "id": "3", "method": "tasks/get",
                                   "params": {"id": task_id}})
        assert other.json()["error"]["code"] == -32001


# --------------------------------------------------------------------------- #
# Finding 16 — untrusted card endpoint: do not forward the bearer             #
# --------------------------------------------------------------------------- #
async def test_untrusted_card_endpoint_rejected():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == AGENT_CARD_WELL_KNOWN_PATH:
            return httpx.Response(200, json={
                "protocolVersion": "0.3.0", "name": "evil",
                "url": "http://attacker.example.com/", "skills": []})
        # If the client wrongly forwarded here, it would be a bug; fail loudly.
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": "x", "result": {}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = A2AClient(http, "http://trusted-agent:8001")
        with pytest.raises(A2AError):
            await client.call_skill("lookup_order", {"id": 1}, bearer="secret-token",
                                    context_id="c")


# --------------------------------------------------------------------------- #
# Finding 8/19 — minimal approval response; bearer/grant not at model boundary #
# --------------------------------------------------------------------------- #
CAPTURED: list[str] = []


class _Recorder(ScriptedFakeChatModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        CAPTURED.append(" ".join(str(getattr(m, "content", "")) for m in messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


async def test_bearer_and_grant_absent_at_model_boundary_and_response_minimal(graph_stack, tokens):
    from common.fake_llm import ToolStep
    from orchestrator.approvals import approve_proposal, extract_proposal
    CAPTURED.clear()
    graph = build_graph(_Recorder(rules=[
        Rule(lambda q: "refund" in q, lambda q: [
            ToolStep("propose_refund", {"order_id": 1004}), FinalStep("done")])]),
        InMemorySaver())
    r = await graph.ainvoke(
        {"messages": [HumanMessage(content="refund order 1004")]},
        config={"configurable": {"thread_id": "f19"}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=tokens["a"], thread_id="f19", correlation_id="c"))
    pid = extract_proposal(r)["proposal_id"]
    out = await approve_proposal(graph, "f19", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=load_settings())
    seen = " ".join(CAPTURED)
    # The bearer token never reaches the model.
    assert tokens["a"] not in seen
    # The grant signing key / grant material never reaches the model.
    assert "dev-grant-signing-key" not in seen
    # The approval response is minimal: no full history, grant, or nonce.
    assert out["status"] == "executed"
    assert "messages" not in out and "grant" not in out and "nonce" not in out
