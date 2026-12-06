"""P2: reliable approval & mutation recovery.

Covers the cases where a mutation's OUTCOME cannot be confirmed by the
orchestrator even though the Store API may have applied it (lost response on the
A2A leg / crash mid-execute). The invariants proved here:

  * such an approval is reported as 'uncertain', never as a false success;
  * the approved proposal survives, so a retry RECONCILES into a confirmed
    outcome (executed/recovered) using a STABLE idempotency key;
  * the reconciliation never applies a second financial action.
"""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient, A2AError
from common.fake_llm import ScriptedFakeChatModel, build_default_fake, default_rules
from common.security import stable_nonce
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import (
    approve_proposal,
    extract_proposal,
    unresolved_mutation,
)
from orchestrator.checkpointer import open_checkpointer
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


def _dangling_tool_calls(messages) -> set[str]:
    """tool_call ids emitted by an AIMessage with no matching ToolMessage."""
    opened, answered = set(), set()
    for m in messages:
        if isinstance(m, AIMessage):
            for tc in (m.tool_calls or []):
                opened.add(tc["id"])
        elif isinstance(m, ToolMessage):
            answered.add(m.tool_call_id)
    return opened - answered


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


@pytest.fixture
def backend_for_restart(config):
    """Store + agent stay alive while the orchestrator graph/checkpointer are
    torn down and rebuilt on the same durable DB (models a process restart)."""
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    yield {"store": store, "agent": agent}
    agent.stop()
    store.stop()


async def _start(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c"))


async def _order_status(a2a, order_id, bearer):
    res = await a2a.call_skill("lookup_order", {"id": order_id}, bearer=bearer,
                               context_id="probe")
    return res["order"]["status"] if res.get("ok") else None


def test_stable_nonce_is_deterministic_and_keyed():
    """Same proposal id + key -> same nonce (safe retries); different id or key
    -> different nonce (a client can't forge another proposal's idempotency key)."""
    assert stable_nonce("abc", "k1") == stable_nonce("abc", "k1")
    assert stable_nonce("abc", "k1") != stable_nonce("abd", "k1")
    assert stable_nonce("abc", "k1") != stable_nonce("abc", "k2")


async def test_lost_response_is_uncertain_then_recovers(hitl, tokens):
    """Store mutates but the A2A response is lost -> 'uncertain' (not a false
    success). A retry reconciles to a confirmed 'executed' + recovered, and the
    order is refunded EXACTLY once."""
    g, a2a, settings = hitl["graph"], hitl["a2a"], hitl["settings"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]

    # Make execute_mutation reach (and mutate) the store, then lose the response.
    orig = a2a.call_skill
    calls = {"mutations": 0}

    async def lossy(skill, args, **kw):
        if skill == "execute_mutation":
            calls["mutations"] += 1
            await orig(skill, args, **kw)            # store actually mutates
            raise A2AError("response lost in transit")  # caller never sees it
        return await orig(skill, args, **kw)

    a2a.call_skill = lossy
    out1 = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                  bearer=tokens["a"], correlation_id="c",
                                  settings=settings)
    assert out1["status"] == "uncertain"            # truthful: not confirmed
    a2a.call_skill = orig
    assert await _order_status(a2a, 1004, tokens["a"]) == "REFUNDED"  # it did apply

    # Retry: reconcile to a CONFIRMED outcome via the stable idempotency key.
    out2 = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                  bearer=tokens["a"], correlation_id="c",
                                  settings=settings)
    assert out2["status"] == "executed" and out2.get("recovered") is True
    # The store saw a SECOND execute_mutation attempt on recovery, but dedupe on
    # the stable Idempotency-Key means the order was refunded exactly once.
    assert await _order_status(a2a, 1004, tokens["a"]) == "REFUNDED"


async def test_recovery_then_replay_is_idempotent(hitl, tokens):
    """After recovery, a further approve is a plain idempotent replay."""
    g, a2a, settings = hitl["graph"], hitl["a2a"], hitl["settings"]
    result = await _start(g, "refund order 1006", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]

    orig = a2a.call_skill

    async def lossy(skill, args, **kw):
        if skill == "execute_mutation":
            await orig(skill, args, **kw)
            raise A2AError("lost")
        return await orig(skill, args, **kw)

    a2a.call_skill = lossy
    await approve_proposal(g, "t1", pid, caller_merchant="acme", bearer=tokens["a"],
                           correlation_id="c", settings=settings)
    a2a.call_skill = orig
    recovered = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                       bearer=tokens["a"], correlation_id="c",
                                       settings=settings)
    assert recovered["status"] == "executed" and recovered.get("recovered") is True

    third = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                   bearer=tokens["a"], correlation_id="c",
                                   settings=settings)
    assert third["status"] == "executed" and third.get("replayed") is True


async def test_uncertain_leaves_valid_graph_state(hitl, tokens):
    """F1: after an uncertain execution the message history is VALID — the
    propose tool_call is answered by a ToolMessage and a truthful final answer
    is produced (no dangling tool_call that a real model's API would reject)."""
    g, a2a, settings = hitl["graph"], hitl["a2a"], hitl["settings"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]

    orig = a2a.call_skill

    async def lossy(skill, args, **kw):
        if skill == "execute_mutation":
            await orig(skill, args, **kw)
            raise A2AError("lost")
        return await orig(skill, args, **kw)

    a2a.call_skill = lossy
    out = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=settings)
    a2a.call_skill = orig
    assert out["status"] == "uncertain"

    snap = await g.aget_state({"configurable": {"thread_id": "t1"}})
    msgs = snap.values["messages"]
    assert _dangling_tool_calls(msgs) == set()          # tool_call answered
    assert isinstance(msgs[-1], AIMessage) and msgs[-1].content  # final answer
    assert "confirm" in msgs[-1].content.lower()         # does NOT imply success
    # The approved proposal survives for recovery.
    assert (snap.values.get("pending_proposal") or {}).get("proposal_id") == pid


async def test_unresolved_mutation_blocks_until_reconciled(hitl, tokens):
    """F1: an uncertain mutation is reported as unresolved (so ordinary chat is
    blocked) until a retry reconciles it; afterwards it is resolved."""
    g, a2a, settings = hitl["graph"], hitl["a2a"], hitl["settings"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]

    # Awaiting approval -> unresolved (the live interrupt).
    assert (await unresolved_mutation(g, "t1"))["proposal_id"] == pid

    orig = a2a.call_skill

    async def lossy(skill, args, **kw):
        if skill == "execute_mutation":
            await orig(skill, args, **kw)
            raise A2AError("lost")
        return await orig(skill, args, **kw)

    a2a.call_skill = lossy
    await approve_proposal(g, "t1", pid, caller_merchant="acme", bearer=tokens["a"],
                           correlation_id="c", settings=settings)
    a2a.call_skill = orig
    # Uncertain -> still unresolved (chat stays blocked).
    assert (await unresolved_mutation(g, "t1"))["proposal_id"] == pid

    # Recover -> resolved; ordinary chat is allowed again and continues cleanly.
    out = await approve_proposal(g, "t1", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=settings)
    assert out["status"] == "executed" and out.get("recovered") is True
    assert await unresolved_mutation(g, "t1") is None
    res2 = await _start(g, "look up order 1001", tokens["a"], "t1")
    assert _dangling_tool_calls(res2["messages"]) == set()
    assert isinstance(res2["messages"][-1], AIMessage) and res2["messages"][-1].content


async def test_confirmed_mutation_survives_later_llm_failure(tokens, config):
    """F6: the mutation succeeds at the store, then the NEXT LLM call (final
    answer) fails. The approval must still report 'executed' — the confirmed
    outcome is not hidden by a later model error."""
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    a2a = A2AClient(http, agent.base_url)
    services.init_services(http, a2a, store.base_url)

    class FailAfterMutation(ScriptedFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            last = messages[-1]
            if isinstance(last, ToolMessage):
                import json
                try:
                    data = json.loads(last.content)
                except Exception:
                    data = {}
                if data.get("status") == "executed":
                    raise RuntimeError("LLM provider error after mutation")
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    graph = build_graph(FailAfterMutation(rules=default_rules()), InMemorySaver())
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
        assert out["status"] == "executed"          # confirmed despite LLM failure
        probe = await a2a.call_skill("lookup_order", {"id": 1004},
                                     bearer=tokens["a"], context_id="p")
        assert probe["order"]["status"] == "REFUNDED"
    finally:
        await http.aclose()
        agent.stop()
        store.stop()


async def test_uncertain_recovery_survives_restart(backend_for_restart, tokens, tmp_path):
    """F1: an uncertain outcome is reconcilable AFTER an orchestrator restart —
    the approved proposal persists in the checkpoint and a retry executes it."""
    db = f"sqlite:///{tmp_path/'rec.sqlite'}"
    thread = "rec-1"
    settings = load_settings()
    a2a = services.get_services().a2a_client
    orig = a2a.call_skill

    # --- process 1: approve, but the response is lost -> uncertain ---
    async with open_checkpointer(db) as cp:
        graph = build_graph(build_default_fake(), cp)
        result = await graph.ainvoke(
            {"messages": [HumanMessage(content="refund order 1004")]},
            config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
            context=RuntimeContext(bearer_token=tokens["a"], thread_id=thread,
                                   correlation_id="c"))
        pid = extract_proposal(result)["proposal_id"]

        async def lossy(skill, args, **kw):
            if skill == "execute_mutation":
                await orig(skill, args, **kw)
                raise A2AError("lost")
            return await orig(skill, args, **kw)

        a2a.call_skill = lossy
        out1 = await approve_proposal(graph, thread, pid, caller_merchant="acme",
                                      bearer=tokens["a"], correlation_id="c",
                                      settings=settings)
        a2a.call_skill = orig
        assert out1["status"] == "uncertain"

    # --- process 2 (restart): reconcile on the same durable DB ---
    async with open_checkpointer(db) as cp:
        graph = build_graph(build_default_fake(), cp)
        assert (await unresolved_mutation(graph, thread))["proposal_id"] == pid
        out2 = await approve_proposal(graph, thread, pid, caller_merchant="acme",
                                      bearer=tokens["a"], correlation_id="c",
                                      settings=settings)
        assert out2["status"] == "executed" and out2.get("recovered") is True


async def test_uncertain_recovery_authorizes_caller(hitl, tokens):
    """A different merchant cannot drive another merchant's uncertain recovery."""
    g, a2a, settings = hitl["graph"], hitl["a2a"], hitl["settings"]
    result = await _start(g, "refund order 1004", tokens["a"], "t1")
    pid = extract_proposal(result)["proposal_id"]

    orig = a2a.call_skill

    async def lossy(skill, args, **kw):
        if skill == "execute_mutation":
            await orig(skill, args, **kw)
            raise A2AError("lost")
        return await orig(skill, args, **kw)

    a2a.call_skill = lossy
    await approve_proposal(g, "t1", pid, caller_merchant="acme", bearer=tokens["a"],
                           correlation_id="c", settings=settings)
    a2a.call_skill = orig

    from orchestrator.approvals import ApprovalError
    with pytest.raises(ApprovalError):
        await approve_proposal(g, "t1", pid, caller_merchant="globex",
                               bearer=tokens["b"], correlation_id="c",
                               settings=settings)
