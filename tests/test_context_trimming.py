"""P4 (enhancement): bounded conversation history sent to the model.

Trimming must (a) cap the model-facing history, (b) start on a human message so
AI tool-call / ToolMessage pairs are never split, (c) never touch the full
checkpointed history or the separate security/approval state, and (d) leave
approval working after a long conversation.
"""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal
from orchestrator.graph import _trim_history, build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


# ---- unit: _trim_history ------------------------------------------------ #
def test_trim_disabled_returns_all():
    msgs = [HumanMessage(content=str(i)) for i in range(10)]
    assert _trim_history(msgs, 0) is msgs
    assert _trim_history(msgs, -1) is msgs


def test_trim_keeps_last_and_starts_on_human():
    # Build a valid multi-turn history with tool pairs.
    msgs = []
    for i in range(8):
        msgs.append(HumanMessage(content=f"q{i}"))
        msgs.append(AIMessage(content="", tool_calls=[{"name": "lookup_order",
                    "args": {"order_id": i}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content="{}", tool_call_id=f"c{i}"))
        msgs.append(AIMessage(content=f"answer {i}"))
    trimmed = _trim_history(msgs, 6)
    assert len(trimmed) <= 6
    assert isinstance(trimmed[0], HumanMessage)            # starts on human
    # No ToolMessage is orphaned: every ToolMessage is preceded by an AIMessage
    # with a matching tool_call id somewhere earlier in the window.
    seen_ids = set()
    for m in trimmed:
        if isinstance(m, AIMessage):
            seen_ids.update(tc["id"] for tc in (m.tool_calls or []))
        if isinstance(m, ToolMessage):
            assert m.tool_call_id in seen_ids


def test_trim_short_history_unchanged():
    msgs = [HumanMessage(content="hi"), AIMessage(content="hello")]
    assert _trim_history(msgs, 40) is msgs


def test_trim_preserves_current_turn_even_when_it_exceeds_cap():
    """F5: if the CURRENT turn alone is longer than the cap, it is preserved in
    FULL (never dropped to an empty window), starting on its human message with
    complete tool-call/ToolMessage pairs."""
    msgs = [HumanMessage(content="current-turn question")]
    for i in range(12):                       # 1 human + 24 pair msgs = 25, cap 8
        msgs.append(AIMessage(content="", tool_calls=[{"name": "lookup_order",
                    "args": {"order_id": i}, "id": f"c{i}"}]))
        msgs.append(ToolMessage(content="{}", tool_call_id=f"c{i}"))
    trimmed = _trim_history(msgs, 8)
    assert trimmed, "current turn must never be dropped to empty"
    assert isinstance(trimmed[0], HumanMessage)            # starts on the human
    assert trimmed[0].content == "current-turn question"   # the live question
    # Full current turn kept; every ToolMessage has its AI tool_call in-window.
    assert len(trimmed) == len(msgs)
    seen = set()
    for m in trimmed:
        if isinstance(m, AIMessage):
            seen.update(tc["id"] for tc in (m.tool_calls or []))
        if isinstance(m, ToolMessage):
            assert m.tool_call_id in seen


def test_trim_is_message_count_not_token_based():
    """F5: trimming bounds the NUMBER of messages (each counts as 1), NOT their
    token size — a single very large message is kept whole (documented limit)."""
    big = "x" * 100_000
    msgs = []
    for i in range(10):
        msgs.append(HumanMessage(content=f"q{i}"))
        msgs.append(AIMessage(content=big))                # huge single message
    trimmed = _trim_history(msgs, 4)
    assert len(trimmed) <= 4                               # counted by message
    # The large message is not shrunk/split — size is not bounded, only count.
    assert any(isinstance(m, AIMessage) and len(m.content) == 100_000 for m in trimmed)


# ---- integration: long conversation + approval after trimming ---------- #
@pytest.fixture
def stack(config, monkeypatch):
    monkeypatch.setenv("MAX_HISTORY_MESSAGES", "8")   # force trimming quickly
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    yield {"graph": graph, "settings": load_settings()}
    agent.stop(); store.stop()


async def _ask(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c"))


async def test_long_conversation_then_approval(stack, tokens):
    g = stack["graph"]
    # Many read turns to exceed the trim window.
    for i in (1001, 1002, 1003, 1006, 1008):
        res = await _ask(g, f"look up order {i}", tokens["a"], "long")
        assert res["merchant_id"] == "acme"
    # Full history is retained in state (trimming only affects model input).
    snap = await g.aget_state({"configurable": {"thread_id": "long"}})
    assert len(snap.values["messages"]) > 8    # not truncated in the checkpoint
    # A refund proposal + approval still works after a long (trimmed) history.
    res = await _ask(g, "refund order 1004", tokens["a"], "long")
    pid = extract_proposal(res)["proposal_id"]
    out = await approve_proposal(g, "long", pid, caller_merchant="acme",
                                 bearer=tokens["a"], correlation_id="c",
                                 settings=stack["settings"])
    assert out["status"] == "executed"


async def test_trimming_preserves_tenant_isolation(stack, tokens):
    g = stack["graph"]
    for i in range(6):
        await _ask(g, f"look up order 100{i%4+1}", tokens["a"], "iso")
    import json
    res = await _ask(g, "look up order 1009", tokens["a"], "iso")   # globex order
    tr = [json.loads(m.content) for m in res["messages"] if isinstance(m, ToolMessage)]
    assert tr[-1]["ok"] is False    # still denied after trimming
