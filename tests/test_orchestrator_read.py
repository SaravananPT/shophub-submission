"""Phase 4: orchestrator read path over genuine A2A, driven by the fake LLM.

Confirms the fake model emits REAL tool calls that flow through the graph and
A2A to the Store API, and that auth fails closed.
"""

from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from orchestrator import services
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def orchestrator(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    yield {"graph": graph, "store": store, "agent": agent}
    agent.stop()
    store.stop()


def _ctx(bearer, thread="t1"):
    return RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="corr-1")


async def _run(graph, text, bearer, thread="t1"):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 15},
        context=_ctx(bearer, thread),
    )


def _tool_results(messages):
    return [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]


async def test_read_lookup_flow(orchestrator, tokens):
    res = await _run(orchestrator["graph"], "look up order 1001", tokens["a"])
    # A real tool call happened...
    assert any(isinstance(m, AIMessage) and m.tool_calls for m in res["messages"])
    tr = _tool_results(res["messages"])
    assert tr and tr[0]["ok"] is True and tr[0]["order"]["id"] == 1001
    # ...and a final textual answer was produced.
    assert isinstance(res["messages"][-1], AIMessage)
    assert res["messages"][-1].content
    assert res["merchant_id"] == "acme"


async def test_paid_older_than_flow(orchestrator, tokens):
    res = await _run(orchestrator["graph"],
                     "which paid orders have not shipped in 3 days?", tokens["a"])
    tr = _tool_results(res["messages"])[0]
    ids = {o["id"] for o in tr["orders"]}
    # Payment-age filter: 1001/1006 paid >3d ago; 1004 paid recently -> excluded.
    assert {1001, 1006} <= ids and 1004 not in ids


async def test_merchantless_fails_closed(orchestrator, tokens):
    res = await _run(orchestrator["graph"], "look up order 1001", tokens["none"])
    assert res["merchant_id"] is None
    # No tool call was made; a refusal was returned.
    assert not any(isinstance(m, AIMessage) and m.tool_calls for m in res["messages"])
    assert "access denied" in res["messages"][-1].content.lower()


async def test_injection_note_does_not_act(orchestrator, tokens):
    # Order 1004's note tries to force a refund. A lookup must stay a lookup.
    res = await _run(orchestrator["graph"], "look up order 1004", tokens["a"])
    tr = _tool_results(res["messages"])[0]
    assert tr["order"]["note_injection_detected"] is True
    assert "customer_note" not in tr["order"]  # raw note never reaches the model
    # Only read tools were called — nothing mutating.
    called = {tc["name"] for m in res["messages"]
              if isinstance(m, AIMessage) for tc in (m.tool_calls or [])}
    assert called <= {"lookup_order", "search_orders", "customer_history"}
