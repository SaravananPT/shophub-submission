"""Phase 10: network-failure handling and the eval harness smoke test.

A dead Orders Agent must surface as a clean error (A2AError / graceful tool
error), never a crash.
"""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from common.a2a import A2AClient, A2AError
from common.fake_llm import build_default_fake
from orchestrator import services
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer, free_port


async def test_a2a_discovery_failure_raises():
    async with httpx.AsyncClient() as http:
        client = A2AClient(http, f"http://127.0.0.1:{free_port()}")  # nothing listening
        with pytest.raises(A2AError):
            await client.fetch_agent_card()


async def test_a2a_call_failure_raises():
    async with httpx.AsyncClient() as http:
        client = A2AClient(http, f"http://127.0.0.1:{free_port()}")
        with pytest.raises(A2AError):
            await client.call_skill("lookup_order", {"id": 1}, bearer="x", context_id="c")


async def test_graph_handles_agent_down_gracefully(config, tokens):
    # Store is up (auth works) but the agent is unreachable.
    store = LiveServer(store_app(build_state(config))).start()
    http = httpx.AsyncClient()
    dead = f"http://127.0.0.1:{free_port()}"
    services.init_services(http, A2AClient(http, dead), store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    try:
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content="look up order 1001")]},
            config={"configurable": {"thread_id": "t1"}, "recursion_limit": 15},
            context=RuntimeContext(bearer_token=tokens["a"], thread_id="t1",
                                   correlation_id="c"))
        assert res["merchant_id"] == "acme"  # auth still worked
        tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
        assert tool_msgs, "expected an error tool message"
        assert "fail" in tool_msgs[0].content.lower() or "error" in tool_msgs[0].content.lower()
        assert isinstance(res["messages"][-1], AIMessage)  # graceful final answer
    finally:
        await http.aclose()
        store.stop()


async def test_eval_harness_runs_green():
    from eval.harness import main
    assert await main() == 0
