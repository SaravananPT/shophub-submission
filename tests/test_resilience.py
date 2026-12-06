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
from orders_agent.server import create_app as agent_app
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


async def test_hallucinated_tool_call_recovers(config, tokens):
    """A model that invents a nonexistent tool must not crash the graph: the
    unknown tool returns an error-as-data ToolMessage and the turn completes."""
    from langchain_core.messages import ToolMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from common.fake_llm import FinalStep, Rule, ScriptedFakeChatModel, ToolStep
    from orchestrator.graph import build_graph

    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    hallucinating = ScriptedFakeChatModel(rules=[
        Rule(lambda q: True, lambda q: [ToolStep("delete_everything", {"x": 1}),
                                        FinalStep("done")])])
    graph = build_graph(hallucinating, InMemorySaver())
    try:
        res = await graph.ainvoke(
            {"messages": [HumanMessage(content="hi")]},
            config={"configurable": {"thread_id": "h"}, "recursion_limit": 10},
            context=RuntimeContext(bearer_token=tokens["a"], thread_id="h",
                                   correlation_id="c"))
        tool_msgs = [m for m in res["messages"] if isinstance(m, ToolMessage)]
        assert tool_msgs and "not a valid tool" in tool_msgs[0].content.lower()
        assert isinstance(res["messages"][-1], AIMessage) and res["messages"][-1].content
    finally:
        await http.aclose()
        agent.stop()
        store.stop()


async def test_a2a_retries_transient_then_succeeds():
    """Bounded retry recovers from transient 5xx/connect failures without the
    caller seeing an error."""
    from common import a2a as a2a_mod

    calls = {"card": 0, "rpc": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == a2a_mod.AGENT_CARD_WELL_KNOWN_PATH:
            calls["card"] += 1
            return httpx.Response(200, json={
                "protocolVersion": "0.3.0", "name": "x",
                "url": "http://agent/", "skills": []})
        calls["rpc"] += 1
        if calls["rpc"] < 3:               # fail twice, succeed on the 3rd
            return httpx.Response(503, text="busy")
        task = a2a_mod.make_task_result(context_id="c", artifact_data={"ok": True},
                                        artifact_name="r")
        import json as _j
        req_id = _j.loads(request.content)["id"]   # echo the request id (as a real server does)
        return httpx.Response(200, json=a2a_mod.jsonrpc_result(req_id, task))

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = a2a_mod.A2AClient(http, "http://agent", retries=2, backoff_base=0.001)
        out = await client.call_skill("lookup_order", {"id": 1}, bearer="t", context_id="c")
        assert out == {"ok": True}
        assert calls["rpc"] == 3           # proves it retried twice then succeeded


async def test_a2a_retry_gives_up_after_bound():
    """Persistent 5xx exhausts the retry budget and surfaces a clean A2AError."""
    from common import a2a as a2a_mod

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == a2a_mod.AGENT_CARD_WELL_KNOWN_PATH:
            return httpx.Response(200, json={
                "protocolVersion": "0.3.0", "name": "x",
                "url": "http://agent/", "skills": []})
        attempts["n"] += 1
        return httpx.Response(503, text="down")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http:
        client = a2a_mod.A2AClient(http, "http://agent", retries=2, backoff_base=0.001)
        with pytest.raises(A2AError):
            await client.call_skill("lookup_order", {"id": 1}, bearer="t", context_id="c")
        assert attempts["n"] == 3          # 1 initial + 2 retries, then gives up


async def test_turn_timeout_emits_error_and_ends():
    """A hung node must not block forever: the per-turn wall-clock budget emits
    a timeout error event and ends the turn."""
    import asyncio

    from orchestrator.chat_api import _stream_turn

    class _HungGraph:
        async def astream(self, *a, **k):
            await asyncio.sleep(5)   # simulate a stuck node
            yield {}                 # never reached within the budget

    events = []
    async for ev in _stream_turn(_HungGraph(), {}, {}, None, timeout=0.05):
        events.append(ev)

    assert len(events) == 1
    assert events[0]["event"] == "error"
    assert "timed out" in events[0]["data"]


async def test_recursion_limit_surfaces_as_error(config, tokens):
    """A runaway agent<->tools loop is bounded by recursion_limit and surfaces
    as a clean error, not an unhandled crash."""
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver

    from common.fake_llm import Rule, ScriptedFakeChatModel, ToolStep
    from orchestrator.graph import build_graph

    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    # A fake that ALWAYS calls a read tool and never finalises -> infinite loop.
    looping = ScriptedFakeChatModel(rules=[
        Rule(lambda q: True, lambda q: [ToolStep("lookup_order", {"order_id": 1001})] * 100)])
    graph = build_graph(looping, InMemorySaver())
    try:
        with pytest.raises(Exception) as ei:   # GraphRecursionError
            await graph.ainvoke(
                {"messages": [HumanMessage(content="loop")]},
                config={"configurable": {"thread_id": "loop"}, "recursion_limit": 8},
                context=RuntimeContext(bearer_token=tokens["a"], thread_id="loop",
                                       correlation_id="c"))
        assert "recursion" in str(ei.value).lower()
    finally:
        await http.aclose()
        agent.stop()
        store.stop()
