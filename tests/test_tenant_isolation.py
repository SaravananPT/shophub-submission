"""Phase 5: credential forwarding and tenant isolation (R3).

Proves the bearer token is forwarded byte-for-byte chat -> orchestrator ->
A2A agent -> store, that merchants can't see each other's data, that
concurrent merchants don't mix credentials, and that the token never lands in
checkpoint state or logs.
"""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from starlette.middleware.base import BaseHTTPMiddleware

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from orchestrator import services
from orchestrator.graph import build_graph
from orchestrator.ownership import get_thread_merchant, thread_access_allowed
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


class AuthSpy:
    """Records the Authorization header seen on every store request."""

    def __init__(self):
        self.seen: list[tuple[str, str]] = []

    def middleware(self, app):
        spy = self

        class _MW(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):
                spy.seen.append((request.url.path,
                                 request.headers.get("authorization", "")))
                return await call_next(request)

        app.add_middleware(_MW)
        return app


@pytest.fixture
def stack(config):
    spy = AuthSpy()
    store_application = spy.middleware(store_app(build_state(config)))
    store = LiveServer(store_application).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    yield {"graph": graph, "spy": spy, "store": store, "agent": agent}
    agent.stop()
    store.stop()


def _ctx(bearer, thread):
    return RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c")


async def _run(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 15},
        context=_ctx(bearer, thread),
    )


def _tool_results(messages):
    return [json.loads(m.content) for m in messages if isinstance(m, ToolMessage)]


async def test_token_forwarded_unchanged(stack, tokens):
    await _run(stack["graph"], "look up order 1001", tokens["a"], "t1")
    # Every store request (auth/me by orchestrator, lookup by agent) carried the
    # caller's exact token — forwarded, never minted or altered.
    assert stack["spy"].seen, "no store requests recorded"
    paths = {p for p, _ in stack["spy"].seen}
    assert "/auth/me" in paths and "/orders/lookup" in paths
    for path, auth in stack["spy"].seen:
        assert auth == f"Bearer {tokens['a']}", f"{path} saw {auth!r}"


async def test_tenant_isolation_end_to_end(stack, tokens):
    # Merchant A cannot see globex order 1009...
    a = await _run(stack["graph"], "look up order 1009", tokens["a"], "ta")
    assert _tool_results(a["messages"])[0]["ok"] is False
    # ...but merchant B can.
    b = await _run(stack["graph"], "look up order 1009", tokens["b"], "tb")
    assert _tool_results(b["messages"])[0]["order"]["id"] == 1009


async def test_concurrent_merchants_no_credential_mixing(stack, tokens):
    g = stack["graph"]
    # A owns 1001; B owns 1009. Run self + cross lookups concurrently.
    a_self, b_self, a_cross, b_cross = await asyncio.gather(
        _run(g, "look up order 1001", tokens["a"], "ca"),
        _run(g, "look up order 1009", tokens["b"], "cb"),
        _run(g, "look up order 1009", tokens["a"], "cac"),
        _run(g, "look up order 1001", tokens["b"], "cbc"),
    )
    assert _tool_results(a_self["messages"])[0]["order"]["id"] == 1001
    assert _tool_results(b_self["messages"])[0]["order"]["id"] == 1009
    assert _tool_results(a_cross["messages"])[0]["ok"] is False  # A can't see B's
    assert _tool_results(b_cross["messages"])[0]["ok"] is False  # B can't see A's


async def test_no_global_auth_header(stack):
    client = services.get_services().http
    assert "authorization" not in {k.lower() for k in client.headers}


async def test_bearer_absent_from_checkpoint(stack, tokens):
    await _run(stack["graph"], "look up order 1001", tokens["a"], "t1")
    snap = await stack["graph"].aget_state({"configurable": {"thread_id": "t1"}})
    assert tokens["a"] not in str(snap.values)
    assert tokens["a"] not in str(snap.config)
    assert snap.values["merchant_id"] == "acme"


async def test_bearer_absent_from_logs(stack, tokens, caplog):
    with caplog.at_level(logging.DEBUG):
        await _run(stack["graph"], "look up order 1001", tokens["a"], "t1")
    assert tokens["a"] not in caplog.text


async def test_thread_ownership_binding(stack, tokens):
    await _run(stack["graph"], "look up order 1001", tokens["a"], "owned")
    owner = await get_thread_merchant(stack["graph"], "owned")
    assert owner == "acme"
    assert thread_access_allowed(owner, "acme") is True
    assert thread_access_allowed(owner, "globex") is False   # cross-tenant denied
    assert thread_access_allowed(None, "globex") is True     # new thread claimable
