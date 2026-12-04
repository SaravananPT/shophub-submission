"""S3: a single correlation id is carried through the orchestrator, the A2A
agent, and the store, and is visible in structured logs end to end.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest
from langchain_core.messages import HumanMessage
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
def stack(config):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    yield {"graph": graph}
    agent.stop()
    store.stop()


async def test_correlation_id_end_to_end(stack, tokens, caplog):
    corr = "corr-trace-me-123"
    with caplog.at_level(logging.INFO, logger="shophub"):
        await stack["graph"].ainvoke(
            {"messages": [HumanMessage(content="look up order 1001")]},
            config={"configurable": {"thread_id": "t1"}, "recursion_limit": 15},
            context=RuntimeContext(bearer_token=tokens["a"], thread_id="t1",
                                   correlation_id=corr))

    # Parse structured log lines that carry our correlation id.
    services_seen = set()
    for rec in caplog.records:
        try:
            payload = json.loads(rec.getMessage())
        except (json.JSONDecodeError, TypeError):
            continue
        if payload.get("correlationId") == corr:
            services_seen.add(payload["service"])

    # The same id appears at the orchestrator, the A2A agent, and the store.
    assert {"orchestrator", "orders-agent", "store-api"} <= services_seen
