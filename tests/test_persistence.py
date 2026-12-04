"""Phase 8: durable persistence across an orchestrator "restart" (R7).

The store and agent stay up; only the orchestrator graph + checkpointer are
torn down and rebuilt on the same durable DB — modelling a process restart.
Uses an async SQLite file offline; the same code path runs on Postgres in
docker-compose. Credentials are re-supplied via runtime context on resume,
never restored from the checkpoint.
"""

from __future__ import annotations

import httpx
import pytest
from langchain_core.messages import HumanMessage

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal, pending_proposal
from orchestrator.checkpointer import open_checkpointer
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def backend(config):
    """Store + agent stay alive across the simulated orchestrator restart."""
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent.base_url), store.base_url)
    yield {"store": store, "agent": agent}
    agent.stop()
    store.stop()


def _ctx(bearer, thread):
    return RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="c")


async def _ask(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
        context=_ctx(bearer, thread))


async def test_conversation_survives_restart(backend, tokens, tmp_path):
    db = f"sqlite:///{tmp_path/'ckpt.sqlite'}"
    thread = "persist-1"

    # --- process 1: start a conversation ---
    async with open_checkpointer(db) as cp:
        graph = build_graph(build_default_fake(), cp)
        await _ask(graph, "look up order 1001", tokens["a"], thread)

    # --- process 2 (restart): same DB, new graph; history is intact ---
    async with open_checkpointer(db) as cp:
        graph = build_graph(build_default_fake(), cp)
        snap = await graph.aget_state({"configurable": {"thread_id": thread}})
        assert snap.values["merchant_id"] == "acme"
        texts = " ".join(str(getattr(m, "content", "")) for m in snap.values["messages"])
        assert "look up order 1001" in texts
        # continue the same thread
        res = await _ask(graph, "look up order 1002", tokens["a"], thread)
        human = [m for m in res["messages"] if isinstance(m, HumanMessage)]
        assert len(human) == 2  # both turns present -> continuity


async def test_pending_approval_resumes_after_restart(backend, tokens, tmp_path):
    db = f"sqlite:///{tmp_path/'ckpt2.sqlite'}"
    thread = "persist-2"
    settings = load_settings()

    # --- process 1: raise a refund proposal, then "crash" ---
    async with open_checkpointer(db) as cp:
        graph = build_graph(build_default_fake(), cp)
        result = await _ask(graph, "refund order 1004", tokens["a"], thread)
        pid = extract_proposal(result)["proposal_id"]

    # --- process 2 (restart): the pending proposal is still there; approve it ---
    async with open_checkpointer(db) as cp:
        graph = build_graph(build_default_fake(), cp)
        still_pending = await pending_proposal(graph, thread)
        assert still_pending is not None and still_pending["proposal_id"] == pid
        out = await approve_proposal(graph, thread, pid, caller_merchant="acme",
                                     bearer=tokens["a"], correlation_id="c",
                                     settings=settings)
        assert out["status"] == "executed"

    # order is refunded in the (still-running) store
    async with httpx.AsyncClient() as raw:
        store_url = services.get_services().store_url
        r = await raw.get(store_url + "/orders/lookup", params={"id": 1004},
                          headers={"Authorization": f"Bearer {tokens['a']}"})
        assert r.json()["order"]["status"] == "REFUNDED"
