"""Phase 9: SSE streaming over the full orchestrator service (R6).

Runs store + agent + orchestrator as live servers and consumes the real SSE
stream, asserting ordered tool_started -> tool_finished events, an
approval_required event, and that approve executes.
"""

from __future__ import annotations

import json

import httpx
import pytest

from orchestrator.chat_api import create_app as orch_app
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def full_stack(config, monkeypatch):
    store = LiveServer(store_app(build_state(config))).start()
    agent = LiveServer(agent_app(store_url=store.base_url)).start()
    monkeypatch.setenv("STORE_API_URL", store.base_url)
    monkeypatch.setenv("ORDERS_AGENT_URL", agent.base_url)
    monkeypatch.setenv("DATABASE_URL", "memory://sse")
    monkeypatch.setenv("LLM_PROVIDER", "fake")
    orch = LiveServer(orch_app()).start()
    yield {"orch": orch.base_url, "store": store, "agent": agent}
    orch.stop()
    agent.stop()
    store.stop()


async def _collect(url, body, bearer, *, stop="done"):
    events = []
    async with httpx.AsyncClient(timeout=30) as client:
        async with client.stream("POST", url, json=body,
                                 headers={"Authorization": f"Bearer {bearer}"}) as r:
            event = None
            async for line in r.aiter_lines():
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data = json.loads(line.split(":", 1)[1].strip())
                    events.append((event, data))
                    if event == stop:
                        break
    return events


async def test_sse_tool_started_and_finished(full_stack, tokens):
    events = await _collect(full_stack["orch"] + "/chat",
                            {"message": "look up order 1001"}, tokens["a"])
    names = [e for e, _ in events]
    assert names[0] == "conversation"
    assert "tool_started" in names and "tool_finished" in names
    assert names.index("tool_started") < names.index("tool_finished")
    assert names[-1] == "done"
    # the tool_started was the lookup and the tool_finished carried real data
    started = next(d for e, d in events if e == "tool_started")
    finished = next(d for e, d in events if e == "tool_finished")
    assert started["tool"] == "lookup_order"
    assert finished["result"]["ok"] is True
    assert finished["result"]["order"]["id"] == 1001
    # a textual message was streamed too
    assert any(e == "message" for e, _ in events)


async def test_turn_summary_metric_logged(full_stack, tokens, caplog):
    """Each turn emits a structured 'turn_summary' with iteration + tool-error
    counts — the alertable metric for monitoring / post-failure RCA."""
    import json as _json
    import logging

    with caplog.at_level(logging.INFO, logger="shophub"):
        await _collect(full_stack["orch"] + "/chat",
                       {"message": "look up order 1001"}, tokens["a"])

    summaries = []
    for rec in caplog.records:
        try:
            p = _json.loads(rec.getMessage())
        except (ValueError, TypeError):
            continue
        if p.get("event") == "turn_summary":
            summaries.append(p)

    assert summaries, "no turn_summary metric was logged"
    s = summaries[-1]
    assert s["tool_calls"] >= 1          # iteration count surfaced
    assert s["tool_errors"] == 0         # happy path: no tool errors
    assert s["timed_out"] is False

    # Token/cost metric: an llm_call event is logged per model call with token
    # fields (null under the fake LLM, real counts under Gemini); summing these
    # by correlationId gives total LLM tokens per completed task.
    llm_calls = []
    for rec in caplog.records:
        try:
            p = _json.loads(rec.getMessage())
        except (ValueError, TypeError):
            continue
        if p.get("event") == "llm_call":
            llm_calls.append(p)
    assert llm_calls, "no llm_call token metric was logged"
    assert {"input_tokens", "output_tokens", "total_tokens", "cost_usd"} <= set(llm_calls[0])

    # Per-tool latency metric (profiling / SLO signal).
    latencies = []
    for rec in caplog.records:
        try:
            p = _json.loads(rec.getMessage())
        except (ValueError, TypeError):
            continue
        if p.get("event") == "tool_latency":
            latencies.append(p)
    assert latencies, "no tool_latency metric was logged"
    assert latencies[0]["skill"] == "lookup_order"
    assert latencies[0]["duration_ms"] >= 0


async def test_sse_approval_flow(full_stack, tokens):
    events = await _collect(full_stack["orch"] + "/chat",
                            {"message": "refund order 1004"}, tokens["a"])
    conv = next(d for e, d in events if e == "conversation")["conversation_id"]
    approval = next((d for e, d in events if e == "approval_required"), None)
    assert approval is not None
    assert approval["order_id"] == 1004 and approval["action"] == "refund"

    # Approve via the explicit endpoint.
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(
            f"{full_stack['orch']}/chat/{conv}/approve",
            json={"proposal_id": approval["proposal_id"]},
            headers={"Authorization": f"Bearer {tokens['a']}"})
        assert r.status_code == 200
        assert r.json()["status"] == "executed"

    # Order is now refunded.
    async with httpx.AsyncClient() as raw:
        resp = await raw.get(full_stack["store"].base_url + "/orders/lookup",
                             params={"id": 1004},
                             headers={"Authorization": f"Bearer {tokens['a']}"})
        assert resp.json()["order"]["status"] == "REFUNDED"


async def test_sse_cross_merchant_conversation_rejected(full_stack, tokens):
    # Merchant A creates a conversation...
    events = await _collect(full_stack["orch"] + "/chat",
                            {"message": "look up order 1001"}, tokens["a"])
    conv = next(d for e, d in events if e == "conversation")["conversation_id"]
    # ...merchant B cannot post to it.
    async with httpx.AsyncClient(timeout=30) as client:
        r = await client.post(f"{full_stack['orch']}/chat",
                              json={"message": "hi", "conversation_id": conv},
                              headers={"Authorization": f"Bearer {tokens['b']}"})
        assert r.status_code == 403
