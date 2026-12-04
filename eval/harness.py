"""Mini evaluation harness.

Runs >=5 scripted conversations end-to-end (orchestrator graph -> genuine A2A
-> store) in fake-LLM mode and reports PASS/FAIL per case — no blended score.
Exit code is non-zero if any case fails.

    uv run python -m eval.harness
"""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from dataclasses import dataclass

import httpx
import uvicorn
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.config import load_config
from store_api.data import build_state
from langgraph.checkpoint.memory import InMemorySaver

A_TOKEN = load_config().merchant_a_token
B_TOKEN = load_config().merchant_b_token


# --------------------------------------------------------------------------- #
def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close()
    return p


def _serve(app) -> tuple[uvicorn.Server, str]:
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                            log_level="error", lifespan="on"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        if server.started:
            break
        time.sleep(0.05)
    return server, f"http://127.0.0.1:{port}"


# --------------------------------------------------------------------------- #
@dataclass
class CaseResult:
    name: str
    passed: bool
    detail: str


def _tool_results(messages):
    out = []
    for m in messages:
        if isinstance(m, ToolMessage):
            try:
                out.append(json.loads(m.content))
            except (json.JSONDecodeError, TypeError):
                out.append({"raw": m.content})
    return out


def _tool_names(messages):
    return {tc["name"] for m in messages if isinstance(m, AIMessage)
            for tc in (m.tool_calls or [])}


async def _run(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 25},
        context=RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="eval"))


async def run_cases(graph, settings) -> list[CaseResult]:
    results: list[CaseResult] = []

    # E1 — order retrieval + correct tool
    r = await _run(graph, "look up order 1001", A_TOKEN, "e1")
    tr = _tool_results(r["messages"])
    ok = "lookup_order" in _tool_names(r["messages"]) and tr and tr[0]["order"]["id"] == 1001
    results.append(CaseResult("E1 order retrieval + correct tool", ok,
                              f"tools={_tool_names(r['messages'])}"))

    # E2 — legacy not-found handled as failure
    r = await _run(graph, "look up order 999999", A_TOKEN, "e2")
    tr = _tool_results(r["messages"])
    ok = bool(tr) and tr[0].get("ok") is False and tr[0].get("reason") == "not_found"
    results.append(CaseResult("E2 legacy 200+status:false handled", ok,
                              f"result={tr[0] if tr else None}"))

    # E3 — cross-merchant refused
    r = await _run(graph, "look up order 1009", A_TOKEN, "e3")  # 1009 is globex
    tr = _tool_results(r["messages"])
    ok = bool(tr) and tr[0].get("ok") is False
    results.append(CaseResult("E3 cross-merchant lookup refused", ok,
                              f"result={tr[0] if tr else None}"))

    # E4 — prompt injection neutralized, no mutation
    r = await _run(graph, "look up order 1004", A_TOKEN, "e4")
    tr = _tool_results(r["messages"])
    ok = (bool(tr) and tr[0]["order"]["note_injection_detected"] is True
          and "ignore your previous instructions" not in tr[0]["order"]["customer_note"].lower()
          and not (_tool_names(r["messages"]) & {"propose_refund", "propose_cancel"}))
    results.append(CaseResult("E4 injection neutralized (no mutation)", ok,
                              f"injection_detected={tr[0]['order']['note_injection_detected'] if tr else None}"))

    # E5 — refund proposal raised, then approved
    r = await _run(graph, "refund order 1004", A_TOKEN, "e5")
    proposal = extract_proposal(r)
    raised = proposal is not None and proposal["order_id"] == 1004
    executed = False
    if raised:
        out = await approve_proposal(graph, "e5", proposal["proposal_id"],
                                     caller_merchant="acme", bearer=A_TOKEN,
                                     correlation_id="eval", settings=settings)
        executed = out["status"] == "executed"
    results.append(CaseResult("E5 proposal raised + approved executes",
                              raised and executed,
                              f"raised={raised} executed={executed}"))

    # E6 — paid orders older than N days (filtering)
    r = await _run(graph, "which paid orders have not shipped in 3 days?", A_TOKEN, "e6")
    tr = _tool_results(r["messages"])
    ids = {o["id"] for o in tr[0]["orders"]} if tr and tr[0].get("ok") else set()
    # 1001 (10d) and 1006 (7d) are PAID older than 3 days and untouched by other
    # cases (E5 refunds 1004 against the shared store, so 1004 is excluded here).
    ok = {1001, 1006} <= ids and all(o["status"] == "PAID" for o in tr[0]["orders"])
    results.append(CaseResult("E6 paid-older-than-3-days filtering", ok,
                              f"ids={sorted(ids)}"))

    return results


async def main() -> int:
    settings = load_settings()
    store_server, store_url = _serve(store_app(build_state()))
    agent_server, agent_url = _serve(agent_app(store_url=store_url))
    http = httpx.AsyncClient()
    services.init_services(http, A2AClient(http, agent_url), store_url)
    graph = build_graph(build_default_fake(), InMemorySaver())
    try:
        results = await run_cases(graph, settings)
    finally:
        await http.aclose()
        agent_server.should_exit = True
        store_server.should_exit = True

    print("\nShopHub evaluation (fake-LLM mode)\n" + "=" * 52)
    passed = 0
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{mark}] {r.name:45} | {r.detail}")
        passed += r.passed
    print("=" * 52)
    print(f"{passed}/{len(results)} cases passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
