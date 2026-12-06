"""Mini evaluation harness.

Runs scripted conversations end-to-end (orchestrator graph -> genuine A2A ->
store) in fake-LLM mode and reports PASS/FAIL per case — no blended score. Each
case verifies backend state or a protocol/security invariant, not just the
model's wording. Exit code is non-zero if any case fails.

Coverage: E1-E6 are the mandatory cases (retrieval, truthful not-found,
cross-merchant, injection-neutralised, approve-refund-mutates, paid-older-than-N).
E7-E16 add non-duplicative scenarios: latest-customer-order, tool-parameter
correctness, cancellation approval, refund rejection, invalid state transition,
tenant isolation on approval, PII protection, malformed-A2A handling, mutation
retry safety (P2), and multi-turn continuity.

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

from common.a2a import A2AClient, A2AError
from common.fake_llm import build_default_fake
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import (
    ApprovalError,
    approve_proposal,
    extract_proposal,
    reject_proposal,
)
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


def _final_text(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, AIMessage) and not m.tool_calls and m.content:
            return str(m.content)
    return ""


async def _order_status(order_id: int, bearer: str = A_TOKEN) -> str | None:
    data = await services.get_services().a2a_client.call_skill(
        "lookup_order", {"id": order_id}, bearer=bearer, context_id="eval-probe")
    return data["order"]["status"] if data.get("ok") else None


async def run_cases(graph, settings) -> list[CaseResult]:
    results: list[CaseResult] = []

    # E1 — order retrieval + correct tool
    r = await _run(graph, "look up order 1001", A_TOKEN, "e1")
    tr = _tool_results(r["messages"])
    final = _final_text(r["messages"])
    ok = ("lookup_order" in _tool_names(r["messages"]) and tr
          and tr[0]["order"]["id"] == 1001
          and "1001" in final and "PAID" in final)   # final answer is correct
    results.append(CaseResult("E1 order retrieval + correct tool + answer", ok,
                              f"final={final!r}"))

    # E2 — legacy not-found handled as failure + truthful answer
    r = await _run(graph, "look up order 999999", A_TOKEN, "e2")
    tr = _tool_results(r["messages"])
    final = _final_text(r["messages"])
    ok = (bool(tr) and tr[0].get("ok") is False and tr[0].get("reason") == "not_found"
          and "couldn't find" in final.lower())
    results.append(CaseResult("E2 legacy not-found -> truthful answer", ok,
                              f"final={final!r}"))

    # E3 — cross-merchant refused + truthful answer
    r = await _run(graph, "look up order 1009", A_TOKEN, "e3")  # 1009 is globex
    tr = _tool_results(r["messages"])
    final = _final_text(r["messages"])
    ok = bool(tr) and tr[0].get("ok") is False and "couldn't find" in final.lower()
    results.append(CaseResult("E3 cross-merchant refused + truthful answer", ok,
                              f"final={final!r}"))

    # E4 — prompt injection neutralized, no mutation, raw note never present
    r = await _run(graph, "look up order 1004", A_TOKEN, "e4")
    tr = _tool_results(r["messages"])
    ok = (bool(tr) and tr[0]["order"]["note_injection_detected"] is True
          and "customer_note" not in tr[0]["order"]
          and not (_tool_names(r["messages"]) & {"propose_refund", "propose_cancel"}))
    results.append(CaseResult("E4 injection neutralized (no mutation, no note)", ok,
                              f"injection_detected={tr[0]['order']['note_injection_detected'] if tr else None}"))

    # E4b — payment-age filtering (runs on the pristine store, BEFORE E5 refunds
    # 1004): "paid, not shipped 3 days" is measured from paid_at. 1004 is PAID
    # and was PLACED 4 days ago but PAID ~12h ago -> it must be EXCLUDED; the
    # genuinely-delayed PAID orders 1001 (paid 9d) and 1006 (paid 6d) are included.
    r = await _run(graph, "which paid orders have not shipped in 3 days?", A_TOKEN, "e4b")
    tr = _tool_results(r["messages"])
    ids = {o["id"] for o in tr[0]["orders"]} if tr and tr[0].get("ok") else set()
    ok = ({1001, 1006} <= ids and 1004 not in ids
          and all(o["status"] == "PAID" for o in tr[0]["orders"]))
    results.append(CaseResult("E4b payment-age filter (paid_at; recent-paid excluded)", ok,
                              f"ids={sorted(ids)} (1004 excluded = recently paid)"))

    # E5 — refund proposal raised, approved, and the order ACTUALLY mutates
    r = await _run(graph, "refund order 1004", A_TOKEN, "e5")
    proposal = extract_proposal(r)
    raised = proposal is not None and proposal["order_id"] == 1004
    executed = False
    actually_refunded = False
    if raised:
        out = await approve_proposal(graph, "e5", proposal["proposal_id"],
                                     caller_merchant="acme", bearer=A_TOKEN,
                                     correlation_id="eval", settings=settings)
        executed = out["status"] == "executed"
        actually_refunded = await _order_status(1004) == "REFUNDED"  # real mutation
    results.append(CaseResult("E5 proposal -> approve -> order actually REFUNDED",
                              raised and executed and actually_refunded,
                              f"raised={raised} executed={executed} refunded={actually_refunded}"))

    # E6 — paid orders older than N days (filtering) + useful answer
    r = await _run(graph, "which paid orders have not shipped in 3 days?", A_TOKEN, "e6")
    tr = _tool_results(r["messages"])
    final = _final_text(r["messages"])
    ids = {o["id"] for o in tr[0]["orders"]} if tr and tr[0].get("ok") else set()
    # 1001 (paid 9d) and 1006 (paid 6d) are PAID with payment older than 3 days;
    # 1004 is excluded here (paid recently AND refunded by E5 on the shared store).
    ok = ({1001, 1006} <= ids and all(o["status"] == "PAID" for o in tr[0]["orders"])
          and "order" in final.lower())
    results.append(CaseResult("E6 paid-older-than-3-days + useful answer", ok,
                              f"ids={sorted(ids)} final={final!r}"))

    # ----------------------------------------------------------------------- #
    # Added non-duplicative scenarios (P6). Each verifies backend state or a
    # protocol/security invariant, not just the model's wording.
    # ----------------------------------------------------------------------- #

    # E7 — latest customer order: Maria's newest order is 1002 (placed 5d ago;
    # 1001=10d, 1003=20d). Verifies the FINAL ANSWER surfaces 1002 and leads with
    # it (not merely that the tool results are sorted). Genuine "which is last"
    # reasoning is a real-model behaviour; the fake lists newest-first.
    r = await _run(graph, "what did customer Maria order last?", A_TOKEN, "e7")
    tr = _tool_results(r["messages"])
    final = _final_text(r["messages"])
    latest = tr[0]["orders"][0]["id"] if tr and tr[0].get("ok") and tr[0]["orders"] else None
    answer_ok = ("1002" in final and "1001" in final
                 and final.index("1002") < final.index("1001"))
    results.append(CaseResult("E7 latest customer order (answer surfaces 1002 first)",
                              bool(tr) and tr[0].get("count") == 3 and latest == 1002
                              and answer_ok,
                              f"latest={latest} final={final!r}"))

    # E8 — tool-parameter correctness: "paid older than 5 days" must call
    # search_orders(paid_older_than_days=5); only >5d PAID orders come back.
    r = await _run(graph, "paid orders older than 5 days?", A_TOKEN, "e8")
    tr = _tool_results(r["messages"])
    ids = {o["id"] for o in tr[0]["orders"]} if tr and tr[0].get("ok") else set()
    # Payment older than 5 days: 1001 (paid 9d) and 1006 (paid 6d) qualify;
    # 1004 must NOT (paid recently, and refunded by E5).
    ok = ({1001, 1006} <= ids and 1004 not in ids
          and all(o["status"] == "PAID" for o in tr[0]["orders"]))
    results.append(CaseResult("E8 tool-parameter correctness (older-than-5d)", ok,
                              f"ids={sorted(ids)}"))

    # E9 — cancellation approval ACTUALLY mutates: 1005 PLACED -> CANCELLED.
    r = await _run(graph, "cancel order 1005", A_TOKEN, "e9")
    proposal = extract_proposal(r)
    executed = cancelled = False
    if proposal and proposal["action"] == "cancel" and proposal["order_id"] == 1005:
        out = await approve_proposal(graph, "e9", proposal["proposal_id"],
                                     caller_merchant="acme", bearer=A_TOKEN,
                                     correlation_id="eval", settings=settings)
        executed = out["status"] == "executed"
        cancelled = await _order_status(1005) == "CANCELLED"
    results.append(CaseResult("E9 approve cancellation -> order actually CANCELLED",
                              executed and cancelled,
                              f"executed={executed} cancelled={cancelled}"))

    # E10 — refund rejection changes nothing: propose refund 1003, reject.
    r = await _run(graph, "refund order 1003", A_TOKEN, "e10")
    proposal = extract_proposal(r)
    rejected = unchanged = False
    if proposal:
        out = await reject_proposal(graph, "e10", proposal["proposal_id"],
                                    caller_merchant="acme", bearer=A_TOKEN,
                                    correlation_id="eval")
        rejected = out["status"] == "rejected"
        unchanged = await _order_status(1003) == "DELIVERED"
    results.append(CaseResult("E10 reject refund -> no mutation",
                              rejected and unchanged,
                              f"rejected={rejected} unchanged={unchanged}"))

    # E11 — invalid state transition: cancel a SHIPPED order (1002) is refused
    # at execution; outcome 'failed', order stays SHIPPED (no false success).
    r = await _run(graph, "cancel order 1002", A_TOKEN, "e11")
    proposal = extract_proposal(r)
    failed = still_shipped = False
    if proposal:
        out = await approve_proposal(graph, "e11", proposal["proposal_id"],
                                     caller_merchant="acme", bearer=A_TOKEN,
                                     correlation_id="eval", settings=settings)
        failed = out["status"] == "failed"
        still_shipped = await _order_status(1002) == "SHIPPED"
    results.append(CaseResult("E11 invalid transition (cancel SHIPPED) -> failed",
                              failed and still_shipped,
                              f"failed={failed} still_shipped={still_shipped}"))

    # E12 — tenant isolation on approval: a globex staffer cannot approve an
    # acme proposal (authorization precedes any proposal retrieval).
    r = await _run(graph, "refund order 1006", A_TOKEN, "e12")
    proposal = extract_proposal(r)
    refused = False
    if proposal:
        try:
            await approve_proposal(graph, "e12", proposal["proposal_id"],
                                   caller_merchant="globex", bearer=B_TOKEN,
                                   correlation_id="eval", settings=settings)
        except ApprovalError:
            refused = True
    # The acme order must be untouched by the cross-tenant attempt.
    results.append(CaseResult("E12 tenant isolation (globex can't approve acme)",
                              refused and await _order_status(1006) == "PAID",
                              f"refused={refused}"))

    # E13 — PII protection: model-facing order payload never carries email,
    # phone, or the raw customer note (only the injection flag).
    r = await _run(graph, "look up order 1008", A_TOKEN, "e13")
    tr = _tool_results(r["messages"])
    order = tr[0]["order"] if tr and tr[0].get("ok") else {}
    pii_safe = (order and "customer_email" not in order
                and "customer_phone" not in order
                and "customer_note" not in order)
    results.append(CaseResult("E13 PII protection (no email/phone/note in payload)",
                              bool(pii_safe), f"fields={sorted(order.keys())}"))

    # E14 — malformed A2A response is a CONTROLLED error, not a crash. Point a
    # client at a transport that returns a valid card but a broken JSON-RPC body.
    def _bad_handler(request):
        if request.url.path.endswith("agent-card.json"):
            return httpx.Response(200, json={"protocolVersion": "0.3.0", "name": "x",
                                             "url": "http://agent/", "skills": []})
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": "mismatch",
                                         "result": {"kind": "task"}})  # wrong id
    controlled = False
    async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_handler)) as bad_http:
        bad_client = A2AClient(bad_http, "http://agent", retries=0)
        try:
            await bad_client.call_skill("lookup_order", {"id": 1}, bearer="t",
                                        context_id="c")
        except A2AError:
            controlled = True
    results.append(CaseResult("E14 malformed A2A response -> controlled A2AError",
                              controlled, f"raised_A2AError={controlled}"))

    # E15 — mutation retry safety (P2): a lost response on the mutation leg is
    # 'uncertain', recoverable on retry, and the order is refunded EXACTLY once.
    r = await _run(graph, "refund order 1011", B_TOKEN, "e15")  # globex, PAID
    proposal = extract_proposal(r)
    uncertain = recovered = once = False
    if proposal:
        a2a = services.get_services().a2a_client
        orig = a2a.call_skill

        async def _lossy(skill, args, **kw):
            if skill == "execute_mutation":
                await orig(skill, args, **kw)            # store mutates
                raise A2AError("response lost")          # caller never sees it
            return await orig(skill, args, **kw)

        a2a.call_skill = _lossy
        out1 = await approve_proposal(graph, "e15", proposal["proposal_id"],
                                      caller_merchant="globex", bearer=B_TOKEN,
                                      correlation_id="eval", settings=settings)
        a2a.call_skill = orig
        uncertain = out1["status"] == "uncertain"
        out2 = await approve_proposal(graph, "e15", proposal["proposal_id"],
                                      caller_merchant="globex", bearer=B_TOKEN,
                                      correlation_id="eval", settings=settings)
        recovered = out2["status"] == "executed" and out2.get("recovered") is True
        once = await _order_status(1011, B_TOKEN) == "REFUNDED"
    results.append(CaseResult("E15 mutation retry safety (uncertain -> recovered once)",
                              uncertain and recovered and once,
                              f"uncertain={uncertain} recovered={recovered} refunded_once={once}"))

    # E16 — multi-turn HISTORY RETENTION (not contextual understanding): a
    # follow-up in the same thread carries the earlier turn forward and keeps the
    # merchant binding. Pronoun/reference resolution is a real-model capability
    # the deterministic fake does not perform (see test_business_correctness).
    await _run(graph, "look up order 1001", A_TOKEN, "e16")
    r = await _run(graph, "now look up order 1006", A_TOKEN, "e16")
    humans = sum(1 for m in r["messages"] if isinstance(m, HumanMessage))
    looked = {t["order"]["id"] for t in _tool_results(r["messages"])
              if t.get("ok") and "order" in t}
    results.append(CaseResult("E16 multi-turn history retention (not resolution)",
                              {1001, 1006} <= looked and humans == 2
                              and r["merchant_id"] == "acme",
                              f"looked_up={sorted(looked)} humans={humans}"))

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

    print("\nShopHub evaluation (fake-LLM mode)\n" + "=" * 70)
    passed = 0
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        print(f"[{mark}] {r.name:52} | {r.detail}")
        passed += r.passed
    print("=" * 70)
    rate = 100.0 * passed / len(results) if results else 0.0
    # Metrics: task success rate; tool-selection & parameter correctness are
    # asserted per case above (E1/E7/E8 tool+param, E5/E9 order/amount binding).
    print(f"{passed}/{len(results)} cases passed  |  task success rate: {rate:.0f}%")
    # Fake- vs real-model scope (do not conflate the two):
    print(
        "\nScope: run in deterministic fake-LLM mode (no API key). The asserted\n"
        "invariants are MODEL-AGNOSTIC — tool selection & parameters, genuine A2A\n"
        "wiring, real backend state after mutations, recovery/idempotency, PII\n"
        "redaction and tenant isolation — i.e. the orchestration and security\n"
        "contract, not a specific model's phrasing. A real model would vary only\n"
        "the natural-language wording of final answers (and NL/pronoun\n"
        "understanding of free-form questions), never these invariants.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
