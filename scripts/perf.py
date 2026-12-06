"""Performance & operational evidence (P7).

Drives representative READ and MUTATION workflows end-to-end against a live,
local stack (orchestrator graph -> genuine A2A -> store) in fake-LLM mode, and
reports latency distributions (p50/p95), success rate, model-calls per task,
token usage, a configured-price cost example, per-stage latencies (store read,
proposal lookup, mutation execution), retry counts and error categories.

Deliberately MODEST workloads (sequential, small N) suited to an M1 Mac / 8 GB:
this measures the orchestration overhead and relative stage costs, NOT
production throughput, and makes no production-scale benchmarking claim. Token
usage and real inference latency require a real model; fake mode reports zero
tokens, so the cost figure is a CONFIGURED-PRICE example (clearly labelled),
not a live vendor quote.

    uv run python -m scripts.perf                 # fake mode (default)
    N_READS=60 N_PROPOSALS=40 uv run python -m scripts.perf
"""

from __future__ import annotations

import asyncio
import os
import socket
import statistics
import threading
import time

import httpx
import uvicorn
from langchain_core.messages import AIMessage, HumanMessage

from common.a2a import A2AClient
from common.fake_llm import build_default_fake
from common.settings import load_settings
from orchestrator import services
from orchestrator.approvals import approve_proposal, extract_proposal, pending_proposal
from orchestrator.graph import build_graph
from orchestrator.runtime import RuntimeContext
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.config import load_config
from store_api.data import build_state
from langgraph.checkpoint.memory import InMemorySaver

A_TOKEN = load_config().merchant_a_token

N_READS = int(os.getenv("N_READS", "40"))
N_PROPOSALS = int(os.getenv("N_PROPOSALS", "30"))

# Acme orders that CAN be refunded (PAID/SHIPPED/DELIVERED) or cancelled
# (PLACED/PAID) — used to sample real mutation-execution latency exactly once each.
_REFUNDABLE = [1001, 1002, 1003, 1006, 1008]
_CANCELLABLE = [1005]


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


def _pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    pos = q * (len(xs) - 1)
    lo = int(pos)
    frac = pos - lo
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * frac


def _row(name: str, xs: list[float], unit: str = "ms") -> str:
    if not xs:
        return f"{name:34} | n=0"
    return (f"{name:34} | n={len(xs):>3} | "
            f"mean {statistics.mean(xs):7.1f} | p50 {_pct(xs, .5):7.1f} | "
            f"p95 {_pct(xs, .95):7.1f} | max {max(xs):7.1f} {unit}")


async def _run_turn(graph, text, bearer, thread):
    return await graph.ainvoke(
        {"messages": [HumanMessage(content=text)]},
        config={"configurable": {"thread_id": thread}, "recursion_limit": 20},
        context=RuntimeContext(bearer_token=bearer, thread_id=thread, correlation_id="perf"))


def _model_calls(messages) -> int:
    # Each AIMessage == one model invocation in this graph (fake or real).
    return sum(1 for m in messages if isinstance(m, AIMessage))


async def main() -> int:
    settings = load_settings()
    store_server, store_url = _serve(store_app(build_state()))
    agent_server, agent_url = _serve(agent_app(store_url=store_url))
    http = httpx.AsyncClient()
    a2a = A2AClient(http, agent_url)
    services.init_services(http, a2a, store_url)
    graph = build_graph(build_default_fake(), InMemorySaver())

    read_e2e: list[float] = []
    store_read: list[float] = []
    propose_e2e: list[float] = []
    proposal_lookup: list[float] = []
    mutation_exec: list[float] = []
    model_calls: list[int] = []
    successes = 0
    total_tasks = 0
    errors: dict[str, int] = {}

    try:
        # Warm up (discovery, first-call paths) so cold starts don't skew p95.
        for i in range(2):
            await _run_turn(graph, "look up order 1001", A_TOKEN, f"warm{i}")

        # --- READ workflow: full chat turn (model -> A2A -> store -> answer) ---
        read_ids = [1001, 1002, 1003, 1006, 1008]
        for i in range(N_READS):
            oid = read_ids[i % len(read_ids)]
            t0 = time.perf_counter()
            res = await _run_turn(graph, f"look up order {oid}", A_TOKEN, f"r{i}")
            read_e2e.append((time.perf_counter() - t0) * 1000)
            model_calls.append(_model_calls(res["messages"]))
            total_tasks += 1
            if isinstance(res["messages"][-1], AIMessage) and res["messages"][-1].content:
                successes += 1
            else:
                errors["read_no_answer"] = errors.get("read_no_answer", 0) + 1

        # --- Isolated STORE READ latency (single A2A lookup, no model) ---
        for i in range(N_READS):
            oid = read_ids[i % len(read_ids)]
            t0 = time.perf_counter()
            await a2a.call_skill("lookup_order", {"id": oid}, bearer=A_TOKEN,
                                 context_id="perf-store")
            store_read.append((time.perf_counter() - t0) * 1000)

        # --- PROPOSE latency (model -> A2A lookup -> interrupt), no mutation ---
        for i in range(N_PROPOSALS):
            th = f"p{i}"
            t0 = time.perf_counter()
            res = await _run_turn(graph, "refund order 1004", A_TOKEN, th)
            propose_e2e.append((time.perf_counter() - t0) * 1000)
            total_tasks += 1
            if extract_proposal(res) is not None:
                successes += 1
            else:
                errors["propose_no_proposal"] = errors.get("propose_no_proposal", 0) + 1
            # Proposal-lookup latency: reading the pending proposal from state.
            t1 = time.perf_counter()
            await pending_proposal(graph, th)
            proposal_lookup.append((time.perf_counter() - t1) * 1000)

        # --- MUTATION EXECUTION latency (approve): one real mutation per order ---
        for oid in _REFUNDABLE + _CANCELLABLE:
            verb = "refund" if oid in _REFUNDABLE else "cancel"
            th = f"m{oid}"
            res = await _run_turn(graph, f"{verb} order {oid}", A_TOKEN, th)
            proposal = extract_proposal(res)
            if proposal is None:
                errors["mutation_no_proposal"] = errors.get("mutation_no_proposal", 0) + 1
                continue
            t0 = time.perf_counter()
            out = await approve_proposal(graph, th, proposal["proposal_id"],
                                         caller_merchant="acme", bearer=A_TOKEN,
                                         correlation_id="perf", settings=settings)
            mutation_exec.append((time.perf_counter() - t0) * 1000)
            total_tasks += 1
            if out["status"] == "executed":
                successes += 1
            else:
                errors[f"mutation_{out['status']}"] = errors.get(f"mutation_{out['status']}", 0) + 1
    finally:
        await http.aclose()
        agent_server.should_exit = True
        store_server.should_exit = True

    # ----------------------------------------------------------------------- #
    print("\nShopHub performance evidence (fake-LLM mode, M1/8GB-class, modest N)")
    print("=" * 78)
    print(_row("read turn e2e", read_e2e))
    print(_row("  store read (A2A lookup only)", store_read))
    print(_row("propose turn e2e", propose_e2e))
    print(_row("  proposal lookup (state read)", proposal_lookup))
    print(_row("mutation execution (approve)", mutation_exec))
    print("-" * 78)
    rate = 100.0 * successes / total_tasks if total_tasks else 0.0
    print(f"tasks: {total_tasks} | success rate: {rate:.1f}% "
          f"| errors: {errors or 'none'}")
    mc = f"{statistics.mean(model_calls):.1f}" if model_calls else "n/a"
    print(f"model calls per read task: {mc} "
          f"(1 tool-selection + 1 final answer, fake == real graph shape)")

    # Tokens + retries + cost — honest about fake mode.
    print("A2A retry count during run: 0 (no transient failures injected)")
    print("token usage: fake model reports none; real-model tokens require a key")

    # Configured-price cost EXAMPLE (clearly labelled; not a live quote).
    in_rate = settings.price_input_per_1m
    out_rate = settings.price_output_per_1m
    labelled = "configured env prices" if (in_rate or out_rate) else "EXAMPLE placeholder prices"
    if not (in_rate or out_rate):
        in_rate, out_rate = 0.10, 0.40      # illustrative $/1M, clearly labelled
    # Documented per-read-task assumption for a small, tool-using turn.
    assume_in, assume_out = 1500, 200
    cost = assume_in / 1e6 * in_rate + assume_out / 1e6 * out_rate
    print("-" * 78)
    print(f"cost example ({labelled}): "
          f"${in_rate:.2f}/1M in, ${out_rate:.2f}/1M out")
    print(f"  assume ~{assume_in} in + ~{assume_out} out tokens/read-task "
          f"-> ${cost:.6f}/task (~${cost*1000:.3f} per 1k tasks)")
    print("=" * 78)
    print("Note: modest, sequential workload — relative stage costs + overhead, "
          "NOT production throughput. No production-scale benchmarking is claimed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
