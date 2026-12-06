"""Tool schemas exposed to the LLM. Read tools execute via the A2A client with
the request-scoped bearer token (from runtime context). Mutation *proposals*
are separate tools that the graph routes to the human-in-the-loop path — their
bodies never execute a mutation.
"""

from __future__ import annotations

import json
import time

from langchain_core.tools import tool
from langgraph.runtime import get_runtime

from common.a2a import A2AError
from common.correlation import log_event
from orchestrator.runtime import RuntimeContext
from orchestrator.services import get_services

# Names the graph treats as mutation proposals (routed to the approval path).
MUTATION_TOOLS = {"propose_refund", "propose_cancel"}


async def _call_skill(skill: str, args: dict) -> str:
    svc = get_services()
    rt = get_runtime(RuntimeContext).context
    log_event("orchestrator", "a2a_call", rt.correlation_id, skill=skill)
    started = time.perf_counter()
    try:
        data = await svc.a2a_client.call_skill(
            skill, args, bearer=rt.bearer_token,
            context_id=rt.thread_id, correlation_id=rt.correlation_id,
        )
    except A2AError as e:
        # Surface transport failures to the model as an actionable code, WITHOUT
        # the raw exception text (which could carry internal URLs/host details).
        # Full detail goes to the structured log, not the model-facing payload.
        log_event("orchestrator", "a2a_error", rt.correlation_id, skill=skill,
                  detail=str(e))
        data = {"ok": False, "error": "agent_unavailable"}
    # Per-tool latency metric (for profiling + SLO signals; not in model context).
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    log_event("orchestrator", "tool_latency", rt.correlation_id, skill=skill,
              duration_ms=elapsed_ms, ok=bool(data.get("ok", True)))
    return json.dumps(data)


@tool
async def lookup_order(order_id: int) -> str:
    """Look up a single order by its numeric id. Returns the order or a not-found result."""
    return await _call_skill("lookup_order", {"id": order_id})


@tool
async def search_orders(status: str | None = None,
                        paid_older_than_days: int | None = None) -> str:
    """Search this merchant's orders. Optional `status`
    (PLACED/PAID/SHIPPED/DELIVERED/CANCELLED/REFUNDED) and/or
    `paid_older_than_days` to find PAID orders whose AGE exceeds N days.

    Note: the data has an order-placed time but no separate payment time, so
    "paid for more than N days" is measured from when the order was PLACED.
    Because an order is placed before it is paid, this age can be LONGER than
    the true time since payment, so results may include orders paid more
    recently than N days ago (it over-, never under-, estimates the delay)."""
    args: dict = {}
    if status:
        args["status"] = status
    if paid_older_than_days is not None:
        args["paid_older_than_days"] = paid_older_than_days
    return await _call_skill("search_orders", args)


@tool
async def customer_history(customer_name: str) -> str:
    """List all orders for a named customer, most recent first."""
    return await _call_skill("customer_history", {"customer_name": customer_name})


@tool
async def propose_refund(order_id: int) -> str:
    """Propose refunding an order. Does NOT refund: it raises a proposal that a
    human must approve. Use this for any refund request."""
    # Never executed directly; the graph intercepts this call and routes it to
    # the approval path. Present only so the model has a schema to call.
    raise RuntimeError("propose_refund must be handled by the approval path")


@tool
async def propose_cancel(order_id: int) -> str:
    """Propose cancelling an order. Does NOT cancel: it raises a proposal that a
    human must approve. Use this for any cancellation request."""
    raise RuntimeError("propose_cancel must be handled by the approval path")


READ_TOOLS = [lookup_order, search_orders, customer_history]
PROPOSE_TOOLS = [propose_refund, propose_cancel]
ALL_TOOLS = READ_TOOLS + PROPOSE_TOOLS
