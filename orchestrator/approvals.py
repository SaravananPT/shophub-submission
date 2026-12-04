"""Approval / rejection coordination for the HITL path.

Durability and at-most-once:
  * The pending proposal lives in the LangGraph checkpoint (survives restart).
  * A per-thread asyncio lock serializes concurrent approve/reject on one thread
    within this orchestrator process (handles approval races / duplicates).
  * Idempotent replay: once a proposal is executed, its result is recorded in
    checkpoint state; a repeat approve returns that result without re-executing.
  * The grant nonce is the Store API Idempotency-Key, so a lost response on the
    mutation leg is recovered on retry without a second mutation.

This is NOT a distributed exactly-once guarantee (a second orchestrator replica
would need DB-level locking); we document that limitation rather than claim it.
"""

from __future__ import annotations

from langgraph.types import Command

from common.a2a import A2AError
from common.security import mint_grant
from common.settings import Settings
from orchestrator.locks import thread_lock as _lock
from orchestrator.runtime import RuntimeContext


class ApprovalError(Exception):
    pass


def _pending_proposal(snapshot) -> dict | None:
    """Extract the pending approval proposal from a state snapshot, if any."""
    containers = list(getattr(snapshot, "tasks", ()) or ())
    for task in containers:
        for intr in getattr(task, "interrupts", ()) or ():
            val = getattr(intr, "value", None)
            if isinstance(val, dict) and val.get("type") == "approval_required":
                return val["proposal"]
    for intr in getattr(snapshot, "interrupts", ()) or ():
        val = getattr(intr, "value", None)
        if isinstance(val, dict) and val.get("type") == "approval_required":
            return val["proposal"]
    return None


def extract_proposal(invoke_result: dict) -> dict | None:
    """Pull the proposal from the `__interrupt__` of an invoke result."""
    for intr in invoke_result.get("__interrupt__", ()) or ():
        val = getattr(intr, "value", None)
        if val is None and isinstance(intr, dict):
            val = intr.get("value")
        if isinstance(val, dict) and val.get("type") == "approval_required":
            return val["proposal"]
    return None


async def pending_proposal(graph, thread_id: str) -> dict | None:
    snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return _pending_proposal(snap)


def _authorize_thread(values: dict, caller_merchant: str) -> None:
    """Authenticated authorization — runs BEFORE any proposal/replay retrieval.

    A caller may only act on a conversation owned by their own merchant.
    """
    thread_merchant = values.get("merchant_id")
    if thread_merchant is None or thread_merchant != caller_merchant:
        raise ApprovalError("caller does not own this conversation")


def _minimal_outcome(rec: dict | None, *, proposal: dict | None = None,
                     replayed: bool = False) -> dict:
    """Return a small, truthful outcome — never full history, grant, or nonce."""
    action = (rec or {}).get("action") or (proposal or {}).get("action")
    order = (rec or {}).get("order") or {}
    order_id = order.get("id") or (proposal or {}).get("order_id")
    if rec is None:
        out = {"status": "failed", "action": action, "order_id": order_id,
               "error": "no execution record"}
    elif rec.get("ok"):
        out = {"status": "executed", "action": action, "order_id": order_id,
               "order_status": order.get("status")}
    else:
        out = {"status": "failed", "action": action, "order_id": order_id,
               "error": rec.get("error") or rec.get("status") or "execution failed"}
    if replayed:
        out["replayed"] = True
    return out


async def approve_proposal(graph, thread_id: str, proposal_id: str, *,
                           caller_merchant: str, bearer: str, correlation_id: str,
                           settings: Settings) -> dict:
    """Approve and execute. Authorization is checked first; the response reflects
    the ACTUAL mutation outcome (executed / failed / uncertain) and is minimal."""
    config = {"configurable": {"thread_id": thread_id}}
    async with _lock(thread_id):
        snap = await graph.aget_state(config)
        values = snap.values or {}

        # Authorize BEFORE touching any pending/executed proposal or replay.
        _authorize_thread(values, caller_merchant)

        # Idempotent replay (only reachable by the owning merchant now).
        executed = values.get("executed_proposals") or {}
        if proposal_id in executed:
            return _minimal_outcome(executed[proposal_id], replayed=True)

        proposal = _pending_proposal(snap)
        if proposal is None or proposal["proposal_id"] != proposal_id:
            raise ApprovalError("no matching pending proposal to approve")
        if proposal["merchant_id"] != caller_merchant:  # defense in depth
            raise ApprovalError("approver merchant does not own this proposal")

        grant, _nonce = mint_grant(proposal, settings.approval_signing_key,
                                   ttl_seconds=settings.grant_ttl_seconds)
        try:
            await graph.ainvoke(
                Command(resume={"decision": "approve", "grant": grant}),
                config,
                context=RuntimeContext(bearer_token=bearer, thread_id=thread_id,
                                       correlation_id=correlation_id),
            )
        except A2AError as e:
            # The mutation may or may not have been applied; do not claim success.
            return {"status": "uncertain", "action": proposal["action"],
                    "order_id": proposal["order_id"], "error": str(e)}

        snap2 = await graph.aget_state(config)
        rec = (snap2.values.get("executed_proposals") or {}).get(proposal_id)
        return _minimal_outcome(rec, proposal=proposal)


async def reject_proposal(graph, thread_id: str, proposal_id: str, *,
                          caller_merchant: str, bearer: str, correlation_id: str) -> dict:
    """Reject a pending proposal. No mutation occurs. Minimal response."""
    config = {"configurable": {"thread_id": thread_id}}
    async with _lock(thread_id):
        snap = await graph.aget_state(config)
        _authorize_thread(snap.values or {}, caller_merchant)

        proposal = _pending_proposal(snap)
        if proposal is None or proposal["proposal_id"] != proposal_id:
            raise ApprovalError("no matching pending proposal to reject")
        if proposal["merchant_id"] != caller_merchant:
            raise ApprovalError("rejecter merchant does not own this proposal")

        await graph.ainvoke(
            Command(resume={"decision": "reject"}),
            config,
            context=RuntimeContext(bearer_token=bearer, thread_id=thread_id,
                                   correlation_id=correlation_id),
        )
        return {"status": "rejected", "action": proposal["action"],
                "order_id": proposal["order_id"]}
