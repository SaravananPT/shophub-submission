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

import asyncio

from langgraph.types import Command

from common.security import mint_grant
from common.settings import Settings
from orchestrator.runtime import RuntimeContext

_locks: dict[str, asyncio.Lock] = {}


class ApprovalError(Exception):
    pass


def _lock(thread_id: str) -> asyncio.Lock:
    return _locks.setdefault(thread_id, asyncio.Lock())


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


async def approve_proposal(graph, thread_id: str, proposal_id: str, *,
                           caller_merchant: str, bearer: str, correlation_id: str,
                           settings: Settings) -> dict:
    """Approve and execute. Bound to the caller's merchant; idempotent on replay."""
    config = {"configurable": {"thread_id": thread_id}}
    async with _lock(thread_id):
        snap = await graph.aget_state(config)
        values = snap.values or {}

        # Idempotent replay: already executed -> return prior result.
        executed = values.get("executed_proposals") or {}
        if proposal_id in executed:
            return {"status": "already_executed", "result": executed[proposal_id]}

        proposal = _pending_proposal(snap)
        if proposal is None or proposal["proposal_id"] != proposal_id:
            raise ApprovalError("no matching pending proposal to approve")

        # Approval is bound to the authenticated merchant that owns it.
        if proposal["merchant_id"] != caller_merchant:
            raise ApprovalError("approver merchant does not own this proposal")

        grant, _nonce = mint_grant(proposal, settings.approval_signing_key,
                                   ttl_seconds=settings.grant_ttl_seconds)
        result = await graph.ainvoke(
            Command(resume={"decision": "approve", "grant": grant}),
            config,
            context=RuntimeContext(bearer_token=bearer, thread_id=thread_id,
                                   correlation_id=correlation_id),
        )
        return {"status": "executed", "messages": result["messages"]}


async def reject_proposal(graph, thread_id: str, proposal_id: str, *,
                          caller_merchant: str, bearer: str, correlation_id: str) -> dict:
    """Reject a pending proposal. No mutation occurs."""
    config = {"configurable": {"thread_id": thread_id}}
    async with _lock(thread_id):
        snap = await graph.aget_state(config)
        proposal = _pending_proposal(snap)
        if proposal is None or proposal["proposal_id"] != proposal_id:
            raise ApprovalError("no matching pending proposal to reject")
        if proposal["merchant_id"] != caller_merchant:
            raise ApprovalError("rejecter merchant does not own this proposal")

        result = await graph.ainvoke(
            Command(resume={"decision": "reject"}),
            config,
            context=RuntimeContext(bearer_token=bearer, thread_id=thread_id,
                                   correlation_id=correlation_id),
        )
        return {"status": "rejected", "messages": result["messages"]}
