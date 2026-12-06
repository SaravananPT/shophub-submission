"""Approval / rejection coordination for the HITL path.

Durability and at-most-once:
  * The pending proposal lives in the LangGraph checkpoint (survives restart).
  * A per-thread asyncio lock serializes concurrent approve/reject on one thread
    within this orchestrator process (handles approval races / duplicates).
  * Idempotent replay: once a proposal is executed, its result is recorded in
    checkpoint state; a repeat approve returns that result without re-executing.
  * The grant nonce is a STABLE function of the proposal id (see
    common.security.stable_nonce), and is forwarded as the Store API
    Idempotency-Key. So every approval attempt for one proposal uses the same
    key, and a lost response on the mutation leg is recovered on retry without a
    second mutation.

Three outcome classes (never conflated):
  * executed  — the Store API confirmed the mutation (ok=True);
  * failed    — the Store API confirmed it did NOT apply (e.g. 409 bad state);
  * uncertain — the result could not be confirmed (A2A/transport failure after
    the request may have been applied). An uncertain approval is RECOVERABLE:
    the approved proposal survives in the checkpoint, so a later approve retry
    re-drives the mutation with the same idempotency key and reconciles the
    outcome into a confirmed executed/failed.

This is NOT a distributed exactly-once guarantee (a second orchestrator replica
would need DB-level locking); we document that limitation rather than claim it.
"""

from __future__ import annotations

from langgraph.types import Command

from common.a2a import A2AError
from common.security import mint_grant, stable_nonce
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


async def unresolved_mutation(graph, thread_id: str) -> dict | None:
    """Return the proposal of any UNRESOLVED mutation on this thread, else None.

    A mutation is unresolved if it is either (a) awaiting a decision (a live
    approval interrupt) or (b) approved but its execution outcome is unconfirmed
    (a durable pending_proposal with no executed record, or an 'uncertain' one).
    Ordinary chat is blocked while this is non-None so a thread can't accumulate
    new turns on top of an un-reconciled financial action.
    """
    snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    interrupted = _pending_proposal(snap)
    if interrupted is not None:
        return interrupted
    values = snap.values or {}
    pending = values.get("pending_proposal")
    if pending is not None:
        rec = (values.get("executed_proposals") or {}).get(pending.get("proposal_id"))
        if rec is None or rec.get("status") == "uncertain":
            return pending
    return None


def _authorize_thread(values: dict, caller_merchant: str) -> None:
    """Authenticated authorization — runs BEFORE any proposal/replay retrieval.

    A caller may only act on a conversation owned by their own merchant.
    """
    thread_merchant = values.get("merchant_id")
    if thread_merchant is None or thread_merchant != caller_merchant:
        raise ApprovalError("caller does not own this conversation")


def _uncertain(proposal: dict | None, rec: dict | None = None) -> dict:
    """A truthful 'could not confirm' outcome (never implies success)."""
    return {"status": "uncertain",
            "action": (rec or {}).get("action") or (proposal or {}).get("action"),
            "order_id": (rec or {}).get("order_id") or (proposal or {}).get("order_id"),
            "error": (rec or {}).get("error") or "mutation result unconfirmed"}


def _minimal_outcome(rec: dict | None, *, proposal: dict | None = None,
                     replayed: bool = False) -> dict:
    """Return a small, truthful outcome — never full history, grant, or nonce.

    Maps an execution record to exactly one of executed / failed / uncertain;
    the three classes are never conflated (an uncertain record is NOT a failure).
    """
    if (rec or {}).get("status") == "uncertain":
        out = _uncertain(proposal, rec)
        if replayed:
            out["replayed"] = True
        return out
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


def _mint_stable_grant(proposal: dict, settings: Settings) -> str:
    """Mint a grant whose idempotency nonce is a stable function of the proposal,
    so every attempt for the same proposal reuses one Store Idempotency-Key."""
    grant, _nonce = mint_grant(
        proposal, settings.approval_signing_key,
        ttl_seconds=settings.grant_ttl_seconds,
        nonce=stable_nonce(proposal["proposal_id"], settings.approval_signing_key))
    return grant


async def _reconcile_uncertain(graph, config, proposal: dict, *, current_executed: dict,
                               bearer: str, correlation_id: str,
                               settings: Settings) -> dict:
    """Recover a prior uncertain approval into a CONFIRMED outcome.

    Re-drives execute_mutation with the SAME stable idempotency key. The Store
    API dedupes on that key, so this is safe to retry: it returns the original
    recorded result if the mutation already applied, applies it exactly once if
    it had not, or reports a definite failure (e.g. 409) if the order state has
    since changed. It can never double-apply a financial action. If the leg is
    still unreachable, the outcome stays 'uncertain' (still recoverable later).
    """
    from orchestrator.services import get_services
    svc = get_services()
    grant = _mint_stable_grant(proposal, settings)
    try:
        result = await svc.a2a_client.call_skill(
            "execute_mutation", {"grant": grant}, bearer=bearer,
            context_id=proposal["thread_id"], correlation_id=correlation_id)
    except A2AError as e:
        return {"status": "uncertain", "action": proposal["action"],
                "order_id": proposal["order_id"], "error": str(e)}

    pid = proposal["proposal_id"]
    # Persist the now-confirmed outcome and clear the pending marker. The channel
    # has a replace reducer, so merge the existing records before writing.
    merged = {**current_executed, pid: result}
    await graph.aupdate_state(config, {"executed_proposals": merged,
                                       "pending_proposal": None,
                                       "pending_grant": None})
    out = _minimal_outcome(result, proposal=proposal)
    out["recovered"] = True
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

        # Idempotent replay of a CONFIRMED outcome (executed/failed). An
        # 'uncertain' record is NOT replayed here — it falls through to recovery.
        executed = values.get("executed_proposals") or {}
        rec0 = executed.get(proposal_id)
        if rec0 is not None and rec0.get("status") != "uncertain":
            return _minimal_outcome(rec0, replayed=True)

        proposal = _pending_proposal(snap)

        # (A) Normal fresh approval: an interrupt is awaiting a decision.
        if proposal is not None and proposal["proposal_id"] == proposal_id:
            if proposal["merchant_id"] != caller_merchant:  # defense in depth
                raise ApprovalError("approver merchant does not own this proposal")

            grant = _mint_stable_grant(proposal, settings)
            graph_error: Exception | None = None
            try:
                await graph.ainvoke(
                    Command(resume={"decision": "approve", "grant": grant}),
                    config,
                    context=RuntimeContext(bearer_token=bearer, thread_id=thread_id,
                                           correlation_id=correlation_id),
                )
            except Exception as e:  # noqa: BLE001 - reconciled against durable state below
                graph_error = e

            # The execute node records its outcome DURABLY before the agent node
            # runs, so a failure in a LATER node (e.g. the final LLM call) must
            # not hide a confirmed mutation: read the persisted record and report
            # it. Only if nothing was recorded do we treat it as unconfirmed, and
            # a non-transport error with no record is re-raised (not masked).
            snap2 = await graph.aget_state(config)
            rec = (snap2.values.get("executed_proposals") or {}).get(proposal_id)
            if rec is not None:
                return _minimal_outcome(rec, proposal=proposal)
            if graph_error is not None and not isinstance(graph_error, A2AError):
                raise graph_error
            return _uncertain(proposal)

        # (B) Recovery: the interrupt is gone (already decided) but a durable
        # approved proposal with this id survives AND has no executed record ->
        # a prior approval's execution is unconfirmed (lost response / crash
        # mid-execute). Reconcile it safely into a confirmed outcome.
        pending_state = values.get("pending_proposal")
        if (pending_state is not None
                and pending_state.get("proposal_id") == proposal_id):
            if pending_state["merchant_id"] != caller_merchant:
                raise ApprovalError("approver merchant does not own this proposal")
            return await _reconcile_uncertain(
                graph, config, pending_state, current_executed=executed,
                bearer=bearer, correlation_id=correlation_id, settings=settings)

        raise ApprovalError("no matching pending proposal to approve")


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
