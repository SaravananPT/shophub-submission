"""Authenticated ownership of conversation threads.

A thread is bound to the merchant that created it (stored in checkpoint state).
A caller may only use a thread owned by their own merchant, preventing
cross-tenant conversation access and approval operations.
"""

from __future__ import annotations


async def get_thread_merchant(graph, thread_id: str) -> str | None:
    """Return the merchant that owns a thread, or None if the thread is new."""
    snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    if snapshot is None or not snapshot.values:
        return None
    return snapshot.values.get("merchant_id")


def thread_access_allowed(thread_merchant: str | None, caller_merchant: str) -> bool:
    """New thread (None) is claimable; otherwise the merchant must match."""
    return thread_merchant is None or thread_merchant == caller_merchant
