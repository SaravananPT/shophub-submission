"""Deterministic pre-proposal guards for refund/cancel requests.

These run in the `propose` node BEFORE a formal approval proposal (interrupt) is
raised. They are **bounded** regex / structured checks — NOT a natural-language
intent parser — that catch the specific risky patterns the real-world audit
surfaced, and otherwise fall back to asking the user to clarify. Human approval
(`/approve`) stays mandatory and separate; these guards only decide whether to
raise the formal proposal, or to ask a clarifying question first.

Anti-speculation property (the key requirement): the context that can establish
*which* order the user means is computed ONLY from turns that happened BEFORE the
current user message. A model's own tool call in the CURRENT turn (e.g. a
speculative `search_orders`) can NOT establish intent — closing the loophole
where a model searches for a candidate order and then proposes mutating it in the
same turn.

Known limitation (documented, not hidden): this is pattern-based, not full NL
understanding. It errs toward asking for confirmation. It does not attempt to
resolve arbitrary paraphrases of intent.
"""

from __future__ import annotations

import json
import re

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

# An order id referenced AS AN ORDER: after "order"/"#", or a bare 3-6 digit run
# that is NOT attached to "$", a decimal, or a date separator (so amounts like
# $499.00 and dates like 2026-12-02 are never mistaken for an order id).
_ORDER_WORD = re.compile(r"(?:order|#)\s*#?\s*0*(\d{3,6})", re.I)
_BARE_ID = re.compile(r"(?<![\w$.\-])(\d{3,6})(?![\w.\-])")
_ORDERISH = re.compile(r"\b(order|refund|cancel)\b", re.I)

_REFUND = re.compile(r"\brefund(?:s|ing|ed)?\b", re.I)
_CANCEL = re.compile(r"\bcancel(?:s|ling|led|lation)?\b", re.I)
# Negation that applies to the action verb (verb within ~2 words of the negator).
_NEG_ACTION = re.compile(
    r"(?:do\s*n'?t|do\s+not|does\s*n'?t|did\s*n'?t|never|no\s+need\s+to|"
    r"please\s+do\s*n'?t)\s+(?:\w+\s+){0,2}(?:refund|cancel)", re.I)
_MASS = re.compile(r"\b(?:all|every|each|everything|bulk|them\s+all)\b", re.I)

# Reasons for which the fake model simply surfaces the pre-built message.
CLARIFY_REASONS = frozenset({
    "action_negated", "multiple_orders", "choose_action", "specify_order",
    "which_order", "confirm_order",
})


def order_ids_in_text(text: str) -> set[int]:
    """Order ids the user clearly referenced AS ORDERS in free text."""
    text = text or ""
    ids = {int(m) for m in _ORDER_WORD.findall(text)}
    # Bare ids only when the message is about orders/refunds/cancels, to avoid
    # treating random numbers as order ids. $-amounts/dates are already excluded.
    if _ORDERISH.search(text):
        ids |= {int(m) for m in _BARE_ID.findall(text)}
    return ids


def last_human_text(messages: list) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content or "")
    return ""


def _tool_result_ids(msg: ToolMessage) -> tuple[int | None, set[int]]:
    """From a read/clarify ToolMessage, return (confirm_target, displayed_ids).

    confirm_target is the single order id a prior `confirm_order` clarify asked
    the user to confirm (so a following "yes" resolves to exactly that order);
    displayed_ids are all order ids a prior read surfaced to the user.
    """
    try:
        data = json.loads(msg.content)
    except (json.JSONDecodeError, TypeError):
        return None, set()
    if not isinstance(data, dict):
        return None, set()
    displayed: set[int] = set()
    order = data.get("order")
    if isinstance(order, dict) and isinstance(order.get("id"), int):
        displayed.add(order["id"])
    for o in (data.get("orders") or []):
        if isinstance(o, dict) and isinstance(o.get("id"), int):
            displayed.add(o["id"])
    confirm_target = None
    if data.get("reason") == "confirm_order":
        oid = data.get("order_id") or (order or {}).get("id")
        if isinstance(oid, int):
            confirm_target = oid
    return confirm_target, displayed


def previous_turn_anchor(messages: list) -> tuple[int | None, set[int]]:
    """Resolve the order context from the PREVIOUS turn only (never the current
    turn). Returns (confirm_target, displayed_ids).

    "Previous turn" = the segment from the second-to-last human message up to the
    last human message. The current turn (everything after the last human
    message, including a speculative search) is excluded.
    """
    human_idx = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    if len(human_idx) < 2:
        return None, set()           # no prior turn
    prev_h, cur_h = human_idx[-2], human_idx[-1]
    segment = messages[prev_h:cur_h]
    displayed: set[int] = set()
    confirm_target = None
    for m in segment:
        if isinstance(m, HumanMessage):
            displayed |= order_ids_in_text(m.content)
        elif isinstance(m, ToolMessage):
            ct, ids = _tool_result_ids(m)
            displayed |= ids
            if ct is not None:
                confirm_target = ct
    return confirm_target, displayed


def action_text_issue(user_text: str, action: str) -> dict | None:
    """Deterministic checks on the user's request text (fix #2). Returns a
    clarify payload if the request is negated / spans multiple orders / mixes
    refund and cancel / is a mass action; else None."""
    text = user_text or ""
    if _NEG_ACTION.search(text):
        return {"ok": False, "reason": "action_negated", "action": action,
                "message": f"You asked me not to {action} that order, so I will "
                           "not. Let me know if you change your mind."}
    ids = order_ids_in_text(text)
    if len(ids) >= 2:
        return {"ok": False, "reason": "multiple_orders", "action": action,
                "candidates": sorted(ids),
                "message": "I can only handle one order at a time. Which single "
                           f"order would you like to {action}? ("
                           + ", ".join(f"#{i}" for i in sorted(ids)) + ")"}
    both = bool(_REFUND.search(text)) and bool(_CANCEL.search(text))
    if both:
        oid = next(iter(ids), None)
        tail = f" order #{oid}" if oid else " that order"
        return {"ok": False, "reason": "choose_action", "order_id": oid,
                "message": f"Would you like to refund or cancel{tail}? "
                           "I can do one action at a time — please confirm which."}
    if _MASS.search(text) and not ids:
        return {"ok": False, "reason": "specify_order", "action": action,
                "message": f"I can't {action} multiple orders at once. Please "
                           "tell me the specific order id."}
    return None


def anchor_decision(messages: list, order_id: int) -> dict | None:
    """Decide whether the proposed `order_id` is anchored to something the USER
    established (fix #1). Returns None to ALLOW the formal proposal, or a clarify
    payload (reason which_order / confirm_order) to ask first.
    """
    current = order_ids_in_text(last_human_text(messages))
    if order_id in current:
        return None                                   # explicit in this message
    confirm_target, displayed = previous_turn_anchor(messages)
    if confirm_target is not None:
        # The previous turn asked the user to confirm exactly one order.
        return None if order_id == confirm_target else _confirm(order_id)
    if len(displayed) == 1 and order_id in displayed:
        return None                                   # sole prior referent
    if len(displayed) >= 2:
        return {"ok": False, "reason": "which_order", "candidates": sorted(displayed),
                "message": "Which order would you like me to act on? I recently "
                           "showed you " + ", ".join(f"#{i}" for i in sorted(displayed))
                           + ". Please tell me the order id."}
    return _confirm(order_id)                          # no basis -> confirm


def _confirm(order_id: int) -> dict:
    return {"ok": False, "reason": "confirm_order", "order_id": order_id,
            "message": None}   # filled in by the propose node with order details


def assess(messages: list, order_id: int, action: str) -> dict | None:
    """Single entry point used by the propose node BEFORE the lookup-dependent
    confirm. Returns a text-level clarify payload (or None). The anchor decision
    is run separately in the node because it needs the looked-up order details."""
    return action_text_issue(last_human_text(messages), action)
