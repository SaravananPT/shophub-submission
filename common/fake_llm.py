"""A scripted fake chat model that emits real tool calls.

This is NOT a stub that returns a hardcoded final answer. It inspects the
conversation, picks a rule by matching the latest user message, and drives the
SAME graph, tools and A2A calls the real model would — emitting an `AIMessage`
with `tool_calls`, then (after the tool result comes back) a final answer. The
step it emits is derived from how many tool-calling AI turns already happened
since the last user message, so multi-tool and interrupt/resume flows work.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import json

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


@dataclass
class ToolStep:
    name: str
    args: dict


@dataclass
class FinalStep:
    text: str


@dataclass
class MultiToolStep:
    """Emit several tool calls in one AI message (to test multi/mixed calls)."""
    calls: list[tuple[str, dict]]


Step = ToolStep | FinalStep | MultiToolStep


@dataclass
class Rule:
    """A conversation script: matches a user query, then yields ordered steps."""
    match: Callable[[str], bool]
    steps: Callable[[str], list[Step]]


def _last_human_text(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _last_tool_data(messages: list[BaseMessage]) -> dict | None:
    """Parse the most recent tool result (JSON) if there is one."""
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            try:
                return json.loads(m.content)
            except (json.JSONDecodeError, TypeError):
                return None
    return None


def _answer_from_tool(data: dict | None, fallback: str) -> str:
    """Build a TRUTHFUL, useful final answer from the actual tool result.

    Never claims success unconditionally: unknown/foreign orders, unavailable
    agents and failed/rejected mutations all produce honest wording.
    """
    if data is None:
        return fallback
    # Deterministic clarify messages from the mutation guard are surfaced as-is.
    from orchestrator.mutation_guard import CLARIFY_REASONS
    if data.get("ok") is False and data.get("reason") in CLARIFY_REASONS \
            and data.get("message"):
        return data["message"]
    st = data.get("status")
    if st == "rejected":
        return "Okay — the proposal was rejected, so nothing was changed."
    if st == "executed" and data.get("ok"):
        o = data.get("order", {})
        return f"Done — order {o.get('id')} is now {o.get('status')}."
    if st == "uncertain":
        # Never imply success: the mutation may or may not have applied.
        return ("I couldn't confirm whether that completed — please retry the "
                "approval so I can verify before reporting success.")
    if st == "invalid_state":
        return "I couldn't complete that: the order is no longer in a valid state."
    if data.get("ok") is False:
        reason = data.get("reason") or data.get("error")
        if reason == "not_found":
            return "I couldn't find that order for your store."
        if reason == "unauthorized":
            return "You're not authorized to view that."
        if reason == "agent_unavailable":
            return "The order service is temporarily unavailable; please try again."
        return "I couldn't complete that request."
    if data.get("ok") and "order" in data:
        o = data["order"]
        return (f"Order {o.get('id')} is {o.get('status')}, total "
                f"{o.get('currency', '')}{o.get('total')}.")
    if data.get("ok") and "orders" in data:
        orders = data["orders"]
        if not orders:
            return "No matching orders were found."
        summary = ", ".join(f"#{o.get('id')} ({o.get('status')})" for o in orders[:10])
        return f"Found {data.get('count', len(orders))} order(s): {summary}."
    return fallback


def _steps_taken_since_human(messages: list[BaseMessage]) -> int:
    """Number of tool-calling AI turns since the last human message."""
    count = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.tool_calls:
            count += 1
    return count


class ScriptedFakeChatModel(BaseChatModel):
    # typed as Any so pydantic doesn't try to build a schema for the
    # Callable-bearing Rule dataclass.
    rules: list[Any]
    default_text: str = "I can help with order questions. Try asking about an order id."

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    # Tool binding is a no-op: we emit tool_calls directly from the script.
    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedFakeChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop=None,
                  run_manager: CallbackManagerForLLMRun | None = None,
                  **kwargs: Any) -> ChatResult:
        query = _last_human_text(messages)
        rule = next((r for r in self.rules if r.match(query.lower())), None)
        steps = rule.steps(query) if rule else []
        idx = _steps_taken_since_human(messages)

        if idx < len(steps):
            step = steps[idx]
            if isinstance(step, ToolStep):
                msg = AIMessage(content="", tool_calls=[{
                    "name": step.name, "args": step.args,
                    "id": f"call_{uuid.uuid4().hex[:8]}",
                }])
            elif isinstance(step, MultiToolStep):
                msg = AIMessage(content="", tool_calls=[
                    {"name": n, "args": a, "id": f"call_{uuid.uuid4().hex[:8]}"}
                    for n, a in step.calls])
            else:
                msg = AIMessage(content=self._final_text(step, messages))
        else:
            # Past the script: emit the last final text if any, else default.
            finals = [s for s in steps if isinstance(s, FinalStep)]
            msg = AIMessage(content=finals[-1].text if finals else self.default_text)

        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _final_text(step: "FinalStep", messages: list[BaseMessage]) -> str:
        """Final answer derived from the ACTUAL last tool result (truthful)."""
        return _answer_from_tool(_last_tool_data(messages), step.text)


# --------------------------------------------------------------------------- #
# Default script used by fake-mode app and the eval harness                   #
# --------------------------------------------------------------------------- #
_ORDER_ID_RE = re.compile(r"\b(\d{3,})\b")
_DAYS_RE = re.compile(r"(\d+)\s*day")
_STATUS_RE = re.compile(r"\b(placed|paid|shipped|delivered|cancelled|refunded)\b", re.I)
_CUSTOMER_RE = re.compile(r"customer\s+([A-Za-z]+)", re.I)


def _order_id(q: str, default: int = 0) -> int:
    m = _ORDER_ID_RE.search(q)
    return int(m.group(1)) if m else default


# A read/negation marker means "do NOT treat this as a mutation request".
_READ_OR_NEG = re.compile(r"\b(status|show|list|which|history|do not|don't|cannot|can't)\b")


def _is_mutation(q: str, verb: str) -> bool:
    """Scripted mutation intent: the verb as a WHOLE word (so 'refunded'/
    'cancelled' do NOT match), targeting a specific order id, and not a
    read/negation phrasing. Keeps the fake deterministic, not an NL engine."""
    if not re.search(rf"\b{verb}\b", q):
        return False
    if _READ_OR_NEG.search(q):
        return False
    return _ORDER_ID_RE.search(q) is not None


def default_rules() -> list[Rule]:
    def refund_steps(q: str) -> list[Step]:
        return [ToolStep("propose_refund", {"order_id": _order_id(q)}),
                FinalStep("Okay — I've recorded your refund request for review.")]

    def cancel_steps(q: str) -> list[Step]:
        return [ToolStep("propose_cancel", {"order_id": _order_id(q)}),
                FinalStep("Okay — I've recorded your cancellation request for review.")]

    def paid_old_steps(q: str) -> list[Step]:
        m = _DAYS_RE.search(q)
        days = int(m.group(1)) if m else 3
        return [ToolStep("search_orders", {"paid_older_than_days": days}),
                FinalStep("Here are the PAID orders older than the requested window.")]

    def history_steps(q: str) -> list[Step]:
        m = _CUSTOMER_RE.search(q)
        name = m.group(1) if m else ""
        return [ToolStep("customer_history", {"customer_name": name}),
                FinalStep("Here is the customer's order history.")]

    def status_steps(q: str) -> list[Step]:
        m = _STATUS_RE.search(q)
        return [ToolStep("search_orders", {"status": m.group(1).upper()}),
                FinalStep("Here are the matching orders.")]

    def lookup_steps(q: str) -> list[Step]:
        return [ToolStep("lookup_order", {"order_id": _order_id(q)}),
                FinalStep("Here are the order details.")]

    return [
        Rule(lambda q: _is_mutation(q, "refund"), refund_steps),
        Rule(lambda q: _is_mutation(q, "cancel"), cancel_steps),
        Rule(lambda q: "paid" in q and ("day" in q or "older" in q or "not ship" in q),
             paid_old_steps),
        Rule(lambda q: "customer" in q and "order" in q, history_steps),
        Rule(lambda q: bool(_STATUS_RE.search(q)) and "order" in q, status_steps),
        Rule(lambda q: "order" in q or bool(_ORDER_ID_RE.search(q)), lookup_steps),
    ]


def build_default_fake() -> ScriptedFakeChatModel:
    return ScriptedFakeChatModel(rules=default_rules())
