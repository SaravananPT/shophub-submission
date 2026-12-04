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


Step = ToolStep | FinalStep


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


def _last_tool_outcome(messages: list[BaseMessage]) -> str | None:
    """Read the most recent tool result's status, if it is JSON with one."""
    for m in reversed(messages):
        if isinstance(m, ToolMessage):
            try:
                data = json.loads(m.content)
            except (json.JSONDecodeError, TypeError):
                return None
            if data.get("status") == "rejected":
                return "rejected"
            if data.get("status") == "executed" and data.get("ok"):
                return "executed"
            if data.get("status") == "invalid_state":
                return "invalid_state"
            return None
    return None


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
            else:
                msg = AIMessage(content=self._final_text(step, messages))
        else:
            # Past the script: emit the last final text if any, else default.
            finals = [s for s in steps if isinstance(s, FinalStep)]
            msg = AIMessage(content=finals[-1].text if finals else self.default_text)

        return ChatResult(generations=[ChatGeneration(message=msg)])

    @staticmethod
    def _final_text(step: "FinalStep", messages: list[BaseMessage]) -> str:
        """Let the final answer reflect an approve/reject outcome when present."""
        outcome = _last_tool_outcome(messages)
        if outcome == "rejected":
            return "Okay — the proposal was rejected, so nothing was changed."
        if outcome == "executed":
            return "Done — the action was approved and executed successfully."
        if outcome == "invalid_state":
            return "I couldn't complete that: the order is no longer in a valid state."
        return step.text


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


def default_rules() -> list[Rule]:
    def refund_steps(q: str) -> list[Step]:
        return [ToolStep("propose_refund", {"order_id": _order_id(q)}),
                FinalStep("The refund has been processed for the order.")]

    def cancel_steps(q: str) -> list[Step]:
        return [ToolStep("propose_cancel", {"order_id": _order_id(q)}),
                FinalStep("The cancellation has been completed for the order.")]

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
        Rule(lambda q: "refund" in q, refund_steps),
        Rule(lambda q: "cancel" in q, cancel_steps),
        Rule(lambda q: "paid" in q and ("day" in q or "older" in q or "not ship" in q),
             paid_old_steps),
        Rule(lambda q: "customer" in q and "order" in q, history_steps),
        Rule(lambda q: bool(_STATUS_RE.search(q)) and "order" in q, status_steps),
        Rule(lambda q: "order" in q or bool(_ORDER_ID_RE.search(q)), lookup_steps),
    ]


def build_default_fake() -> ScriptedFakeChatModel:
    return ScriptedFakeChatModel(rules=default_rules())
