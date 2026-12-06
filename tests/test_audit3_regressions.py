"""Regression tests for the final engineering audit (independent review).

Phase 3: read/negation queries must NOT produce mutation proposals.
Phase 2: user-typed PII is redacted before it reaches the model / checkpoint,
         while order ids, dates and amounts are preserved.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage

from common.fake_llm import build_default_fake
from common.sanitize import redact_user_text


def _tool(model, q: str) -> str:
    msg = model._generate([HumanMessage(content=q)]).generations[0].message
    return msg.tool_calls[0]["name"] if msg.tool_calls else "(final)"


# --------------------------------------------------------------------------- #
# Phase 3 — intent correctness: reads/negation never mutate                   #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("query, expected_tool", [
    ("show refunded orders", "search_orders"),      # status read, not refund
    ("list cancelled orders", "search_orders"),      # status read, not cancel
    ("what is the refund status of order 1012", "lookup_order"),
    ("do not refund order 1001", "lookup_order"),    # negation -> no mutation
    ("look up order 1001", "lookup_order"),
    ("refund order 1004", "propose_refund"),         # explicit mutation still works
    ("cancel order 1005", "propose_cancel"),
])
def test_fake_intent_read_vs_mutation(query, expected_tool):
    assert _tool(build_default_fake(), query) == expected_tool


def test_read_queries_never_emit_mutation_tools():
    model = build_default_fake()
    for q in ["show refunded orders", "list cancelled orders",
              "what is the refund status of order 1012", "can this order be refunded?",
              "do not refund order 1001"]:
        assert _tool(model, q) not in {"propose_refund", "propose_cancel"}, q


# --------------------------------------------------------------------------- #
# Phase 2 — user-typed PII redaction (emails/phones) with dates/ids preserved #
# --------------------------------------------------------------------------- #
def test_user_email_redacted():
    out = redact_user_text("refund the order for john.doe@example.com please")
    assert "john.doe@example.com" not in out and "[REDACTED_EMAIL]" in out


def test_user_phone_redacted_intl_and_local():
    assert "[REDACTED_PHONE]" in redact_user_text("call +1-202-555-0101")
    assert "[REDACTED_PHONE]" in redact_user_text("number 202-555-0101")


def test_multiple_pii_in_one_message():
    out = redact_user_text("email a@b.com and phone +44 20 7946 0102")
    assert "a@b.com" not in out and "7946 0102" not in out
    assert out.count("[REDACTED_") >= 2


def test_order_id_date_money_not_redacted():
    # Phase 2 point 9: legitimate identifiers must survive.
    assert "1001" in redact_user_text("look up order 1001")
    assert "2026-11-25" in redact_user_text("orders since 2026-11-25")   # ISO date kept
    assert "129.99" in redact_user_text("is the total 129.99 correct?")  # money kept
    assert "3 days" in redact_user_text("paid orders older than 3 days")


def test_customer_name_query_preserved():
    assert "Maria" in redact_user_text("what did customer Maria order last?")


def test_fake_mutation_fallback_text_not_misleading():
    # The refund/cancel FinalStep fallback must not falsely claim the action was
    # completed/processed when no executed tool result is present. Use each
    # rule's own matcher (as the model does) so we only invoke matching steps.
    from common.fake_llm import default_rules
    texts = []
    for q in ("refund order 1004", "cancel order 1005"):
        rule = next(r for r in default_rules() if r.match(q.lower()))
        texts += [getattr(s, "text", "").lower() for s in rule.steps(q)]
    joined = " ".join(texts)
    assert "has been processed" not in joined
    assert "has been completed" not in joined


def test_chat_api_applies_user_redaction():
    # The chat handler must build the HumanMessage from redacted text.
    import inspect
    import orchestrator.chat_api as capi
    src = inspect.getsource(capi)
    assert "redact_user_text(req.message)" in src
