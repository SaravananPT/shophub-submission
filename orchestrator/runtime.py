"""Request-scoped runtime context (LangGraph `context_schema`).

Carries the caller's bearer token and correlation/thread ids for ONE graph
invocation. This is runtime-only state: LangGraph does NOT checkpoint it, so
the bearer token never lands in persisted state, artifacts, or logs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RuntimeContext:
    bearer_token: str
    thread_id: str
    correlation_id: str
