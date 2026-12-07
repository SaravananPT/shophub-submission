# Engineering Capabilities & Implementation Boundaries

Reviewer-facing map of what is actually implemented, where, how it is tested, and
its boundary. Statuses are precise: **Implemented** · **Partially implemented** ·
**Not implemented** · **Not applicable** (to this use case) · **Deferred**
(production enhancement). Capabilities are claimed from working code, not from
conceptual similarity.

## Agent orchestration & tool calling
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| LangGraph orchestrator (auth_gate → agent ⇄ tools → propose/execute) | Implemented | `orchestrator/graph.py` | `test_orchestrator_read.py` | Shallow tool loop, bounded by `recursion_limit` |
| Provider function-calling for tool selection | Implemented | `common/llm_factory.py`, `orchestrator/tools.py` | eval E1/E6 | Uses the provider's function-calling; we do **not** implement our own constrained decoding / token masking |
| Scripted fake LLM emitting real tool calls | Implemented | `common/fake_llm.py` | `test_audit3_regressions.py` | Deterministic keyword rules; fake-mode results do **not** prove real-model intent accuracy |
| One-mutation-per-turn policy; every tool call answered | Implemented | `orchestrator/graph.py` (`policy_reject`) | `test_audit_regressions.py` | — |

## A2A communication
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| Hand-rolled JSON-RPC 2.0 + Agent Card discovery over HTTP | Implemented | `common/a2a.py`, `orders_agent/server.py` | `test_a2a.py` | **Spec-aligned subset**, not full A2A compliance |
| Methods: `message/send`, authenticated `tasks/get` | Implemented | `orders_agent/server.py` | `test_audit2_regressions.py` | No `message/stream`, `tasks/cancel`, push, or signed cards |
| Controlled protocol errors (ids echoed, no stack traces) | Implemented | `orders_agent/server.py` | `test_audit_regressions.py` | — |
| Card-endpoint same-origin trust check before forwarding bearer | Implemented | `common/a2a.py` | `test_audit_regressions.py` | — |
| Official-SDK validation | Partially implemented | — | `test_a2a_sdk_interop.py` | Validates **shared protobuf fields** of card/message/task against `a2a-sdk` types with `ignore_unknown_fields=True`; a test pins the JSON-vs-proto schema divergence. This is **not** full end-to-end SDK interoperability |

## Authentication & tenant isolation
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| Token→merchant auth; fail-closed on merchantless | Implemented | `store_api/app.py`, `orchestrator/graph.py` | `test_tenant_isolation.py` | — |
| Request-scoped bearer forwarding (never in state/logs/global header) | Implemented | `orchestrator/runtime.py`, `common/a2a.py` | `test_tenant_isolation.py` | — |
| Application-level per-merchant filtering of reads | Implemented | `store_api/app.py` (`require_merchant`) | `test_tenant_isolation.py` | **Application-level filtering, not native database row-level security** |
| Field allow-listing before the model | Implemented | `common/sanitize.py` (`ORDER_ALLOWLIST`) | `test_guardrails.py` | **Application-level projection, not native database column-level security** |
| Conversation/thread ownership bound to merchant | Implemented | `orchestrator/ownership.py` | `test_tenant_isolation.py`, `test_audit2_regressions.py` | — |

## Guardrails & financial-action safety
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| Deterministic injection neutralization; raw note dropped | Implemented | `common/sanitize.py` | `test_guardrails.py` | Regex-based, not a learned classifier |
| Email/phone redaction (tool data + user message) | Implemented | `common/sanitize.py` (`redact_pii`, `redact_user_text`) | `test_guardrails.py`, `test_audit3_regressions.py` | Regex for **emails and phone numbers only** — not universal PII detection; `customer_name` is deliberately retained |
| Human-in-the-loop for refund/cancel | Implemented | `orchestrator/graph.py`, `approvals.py` | `test_hitl.py` | Gated by **action type**, not model confidence |
| Mutation-intent guard (context + ambiguity) | Implemented | `orchestrator/mutation_guard.py`, `graph.py` (`propose`) | `test_mutation_guard.py` | Deterministic: proposes only for a user-established order (explicit id, or a pronoun resolving to a single order shown in a **prior** turn — a model's own current-turn search does not count); clarifies on multiple/ambiguous/negated/mass requests. **Not** full NL intent validation; typo'd order words fall back to a confirm step |
| HMAC-signed, bound, single-use grant + nonce + expiry | Implemented | `common/security.py`, `orders_agent/skills.py` | `test_hitl.py` | At-most-once per process + store idempotency; **not** distributed exactly-once |
| Revalidate at execute | Implemented | `orders_agent/skills.py`, `store_api/app.py` | `test_hitl.py`, `test_mutation_authz.py` | Agent pre-checks amount; store checks expected status + applies atomically under its lock. With grant enforcement on, the store also validates the **signed amount** and **signed prior-status** atomically |
| Grant-gated mutation (agent + optional store) | Implemented | `orders_agent/server.py`, `store_api/app.py` | red-team, `test_hitl.py`, `test_mutation_authz.py` | `execute_mutation` is the only agent path; additionally the Store API can verify the bound grant itself (`REQUIRE_APPROVAL_GRANT`, on in hardened compose) so a direct internal call can't bypass approval — the network boundary is then not the sole defence |
| Anti-hallucination grounding (prompt) | Implemented | `orchestrator/graph.py` (`SYSTEM_PROMPT`) | eval E2 | Prompt guidance; the deterministic not-found/legacy handling is the hard backstop. **Not** a guarantee against hallucination |

## Conversation state & persistence
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| Postgres checkpointer (async SQLite offline) | Implemented | `orchestrator/checkpointer.py` | `test_persistence.py` | — |
| Conversation + pending approval survive orchestrator restart | Implemented | — | `test_persistence.py` + Docker | — |
| Per-thread message history (buffer memory) | Implemented | `graph.ChatState` | — | Full history in the checkpoint; model-facing input bounded by **message count** (`_trim_history`, current turn always preserved, pairs intact). No token-aware trimming / rolling summarization yet |
| Episodic / cross-session agent memory | Not applicable | — | — | The order database is the external record of truth, re-queried each turn; this is a store query, **not** a dedicated agent archival-memory subsystem |

## Reliability & error handling
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| `recursion_limit` + per-turn wall-clock timeout | Implemented | `orchestrator/chat_api.py` | `test_resilience.py` | — |
| Tool/A2A errors returned to model as data | Implemented | `orchestrator/tools.py` | `test_resilience.py` | Model-facing error is an actionable code; raw detail goes only to logs |
| Bounded retry + exponential backoff (transient/5xx only) | Implemented | `common/a2a.py` | `test_resilience.py` | Safe (reads idempotent; mutations nonce-deduped) |
| Hallucinated-tool / bad-arg recovery | Implemented | `langgraph` ToolNode | `test_resilience.py` | — |
| Approval outcome classification | Implemented | `orchestrator/approvals.py`, `orchestrator/graph.py` | `test_hitl.py`, `test_recovery.py` | Three distinct classes: `executed` / `failed` / `uncertain`. The execute node never leaves a dangling tool-call; an `uncertain` outcome is **recoverable** (retry reconciles via the stable key); a confirmed mutation is reported even if a **later LLM call fails**; a genuine pre-execute error still surfaces (not masked) |
| Request-size limit | Implemented | `orchestrator/chat_api.py` (`MAX_MESSAGE_CHARS`) | `test_audit2_regressions.py` | A single-message cap, **not** full HTTP request-size limiting or rate limiting / DoS protection |

## Observability & metrics
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| End-to-end correlation id in structured JSON logs | Implemented | `common/correlation.py` | `test_correlation.py` + Docker | Enables **log correlation**; it is **not** a centralized durable audit system |
| Per-turn summary (tool_calls, tool_errors, timeout) | Implemented | `orchestrator/chat_api.py` | `test_sse.py` | `tool_calls` = number of tool invocations, **not** exact LangGraph step count |
| Per-tool latency | Partially implemented | `orchestrator/tools.py` (`_call_skill`) | `test_sse.py` | Covers **read tools** routed through `_call_skill`. The propose-time lookup and `execute_mutation` call the A2A client directly in `graph.py` and are **not** in this metric |
| LLM token usage + configured cost | Implemented | `orchestrator/graph.py` (`llm_call`) | `test_sse.py` | Real tokens on the Gemini path only (null under fake); cost = tokens × configured per-1M price. Prices are config (`PRICE_*_PER_1M`), default 0 = unconfigured, not a vendor price feed |

## Testing & evaluation
| Capability | Status | Source | Test | Boundary |
|---|---|---|---|---|
| Offline pytest suite (no API key) | Implemented | `tests/` | 218 passing | — |
| Mandatory tenant-isolation + proposal/approve/reject tests | Implemented | `test_tenant_isolation.py`, `test_hitl.py` | — | — |
| Eval harness, per-case pass/fail | Implemented | `eval/harness.py` | 17/17 | Fake mode; per-case, no blended score |
| Genuine-TCP integration (live servers) | Implemented | `tests/live_servers.py` | `test_a2a.py`, `test_sse.py` | — |

## Deployment & scalability limitations
| Capability | Status | Source | Boundary |
|---|---|---|---|
| `docker compose up` → 4 services, healthchecks, non-root, internal network | Implemented | `docker-compose.yml`, `Dockerfile` | Only the orchestrator port is published |
| Statefulness | — | `store_api/`, `orders_agent/server.py` | The Store API (in-memory orders + idempotency ledger) and the Orders Agent (in-memory task store) are **stateful**; they are not horizontally scalable as-is |
| Horizontal scaling / load balancing / sticky sessions | Not implemented | — | Single instance per service; multi-replica orchestrator would need a DB-level approval lock |
| Async handling vs. background execution | — | — | Requests are served **asynchronously** (async I/O); there is **no** asynchronous background task queue/worker |

## Deliberately deferred production capabilities
Not needed to satisfy the assignment; the signals/seams exist where noted.
- Durable approval-attempt record + client idempotency key on `/approve` (closes the `uncertain` gap).
- Persistent store + durable idempotency ledger (closes the in-memory restart window).
- Rolling summarization / history trimming for context overflow.
- Per-merchant rate limiting and stream-level token/cost accounting (S2).
- Output-side PII/NER scanner; TLS termination; secrets manager; DB row/column-level security.
- OpenTofu/ECS deployment sketch (S1); Langfuse/LangSmith tracing (config-level seam).

## Not applicable to this use case
- RAG / vector database — not graded and unnecessary for exact order lookup (not forbidden by the assignment, simply out of scope here).
- Redis — not required for this scope (not explicitly forbidden).
- Semantic/episodic agent memory, recency/importance scoring — the order DB is the record of truth.
