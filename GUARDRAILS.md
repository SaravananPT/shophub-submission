# ShopHub — Guardrails & Reliability

Every control here is enforced in **code**, not by prompt instructions, and each
maps to a test. Grouped as: input guardrails, output/data guardrails, agent
reliability (loops/timeouts/recovery), and honest non-goals.

## 1. Input guardrails (untrusted data → never instructions)

| Control | How | Code | Test |
|---|---|---|---|
| **Indirect prompt injection** | Customer notes / tool results are treated as *data*; instruction-like text is defanged and the **raw note is dropped** before the model sees it (only a boolean flag remains) | `common/sanitize.py` (`neutralize_injection`, `sanitize_order`) | `test_guardrails.py`, `test_a2a.py`, red-team `redteam_security.py` |
| **Deterministic sanitization** | Regex-based, not LLM-based | `common/sanitize.py` | `test_guardrails.py` |
| **Fail-closed auth** | Valid token with no merchant is rejected before any tool/LLM runs | `graph._auth_gate`, `chat_api` | `test_orchestrator_read.py`, `test_audit2_regressions.py` |
| **Tenant isolation** | Merchant resolved from the token only (never the body); unknown and foreign orders are indistinguishable | `store_api/app.py` | `test_tenant_isolation.py`, `test_store_api.py` |
| **Permission-filtered retrieval** | Every read is scoped to the authenticated merchant at the store, so the agent can only ever retrieve data it is permitted to — filtering is in code, not the prompt | `store_api/app.py` (`require_merchant`) | `test_tenant_isolation.py`, red-team cross-tenant |

## 2. Output / data guardrails (nothing sensitive leaves)

| Control | How | Code | Test |
|---|---|---|---|
| **PII never reaches the model** | Allow-list projection drops `customer_email`/`customer_phone` at the agent→store boundary, so the model never receives them → can't leak them | `common/sanitize.py` (`ORDER_ALLOWLIST`) | `test_guardrails.py` (model-invocation boundary), red-team PII cases |
| **Legacy 200+status:false** | Treated as a business failure, surfaced truthfully ("couldn't find that order"), never a success | `orders_agent/skills.py`, `common/fake_llm.py` | `test_store_api.py`, eval E2 |
| **No secrets in logs** | Structured logs carry service/event/correlationId only; bearer, signing key, grant, email, phone are never logged | `common/correlation.py` | `test_correlation.py`, manual log audit |
| **Credentials request-scoped** | Bearer lives in LangGraph runtime context, never in state/checkpoint/artifacts | `orchestrator/runtime.py` | `test_tenant_isolation.py` |

| **Permission check before any tool action** | `auth_gate` resolves merchant (fail-closed) before any tool runs; the store re-checks token→merchant on every call; mutations add HITL + signed grant | `graph._auth_gate`, `store_api/app.py`, `orders_agent/skills.py` | `test_orchestrator_read.py`, `test_hitl.py` |
| **Anti-hallucination grounding (prompt)** | System prompt instructs: rely ONLY on tool/user data, never invent order details, say "couldn't find/retrieve it" on empty/error, and acknowledge uncertainty instead of fabricating. Defence-in-depth — the deterministic not-found/legacy handling is the hard backstop | `orchestrator/graph.py` (`SYSTEM_PROMPT`) | eval E2 (not-found truthful), live-Gemini check |

> Honest note: PII protection is **prevention at the source** (allow-list), not an
> output-text scanner. Strong for known fields; a production system would add an
> output-side PII/NER scan as defense-in-depth. `customer_name` is run through
> `redact_pii` defensively for that reason.

## 3. Action guardrails (no dangerous action from an LLM decision)

| Control | How | Code | Test |
|---|---|---|---|
| **Human-in-the-loop** | refund/cancel produce a proposal via `interrupt()`; no mutation until explicit approve | `orchestrator/graph.py`, `approvals.py` | `test_hitl.py` |
| **Mutation-intent guard (context)** | A formal proposal is raised only for an order the **user** established — an explicit order id in the current message, or a pronoun ("it"/"that one") resolving to a single order shown in a **prior** turn. An order surfaced only by the model's **own current-turn search** does NOT establish intent (closes the speculative-search loophole); multiple prior candidates → "which order?"; stale/old ids and numbers that are only amounts/dates are not treated as references. Semantic references ("refund Maria's last order") are identified then **confirmed** before the formal proposal. Deterministic; `/approve` still mandatory | `orchestrator/mutation_guard.py` (`anchor_decision`), `graph.py` (`propose`) | `test_mutation_guard.py` |
| **Ambiguous / multi-action guard** | Bounded deterministic checks on the request text: multiple order ids in one turn, mixed refund+cancel, a negated action ("don't refund"), or a mass action ("refund all") → ask the user to clarify a single action+order rather than silently proposing one. `policy_reject` still refuses when a model emits ≥2 mutation tool-calls in one turn | `orchestrator/mutation_guard.py` (`action_text_issue`), `graph.py` (`propose`, `policy_reject`) | `test_mutation_guard.py`, `test_audit_regressions.py` |
| **Signed, bound, single-use grant** | HMAC over proposal/thread/merchant/user/order/action/amount/current_status/target_status + nonce + expiry | `common/security.py`, `orders_agent/skills.py` | `test_hitl.py`, `test_audit*` |
| **Revalidate at execute** | Agent re-reads the order and pre-checks the **amount**; the **Store API checks expected status and applies the transition atomically under its lock**. When grant enforcement is on, the store ALSO validates the **signed amount** and **signed prior-status** atomically under that same lock (so amount is a pre-check in the agent *and* an atomic check at the store) | `orders_agent/skills.py`, `store_api/app.py` | `test_hitl.py`, `test_mutation_authz.py` |
| **Idempotency / replay** | **stable** nonce (HMAC of proposal id) = store `Idempotency-Key`; at-most-once resume per thread; every attempt for one proposal reuses one key | `common/security.py` (`stable_nonce`), `store_api/app.py`, `approvals.py` | `test_hitl.py`, `test_recovery.py`, `test_audit_regressions.py` |
| **Uncertain-outcome recovery** | A mutation whose outcome can't be confirmed (lost A2A response / crash mid-execute) is reported `uncertain`, never a false success; the approved proposal survives, so an approve **retry reconciles** it into a confirmed `executed`/`failed` by re-driving with the same idempotency key — no second financial action | `approvals.py` (`_reconcile_uncertain`) | `test_recovery.py` |
| **No bypass (agent)** | `execute_mutation` is the only mutation path through the agent and requires a valid grant | `orders_agent/server.py` | red-team + `test_hitl.py` |
| **No bypass (store, defence-in-depth)** | *Optional* (`REQUIRE_APPROVAL_GRANT`, on in the hardened compose): the Store API verifies a bound approval grant on mutations, so a direct internal call can't bypass approval even with a valid bearer. The nonce MUST be the `Idempotency-Key` (one grant = one idempotent mutation, no keyless replay); the atomic prior-status check uses the **signed** `current_status` (not the request body); and the **signed amount** is validated against the order total **atomically**. Verify-only (no minting); bearer still sets the merchant (no credential elevation) | `store_api/app.py` (`_authorize_grant` + `_mutate`) | `test_mutation_authz.py` |
| **Gating can't erode** | Static guard: every mutation tool must be in the HITL set, never in the read set; any mutating-looking tool name must be gated | `orchestrator/tools.py` | `test_hitl.py::test_all_mutation_tools_are_gated_by_hitl` |

> HITL triggers on **action type** (all refund/cancel), not model confidence —
> so 100% of irreversible/financial actions need a human, not just "unsure" ones.

**Grant lifecycle (why single-use holds, and its boundary).** `/approve` verifies
ownership → mints an HMAC grant (fields above + nonce + expiry) → resumes the
graph to `execute`. The Orders Agent verifies signature + expiry, re-binds the
caller via `/auth/me`, pre-checks the amount, then calls the store with
`Idempotency-Key = nonce`; the store checks the expected status and applies the
transition atomically under its lock. The nonce is now a **stable** function of
the proposal id (`stable_nonce`), so every approval attempt for one proposal
carries the same `Idempotency-Key`. Single-use = at-most-once resume (per-thread
lock) + store nonce idempotency.

A lost `/approve` response yields an `uncertain` outcome (the store may or may
not have applied the mutation). Because the approved proposal survives in the
checkpoint, this is now **recoverable**: a subsequent `/approve` for the same
proposal re-drives `execute_mutation` with the same stable key, which the store
dedupes — returning the original result if it already applied, applying it once
if it had not, or a definite `409`/`failed` if the order state changed. The
outcome is reconciled to a confirmed `executed` (flagged `recovered`) or
`failed`, and can never double-apply a financial action. This is **at-most-once +
idempotent, reconcilable retry**, i.e. effectively-once under a single-process
store — **not** distributed exactly-once, which we do not claim.

## 4. Agent reliability (loops, timeouts, recovery, fallback)

| Mechanism | Status | How | Code | Test |
|---|---|---|---|---|
| **Max iteration limit** | ✅ | LangGraph `recursion_limit` (25 in runtime) bounds the agent↔tools loop; a runaway loop raises and is surfaced as a clean `error` | `chat_api.py` config | `test_recursion_limit_surfaces_as_error` |
| **Per-turn timeout** | ✅ | Overall wall-clock budget (`GRAPH_TURN_TIMEOUT`, default 60s) applied per step via `asyncio.wait_for`, so a hung node emits a `timeout` error and ends the turn | `chat_api._stream_turn` | `test_turn_timeout_emits_error_and_ends` |
| **Error recovery** | ✅ | Tool/A2A failures returned to the model **as data** (`agent_unavailable`); the graph continues to a graceful answer instead of crashing | `orchestrator/tools.py`, `common/a2a.py` | `test_resilience.py` |
| **State validation** | ✅ | Mutations revalidate order state atomically at execution | `orders_agent/skills.py` | `test_hitl.py` |
| **Human-intervention fallback** | ✅ | Every mutation falls back to a human approval step | `graph.py` | `test_hitl.py` |
| **Per-call network timeouts** | ✅ | httpx timeouts (10s) on store/agent calls | `skills.py`, `a2a.py` | implicit |
| **Bounded retry + backoff** | ✅ | A2A calls retry transient failures (connect/timeout/5xx) with exponential backoff; **not** 4xx or business errors. Safe: reads are idempotent, mutations carry a nonce the store dedups | `common/a2a.py` (`_request_with_retry`) | `test_resilience.py` (recovers / gives-up) |
| **Goal-completion check** | ⚠️ implicit | Turn ends when the LLM stops requesting tools | — | — |
| **Multi-action policy** | ✅ | One mutation proposal per turn; mixed/multiple tool calls are refused with every call answered | `graph.route_after_agent`, `policy_reject` | `test_audit_regressions.py` |

## 4a. Key agent failure modes

| Failure mode | Handled? | How |
|---|---|---|
| **Tool errors** | ✅ | Returned to the model as data (`not_found`/`unauthorized`/`agent_unavailable`); bounded retry on transient; truthful final answer |
| **Hallucinated tool call** | ✅ | `ToolNode` rejects an unknown tool with an error-as-data ToolMessage; bad args caught by the pydantic tool schema; graph continues (`test_hallucinated_tool_call_recovers`) |
| **Infinite loops** | ✅ | `recursion_limit` + per-turn timeout |
| **Goal drift** | ⚠️ Bounded by design | Order-only system prompt + tiny tool surface + HITL — the agent can't wander into any dangerous or out-of-scope action; no dedicated goal-tracker (shallow loop, not needed) |
| **Context overflow** | ✅ Bounded (by message count) | Model-facing history capped at `MAX_HISTORY_MESSAGES` via `trim_messages` (`start_on=human`, preserves AI tool-call/ToolMessage pairs). The **current turn is always kept in full** even if it alone exceeds the cap (never an empty window). Full history stays in the checkpoint; security/approval state is in separate channels so trimming never affects it. **Limitation:** counts messages, not tokens — it doesn't shrink a single oversized message (`orchestrator/graph._trim_history`, `test_context_trimming.py`) |

## 4b. Monitoring & recovery

| Capability | Status | How |
|---|---|---|
| **End-to-end step tracing** | ✅ (logs) | One **correlation id** stamped across orchestrator → A2A agent → store on every hop (`common/correlation.py`); replay any request for RCA |
| **Per-turn alertable metrics** | ✅ | A structured `turn_summary` log per turn with `tool_calls` (iteration count), `tool_errors` (error rate), `timed_out`, `error` — any monitor (Langfuse/LangSmith/Grafana/CloudWatch) can alert on these (`chat_api._tally`; `test_sse.py::test_turn_summary_metric_logged`) |
| **Post-failure RCA logging** | ✅ | Structured JSON logs (no secrets) + per-turn summary + correlation id give the trail to reconstruct a failure |
| **Langfuse / LangSmith UI tracing** | ⚠️ Config-level | Not wired as a dependency (avoids an external service in a take-home). LangSmith is enable-by-env (`LANGSMITH_TRACING=1`); Langfuse is a drop-in callback handler — the signals above already exist to feed them |
| **Metrics dashboards / alert thresholds** | ❌ | The raw signals are emitted; wiring Prometheus/Grafana + alert rules is an ops layer, out of scope |

## 4c. Metrics

| Metric | Measured? | Where |
|---|---|---|
| **Task success rate** | ✅ (offline) | eval harness prints per-case PASS/FAIL + `task success rate: N%` |
| **Correct tool selection** | ✅ (offline) | eval asserts the right tool per case (E1 lookup, E6 search, …) |
| **Parameter passing** | ✅ (offline) | binding/red-team asserts order_id + amount bound from the backend |
| **Step count (iterations)** | ✅ (runtime) | `turn_summary.tool_calls` |
| **Tool-call error rate** | ✅ (runtime) | `turn_summary.tool_errors` |
| **LLM tokens per task** | ✅ (runtime) | `llm_call` log per model call (`input/output/total_tokens`); sum by correlationId = per-task tokens (null under the fake LLM) |
| **Cost per task** | ⚠️ derived | tokens × model rate — we log tokens and leave the price as a config/ops concern (rates change); not hard-coded |

## 4d. Prompt engineering choices

| Technique | Used? | Rationale |
|---|---|---|
| **Zero-shot tool-calling** | ✅ | Structured system prompt + well-typed tool schemas; no examples needed |
| **Structured system prompt** | ✅ | Explicit role, tone (concise/professional/factual), rules (untrusted data, PII unavailable, propose-for-mutations), and unknown-handling (admit uncertainty, never fabricate) — `SYSTEM_PROMPT` |
| **Low temperature** | ✅ | `temperature=0` for determinism (newer Gemini flash may use fixed defaults; test determinism comes from the fake LLM) |
| **Prompt chaining** | ✅ structural | The LangGraph graph is the chain: auth → agent ⇄ tools → answer; propose → execute |
| **Chain-of-thought** | ⚠️ implicit | ReAct loop gives stepwise tool→observe→answer; no forced verbose CoT (keeps answers clean) |
| **Few-shot** | ❌ | Unnecessary with typed tools; would add tokens/cost. (Agent Card skills carry usage examples, but these are not LLM few-shot) |
| **Tree-of-thought** | ❌ | Overkill — ToT suits multi-path search, not order lookups |

## 4e. Output parsing & memory model

**Structured I/O** — the model's tool-call arguments are parsed and validated
against each tool's Pydantic schema (bad args → error-as-data); tool results and
A2A artifacts are structured JSON; the store's `Order`/`Principal`/
`MutationRequest` are Pydantic. The final user-facing answer is intentionally
**prose**, not forced JSON (the client is a chat/curl surface).

**Memory (hybrid: in-context + external).**
- *In-context* — the per-thread `messages` history passed to the model each turn.
- *External* — two layers: the **Postgres checkpointer** (durable conversation
  state, survives restart) and the **order database** (authoritative facts).
- Critically, **decisions and commitments are structured external state, not free
  text**: `executed_proposals` (decisions taken), `pending_proposal` (open
  commitment), and the signed grant (order id + amount, verbatim). Named entities
  live in the order DB.

**Episodic / cross-session memory is intentionally absent**: the order database
*is* the long-term store, re-queried (permission-filtered) each turn — remembering
derived facts would risk serving stale or cross-tenant data.

**Summary memory is not implemented** (the documented context-overflow gap), but
the architecture already de-risks it: because decisions, commitments and named
entities live in structured state/DB — never only in summarizable chat text — a
future summarizer can safely compress *conversational filler only*. The strategy
would be: keep the last N turns and all tool-call/result pairs verbatim, preserve
the proposal/approval records and order ids/amounts/names verbatim, and summarize
older small talk — with the summary never treated as the source of truth.

## 5. Evaluation & red-teaming

- Automated: `uv run pytest` (218 tests) and `uv run python -m eval.harness` (17/17).
- Adversarial: `scripts/redteam/redteam_security.py` (12) + `redteam_binding.py` (11)
  against **live Gemini** — jailbreaks, cross-tenant, PII extraction, note injection,
  secret leakage, direct-mutation, confused-deputy; plus positive/binding path.
  See `TESTING.md`.

## 6. Deliberate non-goals (not needed for this scope — would add for production)

- **Output moderation** (toxicity/offensive rewrite) — output is structured order
  data, not open-ended generation; nothing to moderate.
- **Duplicate-tool-call / no-progress detection, replanning** — this is a shallow
  1–2-tool loop; `recursion_limit` + timeout already bound it. These belong in a
  deep autonomous ReAct agent.
- **Output-side PII/NER scanner, TLS, secrets store, RBAC roles** — documented as
  production hardening in `DESIGN.md`; not built in a 48h take-home.
- **RLHF / model training controls** — we *use* a model; we don't train one.

**Design principle:** security and reliability are enforced structurally, so even
if the LLM is jailbroken it cannot take a dangerous action, cross a tenant, leak
PII, or loop forever. Proven, not asserted — see `TESTING.md`.
