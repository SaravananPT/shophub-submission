# ShopHub — Engineering Improvements & Defect Corrections

A reviewer-facing record of the correctness, security, reliability and
evidence improvements made after the initial implementation, with the confirmed
defects they fixed, the alternatives considered, and the limitations that remain.
Each change is backed by tests; offline suite **218 passed**, evaluation
**17/17**, and a clean-clone Docker deployment is verified. No distributed
exactly-once execution is claimed. Developed with the assistance of Claude Code
(Anthropic); see `README.md` / `DESIGN.md`.

## Summary of what changed

| Area | Improvement |
|---|---|
| A2A protocol robustness | Comprehensive client-side response validation and server-side request validation — every malformed case yields a controlled error, never an uncaught exception |
| Approval & mutation recovery | A mutation whose outcome can't be confirmed is reported `uncertain` (never a false success) and is **recoverable**: a retry reconciles it to a confirmed `executed`/`failed` via a stable idempotency key, with no second financial action |
| Valid graph state | The execute step never leaves a dangling tool-call; the message history stays valid and ordinary chat is blocked while a mutation is unresolved |
| Defence-in-depth store auth | Optional Store-API grant verification (nonce-as-idempotency-key, signed prior-status and signed amount validated atomically) so a direct internal call can't bypass approval |
| Context management | Model-facing history bounded by message count, always preserving the current turn and complete tool-call/ToolMessage pairs |
| Business correctness & evaluation | Backend-verified tests for the assignment's questions; the evaluation harness covers retrieval, tool-parameter correctness, invalid transitions, tenant isolation, PII, malformed-A2A and mutation retry safety |
| Performance & operations | A reproducible, modest latency/throughput probe with p50/p95 per stage and a clearly-labelled configured-price cost example |
| Persistence | Self-healing Postgres connectivity: a database restart no longer bricks the orchestrator |

---

## Confirmed defects fixed (reproduced before correcting)

### D1 — Unrecoverable "uncertain" mutation outcome
**Defect.** When the Store API mutation succeeded but the response was lost on
the A2A leg (or the orchestrator crashed mid-execute), the approval returned
`uncertain` and the proposal became unrecoverable — a retry failed with
`409 "no matching pending proposal"`, so an operator had no API path to discover
the mutation had actually applied.
**Root cause.** The grant used a fresh random idempotency nonce per attempt (so a
retry couldn't dedupe at the store), and approval only inspected the live
interrupt, ignoring the durable pending-proposal state that survives the failure.
**Fix.** A **stable** idempotency nonce derived from the proposal id (every
attempt reuses one Store `Idempotency-Key`), plus a recovery path that reconciles
a surviving uncertain proposal by re-driving the mutation with that stable key —
the store dedupes, returning the original result if it already applied, applying
it exactly once if it had not, or a definite `409` if the order state changed.
**Alternatives considered.** A durable per-attempt ledger table (more faithful,
but needs schema/migration — disproportionate for an in-memory mock). The chosen
approach is smaller and equally correct for a single-process store.

### D2 — Invalid graph state after an uncertain execution
**Defect.** On a lost response the execute step raised, leaving the conversation
with a mutation tool-call that had **no matching tool result** and no final
answer. A permissive test model tolerated it, but a real model's API rejects an
unanswered tool-call, and the history could not be safely continued.
**Fix.** The execute step never raises on a transport failure: it records the
outcome as data, **always answers the tool-call**, emits a truthful
"couldn't confirm" message, and keeps the proposal only while unconfirmed.
Ordinary chat is now blocked whenever a mutation is unresolved (awaiting approval
*or* uncertain).

### D3 — A confirmed mutation hidden by a later model failure
**Defect.** The mutation succeeded and was recorded, but if the subsequent
final-answer model call failed, the error propagated and the confirmed success
was lost to the caller.
**Fix.** After executing, the approval reads the **durable** execution record and
reports it even when a later step fails; a genuine pre-execution error still
surfaces (it is not masked), and an unconfirmed outcome is reported as uncertain.

### D4 — Store mutation endpoints relied solely on the network boundary
**Defect.** The Store API refund/cancel endpoints were protected only by bearer
auth and state validation; the approval grant was verified only at the agent, so
a direct internal call with a valid bearer could bypass the approved workflow.
**Fix.** An optional, config-gated grant-verification layer at the store
(`REQUIRE_APPROVAL_GRANT`, off by default to preserve the plain mock contract, on
in the hardened compose). When on, the store requires a valid grant bound to the
independently-resolved merchant, order and action; requires the single-use nonce
to be the `Idempotency-Key`; and validates the signed prior-status and signed
amount atomically under its lock. The bearer still determines the merchant (no
credential elevation); the store only verifies (never mints).
**Trade-off.** This makes the store a third holder of the shared signing key — a
bounded extension within one internal trust domain. An asymmetric verify-only key
is a cleaner alternative, noted but out of scope for the mock.

### D5 — History trimming could drop the current turn
**Defect.** When a single in-progress turn exceeded the history cap, trimming
returned an empty window, discarding the live turn (including the user's
question).
**Fix.** Trimming always preserves the current turn in full (from the last human
message onward) with complete tool-call/ToolMessage pairs, and still starts on a
human message. It is **message-count** based (not token based); it does not shrink
a single oversized message — documented as a limitation.

### D6 — Postgres restart bricked the orchestrator
**Defect.** After a database restart the orchestrator returned
`500 "the connection is closed"` on every subsequent request until it too
restarted; the checkpoint data itself was never lost.
**Fix.** A health-checked connection pool backs the checkpointer, so a stale
connection is recycled on checkout and a database restart self-heals.

### D7 — Documentation accuracy
Corrected the delayed-order filter explanation: order age (`now − placed_at`) is
an **upper bound** on time-since-payment (it can **overestimate** the delay),
because an order is placed before it is paid — not the "conservative lower bound"
previously stated. Also verified the latest-customer-order **final answer** (not
only the sorted tool results) and separated history **retention** from genuine
contextual **understanding** (a real-model capability, not demonstrated by the
deterministic test model).

---

## Remaining limitations (honestly retained)

- **Not** distributed exactly-once — single-process at-most-once plus idempotent,
  reconcilable retry; a multi-replica deployment would need a database-level
  approval lock.
- The in-memory store loses its idempotency ledger on its own restart.
- A2A is a spec-aligned subset (`message/send` + authenticated `tasks/get`); no
  streaming, cancellation, push or signed cards; full-spec compliance is not
  claimed.
- History trimming is message-count based; no token-aware bound or summarization.
- PII redaction is regex-based (emails/phones), not universal; names are retained
  for legitimate queries.
- One real provider (Gemini) plus a deterministic fake; genuine contextual /
  pronoun understanding is a real-model capability the fake does not demonstrate.


## Subsequent correctness and mutation-intent improvements

- **Payment-based delayed-shipment filtering.** `paid_at` is nullable; a PAID order counts as delayed only when its actual payment time is older than the requested threshold. Unknown payment times are excluded rather than inferred from `placed_at`.
- **Deterministic mutation-intent guards.** A formal proposal requires a user-established order: an explicit current-turn reference or an unambiguous prior-turn reference. A model's own current-turn speculative search cannot establish that reference. Multiple, mixed, negated or bulk mutation requests are clarified rather than silently reduced to one action. Explicit human approval remains mandatory. These checks are bounded rules, not full natural-language intent validation.
- **Regression evidence.** The current offline suite reports 218 passing tests and 17/17 evaluation cases. See `TESTING.md`, `DESIGN.md`, `GUARDRAILS.md` and `API_TESTING.md` for reproducible commands, limitations and verification coverage.
