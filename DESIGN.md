# ShopHub — Design

Multi-tenant order-support assistant: a LangGraph orchestrator answers questions
and proposes refunds/cancellations behind human approval, talking to an
independent order agent over a genuine A2A (JSON-RPC) boundary, which calls a
mock store that owns authorization and tenancy.

*(One-to-three-page overview per R11. Depth lives in `GUARDRAILS.md`,
`CAPABILITIES.md` and `TESTING.md`.)*

## Architecture

### System architecture

```mermaid
flowchart TB
    U["Merchant staff<br/>ACME / GLOBEX"]
    subgraph O["Orchestrator · FastAPI · :8002"]
        C["Chat API<br/>Auth, thread ownership, input PII redaction<br/>Request-scoped bearer + correlation ID"]
        G["LangGraph<br/>Gemini / Fake LLM<br/>Read tools, mutation guard, HITL"]
        A["A2A client<br/>Agent Card discovery/cache<br/>Same-origin check, bounded retry"]
        C --> G
        G --> A
    end
    P[("PostgreSQL<br/>Checkpoints, pending proposals<br/>Executed outcomes")]
    subgraph D["Orders Agent · :8001 · LLM-free"]
        S["Agent Card + JSON-RPC<br/>lookup / search / history / execute"]
        V["Grant verification<br/>Result allowlist, PII redaction<br/>Customer note removed"]
        S --- V
    end
    subgraph B["Store API · FastAPI · :8000"]
        T["Bearer validation + tenant isolation<br/>State-transition and grant validation"]
        M[("In-memory orders + idempotency ledger")]
        T --- M
    end
    U -->|"POST /chat · bearer<br/>approve / reject"| C
    C -->|"SSE events / decision response"| U
    G <-->|"Save / resume by thread ID"| P
    A <-->|"Card GET · JSON-RPC message/send<br/>Unchanged bearer on RPC"| S
    S <-->|"REST · unchanged bearer<br/>Grant + nonce for mutations"| T
    C -.->|"GET /auth/me"| T
    G -.->|"Auth gate revalidation"| T
```

All four services run via Docker Compose; only the chat API is published on
localhost. The bearer is not checkpointed. Correlation IDs travel across all
three application services; PostgreSQL holds graph state, not order data or logs.

### LangGraph control flow

```mermaid
flowchart TD
    ST([START]) --> AU[auth_gate]
    AU -->|"Denied"| AR[auth_reject] --> EN([END])
    AU -->|"Authorized"| AG["agent · LLM"]
    AG -->|"No tool calls"| EN
    AG -->|"Read-only calls"| RT["tools · ToolNode"] --> AG
    AG -->|"Mixed or multiple mutation calls"| PR[policy_reject] --> AG
    AG -->|"Exactly one mutation call"| PG["propose · validate order and intent"]
    PG -->|"Invalid / clarify"| AG
    PG -->|"Valid proposal"| HI["interrupt · checkpoint<br/>Wait for explicit decision"]
    HI -->|"Reject"| AG
    HI -->|"Approve · signed grant"| EX["execute · A2A mutation"]
    EX -->|"ToolMessage with outcome"| AG
```

The approval endpoint authorizes the decision, mints the HMAC grant on approval,
and resumes the interrupted graph. The propose node performs deterministic
validation (including context grounding) before raising an approval interrupt.
Tool results and rejected/clarified proposals return to the agent; no read-tool
call is mandatory after execution.

## Flow of one turn

1. `POST /chat {message}` with `Authorization: Bearer T`. The chat API resolves
   the caller's merchant (`/auth/me`), binds the thread to it, puts `T` in the
   **runtime context** (not state), and **redacts PII from the user message**
   before it enters the model or checkpoint (order ids/dates/amounts preserved).
2. `auth_gate` fails closed if there is no merchant.
3. The `agent` (LLM) emits a tool call. Read tools call the Orders Agent over A2A
   with `T` forwarded unchanged; the agent calls the store and **sanitizes the
   result** (allow-list — drops email/phone and the raw note, keeping a boolean
   injection flag). SSE streams `tool_started`/`tool_finished`/`message`/`done`.

A refund/cancel instead routes `agent → propose`, which builds a bound proposal
and calls `interrupt()` (streamed as `approval_required`) — **no mutation**.
`POST /approve` mints an HMAC grant and resumes to `execute`; `POST /reject`
resumes with no change.

## A2A communication

Hand-rolled, a **spec-aligned subset** of A2A (the brief permits hand-rolling;
full-spec compliance not claimed). The agent serves an Agent Card at
`/.well-known/agent-card.json`; the orchestrator **discovers** the agent from the
card and calls its advertised `url` via JSON-RPC `message/send` (skill + args in
a data part, `contextId` = thread), getting back a `Task` artifact. It never
imports the agent — separate processes/containers. Implemented: `message/send` +
authenticated `tasks/get` (protocol `0.3.0`); not: streaming/cancel/push/signed
cards. Malformed input → controlled JSON-RPC errors; a card advertising a
foreign origin is refused before the bearer is forwarded. Full operation list,
error codes and official-SDK interop evidence: `GUARDRAILS.md` + `CAPABILITIES.md`.

*Why not `a2a-sdk`?* The 1.4.x SDK is entirely protobuf-backed with a V2 handler
stack; the envelope we need (card + JSON-RPC + Task) is small and well-specified,
so hand-rolling is simpler, explainable, and still genuine networked A2A.

## Tenant isolation & credential propagation

One token, forwarded **unchanged** chat → orchestrator → agent → store. It lives
only in the runtime context + a per-call `Authorization` header — never in state,
checkpoints, artifacts, or logs, and never a global header (tests assert this).
Tenancy is enforced **in the store** by a token→merchant map, not by the LLM;
unknown and foreign orders are indistinguishable. Threads are owned by their
creating merchant (cross-merchant → `403`); a valid token with no merchant is
rejected before any tool runs.

## Human approval & persistence

Mutations are reachable only via `propose → interrupt → execute`; the LLM has
only `propose_*` tools and cannot mint a grant or execute. Approval is authorized
at the **merchant** boundary and mints an **HMAC-signed grant** binding
proposal/thread/merchant/user/order/action/amount/currency/current_status/
target_status + nonce + expiry. The Orders Agent is the only mutation path: it
verifies signature + expiry, re-binds the caller, and re-reads the order to
**check the amount** before issuing the mutation; the **Store API then checks the
expected status and applies the transition atomically under its lock** (keyed by
`Idempotency-Key = nonce`, now a **stable** function of the proposal id). When
store grant-enforcement is on, the store additionally re-validates the **signed
amount** and **signed prior-status** atomically under that lock. (So the amount
is a pre-check in the agent AND an atomic check at the hardened store; the
status check + apply are the atomic step in the store.) Single-use =
at-most-once resume (per-thread lock) + store
idempotency — **not** distributed exactly-once. A lost `/approve` response returns
an **`uncertain`** outcome (we never claim a false success); because the approved
proposal survives in the checkpoint it is **recoverable** — a retry reconciles it
into a confirmed `executed`/`failed` via the same idempotency key, never
double-applying. Optionally (hardened compose) the **store itself** verifies the
grant, so a direct internal call can't bypass approval. Grant fields + lifecycle:
`GUARDRAILS.md`.

**Business rules.** Transitions: `cancel` only from PLACED/PAID, `refund` only
from PAID/SHIPPED/DELIVERED; terminal states reject both (HTTP 409). Delayed-order
filtering ("PAID, not shipped for N days") is measured from the order's **payment
time** (`paid_at`, a nullable column on the order): an order counts as delayed
only if it is PAID *and* `now − paid_at > N days`. So an order placed long ago
but paid recently is **not** flagged, and an order whose `paid_at` is unknown is
**excluded** (we never invent a payment date).

**Mutation-intent guard.** Before a formal proposal is raised, the `propose` node
applies deterministic checks (`orchestrator/mutation_guard.py`): a refund/cancel
is proposed only for an order the **user** established — an explicit id this turn,
or a pronoun resolving to a single order shown in a **prior** turn. An order the
model surfaced only via its **own current-turn search** does not establish intent
(so a speculative "cancel that one" asks the user to confirm rather than acting on
a guess). Multiple candidates, mixed refund+cancel, negated ("don't refund") or
mass ("refund all") requests are sent back for clarification instead of silently
proposing one. This is bounded pattern-matching, **not** full NL intent
validation (e.g. typo'd order words fall back to a confirm step); human `/approve`
remains mandatory in every case.

Persistence is a LangGraph **Postgres checkpointer** (async SQLite offline). A
pending interrupt is part of the checkpoint, so after an orchestrator restart the
conversation **and** the pending proposal survive and can be approved/rejected
(proven by tests + Docker). Credentials are re-supplied via runtime context on
resume, never restored from the checkpoint.

## Key decisions & trade-offs

- **LLM-free Orders Agent** — deterministic, cheap, offline-testable; still a real
  networked A2A agent. PII/injection controls at the data boundary, so "PII never
  reaches a model" holds regardless.
- **Grant in transient checkpoint state vs. a separate table** — it's a bound,
  single-use, short-lived authorization artifact, not a credential; avoids a
  second schema. Trade-off: at-most-once is per-process, not a distributed txn.
- **`message/send` (not streaming) A2A leg** — tool ops are quick; the
  orchestrator synthesizes the SSE tool events itself.
- **Fake LLM emits real tool calls** — drives the same graph/A2A/tools as the
  real model, so tests exercise the real system, not a stub.

## Cost & latency (per turn)

- **Measured (fake-LLM, Docker over HTTP, n=30, M1/Colima):** a read turn
  (2 model steps, 1 A2A call, 2 store calls) is **p50 15.9 ms, p95 17.6 ms**
  (~6 ms in-process). Fake mode is **$0**.
- **Estimated (real Gemini 3.5-flash-lite):** model-dominated, ~**1–3 s** end to
  end. Token/cost is instrumented per call (`llm_call` log; cost = tokens ×
  configured per-1M price). Not load-tested (avoiding paid quota).

## What was cut / limitations

- Hand-rolled spec-aligned-subset A2A; non-streaming leg; no push.
- In-memory store resets on its **own** restart (idempotency ledger included);
  residual mid-flight double-mutation window — no exactly-once claim.
- Single-orchestrator at-most-once approval; multi-replica needs a DB lock.
- `/approve` lost-response → `uncertain`, but now **recoverable**: a retry
  reconciles it to a confirmed outcome via a stable idempotency key (P2). The
  residual non-goal is distributed exactly-once.
- PII redaction is regex (emails/phones), not universal; names kept for queries.
- One real provider (Gemini) + fake, per the brief; no RAG/vector/UI.

## With another week

- Durable approval-attempt table + client idempotency key → close the `/approve`
  uncertainty; persistent store → close the mid-flight window.
- Token-aware trimming / summarization: today's cap is MESSAGE-COUNT based (via
  `trim_messages`, preserving tool-call pairs and the full current turn); a
  token-budget counter would also bound individual oversized messages.
- Stream the A2A leg; S1 (ECS/ALB/secrets) and full S2 (per-merchant rate limit
  + stream-level token/cost accounting).

## AI assistance disclosure

Developed with **Claude Code (Anthropic)** assisting design, implementation and
tests. All code was reviewed and is understood by the author; every file is
intended to be explainable line-by-line in the review.
