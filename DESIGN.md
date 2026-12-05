# ShopHub — Design

Multi-tenant order-support assistant: a LangGraph orchestrator that answers
questions and proposes refunds/cancellations behind human approval, talking to
an independent order agent over a genuine A2A (JSON-RPC) boundary, which in turn
calls a mock store that owns authorization and tenancy.

## Architecture

```
                         Bearer T (request-scoped, runtime context)
  merchant staff ──────────────────────────────────────────────┐
        │ POST /chat (SSE)                                       │
        ▼                                                        ▼
  ┌──────────────────────────── Orchestrator :8002 ───────────────────────────┐
  │  Chat API ── LangGraph:  auth_gate → agent ⇄ tools                         │
  │                                   └→ propose → [interrupt] → execute        │
  │  A2A client (discovers card, JSON-RPC message/send)                         │
  │  Postgres: checkpoints (+ pending interrupts, executed proposals)           │
  └───────┬───────────────────────────────────────┬────────────────────────────┘
          │ GET /auth/me (Bearer T)                │ A2A POST / (Bearer T)
          ▼                                        ▼
  ┌─ Store API :8000 ─────────────┐        ┌─ Orders Agent :8001 (LLM-free) ─────┐
  │ /auth/me /orders /lookup       │◀───────│ skills: lookup/search/history/      │
  │ /refund /cancel (idempotent)   │ Bearer │ execute_mutation (grant-gated)      │
  │ token→merchant; tenancy here   │   T    │ sanitizes output (PII + injection)  │
  └────────────────────────────────┘        └─────────────────────────────────────┘
```

## One turn (read)

1. `POST /chat {message}` with `Authorization: Bearer T`. The chat API resolves
   the caller's merchant (`/auth/me`), binds the thread to that merchant, puts
   `T` in the **runtime context** (not state), and **redacts PII from the user
   message** (`redact_user_text`) before it enters the model or checkpointed
   history — order ids/dates/amounts are preserved.
2. `auth_gate` fails closed if there is no merchant.
3. `agent` (LLM) emits a tool call. Read tools call the Orders Agent over A2A
   with `T` forwarded unchanged; the agent calls the store, sanitizes the result
   (allowlist only — drops email/phone AND the raw customer note, keeping just a
   boolean injection-detected flag), and returns a typed artifact.
4. `agent` produces the final answer. SSE streams `tool_started`,
   `tool_finished`, `message`, `done`.

A refund/cancel instead routes `agent → propose`, which builds a bound proposal
and calls `interrupt()` (streamed as `approval_required`) — **no mutation**.
`POST /approve` mints an HMAC grant and resumes to `execute`; `POST /reject`
resumes with no change.

## A2A communication

Hand-rolled, implementing a **spec-aligned subset** of A2A (the task permits
this; full-spec compliance is not claimed — see the compliance section below
and `tests/test_a2a_sdk_interop.py`). The agent serves an
Agent Card at `/.well-known/agent-card.json` listing its skills and advertised
`url`. The orchestrator **discovers** the agent from the card and calls the
advertised URL via JSON-RPC `message/send`, passing the skill + args in a data
part and a `contextId` = conversation thread. The agent replies with a `Task`
whose artifact carries the structured result. The orchestrator never imports the
agent's code; they are separate processes/containers.

*Why not the `a2a-sdk`?* The installed official SDK (1.4.x) is entirely
protobuf-backed (`a2a_pb2`) with a V2 handler stack; wiring it genuinely means
hand-constructing protobuf messages through a lazy, bridged API — heavy and hard
to explain line-by-line. The envelope we need (card + JSON-RPC + Task/Artifact)
is small and well-specified, so hand-rolling it is simpler, fully explainable,
and still genuine networked A2A.

## A2A: implemented protocol version, operations & limitations

- **Protocol version advertised:** `0.3.0` (in the Agent Card `protocolVersion`).
- **Transport:** JSON-RPC 2.0 over HTTP; card at `/.well-known/agent-card.json`.
- **Methods implemented:** `message/send` (synchronous; returns a completed
  `Task` with a typed data artifact) and `tasks/get` (authenticated — the task
  store records only the caller's **ownership** (merchant/user), never the raw
  bearer, and `tasks/get` re-resolves the current caller via `/auth/me` and
  compares it to the recorded owner before returning the task).
- **Not implemented (documented, not claimed):** `message/stream`,
  `tasks/cancel`, `tasks/resubscribe`, push-notification config methods, and
  signed Agent Cards (JWS). Capabilities advertise `streaming:false`,
  `pushNotifications:false`.
- **Validation:** envelopes are checked (jsonrpc version, method type, params
  object), request ids are echoed, malformed input returns controlled JSON-RPC
  errors (`-32700/-32600/-32601/-32602`), and no uncaught exception escapes
  (last-resort `-32603`). Auth uses our extension code `-32000`; `-32001` is the
  A2A `TaskNotFoundError`.
- **Credential safety:** the client validates the card's advertised `url` is on
  the **same origin** as the configured trusted agent before forwarding the
  bearer — a card cannot redirect credentials to an arbitrary host.
- **Interoperability evidence:** protocol/structure is validated by tests
  (`test_audit_regressions.py`: envelope errors, ids, `tasks/get`, trust-check),
  not by a claim. In addition, `tests/test_a2a_sdk_interop.py` validates our
  Agent Card, Message and Task against the **official `a2a-sdk`** type
  definitions (dev-only dependency). **Documented divergence:** the SDK 1.4.x
  ships the gRPC/protobuf schema (`lf.a2a.v1`), a different representation from
  the JSON-RPC card we serve — the shared CORE fields (name, version, skills,
  capabilities, input/output modes) validate, while JSON-surface-only fields
  (`protocolVersion`/`url`/`preferredTransport`) are absent from the proto
  schema (a test pins this exact divergence). This is a hand-rolled, spec-aligned
  subset — **we do not claim full A2A specification compliance.**

## Approval identity policy

An approval is authorized at the **merchant** boundary: any authenticated staff
token of the owning merchant may approve/reject that merchant's proposals. The
grant binds and records the proposing `user_id`, and binds thread/context,
order id, action, amount, currency, prior status (`current_status`), the
explicit `target_status` (validated against the action — refund→REFUNDED,
cancel→CANCELLED, both at proposal time and re-checked at the execute boundary),
a unique nonce and an expiry; all are HMAC-signed. The Store API re-checks prior
status atomically and dedups on the nonce. Single-use is enforced per-process
(at-most-once resume) plus store idempotency — **not** a distributed
exactly-once guarantee (§ Limitations).

While a proposal is pending, ordinary chat turns on that conversation are
refused (under the same per-thread lock as approve/reject): the caller must
approve or reject the proposal before sending another message. This prevents a
new turn from racing or burying a pending approval.

## Tenant isolation & credential propagation

- **One token, forwarded unchanged**, chat → orchestrator → A2A agent → store.
  It lives only in the LangGraph **runtime context** and a per-call
  `Authorization` header — never in graph state, checkpoints, artifacts, or logs,
  and never a global mutable header. Tests assert byte-for-byte forwarding and
  absence from the checkpoint and logs.
- **Tenancy is enforced in the store**, by a token→merchant map — never by LLM
  instructions. Unknown and foreign orders are indistinguishable in every
  response, so an id cannot be probed across merchants.
- **Threads are owned**: a conversation is bound to its creating merchant; a
  different merchant gets `403`. Fail closed: a valid token with no merchant is
  rejected before any tool runs.

## Human approval & persistence

Mutations are reachable only via `propose → interrupt → execute`; the LLM has
only `propose_*` tools and cannot mint a grant or execute. Approval mints an
**HMAC-signed grant** bound to proposal/thread/merchant/user/order/action/amount
with a unique nonce and expiry. The Orders Agent is the **only** mutation path:
it verifies signature + expiry, re-binds the caller merchant, **revalidates order
state and amount at execution**, and calls the store with `Idempotency-Key =
nonce`. Direct, un-approved calls to `execute_mutation` are refused. See
`GUARDRAILS.md` for the full lifecycle and an explicit refusal to
claim exactly-once.

**Lost-response recovery — what is and isn't proven.** The store dedups on the
grant nonce (`Idempotency-Key`), so *re-submitting the same grant* returns the
original result without re-applying the mutation. Our test
(`test_lost_response_recovery_stable_nonce`) demonstrates exactly this:
**same-grant idempotent replay at the agent→store boundary**. It does **not**
simulate a real network response-loss through the public `/approve` endpoint and
automatic client retry — we do not have an end-to-end retry/recovery path on the
approval HTTP surface. If an `/approve` call's response is lost in transit, the
caller cannot today safely re-drive it to a guaranteed outcome: `approve_proposal`
returns **`uncertain`** when the graph invocation raises, and a blind re-POST
may hit the idempotent replay (safe) or a now-decided proposal (409). This
**uncertain-outcome limitation on the public approval endpoint is a known gap**;
closing it would need a client-supplied idempotency key on `/approve` plus a
durable approval-attempt record. We do not claim distributed exactly-once.

Persistence is a LangGraph Postgres checkpointer (async SQLite offline). A
pending interrupt is part of the checkpoint, so after an orchestrator restart the
conversation **and** the pending proposal are still there and can be approved or
rejected — proven by tests and in Docker. Credentials are re-supplied through the
runtime context on resume, never restored from the checkpoint. Concurrent
requests to one thread are serialized by a per-thread lock; approval is
idempotent on replay.

## Key decisions & trade-offs

- **LLM-free Orders Agent** — deterministic, cheap, offline-testable; still a
  real networked A2A agent. PII/injection controls live at the data boundary, so
  "PII never reaches a model" holds regardless.
- **Grant in transient state vs. a separate approvals table** — the signed grant
  rides the checkpoint briefly between `propose` and `execute`; it is an
  authorization artifact (bound, single-use, short-lived), not a credential. This
  avoids a second schema. The trade-off: at-most-once is enforced per-process
  (per-thread lock) + store idempotency, not by a distributed transaction.
- **`message/send` (not streaming) on the A2A leg** — tool ops are quick; the
  orchestrator synthesizes `tool_started/finished` SSE itself.
- **Fake LLM that emits real tool calls** — it drives the same graph, A2A, and
  tools as the real model, so tests exercise the real system, not a stub.

## Cost & latency (per turn)

- **Measured (fake-LLM, Docker over HTTP, n=30, M1/Colima):** a read turn
  (2 model steps, 1 A2A call, 2 store calls) is **p50 15.9 ms, p95 17.6 ms**
  (~6 ms in-process). Fake mode has **$0** cost.
- **Estimated (real Gemini 3.5-flash-lite):** a read turn is ~2 model round-trips
  (route + answer), so latency is dominated by the model — roughly **1–3 s**
  end-to-end. Token/cost is instrumented per call (`llm_call` log); cost =
  tokens × configured per-1M price. These are estimates; the real path was not
  load-tested (avoiding paid quota).

## What was cut / limitations

- **Hand-rolled A2A** instead of the protobuf SDK (justified above). Non-streaming
  A2A leg; no push notifications.
- **In-memory store** → its idempotency ledger and data do not survive a *store*
  restart; the residual double-mutation window if the store crashes mid-flight is
  documented (a persistent store closes it). No exactly-once claim.
- **Single orchestrator** assumption for at-most-once approval; a second replica
  would need DB-level locking.
- **One real provider (Gemini) + fake**, per the brief; no RAG/vector/UI.
- The eval harness shares one store, so cases that mutate (E5) affect later
  case expectations — handled by design, noted in the harness.
- A2A is a hand-rolled, spec-aligned subset (`message/send` + authenticated
  `tasks/get`); streaming, cancel, push and signed cards are not implemented and
  full-spec compliance is not claimed.

## Production notes (not configured for this demo)

The demo is local-only: the three bearer tokens and the `APPROVAL_SIGNING_KEY`
are clearly-labelled local placeholders, and the orchestrator port is bound to
`127.0.0.1`. A real deployment must: load all tokens/keys from a secrets store
(never the repo or env defaults), terminate TLS in front of the orchestrator,
keep the store and agent on a private network, and run the orchestrator as a
single writer per thread (or add DB-level approval locking) before scaling out.

## With another week

- Back approvals with a dedicated Postgres table using a conditional `UPDATE`
  for true cross-replica atomic consumption; add store-side persistent
  idempotency to close the mid-flight window.
- Stream the A2A leg (`message/stream`) and surface token-level deltas.
- Add per-merchant rate limiting and token/cost accounting (S2), and an
  OpenTofu ECS sketch (S1).
- Property-based tests for the sanitizer; a small adversarial injection corpus.

## AI assistance disclosure

This project was developed with **Claude Code (Anthropic)** assisting with
design, implementation, and tests. All code was reviewed and is understood by the
author; every file is intended to be explainable line-by-line in the review.
