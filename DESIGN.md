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
   the caller's merchant (`/auth/me`), binds the thread to that merchant, and
   puts `T` in the **runtime context** (not state).
2. `auth_gate` fails closed if there is no merchant.
3. `agent` (LLM) emits a tool call. Read tools call the Orders Agent over A2A
   with `T` forwarded unchanged; the agent calls the store, sanitizes the result
   (drops email/phone, defangs injection), and returns a typed artifact.
4. `agent` produces the final answer. SSE streams `tool_started`,
   `tool_finished`, `message`, `done`.

A refund/cancel instead routes `agent → propose`, which builds a bound proposal
and calls `interrupt()` (streamed as `approval_required`) — **no mutation**.
`POST /approve` mints an HMAC grant and resumes to `execute`; `POST /reject`
resumes with no change.

## A2A communication

Hand-rolled but spec-compliant (the task permits this). The agent serves an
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

- **Measured (fake-LLM, local):** a read turn (2 model steps, 1 A2A call, 2 store
  calls) averages **~6 ms** in-process; Docker adds container-network overhead
  (still well under ~50 ms observed in the smoke test). Fake mode has **$0** cost.
- **Estimated (real Gemini 2.5-flash):** a read turn is ~2 model round-trips
  (route + answer), so latency is dominated by the model — roughly **1–3 s**
  end-to-end. Cost is a small-prompt order of **~500–1500 tokens/turn**,
  i.e. well under a US cent per turn at flash pricing. These are estimates; the
  real path was not load-tested here.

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
