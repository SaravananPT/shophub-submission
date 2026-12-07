# ShopHub — Multi-Tenant Agentic E-commerce Support Assistant

Merchant support staff chat with an assistant that answers questions about
**their** store's orders and can *propose* refunds/cancellations behind human
approval. Built with LangGraph, a genuine networked A2A agent, strict tenant
isolation, deterministic guardrails, human-in-the-loop with HMAC-signed grants,
SSE streaming, and durable Postgres persistence.

- **R0–R11** implemented. Stretch **S3** (end-to-end correlation ids) implemented.
- **Fake-LLM mode is the default** — `pytest`, the eval harness, and the whole
  Docker stack run with **no API key**.
- Architecture, trade-offs, and limitations: [`DESIGN.md`](DESIGN.md).
- Guardrails & reliability mechanisms: [`GUARDRAILS.md`](GUARDRAILS.md).
- Full test/verification record: [`TESTING.md`](TESTING.md).
- Performance & operational evidence: [`PERFORMANCE.md`](PERFORMANCE.md).
- Engineering improvements & defect corrections (with evidence): [`IMPROVEMENTS.md`](IMPROVEMENTS.md).
- Engineering capabilities & implementation boundaries: [`CAPABILITIES.md`](CAPABILITIES.md).
- Live demo script: [`DEMO.md`](DEMO.md).
- Copy-paste API testing guide (curl, verified vs Docker): [`API_TESTING.md`](API_TESTING.md).

## Architecture

```
staff --Bearer--> Orchestrator(:8002, FastAPI+LangGraph) --A2A/JSON-RPC--> Orders Agent(:8001)
                        |  \--Postgres checkpoints + approvals                   |
                        \--/auth/me                                              \--HTTP--> Store API(:8000)
```

The orchestrator owns conversation + HITL + streaming; the Orders Agent (LLM-free)
owns the order tools behind the A2A boundary; the Store API owns authorization
and tenancy. The bearer token is forwarded unchanged through every hop.

## Prerequisites

- Python 3.11+ and [uv](https://docs.astral.sh/uv/)
- Docker + Docker Compose (Colima on macOS) for the container stack

## Setup

```bash
uv sync                 # create .venv and install deps
cp .env.example .env     # optional; demo tokens work out of the box
```

## Run the tests (no API key)

```bash
uv run pytest            # 218 tests, fully offline
```

## Run the evaluation harness (fake-LLM, per-case PASS/FAIL)

```bash
uv run python -m eval.harness
```

## Exact fake-LLM commands (run locally without Docker)

Fake-LLM mode is the default (`LLM_PROVIDER=fake`). In three terminals:

```bash
# 1) store API
uv run uvicorn store_api.app:app --port 8000
# 2) orders agent  (knows where the store is)
STORE_API_URL=http://localhost:8000 uv run uvicorn orders_agent.server:app --port 8001
# 3) orchestrator  (fake LLM, sqlite checkpoints, points at store + agent)
LLM_PROVIDER=fake \
STORE_API_URL=http://localhost:8000 \
ORDERS_AGENT_URL=http://localhost:8001 \
DATABASE_URL=sqlite:///./shophub_checkpoints.sqlite \
uv run uvicorn orchestrator.chat_api:app --port 8002
```

Then drive it:

```bash
uv run python scripts/chat_client.py "which paid orders have not shipped in 3 days?"
uv run python scripts/chat_client.py "refund order 1004"   # prints approve/reject curls
```

## Docker (one command starts everything)

```bash
docker compose up --build        # postgres + store + orders agent + orchestrator
```

Only the orchestrator is published (`localhost:8002`); the store (including its
mutation endpoints) and the agent stay on the internal network.

## Example API requests

```bash
TOK=demo-merchant-a-token-local-only

# Streamed chat (SSE): tool_started / tool_finished / message / done
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $TOK" \
     -H 'Content-Type: application/json' -d '{"message":"look up order 1001"}'

# Refund -> emits an approval_required event with a proposal_id (no mutation yet)
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $TOK" \
     -H 'Content-Type: application/json' -d '{"message":"refund order 1004"}'

# Approve (executes) / Reject (no change)
curl -XPOST localhost:8002/chat/<conversation_id>/approve -H "Authorization: Bearer $TOK" \
     -H 'Content-Type: application/json' -d '{"proposal_id":"<id>"}'
curl -XPOST localhost:8002/chat/<conversation_id>/reject  -H "Authorization: Bearer $TOK" \
     -H 'Content-Type: application/json' -d '{"proposal_id":"<id>"}'
```

### Demonstration tokens

| Token | Principal |
|-------|-----------|
| `demo-merchant-a-token-local-only` | merchant **acme** |
| `demo-merchant-b-token-local-only` | merchant **globex** |
| `demo-no-merchant-token-local-only` | valid token, **no merchant** (rejected) |

These are local-only placeholders for the in-memory mock. **No real secret is
committed.** Override via `.env` / environment.

## Real Gemini configuration

Fake is the default. To use the real model:

```bash
export LLM_PROVIDER=gemini
export GEMINI_MODEL=gemini-3.5-flash-lite   # gemini-2.5-flash is retired for new keys
export GOOGLE_API_KEY=...          # your key; never commit it
```

or set them under the `orchestrator` service in `docker-compose.yml` /`.env`.
Tests and the eval harness still run in fake mode with no key.

## Troubleshooting

- **`pytest` can't import `store_api`/`orchestrator`** — run via `uv run pytest`
  (the project root is on `pythonpath` in `pyproject.toml`).
- **Docker daemon not found (macOS)** — `colima start --cpu 2 --memory 4`.
- **Orchestrator unhealthy on first boot** — it waits for Postgres; `docker compose logs orchestrator`.
- **`403 conversation belongs to another merchant`** — expected: a thread is bound
  to the merchant that created it (tenant isolation).
- **Approval returns `409 no matching pending proposal`** — the proposal was
  already decided, expired, or the id is wrong.
- **Real Gemini errors** — confirm `GOOGLE_API_KEY` is set and
  `langchain-google-genai>=4.5.4`.

## Production notes

This is a **local demo**, hardened but not production-configured:

- The three bearer tokens and `APPROVAL_SIGNING_KEY` are clearly-labelled
  **local-only placeholders**. Production must load them from a secrets store and
  never from the repo or env defaults.
- The orchestrator port is published on **`127.0.0.1` only**. Production needs a
  **TLS-terminating** proxy in front; the store (incl. mutation endpoints) and
  the agent stay on a private network.
- Approval at-most-once is enforced per orchestrator process. Scaling to multiple
  orchestrator replicas requires DB-level approval locking (see `DESIGN.md`).
- A2A is a spec-aligned subset: `message/send` + authenticated `tasks/get` over
  JSON-RPC 2.0 (protocol `0.3.0`). Streaming/cancel/push/signed-cards are not
  implemented; full-spec compliance is not claimed. The client refuses to forward
  the bearer unless the discovered card endpoint is same-origin as the configured
  trusted agent.

## AI assistance

Developed with the assistance of Claude Code (Anthropic). See `DESIGN.md`.
