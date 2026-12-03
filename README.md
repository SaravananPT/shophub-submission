# ShopHub — Multi-Tenant Agentic E-commerce Support Assistant

A take-home build: merchant support staff chat with an assistant that answers
questions about **their** store's orders and can *propose* refunds/cancellations
behind human approval. Tenant isolation, credential forwarding, guardrails,
human-in-the-loop, streaming, persistence, tests and an eval harness.

> **Status: Phase 2 of a phased build.** The mock store API (R0) is implemented
> and tested. Later phases (A2A Orders Agent, LangGraph orchestrator, guardrails,
> HITL, SSE, Postgres persistence, Docker Compose, eval harness) are tracked in
> the project plan. Dependencies for those phases are added in their phases.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)

## Setup

```bash
uv sync                     # create .venv and install deps
cp .env.example .env        # optional; demo tokens work out of the box
```

No API key is required for anything in this repo so far (and the eventual
fake-LLM mode, tests, and eval harness will also run with **no key**).

## Run the mock store API (R0)

```bash
uv run uvicorn store_api.app:app --port 8000
```

Then, using the demonstration tokens from `.env.example`:

```bash
A="demo-merchant-a-token-local-only"
curl -s localhost:8000/auth/me          -H "Authorization: Bearer $A"
curl -s "localhost:8000/orders?status=PAID" -H "Authorization: Bearer $A"
curl -s "localhost:8000/orders/lookup?id=1001" -H "Authorization: Bearer $A"
curl -s -X POST localhost:8000/orders/refund \
     -H "Authorization: Bearer $A" -H "Content-Type: application/json" \
     -d '{"id":1001}'
```

The three demo tokens (merchant A, merchant B, and one valid **merchantless**
token) are local-only placeholders for the in-memory mock. **No real secret is
ever committed**; override via environment variables if you wish.

## Run the tests

```bash
uv run pytest
```

Runs with no API key and no network.

## Model provider

Planned: a single LangChain-compatible factory with **`gemini-2.5-flash`** on the
real path and a **scripted fake LLM** as the default for tests/eval. (Not yet
wired — later phase.)

## Layout (so far)

```
store_api/     # R0 mock store: config, seed data + state machine, FastAPI app
tests/         # offline pytest suite for R0
```

AI-assistant usage is disclosed in `DESIGN.md` (added in the documentation phase).
