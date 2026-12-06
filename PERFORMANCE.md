# ShopHub — Performance & Operational Evidence (P7)

Reproducible, **modest** measurements of representative read and mutation
workflows, sized for an M1 Mac / 8 GB. This measures orchestration overhead and
relative per-stage costs — **not** production throughput, and no production-scale
benchmarking is claimed.

```bash
uv run python -m scripts.perf                    # fake mode, default N
N_READS=60 N_PROPOSALS=40 uv run python -m scripts.perf
```

The harness drives the real graph → genuine A2A → store, times each stage with
`perf_counter`, and reports mean/p50/p95/max per stage, success rate, model calls
per task, retry count, error categories, and a configured-price cost example.

## What is measured

| Stage | What it captures |
|---|---|
| **read turn e2e** | full chat turn: model tool-selection → A2A → store lookup → final answer |
| **store read (A2A lookup only)** | one isolated A2A `lookup_order` round-trip (no model) |
| **propose turn e2e** | model → A2A lookup → HITL interrupt raised (no mutation) |
| **proposal lookup (state read)** | reading the pending proposal from checkpoint state |
| **mutation execution (approve)** | `/approve`: mint grant → A2A `execute_mutation` → store atomic transition |

## Representative run (fake-LLM mode, Apple M1, 8 GB, Python 3.11)

```
read turn e2e                      | n= 40 | mean   7.1 | p50   6.9 | p95   7.9 | max   8.2 ms
  store read (A2A lookup only)     | n= 40 | mean   2.7 | p50   2.6 | p95   2.8 | max   3.4 ms
propose turn e2e                   | n= 30 | mean   6.5 | p50   5.8 | p95   6.6 | max  26.8 ms
  proposal lookup (state read)     | n= 30 | mean   0.1 | p50   0.1 | p95   0.2 | max   0.5 ms
mutation execution (approve)       | n=  6 | mean  10.4 | p50  10.4 | p95  11.0 | max  11.0 ms

tasks: 76 | success rate: 100.0% | errors: none
model calls per read task: 2.0 (1 tool-selection + 1 final answer)
A2A retry count during run: 0 (no transient failures injected)
token usage: fake model reports none; real-model tokens require a key
```

Readings (fake mode isolates infrastructure cost from model latency):

- **Read turns ~7 ms p50 / ~8 ms p95**, of which ~2.7 ms is the A2A+store leg;
  the remainder is two graph/model hops (fake model returns instantly).
- **Proposal lookup is ~0.1 ms** — reading HITL state from the checkpoint is
  effectively free; the `propose` turn cost is dominated by the A2A order lookup.
- **Mutation execution ~10 ms** covers grant minting, the A2A `execute_mutation`
  round-trip (re-auth + re-read + atomic store transition), and the state write.
  `n=6` because each real mutation consumes one eligible order (honest small
  sample — this is a latency probe, not a throughput test).
- **Model calls per read task = 2** — one tool-selection turn + one final answer.
  This graph shape is identical under a real model; only each call's wall time
  and token usage change.

## Cost example (configured prices — not a live vendor quote)

Fake mode reports **zero tokens**, so cost is computed from **configured**
per-1M-token prices (`PRICE_INPUT_PER_1M` / `PRICE_OUTPUT_PER_1M`; the script
falls back to clearly-labelled EXAMPLE placeholder rates when unset) against a
documented per-task token assumption:

```
cost example (EXAMPLE placeholder prices): $0.10/1M in, $0.40/1M out
  assume ~1500 in + ~200 out tokens/read-task -> $0.000230/task (~$0.230 per 1k tasks)
```

To produce a real figure, set the two price envs to your model's **verified**
published prices and multiply by measured tokens from a real-model run. The
orchestrator already emits per-LLM-call `input_tokens` / `output_tokens` /
`total_tokens` / `cost_usd` in its structured logs (`llm_call` events), so a
real-model run yields real per-task token and cost numbers without code changes.

## Real-Gemini latency

Not measured here: it requires a `GOOGLE_API_KEY`, quota and budget, which this
offline evaluation deliberately does not assume. With a key
(`LLM_PROVIDER=gemini`), the same workflows run unchanged and the structured
`llm_call` logs capture real latency, tokens and cost per turn; end-to-end
latency then becomes model-dominated (the ~3–11 ms infrastructure legs above are
unchanged).

## Operational signals already emitted

- **Per-turn summary** (`turn_summary`): tool-call count (iteration depth),
  tool-error count, timeout flag — alertable for post-failure RCA.
- **Per-tool latency** (`tool_latency`) and **per-LLM-call usage/cost**
  (`llm_call`), all tagged with the `correlationId` so one task is traceable
  across orchestrator → agent → store.
