# ShopHub — Capabilities Matrix

Honest status of advanced agent-engineering concepts against this codebase.
Legend: ✅ implemented · ◐ partial / signal present · ✖ not done (with *needed?*).
Guiding principle: this is a 48h take-home — we build what the task needs and the
risk surface demands, name production items as roadmap, and don't over-engineer
(over-building would hurt the assignment's "honest trade-offs" grade).

## Memory & retrieval

| Concept | Status | Note |
|---|---|---|
| In-context + external **hybrid memory** | ✅ | messages (in-context) + Postgres checkpoint + order DB (external) |
| Centralized vs separate/hybrid memory | ✅ hybrid | conversation state in checkpoint; facts in the DB; decisions in structured state |
| Semantic search / vector retrieval | ✖ | *Not needed* — order lookup is exact, not semantic; assignment forbids RAG/vector |
| Recency weighting / importance scoring | ✖ | *Not needed* — full history kept; no ranking required for short order chats |
| Memory compression / summarization | ✖ | = the documented context-overflow gap; strategy documented (compress filler, keep decisions/entities verbatim) |
| Core / archival / recall memory (MemGPT-style) | ✖ | *Not needed* — the order DB is the archival/recall store, re-queried each turn |
| Memory hit rate | ✖ | not a meaningful metric here (no retrieval memory) |

## Privacy & security

| Concept | Status | Note |
|---|---|---|
| Data isolation (tenant) | ✅ | token→merchant; cross-tenant indistinguishable |
| Row-level security | ✅ (in effect) | every read filtered by the authenticated merchant |
| Column-level security | ✅ (in effect) | allow-list drops PII columns (email/phone) before the model |
| PII handling / redaction | ✅ | allow-list + defensive `redact_pii` |
| Centralized authn / authz / auditing | ✅ | the store is the single authorization authority; correlation logs centralize audit |
| Audit logging (read & write) | ◐ | structured event logs (chat, a2a_call, skill_invoked, mutations, turn_summary); not a dedicated append-only audit table |
| Encryption (transit/at rest) | ✖ | demo; documented as production requirement (TLS + secrets store) |
| Retention policies | ✖ | in-memory mock; a prod concern |
| Never trust the LLM / tool allow-listing | ✅ | mutations gated; ToolNode runs read tools only; grant required to mutate |
| Rate limiting per agent | ✖ | stretch S2, not done; *not needed* for the take-home |

## Function / tool calling

| Concept | Status | Note |
|---|---|---|
| Clear tool naming / descriptions / param docs | ✅ | typed `@tool` schemas with docstrings |
| Sequential tool calls | ✅ | the ReAct loop |
| Parallel tool calls | ◐ | multiple **reads** can run in one step; **mutations** are serialized to one per turn by policy |
| Not plain-JSON prompting (real function calling) | ✅ | `bind_tools` provider function-calling, not "please output JSON" |
| JSON mode / schema-constrained decoding / token masking | ◐ | provider-side via function-calling; we rely on it + Pydantic validation (no custom token masking) |
| Application-level validation / business rules / arg-vs-schema | ✅ | Pydantic tool args, store state-machine, grant revalidation |
| Non-streaming tool calls | ✅ | A2A `message/send` is synchronous |
| Retry with exponential backoff | ✅ | A2A transient-failure retry (idempotent-safe) |
| Max retries | ✅ | bounded (default 2), then clean error |
| Error message back to agent to replan | ✅ | errors returned as data |
| Fallback tools | ✖ | *Not needed* — one tool per job; no alternative-tool routing |
| Graceful degradation | ✅ | agent/store down → error-as-data → graceful answer |
| Circuit breaker | ✖ | retry+timeout+error-as-data suffice at this scale; CB is a prod add |
| Per-tool-call timeouts | ✅ | httpx 10s per call + per-turn wall-clock budget |
| Lightweight/deterministic tools before LLM | ✅ | Orders Agent is LLM-free; routing is cheap |
| Profiling individual tool latencies | ✖ | turn-level timing only; per-tool latency is an easy add, not required |
| Tool-selection accuracy | ✅ | asserted per eval case |
| Adversarial / ambiguous-query testing | ◐ | red-team covers jailbreak/cross-tenant/PII; natural-phrasing tool selection verified on live Gemini |
| Alert on repeated tool failures | ◐ | `turn_summary.tool_errors` is the signal; alerting itself is an ops layer |

## Structured output

| Concept | Status | Note |
|---|---|---|
| Output → Pydantic / JSON | ✅ | tool args validated to Pydantic; results/artifacts JSON; store models Pydantic |
| Final answer structure | ✅ by design | prose for the chat client, not forced JSON |

## Orchestration & metrics

| Concept | Status | Note |
|---|---|---|
| Centralized orchestration layer | ✅ | the orchestrator service |
| Ownership per agent; prevent duplicate work/conflict | ✅ | thread ownership + per-thread lock + idempotency prevent conflicting/duplicate mutations |
| Metrics of agent tool usage | ✅ | `turn_summary.tool_calls` |
| Workflow success rate | ✅ | eval success rate |
| Latency / resource per task | ◐ | one-off measured turn latency; token usage logged per call; no continuous resource monitor |
| Unnecessary tool calls / cost analysis | ◐ | raw signals emitted (tool_calls, llm_call tokens); no analyzer dashboard |
| Compare agent decisions vs expert workflows | ◐ | eval encodes expected tool/outcome per case (a lightweight "golden workflow"); no broad workflow-diff engine |

## Scaling & serving (mostly a deployment layer — out of scope for a local take-home)

| Concept | Status | Note |
|---|---|---|
| Streaming responses | ✅ | SSE (`tool_started`/`finished`/`message`/`done`) |
| Fully async | ✅ | FastAPI + httpx + LangGraph async throughout |
| Health checks | ✅ | `/healthz` on all 3 services + Docker healthchecks + ordered readiness |
| Response-time / latency | ◐ | one measured turn (~ms fake, ~1–3s Gemini); no load test |
| Async job + polling | ◐ | A2A `tasks/get` supports status polling; our calls are synchronous |
| WebSocket | ✖ | assignment allows SSE **or** WS; chose SSE (simpler, sufficient) |
| Webhooks / push notifications | ✖ | A2A push not implemented (documented) |
| Load balancer / least-connections / sticky sessions | ✖ | single instance; multi-replica is the documented single-orchestrator limitation (needs a DB lock + LB) |
| Queuing / load-leveling / throttling | ✖ (partial) | per-thread lock serializes same-thread work (per-thread leveling); no global queue |
| Global rate limiting / token-bucket / per-user limits | ✖ | stretch S2, not done; belongs at an API gateway |
| Prompt compression | ✖ | *Not needed* — short prompts; relates to the context-overflow item |
| Request batching (static / dynamic) | ✖ | LLM-serving infra (vLLM/TGI); the hosted Gemini API batches server-side — not our concern |
| Throughput vs latency tuning | ✖ | no load profile; single-user demo scope |

These are the **S1 stretch** territory (ECS Fargate + ALB + secrets) — sketched as a
"what I'd do with another week," not built, because the task must run on one 8 GB
machine via Colima and explicitly says *no unnecessary infra*.

## API design & robustness

| Concept | Status | Note |
|---|---|---|
| Service decomposition | ✅ | store / orders-agent / orchestrator as separate services |
| Error clarity | ✅ | typed HTTP codes (401/403/404/409/413) + controlled JSON-RPC errors + errors-as-data to the model |
| Request idempotency / idempotency key | ✅ | mutation nonce = store `Idempotency-Key`; safe retry |
| Input size limit | ✅ | `MAX_MESSAGE_CHARS` (8000) → 413 before auth/model work |
| Unit + integration tests | ✅ | unit (sanitize/security) + genuine-TCP integration (A2A/SSE/persistence) |
| Performance test | ◐ | one measured turn; no load test |
| Statelessness (to scale) | ◐ | store/agent stateless; orchestrator stateless except the in-process per-thread lock (documented single-instance limit) |
| Caching | ◐ | agent card cached in-process; order data deliberately **not** cached (freshness + tenant safety) |
| API versioning (URL/header) | ✖ | no `/v1` prefix; the A2A card carries `protocolVersion`/`version`. A prod add |
| Redis | ✖ | forbidden by the brief; not needed |
| API gateway | ✖ | prod layer (would host rate-limit/authn/versioning) |

## The honest meta-point (for the interview)
Roughly **two-thirds of this list is implemented** (often under plain names:
row/column security = tenant-scoping + PII allow-list; centralized memory = the
order DB; constrained decoding = provider function-calling). The rest is either
**not needed for exact-lookup order support** (semantic/episodic memory, recency
weighting, fallback tools) or **production hardening deliberately deferred and
documented** (encryption, retention, rate limiting, circuit breakers, per-tool
profiling, monitoring dashboards). Knowing which to *skip* is the senior signal —
building all of it into a 48h take-home would be the wrong call.
