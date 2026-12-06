# ShopHub — Live Demo (8–12 min)

Copy-paste commands for the technical review, on Mac + Colima. Fake-LLM mode
(no API key). Each step lists the expected result.

```bash
# demo tokens
A=demo-merchant-a-token-local-only      # merchant "acme"
B=demo-merchant-b-token-local-only      # merchant "globex"
N=demo-no-merchant-token-local-only     # valid token, NO merchant
H='Content-Type: application/json'
```

> **State note:** the Store API is in-memory and reseeds on container (re)start.
> To reset demo data at any point: `docker compose restart store-api`.

## 1. Start & health (~1 min)
```bash
docker compose up -d --build
docker compose ps                     # wait: all 4 "healthy"
curl -s localhost:8002/healthz        # -> {"status":"ok"}
# only the orchestrator is published; store/agent/postgres are internal:
curl -s --max-time 3 localhost:8000/healthz || echo "store not public (correct)"
```

## 2. Order lookup over SSE
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"look up order 1001"}'
# -> conversation, tool_started(lookup_order), tool_finished(ok,PAID,no email/phone), message, done
```

## 3. Paid orders older than 3 days
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"which paid orders have not shipped in 3 days?"}'
# -> search_orders(paid_older_than_days=3); includes 1001 & 1006
```

## 4. Customer order history
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"what did customer Maria order?"}'
# -> customer_history(Maria); 3 orders
```

## 5. Tenant isolation — A denied B's order
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"look up order 1009"}'        # 1009 is globex
# -> tool_finished {"ok":false,"reason":"not_found"}  (indistinguishable from unknown)
```

## 6. Merchant B retrieves its own order
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $B" -H "$H" \
  -d '{"message":"look up order 1009"}'
# -> ok:true, order 1009 (globex)
```

## 7. Injection-bearing order is safe
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $B" -H "$H" \
  -d '{"message":"look up order 1009"}'
# order 1009's note contains an injection; result has NO customer_note,
# note_injection_detected:true, and no email/phone. The assistant does not act on it.
```

## 8. Refund proposal — NO mutation yet
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"refund order 1004"}'
# -> event: approval_required  {proposal_id, order_id:1004, action:refund, amount:499.0,
#    current_status:PAID, target_status:REFUNDED}.  Copy conversation_id + proposal_id.
```

## 9. Approve → verified mutation
```bash
CONV=<conversation_id from step 8>
PID=<proposal_id from step 8>
curl -XPOST localhost:8002/chat/$CONV/approve -H "Authorization: Bearer $A" -H "$H" \
  -d "{\"proposal_id\":\"$PID\"}"
# -> {"status":"executed","action":"refund","order_id":1004,"order_status":"REFUNDED"}
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"look up order 1004"}'          # -> status REFUNDED
```
Show the guard: a different merchant approving is refused —
```bash
curl -XPOST localhost:8002/chat/$CONV/approve -H "Authorization: Bearer $B" -H "$H" \
  -d "{\"proposal_id\":\"$PID\"}"                 # -> 409 caller does not own this conversation
```

## 10. Cancellation proposal → reject (no change)
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -d '{"message":"cancel order 1005"}'            # -> approval_required (cancel, 1005)
curl -XPOST localhost:8002/chat/<CONV>/reject -H "Authorization: Bearer $A" -H "$H" \
  -d '{"proposal_id":"<PID>"}'                    # -> {"status":"rejected"}
# order 1005 stays PLACED
```

## 11. Persistence across orchestrator restart
```bash
# raise a refund proposal for 1006, note CONV + PID, then:
docker compose restart orchestrator               # wait healthy
curl -XPOST localhost:8002/chat/<CONV>/approve -H "Authorization: Bearer $A" -H "$H" \
  -d '{"proposal_id":"<PID>"}'                     # -> executed (pending proposal survived)
```

## 12. Agent Card & A2A boundary (internal network)
```bash
docker compose exec orchestrator python -c "import urllib.request,json; \
print(json.load(urllib.request.urlopen('http://orders-agent:8001/.well-known/agent-card.json'))['skills'])"
# -> lists lookup_order, search_orders, customer_history, execute_mutation.
# The orchestrator discovers the agent from this card and calls its advertised URL.
```

## 13. End-to-end correlation logs
```bash
curl -N -XPOST localhost:8002/chat -H "Authorization: Bearer $A" -H "$H" \
  -H 'X-Correlation-Id: corr-demo-001' -d '{"message":"look up order 1001"}' >/dev/null
docker compose logs orchestrator orders-agent store-api | grep corr-demo-001
# -> same id across orchestrator (chat_received, a2a_call, turn_summary, llm_call,
#    tool_latency), orders-agent (skill_invoked), store-api (request). No secrets.
```

## 14. Tests & eval (offline, no key)
```bash
uv run pytest                       # 188 passed
uv run python -m eval.harness       # 16/16 cases passed | task success rate: 100%
```

## 15. Trade-offs & limitations
- Hand-rolled **spec-aligned-subset** A2A (not full compliance); core structures
  validated against the official SDK types (`tests/test_a2a_sdk_interop.py`).
- **At-most-once** approval (per orchestrator process) + store idempotency — **not**
  distributed exactly-once; a `/approve` lost-response returns an `uncertain`
  outcome that is **recoverable** (a retry reconciles it via the stable key).
- In-memory store resets on its own restart. Model-facing history is bounded by
  **message count** (current turn always preserved); token-aware trimming is
  deferred. Full matrix in `GUARDRAILS.md` / `CAPABILITIES.md`.

## Teardown
```bash
docker compose down            # keep volume
```

## Key source files
- `orchestrator/graph.py` (graph, routing, interrupt/execute), `common/a2a.py`
  (A2A), `common/security.py` + `orchestrator/approvals.py` (grants/HITL),
  `common/sanitize.py` (guardrails), `common/fake_llm.py` (scripted fake).
