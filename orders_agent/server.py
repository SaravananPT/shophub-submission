"""Orders Agent: a standalone FastAPI service speaking A2A (JSON-RPC 2.0) with
an Agent Card at the well-known path. It owns the order tools and calls the
Store API with the forwarded bearer token. No LLM.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request

from common import a2a
from common.correlation import configure_logging, log_event
from common.settings import load_settings
from orders_agent.skills import OrdersAgent, StoreError


def _skills_catalog() -> list[dict]:
    return [
        a2a.skill("lookup_order", "Look up an order by id",
                  "Fetch a single order; handles the legacy not-found envelope.",
                  ["Look up order 1001"]),
        a2a.skill("search_orders", "Search / filter orders",
                  "List the merchant's orders, optionally by status or paid-older-than-N-days.",
                  ["Which PAID orders are older than 3 days?"]),
        a2a.skill("customer_history", "Customer order history",
                  "All orders for a named customer, most recent first.",
                  ["What did customer Maria order?"]),
        a2a.skill("execute_mutation", "Execute an approved refund/cancel",
                  "Applies a refund or cancellation. Requires a valid HMAC "
                  "approval grant; rejects any un-approved (bypass) request.",
                  []),
    ]


def create_app(store_url: str | None = None) -> FastAPI:
    configure_logging()  # emit structured JSON logs in normal runtime
    settings = load_settings()
    store_url = store_url or settings.store_api_url

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # One shared client, NO default auth header.
        client = httpx.AsyncClient()
        app.state.http = client
        app.state.agent = OrdersAgent(store_url, client,
                                      signing_key=settings.approval_signing_key)
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(title="ShopHub Orders Agent", version="0.1.0", lifespan=lifespan)
    # Small in-memory task store for authenticated tasks/get (process-local).
    app.state.tasks = {}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.get(a2a.AGENT_CARD_WELL_KNOWN_PATH)
    def agent_card(request: Request) -> dict:
        # Advertise the endpoint we are actually served on, so a client that
        # discovers us always calls the right URL.
        return a2a.build_agent_card(
            name="ShopHub Orders Agent",
            description="Deterministic order lookup, search and mutation tools over A2A.",
            url=str(request.base_url),
            version="0.1.0",
            skills=_skills_catalog(),
        )

    @app.post(a2a.DEFAULT_RPC_PATH)
    async def jsonrpc(request: Request) -> dict:
        # Any unexpected error becomes a controlled JSON-RPC internal error,
        # never an uncaught 500 with a stack trace.
        try:
            agent: OrdersAgent = request.app.state.agent
            try:
                body = await request.json()
            except Exception:
                return a2a.jsonrpc_error(None, a2a.ERR_PARSE, "Parse error")
            if not isinstance(body, dict):
                return a2a.jsonrpc_error(None, a2a.ERR_INVALID_REQUEST, "Invalid request")

            req_id = body.get("id")
            if body.get("jsonrpc") != a2a.JSONRPC_VERSION \
                    or not isinstance(body.get("method"), str):
                return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_REQUEST, "Invalid request")
            method = body["method"]

            params = body.get("params")
            if params is not None and not isinstance(params, dict):
                return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_PARAMS,
                                         "params must be an object")
            params = params or {}

            # Bearer must be present; the agent forwards it, never mints it.
            auth = request.headers.get("authorization", "")
            if not auth.lower().startswith("bearer "):
                return a2a.jsonrpc_error(req_id, a2a.ERR_UNAUTHENTICATED,
                                         "Missing bearer token")
            bearer = auth.split(" ", 1)[1].strip()
            correlation_id = (params.get("metadata") or {}).get("correlationId") \
                or request.headers.get("x-correlation-id")

            if method == "message/send":
                message = params.get("message")
                if not isinstance(message, dict):
                    return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_PARAMS,
                                             "message must be an object")
                invocation = a2a.get_data_part(message)
                if not invocation or "skill" not in invocation:
                    return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_PARAMS,
                                             "Expected a data part with a 'skill'")
                skill = invocation["skill"]
                args = invocation.get("args") or {}
                context_id = message.get("contextId")
                log_event("orders-agent", "skill_invoked", correlation_id, skill=skill)
                try:
                    result = await agent.handle(skill, args, bearer=bearer,
                                                correlation_id=correlation_id)
                except StoreError as e:
                    return a2a.jsonrpc_error(req_id, a2a.ERR_INTERNAL, str(e))
                task = a2a.make_task_result(context_id=context_id, artifact_data=result,
                                            artifact_name=f"{skill}_result")
                # Record OWNERSHIP (merchant/user), never the raw bearer token.
                owner = await agent.resolve_identity(bearer=bearer,
                                                     correlation_id=correlation_id)
                request.app.state.tasks[task["id"]] = {"task": task, "owner": owner}
                return a2a.jsonrpc_result(req_id, task)

            if method == "tasks/get":
                task_id = params.get("id")
                if not task_id:
                    return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_PARAMS,
                                             "Expected params.id")
                entry = request.app.state.tasks.get(task_id)
                if entry is None:
                    return a2a.jsonrpc_error(req_id, a2a.ERR_TASK_NOT_FOUND,
                                             "Task not found")
                # Revalidate the CURRENT caller via /auth/me and compare against
                # the recorded owner (merchant + user) — no stored bearer.
                caller = await agent.resolve_identity(bearer=bearer,
                                                      correlation_id=correlation_id)
                owner = entry["owner"]
                if (caller is None or owner is None
                        or caller.get("merchant") != owner.get("merchant")
                        or caller.get("user") != owner.get("user")):
                    return a2a.jsonrpc_error(req_id, a2a.ERR_TASK_NOT_FOUND,
                                             "Task not found")
                return a2a.jsonrpc_result(req_id, entry["task"])

            return a2a.jsonrpc_error(req_id, a2a.ERR_METHOD_NOT_FOUND,
                                     f"Method not found: {method}")
        except Exception:  # pragma: no cover - last-resort controlled error
            return a2a.jsonrpc_error(None, a2a.ERR_INTERNAL, "internal error")

    return app


app = create_app()
