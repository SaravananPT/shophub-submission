"""Orders Agent: a standalone FastAPI service speaking A2A (JSON-RPC 2.0) with
an Agent Card at the well-known path. It owns the order tools and calls the
Store API with the forwarded bearer token. No LLM.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request

from common import a2a
from common.correlation import log_event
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
        agent: OrdersAgent = request.app.state.agent
        try:
            body = await request.json()
        except Exception:
            return a2a.jsonrpc_error(None, a2a.ERR_PARSE, "Parse error")

        req_id = body.get("id")
        if body.get("jsonrpc") != a2a.JSONRPC_VERSION or "method" not in body:
            return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_REQUEST, "Invalid request")

        method = body["method"]
        if method != "message/send":
            return a2a.jsonrpc_error(req_id, a2a.ERR_METHOD_NOT_FOUND,
                                     f"Method not found: {method}")

        # Bearer must be present; the agent forwards it, never mints it.
        auth = request.headers.get("authorization", "")
        if not auth.lower().startswith("bearer "):
            return a2a.jsonrpc_error(req_id, a2a.ERR_UNAUTHENTICATED,
                                     "Missing bearer token")
        bearer = auth.split(" ", 1)[1].strip()

        params = body.get("params") or {}
        message = params.get("message") or {}
        invocation = a2a.get_data_part(message)
        if not invocation or "skill" not in invocation:
            return a2a.jsonrpc_error(req_id, a2a.ERR_INVALID_PARAMS,
                                     "Expected a data part with a 'skill'")

        skill = invocation["skill"]
        args = invocation.get("args") or {}
        context_id = message.get("contextId")
        correlation_id = (params.get("metadata") or {}).get("correlationId") \
            or request.headers.get("x-correlation-id")
        log_event("orders-agent", "skill_invoked", correlation_id, skill=skill)

        try:
            result = await agent.handle(skill, args, bearer=bearer,
                                        correlation_id=correlation_id)
        except StoreError as e:
            return a2a.jsonrpc_error(req_id, a2a.ERR_INTERNAL, str(e))

        task = a2a.make_task_result(
            context_id=context_id, artifact_data=result, artifact_name=f"{skill}_result",
        )
        return a2a.jsonrpc_result(req_id, task)

    return app


app = create_app()
