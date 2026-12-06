"""Chat API: the orchestrator's HTTP surface.

  POST /chat                         -> SSE stream of a turn
  POST /chat/{conversation_id}/approve  {proposal_id}
  POST /chat/{conversation_id}/reject   {proposal_id}
  GET  /healthz

SSE events: conversation, tool_started, tool_finished, approval_required,
message, error, done. The bearer token is request-scoped (runtime context),
never persisted or logged.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from common.a2a import A2AClient
from common.correlation import configure_logging, log_event
from common.llm_factory import get_chat_model
from common.sanitize import redact_user_text
from common.settings import load_settings
from orchestrator.approvals import (
    ApprovalError,
    approve_proposal,
    reject_proposal,
    unresolved_mutation,
)
from orchestrator.checkpointer import open_checkpointer
from orchestrator.graph import build_graph
from orchestrator.locks import thread_lock
from orchestrator.ownership import get_thread_merchant, thread_access_allowed
from orchestrator.runtime import RuntimeContext
from orchestrator.services import init_services
from orchestrator.tools import MUTATION_TOOLS


# Upper bound on a chat message (abuse / oversized-input guard). Generous for
# real questions; rejects pathological payloads before they reach the model.
MAX_MESSAGE_CHARS = 8000


class ChatRequest(BaseModel):
    message: str
    conversation_id: str | None = None


class DecisionRequest(BaseModel):
    proposal_id: str


def _bearer(authorization: str | None) -> str:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")
    return authorization.split(" ", 1)[1].strip()


def _sse(event: str, data: dict) -> dict:
    return {"event": event, "data": json.dumps(data)}


def _tally(ev: dict, stats: dict) -> None:
    """Update per-turn observability counters from a streamed SSE event."""
    try:
        data = json.loads(ev["data"])
    except (json.JSONDecodeError, TypeError, KeyError):
        return
    kind = ev.get("event")
    if kind == "tool_started":
        stats["tool_calls"] += 1
    elif kind == "tool_finished":
        result = data.get("result")
        if isinstance(result, dict) and result.get("ok") is False:
            stats["tool_errors"] += 1
    elif kind == "error":
        stats["error"] = True
        if data.get("kind") == "timeout":
            stats["timed_out"] = True


def create_app() -> FastAPI:
    configure_logging()  # emit structured JSON logs in normal runtime
    settings = load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        http = httpx.AsyncClient()
        a2a = A2AClient(http, settings.orders_agent_url)
        init_services(http, a2a, settings.store_api_url)
        async with open_checkpointer(settings.database_url) as cp:
            app.state.graph = build_graph(get_chat_model(settings), cp)
            app.state.settings = settings
            try:
                await a2a.fetch_agent_card()  # discover the agent at startup
            except Exception:
                pass
            yield
        await http.aclose()

    app = FastAPI(title="ShopHub Orchestrator", version="0.1.0", lifespan=lifespan)

    async def _resolve_caller(bearer: str) -> tuple[str | None, str | None]:
        """Return (user, merchant) from the store; merchant may be None."""
        from orchestrator.services import get_services
        svc = get_services()
        try:
            r = await svc.http.get(svc.store_url + "/auth/me",
                                   headers={"Authorization": f"Bearer {bearer}"}, timeout=10)
        except Exception:
            raise HTTPException(status_code=503, detail="auth backend unavailable")
        if r.status_code == 401:
            raise HTTPException(status_code=401, detail="Invalid token")
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail="auth backend error")
        data = r.json()
        return data.get("user"), data.get("merchant")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok"}

    @app.post("/chat")
    async def chat(req: ChatRequest, request: Request,
                   authorization: str | None = Header(default=None)):
        bearer = _bearer(authorization)
        # Oversized-input guard before any auth/model work (413 Payload Too Large).
        if len(req.message) > MAX_MESSAGE_CHARS:
            raise HTTPException(status_code=413,
                                detail=f"message exceeds {MAX_MESSAGE_CHARS} characters")
        _user, caller_merchant = await _resolve_caller(bearer)
        # Fail closed BEFORE the graph: a merchantless caller never enters it
        # (so it can never blank/overwrite a thread's merchant binding).
        if caller_merchant is None:
            raise HTTPException(status_code=403,
                                detail="token is valid but not associated with a merchant")
        graph = request.app.state.graph
        conv_id = req.conversation_id or f"conv-{uuid.uuid4().hex[:12]}"

        owner = await get_thread_merchant(graph, conv_id)
        if not thread_access_allowed(owner, caller_merchant):
            raise HTTPException(status_code=403, detail="conversation belongs to another merchant")

        correlation_id = request.headers.get("x-correlation-id") or f"corr-{uuid.uuid4().hex[:12]}"
        context = RuntimeContext(bearer_token=bearer, thread_id=conv_id,
                                 correlation_id=correlation_id)
        config = {"configurable": {"thread_id": conv_id}, "recursion_limit": 25}
        # Redact PII from the USER message before it reaches the model or the
        # checkpointed history (defence-in-depth; order ids/dates/amounts kept).
        payload = {"messages": [HumanMessage(content=redact_user_text(req.message))]}

        log_event("orchestrator", "chat_received", correlation_id,
                  conversation_id=conv_id, merchant=caller_merchant)

        async def gen():
            yield _sse("conversation", {"conversation_id": conv_id,
                                        "correlation_id": correlation_id})
            # Observability tallies for the per-turn summary (alertable metrics
            # for post-failure RCA: iteration count, tool-error rate, timeout).
            stats = {"tool_calls": 0, "tool_errors": 0, "timed_out": False,
                     "error": False}
            # Same per-thread lock as approve/reject: one consistent policy.
            try:
                async with thread_lock(conv_id):
                    # Re-check ownership under the lock to close the concurrent
                    # new-thread race (two merchants claiming the same id).
                    owner2 = await get_thread_merchant(graph, conv_id)
                    if not thread_access_allowed(owner2, caller_merchant):
                        stats["error"] = True
                        yield _sse("error", {"message": "conversation belongs to another merchant"})
                    else:
                        prop = await unresolved_mutation(graph, conv_id)
                        if prop is not None:
                            # A mutation is unresolved — awaiting approval OR
                            # approved-but-unconfirmed (uncertain). Refuse ordinary
                            # chat until it is approved/rejected or reconciled
                            # (same lock as the decision endpoints).
                            yield _sse("error", {
                                "message": "a mutation on this conversation is "
                                           "unresolved; approve, reject, or retry it "
                                           "before sending another message",
                                "pending_proposal_id": prop["proposal_id"]})
                        else:
                            async for ev in _stream_turn(graph, payload, config, context,
                                                         timeout=settings.graph_turn_timeout):
                                _tally(ev, stats)
                                yield ev
            except Exception as e:  # pragma: no cover - defensive
                stats["error"] = True
                yield _sse("error", {"message": str(e)})
            # One structured summary per turn -> any monitor can alert on
            # tool_calls (iteration count) and tool_errors (error rate).
            log_event("orchestrator", "turn_summary", correlation_id,
                      conversation_id=conv_id, **stats)
            yield _sse("done", {"conversation_id": conv_id})

        return EventSourceResponse(gen())

    @app.post("/chat/{conversation_id}/approve")
    async def approve(conversation_id: str, req: DecisionRequest, request: Request,
                      authorization: str | None = Header(default=None)):
        bearer = _bearer(authorization)
        _user, caller_merchant = await _resolve_caller(bearer)
        if caller_merchant is None:
            raise HTTPException(status_code=403, detail="merchantless token")
        graph = request.app.state.graph
        try:
            out = await approve_proposal(
                graph, conversation_id, req.proposal_id,
                caller_merchant=caller_merchant, bearer=bearer,
                correlation_id=f"corr-{uuid.uuid4().hex[:12]}",
                settings=request.app.state.settings)
        except ApprovalError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return out

    @app.post("/chat/{conversation_id}/reject")
    async def reject(conversation_id: str, req: DecisionRequest, request: Request,
                     authorization: str | None = Header(default=None)):
        bearer = _bearer(authorization)
        _user, caller_merchant = await _resolve_caller(bearer)
        if caller_merchant is None:
            raise HTTPException(status_code=403, detail="merchantless token")
        graph = request.app.state.graph
        try:
            out = await reject_proposal(
                graph, conversation_id, req.proposal_id,
                caller_merchant=caller_merchant, bearer=bearer,
                correlation_id=f"corr-{uuid.uuid4().hex[:12]}")
        except ApprovalError as e:
            raise HTTPException(status_code=409, detail=str(e))
        return out

    return app


async def _stream_turn(graph, payload, config, context, timeout: float = 60.0):
    """Translate LangGraph node updates into SSE events as they happen.

    Reliability guards:
      * LangGraph `recursion_limit` (set in `config`) bounds the agent<->tools
        loop; a runaway loop raises and is surfaced by the caller as an `error`.
      * `timeout` is an overall wall-clock budget for the turn, applied per
        step via asyncio.wait_for, so a hung node (e.g. a stuck model call)
        can't block forever — it emits a `timeout` error and ends the turn.
    """
    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout
    agen = graph.astream(payload, config=config, context=context,
                         stream_mode="updates").__aiter__()
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            yield _sse("error", {"message": "turn timed out", "kind": "timeout"})
            return
        try:
            chunk = await asyncio.wait_for(agen.__anext__(), timeout=remaining)
        except StopAsyncIteration:
            return
        except asyncio.TimeoutError:
            yield _sse("error", {"message": "turn timed out", "kind": "timeout"})
            return
        if "__interrupt__" in chunk:
            for intr in chunk["__interrupt__"]:
                val = getattr(intr, "value", None)
                if isinstance(val, dict) and val.get("type") == "approval_required":
                    yield _sse("approval_required", val["proposal"])
            continue
        for node, update in chunk.items():
            msgs = (update or {}).get("messages", []) if isinstance(update, dict) else []
            if node == "agent":
                for m in msgs:
                    if isinstance(m, AIMessage) and m.tool_calls:
                        for tc in m.tool_calls:
                            if tc["name"] not in MUTATION_TOOLS:
                                yield _sse("tool_started",
                                           {"tool": tc["name"], "args": tc["args"]})
                    elif isinstance(m, AIMessage) and m.content:
                        yield _sse("message", {"content": m.content})
            elif node in ("tools", "execute", "propose"):
                for m in msgs:
                    if isinstance(m, ToolMessage):
                        try:
                            result = json.loads(m.content)
                        except (json.JSONDecodeError, TypeError):
                            result = {"raw": m.content}
                        tool = getattr(m, "name", None) or (
                            "execute_mutation" if node == "execute" else "proposal")
                        yield _sse("tool_finished", {"tool": tool, "result": result})
            elif node == "auth_reject":
                for m in msgs:
                    if isinstance(m, AIMessage):
                        yield _sse("message", {"content": m.content})



app = create_app()
