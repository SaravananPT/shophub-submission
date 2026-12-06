"""A minimal, spec-ALIGNED SUBSET of A2A (Agent-to-Agent) over HTTP.

This implements a subset of the A2A JSON-RPC surface (protocol 0.3.0):
`message/send` and authenticated `tasks/get`, with an Agent Card at the
well-known path. It is NOT a full A2A implementation — streaming, task
cancellation, push notifications and signed cards are not implemented, and
full-spec compliance is not claimed. See DESIGN.md "A2A: implemented protocol
version, operations & limitations" and tests/test_a2a_sdk_interop.py.

The official `a2a-sdk` 1.4.x is entirely protobuf-backed; wiring it genuinely
means hand-building `a2a_pb2` messages through a lazy, bridged API, which fights
the "explain every line" and "no unnecessary abstraction" constraints of this
task. The assignment explicitly permits the alternative: *"You may use the
a2a-sdk package or hand-roll the envelope."* So this module implements the A2A
wire contract directly:

  * Agent Card served at `/.well-known/agent-card.json`
  * JSON-RPC 2.0 endpoint, method `message/send`
  * Message / Part / Task / Artifact JSON shapes per the A2A schema
  * contextId (conversation thread), taskId, and typed data artifacts

The orchestrator **discovers** the agent by fetching its card and then calling
the card's advertised `url` — it never imports the agent's logic.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any
from urllib.parse import urlparse

import httpx


def _effective_origin(url: str) -> tuple[str | None, str | None, int | None]:
    p = urlparse(url)
    port = p.port or (443 if p.scheme == "https" else 80)
    return (p.scheme, p.hostname, port)

JSONRPC_VERSION = "2.0"
A2A_PROTOCOL_VERSION = "0.3.0"
AGENT_CARD_WELL_KNOWN_PATH = "/.well-known/agent-card.json"
DEFAULT_RPC_PATH = "/"

# Custom JSON-RPC error codes (outside the reserved -32768..-32000 core set
# where sensible); transport/auth problems are JSON-RPC errors, while business
# failures (order not found, bad grant) are returned as data in a Task.
# JSON-RPC 2.0 core codes.
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_INTERNAL = -32603
# A2A task error (spec): TaskNotFoundError.
ERR_TASK_NOT_FOUND = -32001
# Our extension (A2A does not standardise a JSON-RPC auth code).
ERR_UNAUTHENTICATED = -32000


# --------------------------------------------------------------------------- #
# Part / Message / Task builders (A2A JSON shapes)                            #
# --------------------------------------------------------------------------- #
def text_part(text: str) -> dict:
    return {"kind": "text", "text": text}


def data_part(data: dict) -> dict:
    return {"kind": "data", "data": data}


def get_data_part(message_or_artifact: dict) -> dict | None:
    """Return the `data` payload of the first data part, if any.

    Tolerant of malformed input: non-dict messages/parts, non-list `parts`, and
    data parts whose `data` is not an object all yield None rather than raising.
    """
    if not isinstance(message_or_artifact, dict):
        return None
    parts = message_or_artifact.get("parts")
    if not isinstance(parts, list):
        return None
    for part in parts:
        if isinstance(part, dict) and part.get("kind") == "data":
            data = part.get("data")
            return data if isinstance(data, dict) else None
    return None


def make_message(parts: list[dict], *, role: str = "user",
                 context_id: str | None = None, message_id: str | None = None) -> dict:
    msg = {
        "kind": "message",
        "role": role,
        "messageId": message_id or str(uuid.uuid4()),
        "parts": parts,
    }
    if context_id:
        msg["contextId"] = context_id
    return msg


def make_task_result(*, context_id: str | None, artifact_data: dict,
                     artifact_name: str, state: str = "completed",
                     task_id: str | None = None) -> dict:
    """Build a completed A2A Task carrying one typed data artifact."""
    return {
        "kind": "task",
        "id": task_id or str(uuid.uuid4()),
        "contextId": context_id or str(uuid.uuid4()),
        "status": {"state": state},
        "artifacts": [
            {
                "artifactId": str(uuid.uuid4()),
                "name": artifact_name,
                "parts": [data_part(artifact_data)],
            }
        ],
    }


def jsonrpc_result(req_id: Any, result: dict) -> dict:
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "result": result}


def jsonrpc_error(req_id: Any, code: int, message: str, data: Any = None) -> dict:
    err: dict = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": JSONRPC_VERSION, "id": req_id, "error": err}


# --------------------------------------------------------------------------- #
# Agent Card builder                                                          #
# --------------------------------------------------------------------------- #
def build_agent_card(*, name: str, description: str, url: str, version: str,
                     skills: list[dict]) -> dict:
    """A2A Agent Card. `url` is the advertised JSON-RPC endpoint clients call."""
    return {
        "protocolVersion": A2A_PROTOCOL_VERSION,
        "name": name,
        "description": description,
        "url": url,
        "preferredTransport": "JSONRPC",
        "version": version,
        "capabilities": {"streaming": False, "pushNotifications": False},
        "defaultInputModes": ["application/json", "text/plain"],
        "defaultOutputModes": ["application/json"],
        "skills": skills,
    }


def skill(skill_id: str, name: str, description: str,
          examples: list[str] | None = None) -> dict:
    return {
        "id": skill_id,
        "name": name,
        "description": description,
        "tags": ["orders"],
        "examples": examples or [],
    }


# --------------------------------------------------------------------------- #
# Client: discovery + message/send                                            #
# --------------------------------------------------------------------------- #
class A2AError(Exception):
    """Transport- or protocol-level A2A failure (JSON-RPC error or bad reply)."""

    def __init__(self, message: str, *, code: int | None = None):
        super().__init__(message)
        self.code = code


class A2AClient:
    """Discovers a remote agent from its card and calls skills over JSON-RPC.

    One shared httpx client, NO default auth header — the bearer is attached
    per call so credentials are request-scoped and never cross users.
    """

    def __init__(self, http: httpx.AsyncClient, base_url: str,
                 *, default_timeout: float = 10.0, retries: int = 2,
                 backoff_base: float = 0.1):
        self._http = http
        self._base_url = base_url.rstrip("/")
        self._card: dict | None = None
        self._default_timeout = default_timeout
        self._retries = retries
        self._backoff_base = backoff_base

    async def _request_with_retry(self, make_request, what: str) -> httpx.Response:
        """Issue an HTTP request with bounded exponential backoff.

        Retries ONLY transient failures — connect/timeout errors and HTTP 5xx —
        because those are the ones a retry can fix. It does NOT retry 4xx (client
        errors) or JSON-RPC business errors. This is safe to retry: read skills
        are naturally idempotent, and the only mutation (`execute_mutation`)
        carries a nonce that the Store API dedups, so a retried mutation never
        double-applies.
        """
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                resp = await make_request()
                if resp.status_code >= 500:
                    last = A2AError(f"{what}: HTTP {resp.status_code}")
                else:
                    return resp
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last = A2AError(f"{what} failed: {e}")
            if attempt < self._retries:
                await asyncio.sleep(self._backoff_base * (2 ** attempt))
        raise last if last else A2AError(f"{what} failed")

    @staticmethod
    def _safe_json(resp: httpx.Response, what: str):
        """Parse a response body as JSON, turning malformed JSON into a
        controlled A2AError instead of a raw ValueError/JSONDecodeError."""
        try:
            return resp.json()
        except ValueError as e:
            raise A2AError(f"{what}: malformed JSON response") from e

    @staticmethod
    def _validate_card(card) -> dict:
        """Validate the required Agent Card fields and endpoint URL shape."""
        if not isinstance(card, dict):
            raise A2AError("agent card is not a JSON object")
        for field in ("name", "url", "skills"):
            if field not in card:
                raise A2AError(f"agent card missing required field {field!r}")
        url = card["url"]
        parsed = urlparse(url if isinstance(url, str) else "")
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise A2AError(f"agent card has an invalid endpoint url {url!r}")
        if not isinstance(card["skills"], list):
            raise A2AError("agent card 'skills' must be a list")
        return card

    async def fetch_agent_card(self) -> dict:
        """GET the well-known Agent Card, validate it, and cache it."""
        if self._card is None:
            resp = await self._request_with_retry(
                lambda: self._http.get(self._base_url + AGENT_CARD_WELL_KNOWN_PATH,
                                       timeout=self._default_timeout),
                "agent discovery")
            try:
                resp.raise_for_status()
            except httpx.HTTPError as e:
                raise A2AError(f"agent discovery failed: {e}") from e
            self._card = self._validate_card(self._safe_json(resp, "agent discovery"))
        return self._card

    @property
    def cached_card(self) -> dict | None:
        return self._card

    async def call_skill(self, skill_name: str, args: dict, *, bearer: str,
                         context_id: str | None = None,
                         correlation_id: str | None = None,
                         timeout: float | None = None) -> dict:
        """Invoke one remote skill; return the artifact's data payload."""
        card = await self.fetch_agent_card()
        endpoint = card["url"]  # discovered, not hard-coded
        # Trust check: only forward the bearer to an endpoint on the SAME origin
        # as the configured, trusted agent service. A card advertising a foreign
        # URL must not be able to exfiltrate the caller's credential.
        if _effective_origin(endpoint) != _effective_origin(self._base_url):
            raise A2AError(
                f"agent card advertised an untrusted endpoint {endpoint!r}; "
                f"refusing to forward credentials")

        message = make_message(
            [data_part({"skill": skill_name, "args": args})],
            context_id=context_id,
        )
        request_id = str(uuid.uuid4())
        payload = {
            "jsonrpc": JSONRPC_VERSION,
            "id": request_id,
            "method": "message/send",
            "params": {"message": message, "metadata": {}},
        }
        if correlation_id:
            payload["params"]["metadata"]["correlationId"] = correlation_id

        headers = {"Authorization": f"Bearer {bearer}"}
        if correlation_id:
            headers["X-Correlation-Id"] = correlation_id

        resp = await self._request_with_retry(
            lambda: self._http.post(endpoint, json=payload, headers=headers,
                                    timeout=timeout or self._default_timeout),
            f"A2A call to {skill_name}")
        try:
            resp.raise_for_status()      # non-retriable 4xx -> surface as error
        except httpx.HTTPError as e:
            raise A2AError(f"A2A call to {skill_name} failed: {e}") from e

        body = self._safe_json(resp, f"A2A call to {skill_name}")
        # --- JSON-RPC response envelope validation (controlled errors) ---
        if not isinstance(body, dict):
            raise A2AError("A2A response is not a JSON-RPC object")
        if body.get("jsonrpc") != JSONRPC_VERSION:
            raise A2AError(f"A2A response has wrong jsonrpc version {body.get('jsonrpc')!r}")
        if body.get("id") != request_id:
            raise A2AError("A2A response id does not match the request id")
        if ("result" in body) == ("error" in body):
            raise A2AError("A2A response must contain exactly one of result/error")

        if "error" in body:
            err = body["error"] if isinstance(body["error"], dict) else {}
            raise A2AError(err.get("message", "A2A error"), code=err.get("code"))

        task = body.get("result")
        if not isinstance(task, dict):
            raise A2AError("A2A result is not a task object")
        artifacts = task.get("artifacts")
        if not isinstance(artifacts, list) or not artifacts:
            raise A2AError("A2A task returned no artifacts")
        if not isinstance(artifacts[0], dict):
            raise A2AError("A2A artifact is malformed")
        data = get_data_part(artifacts[0])
        if not isinstance(data, dict):
            raise A2AError("A2A artifact had no valid data part")
        return data
