"""HMAC-signed approval grants.

A grant authorizes exactly one mutation. The signature proves authenticity,
integrity and binding of the grant's fields — it does NOT by itself prevent
replay; single-use is enforced downstream (orchestrator at-most-once resume +
Store API idempotency keyed by the grant nonce). See DESIGN.md.

Grant wire format:  base64url(json(payload)) + "." + hex(hmac_sha256(payload))
Bound payload fields: proposal_id, thread_id, merchant_id, user_id, order_id,
action, amount, currency, plus a unique `nonce` and an `exp` timestamp.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
import uuid


class GrantError(Exception):
    """A grant is malformed, mis-signed, expired, or fails a binding check."""


GRANT_BOUND_FIELDS = (
    "proposal_id", "thread_id", "merchant_id", "user_id",
    "order_id", "action", "amount", "currency", "current_status",
    "target_status",
)


def deterministic_proposal_id(thread_id: str, order_id: int, action: str,
                              tool_call_id: str) -> str:
    """Stable id so re-running the propose node (on resume) yields the same id."""
    raw = f"{thread_id}|{order_id}|{action}|{tool_call_id}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def stable_nonce(proposal_id: str, key: str) -> str:
    """Deterministic idempotency nonce bound to one proposal.

    Every approval attempt for the SAME proposal mints a grant with the SAME
    nonce, which is forwarded to the Store API as the Idempotency-Key. So a
    mutation whose response was lost can be retried and will *dedupe* to the
    original recorded result instead of applying a second financial action or
    being misreported as a failure. Keyed by the signing secret so the nonce is
    unguessable (a client can't pre-compute another proposal's idempotency key).
    """
    return hmac.new(key.encode(), f"nonce:{proposal_id}".encode(),
                    hashlib.sha256).hexdigest()


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sign(body: bytes, key: str) -> str:
    return hmac.new(key.encode(), body, hashlib.sha256).hexdigest()


def mint_grant(proposal: dict, key: str, *, ttl_seconds: int,
               nonce: str | None = None) -> tuple[str, str]:
    """Return (grant_token, nonce). Binds exactly the proposal's fields."""
    nonce = nonce or uuid.uuid4().hex
    payload = {f: proposal[f] for f in GRANT_BOUND_FIELDS}
    payload["nonce"] = nonce
    payload["exp"] = int(time.time()) + ttl_seconds
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"{_b64e(body)}.{_sign(body, key)}", nonce


def verify_grant(token: str, key: str) -> dict:
    """Verify signature + expiry; return the payload. Raise GrantError otherwise."""
    try:
        body_b64, sig = token.rsplit(".", 1)
        body = _b64d(body_b64)
    except Exception as e:  # malformed structure/base64
        raise GrantError("malformed grant") from e
    if not hmac.compare_digest(_sign(body, key), sig):
        raise GrantError("bad signature")
    payload = json.loads(body)
    if int(payload.get("exp", 0)) < int(time.time()):
        raise GrantError("expired")
    return payload
