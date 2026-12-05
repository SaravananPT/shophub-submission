"""S3: end-to-end correlation ids in structured logs.

A correlation id is generated at the chat API, carried through the runtime
context -> A2A request (metadata + X-Correlation-Id header) -> Store API request,
and logged as structured JSON at each hop so one turn can be traced end to end.

Credentials are never logged here.
"""

from __future__ import annotations

import json
import logging
import sys
import uuid

logger = logging.getLogger("shophub")

CORRELATION_HEADER = "X-Correlation-Id"

_configured = False


def configure_logging(level: int = logging.INFO) -> None:
    """Make the 'shophub' logger actually emit in normal runtime.

    The logger is otherwise unconfigured (NOTSET) and inherits root's WARNING
    level with no handler, so `log_event`'s INFO records are dropped under
    uvicorn/Docker (they only appeared under pytest's `caplog`, which forces the
    level). This attaches ONE stdout handler at INFO, exactly once (idempotent).

    The record message is already a JSON string, so the formatter emits it
    verbatim — structured JSON, one line per event. `propagate` is left True:
    root has no handler in our runtime (uvicorn configures only its own
    loggers), so there is no duplicate emission, and pytest's `caplog` still
    captures via propagation. Root and uvicorn logging are left untouched.
    """
    global _configured
    if _configured:
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(level)
    _configured = True


def new_correlation_id() -> str:
    return f"corr-{uuid.uuid4().hex[:12]}"


def log_event(service: str, event: str, correlation_id: str | None = None,
              **fields) -> None:
    """Emit one structured log line. Never pass secrets in `fields`."""
    logger.info(json.dumps({
        "service": service, "event": event,
        "correlationId": correlation_id, **fields,
    }))
