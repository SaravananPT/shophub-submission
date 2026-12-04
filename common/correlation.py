"""S3: end-to-end correlation ids in structured logs.

A correlation id is generated at the chat API, carried through the runtime
context -> A2A request (metadata + X-Correlation-Id header) -> Store API request,
and logged as structured JSON at each hop so one turn can be traced end to end.

Credentials are never logged here.
"""

from __future__ import annotations

import json
import logging
import uuid

logger = logging.getLogger("shophub")

CORRELATION_HEADER = "X-Correlation-Id"


def new_correlation_id() -> str:
    return f"corr-{uuid.uuid4().hex[:12]}"


def log_event(service: str, event: str, correlation_id: str | None = None,
              **fields) -> None:
    """Emit one structured log line. Never pass secrets in `fields`."""
    logger.info(json.dumps({
        "service": service, "event": event,
        "correlationId": correlation_id, **fields,
    }))
