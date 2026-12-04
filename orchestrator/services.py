"""App-level infrastructure singletons (stateless w.r.t. the caller).

These hold NO credentials — the bearer token is request-scoped and travels
through the LangGraph runtime context, never here.
"""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from common.a2a import A2AClient


@dataclass
class Services:
    http: httpx.AsyncClient
    a2a_client: A2AClient
    store_url: str


_services: Services | None = None


def init_services(http: httpx.AsyncClient, a2a_client: A2AClient, store_url: str) -> Services:
    global _services
    _services = Services(http=http, a2a_client=a2a_client, store_url=store_url.rstrip("/"))
    return _services


def get_services() -> Services:
    if _services is None:
        raise RuntimeError("services not initialised")
    return _services
