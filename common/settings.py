"""Environment-based configuration for the agent and orchestrator services.

Credentials (bearer tokens) are NEVER read from here — they arrive per request.
The only secret here is the approval-grant signing key, shared solely between
the orchestrator (minter) and the Orders Agent (verifier).
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    store_api_url: str
    orders_agent_url: str
    database_url: str
    approval_signing_key: str
    llm_provider: str          # "fake" | "gemini"
    gemini_model: str
    grant_ttl_seconds: int
    graph_turn_timeout: float  # overall wall-clock budget per chat turn (s)
    # USD per 1M tokens — config, not a live fetch (no vendor price API).
    price_input_per_1m: float
    price_output_per_1m: float
    # Max history messages sent to the model (<=0 disables trimming). Full
    # history always stays in the checkpoint; this only bounds model input.
    max_history_messages: int


def load_settings() -> Settings:
    return Settings(
        store_api_url=os.getenv("STORE_API_URL", "http://localhost:8000"),
        orders_agent_url=os.getenv("ORDERS_AGENT_URL", "http://localhost:8001"),
        # Default to a local sqlite file so the stack and tests run with no
        # Postgres daemon; docker-compose sets a postgres:// URL.
        database_url=os.getenv("DATABASE_URL", "sqlite:///./shophub_checkpoints.sqlite"),
        # Dev-only default; docker-compose / .env override it. Not a real secret.
        approval_signing_key=os.getenv("APPROVAL_SIGNING_KEY", "dev-grant-signing-key-local-only"),
        llm_provider=os.getenv("LLM_PROVIDER", "fake"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        grant_ttl_seconds=int(os.getenv("GRANT_TTL_SECONDS", "300")),
        graph_turn_timeout=float(os.getenv("GRAPH_TURN_TIMEOUT", "60")),
        price_input_per_1m=float(os.getenv("PRICE_INPUT_PER_1M", "0")),
        price_output_per_1m=float(os.getenv("PRICE_OUTPUT_PER_1M", "0")),
        max_history_messages=int(os.getenv("MAX_HISTORY_MESSAGES", "40")),
    )
