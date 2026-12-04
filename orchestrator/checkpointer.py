"""Checkpointer factory. Selects the saver from DATABASE_URL:

  * postgres://...  -> AsyncPostgresSaver   (production / docker-compose)
  * sqlite:///path  -> AsyncSqliteSaver     (offline default; durable file)
  * anything else   -> InMemorySaver        (ephemeral)

All are opened as async context managers so the connection lifecycle is tied to
the orchestrator process — a restart reopens the same durable store and the
conversation (and any pending approval interrupt) is still there.
"""

from __future__ import annotations

from contextlib import asynccontextmanager


def _sqlite_path(url: str) -> str:
    return url.replace("sqlite:///", "").replace("sqlite://", "") or ":memory:"


@asynccontextmanager
async def open_checkpointer(database_url: str):
    if database_url.startswith("postgres"):
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(database_url) as cp:
            await cp.setup()
            yield cp
    elif database_url.startswith("sqlite"):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(_sqlite_path(database_url)) as cp:
            yield cp
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
