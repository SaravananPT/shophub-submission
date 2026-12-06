"""Checkpointer factory. Selects the saver from DATABASE_URL:

  * postgres://...  -> AsyncPostgresSaver over a health-checked pool
  * sqlite:///path  -> AsyncSqliteSaver     (offline default; durable file)
  * anything else   -> InMemorySaver        (ephemeral)

All are opened as async context managers so the connection lifecycle is tied to
the orchestrator process — a restart reopens the same durable store and the
conversation (and any pending approval interrupt) is still there.

Postgres uses a CONNECTION POOL with a liveness check rather than one long-lived
connection: if Postgres restarts (failover / maintenance), a stale connection is
detected and replaced on checkout, so the orchestrator SELF-HEALS and keeps
serving instead of failing every request with "the connection is closed" until
it too is restarted. The checkpoint data itself lives in the durable Postgres
volume and is unaffected either way.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

# LangGraph's AsyncPostgresSaver requires these per-connection settings
# (autocommit + no server-side prepared-statement caching across the pool).
_PG_CONN_KWARGS = {"autocommit": True, "prepare_threshold": 0}


def _sqlite_path(url: str) -> str:
    return url.replace("sqlite:///", "").replace("sqlite://", "") or ":memory:"


@asynccontextmanager
async def open_checkpointer(database_url: str):
    if database_url.startswith("postgres"):
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        from psycopg_pool import AsyncConnectionPool

        # check=check_connection validates (and recycles) a connection on
        # checkout, so a connection killed by a Postgres restart is transparently
        # replaced rather than handed out dead.
        async with AsyncConnectionPool(
            conninfo=database_url, min_size=1, max_size=10, open=False,
            kwargs=_PG_CONN_KWARGS, check=AsyncConnectionPool.check_connection,
        ) as pool:
            await pool.open(wait=True)
            cp = AsyncPostgresSaver(pool)
            await cp.setup()
            yield cp
    elif database_url.startswith("sqlite"):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(_sqlite_path(database_url)) as cp:
            yield cp
    else:
        from langgraph.checkpoint.memory import InMemorySaver

        yield InMemorySaver()
