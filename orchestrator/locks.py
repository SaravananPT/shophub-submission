"""One per-thread lock registry shared by chat execution and approval/rejection.

A single policy: all operations on a given conversation thread (a chat turn, an
approve, a reject) serialize on the same lock, so same-thread requests can't
race or interleave checkpoint writes. Different threads use different locks and
run concurrently.
"""

from __future__ import annotations

import asyncio

_locks: dict[str, asyncio.Lock] = {}


def thread_lock(thread_id: str) -> asyncio.Lock:
    return _locks.setdefault(thread_id, asyncio.Lock())
