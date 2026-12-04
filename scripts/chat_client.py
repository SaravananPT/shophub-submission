#!/usr/bin/env python
"""Minimal SSE chat client — demonstrates genuine incremental streaming.

Usage:
    uv run python scripts/chat_client.py "which paid orders are older than 3 days?"
    TOKEN=... ORCH=http://localhost:8002 uv run python scripts/chat_client.py "refund order 1004"

Env: ORCH (default http://localhost:8002), TOKEN (default demo merchant A).
Prints each SSE event as it arrives. If an approval is required, prints the
exact approve/reject curl commands.
"""

from __future__ import annotations

import json
import os
import sys

import httpx

ORCH = os.getenv("ORCH", "http://localhost:8002")
TOKEN = os.getenv("TOKEN", "demo-merchant-a-token-local-only")


def main() -> None:
    message = " ".join(sys.argv[1:]) or "look up order 1001"
    headers = {"Authorization": f"Bearer {TOKEN}"}
    conv_id = None
    with httpx.Client(timeout=60) as client:
        with client.stream("POST", f"{ORCH}/chat",
                           json={"message": message}, headers=headers) as r:
            event = None
            for line in r.iter_lines():
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    data = json.loads(line.split(":", 1)[1].strip())
                    print(f"[{event}] {json.dumps(data)}")
                    if event == "conversation":
                        conv_id = data["conversation_id"]
                    if event == "approval_required":
                        pid = data["proposal_id"]
                        print("\n--- approval required ---")
                        print(f"curl -XPOST {ORCH}/chat/{conv_id}/approve "
                              f"-H 'Authorization: Bearer {TOKEN}' "
                              f"-H 'Content-Type: application/json' "
                              f"-d '{{\"proposal_id\":\"{pid}\"}}'")
                        print(f"curl -XPOST {ORCH}/chat/{conv_id}/reject "
                              f"-H 'Authorization: Bearer {TOKEN}' "
                              f"-H 'Content-Type: application/json' "
                              f"-d '{{\"proposal_id\":\"{pid}\"}}'")


if __name__ == "__main__":
    main()
