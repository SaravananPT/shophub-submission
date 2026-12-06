"""P1 (enhancement): A2A client-side response validation.

The client must turn every malformed/invalid agent response into a controlled
A2AError, never an uncaught exception. Driven with httpx.MockTransport.
"""

from __future__ import annotations

import json

import httpx
import pytest

from common import a2a as A
from common.a2a import A2AClient, A2AError

GOOD_CARD = {"protocolVersion": "0.3.0", "name": "x", "url": "http://agent/", "skills": []}


def _client(handler):
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return http, A2AClient(http, "http://agent", retries=0)


def _card_then(rpc_response):
    def handler(request):
        if request.url.path == A.AGENT_CARD_WELL_KNOWN_PATH:
            return httpx.Response(200, json=GOOD_CARD)
        return rpc_response(request)
    return handler


async def _expect_a2a_error(handler, match=None):
    http, client = _client(handler)
    try:
        with pytest.raises(A2AError) as ei:
            await client.call_skill("lookup_order", {"id": 1}, bearer="t", context_id="c")
        if match:
            assert match in str(ei.value).lower()
    finally:
        await http.aclose()


# ---- Agent Card validation ---------------------------------------------- #
async def test_card_malformed_json():
    http, client = _client(lambda r: httpx.Response(200, content=b"{not json"))
    try:
        with pytest.raises(A2AError) as ei:
            await client.fetch_agent_card()
        assert "malformed json" in str(ei.value).lower()
    finally:
        await http.aclose()


@pytest.mark.parametrize("card", [
    {"name": "x", "skills": []},                              # missing url
    {"url": "http://a/", "skills": []},                        # missing name
    {"name": "x", "url": "http://a/"},                          # missing skills
    {"name": "x", "url": "ftp://a/", "skills": []},             # bad scheme
    {"name": "x", "url": "not-a-url", "skills": []},            # no netloc
    {"name": "x", "url": "http://a/", "skills": "nope"},        # skills not list
    ["not", "an", "object"],                                    # not an object
])
async def test_card_invalid_fields(card):
    http, client = _client(lambda r: httpx.Response(200, json=card))
    try:
        with pytest.raises(A2AError):
            await client.fetch_agent_card()
    finally:
        await http.aclose()


# ---- JSON-RPC response envelope validation ------------------------------ #
async def test_rpc_malformed_json():
    await _expect_a2a_error(_card_then(lambda r: httpx.Response(200, content=b"{bad")),
                            "malformed json")


async def test_rpc_wrong_jsonrpc_version():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "1.0", "id": rid, "result": {}})
    await _expect_a2a_error(_card_then(rpc), "jsonrpc version")


async def test_rpc_id_mismatch():
    def rpc(r):
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": "WRONG", "result": {}})
    await _expect_a2a_error(_card_then(rpc), "id does not match")


async def test_rpc_missing_result_and_error():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid})
    await _expect_a2a_error(_card_then(rpc), "exactly one of result/error")


async def test_rpc_both_result_and_error():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
                                         "result": {}, "error": {"message": "x"}})
    await _expect_a2a_error(_card_then(rpc), "exactly one of result/error")


async def test_rpc_error_envelope_raises():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
                                         "error": {"code": -32601, "message": "nope"}})
    http, client = _client(_card_then(rpc))
    try:
        with pytest.raises(A2AError) as ei:
            await client.call_skill("lookup_order", {"id": 1}, bearer="t", context_id="c")
        assert ei.value.code == -32601
    finally:
        await http.aclose()


async def test_rpc_result_not_task_object():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid, "result": "nope"})
    await _expect_a2a_error(_card_then(rpc), "not a task object")


async def test_rpc_no_artifacts():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
                                         "result": {"artifacts": []}})
    await _expect_a2a_error(_card_then(rpc), "no artifacts")


async def test_rpc_artifact_no_data_part():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
            "result": {"artifacts": [{"parts": [{"kind": "text", "text": "hi"}]}]}})
    await _expect_a2a_error(_card_then(rpc), "no valid data part")


async def test_rpc_invalid_data_part_type():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rid,
            "result": {"artifacts": [{"parts": [{"kind": "data", "data": "not-an-object"}]}]}})
    await _expect_a2a_error(_card_then(rpc), "no valid data part")


async def test_rpc_body_not_object():
    def rpc(r):
        return httpx.Response(200, json=["not", "an", "object"])
    await _expect_a2a_error(_card_then(rpc), "not a json-rpc object")


# ---- Happy path still works --------------------------------------------- #
async def test_valid_response_passes():
    def rpc(r):
        rid = json.loads(r.content)["id"]
        task = A.make_task_result(context_id="c", artifact_data={"ok": True}, artifact_name="r")
        return httpx.Response(200, json=A.jsonrpc_result(rid, task))
    http, client = _client(_card_then(rpc))
    try:
        out = await client.call_skill("lookup_order", {"id": 1}, bearer="t", context_id="c")
        assert out == {"ok": True}
    finally:
        await http.aclose()
