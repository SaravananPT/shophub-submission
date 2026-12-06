"""P1 (server side): the Orders Agent returns CONTROLLED JSON-RPC errors for
malformed requests, never an uncaught 500/stack trace.

Complements tests/test_a2a_client_validation.py (which hardens the client
against malformed *responses*). Here we post raw, deliberately-broken JSON-RPC
*requests* and assert the agent replies with the right controlled error code.

Design note on the error/data split (deliberate, documented in common/a2a.py):
  * PROTOCOL faults (bad JSON, bad envelope, missing bearer, unknown method,
    missing params) -> JSON-RPC *error* objects;
  * SEMANTIC/business faults (unknown skill, bad skill args, order not found)
    -> a successful Task whose artifact carries {ok: False, ...} as *data*,
    so the model can reason about them and the graph degrades gracefully.
"""

from __future__ import annotations

import httpx
import pytest

from common.a2a import (
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    ERR_UNAUTHENTICATED,
    JSONRPC_VERSION,
    get_data_part,
)
from orders_agent.server import create_app as agent_app
from store_api.app import create_app as store_app
from store_api.data import build_state
from tests.live_servers import LiveServer


@pytest.fixture
def agent(config):
    store = LiveServer(store_app(build_state(config))).start()
    ag = LiveServer(agent_app(store_url=store.base_url)).start()
    yield ag
    ag.stop()
    store.stop()


def _auth(tokens):
    return {"Authorization": f"Bearer {tokens['a']}"}


def _skill_msg(skill, args=None):
    return {"jsonrpc": JSONRPC_VERSION, "id": "r1", "method": "message/send",
            "params": {"message": {"parts": [{"kind": "data",
                       "data": {"skill": skill, "args": args or {}}}]}}}


async def _post(agent, json=None, content=None, headers=None):
    async with httpx.AsyncClient() as http:
        return await http.post(agent.base_url + "/", json=json, content=content,
                               headers=headers)


# -- PROTOCOL faults -> JSON-RPC error -------------------------------------- #
async def test_non_json_body_is_parse_error(agent, tokens):
    r = await _post(agent, content=b"not json at all", headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_PARSE


async def test_non_object_body_is_invalid_request(agent, tokens):
    r = await _post(agent, json=[1, 2, 3], headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_REQUEST


async def test_wrong_jsonrpc_version_is_invalid_request(agent, tokens):
    r = await _post(agent, json={"jsonrpc": "1.0", "id": "x", "method": "message/send"},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_REQUEST


async def test_non_string_method_is_invalid_request(agent, tokens):
    r = await _post(agent, json={"jsonrpc": JSONRPC_VERSION, "id": "x", "method": 123},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_REQUEST


async def test_non_object_params_is_invalid_params(agent, tokens):
    r = await _post(agent, json={"jsonrpc": JSONRPC_VERSION, "id": "x",
                                 "method": "message/send", "params": "oops"},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_PARAMS


async def test_missing_bearer_is_unauthenticated(agent):
    r = await _post(agent, json=_skill_msg("lookup_order", {"id": 1001}))
    assert r.json()["error"]["code"] == ERR_UNAUTHENTICATED


async def test_unknown_method_is_method_not_found(agent, tokens):
    r = await _post(agent, json={"jsonrpc": JSONRPC_VERSION, "id": "x",
                                 "method": "message/teleport"},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_METHOD_NOT_FOUND


async def test_message_without_data_part_is_invalid_params(agent, tokens):
    r = await _post(agent, json={"jsonrpc": JSONRPC_VERSION, "id": "x",
                                 "method": "message/send",
                                 "params": {"message": {"parts": [
                                     {"kind": "text", "text": "hello"}]}}},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_PARAMS


async def test_non_object_message_is_invalid_params(agent, tokens):
    r = await _post(agent, json={"jsonrpc": JSONRPC_VERSION, "id": "x",
                                 "method": "message/send",
                                 "params": {"message": "not-an-object"}},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_PARAMS


async def test_tasks_get_without_id_is_invalid_params(agent, tokens):
    r = await _post(agent, json={"jsonrpc": JSONRPC_VERSION, "id": "x",
                                 "method": "tasks/get", "params": {}},
                    headers=_auth(tokens))
    assert r.json()["error"]["code"] == ERR_INVALID_PARAMS


# -- SEMANTIC faults -> controlled error-as-data (successful Task) ---------- #
async def test_unknown_skill_is_controlled_error_as_data(agent, tokens):
    r = await _post(agent, json=_skill_msg("drop_database", {"x": 1}),
                    headers=_auth(tokens))
    body = r.json()
    assert "result" in body            # a well-formed Task, not a crash
    data = get_data_part(body["result"]["artifacts"][0])
    assert data["ok"] is False and "unknown skill" in data["error"]


async def test_invalid_skill_args_is_controlled_error_as_data(agent, tokens):
    # lookup_order with no id -> deterministic error-as-data, no exception.
    r = await _post(agent, json=_skill_msg("lookup_order", {}),
                    headers=_auth(tokens))
    body = r.json()
    assert "result" in body
    data = get_data_part(body["result"]["artifacts"][0])
    assert data["ok"] is False and "id" in data["error"]
