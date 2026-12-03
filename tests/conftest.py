"""Shared pytest fixtures. All tests run with no API key and no network."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from store_api.app import create_app
from store_api.config import load_config
from store_api.data import build_state


@pytest.fixture
def config():
    return load_config()


@pytest.fixture
def tokens(config):
    return {
        "a": config.merchant_a_token,
        "b": config.merchant_b_token,
        "none": config.no_merchant_token,
    }


@pytest.fixture
def state(config):
    # Fresh, fully-seeded state per test keeps mutation cases isolated.
    return build_state(config)


@pytest.fixture
def client(state):
    return TestClient(create_app(state))


@pytest.fixture
def auth():
    def _auth(token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    return _auth
