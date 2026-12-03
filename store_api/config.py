"""Environment-based configuration for the mock store.

The three bearer tokens are *demonstration* credentials: they only unlock the
in-memory mock. Defaults are intentionally obvious placeholders and can be
overridden via environment variables (see `.env.example`). Tests read the same
defaults so they run with no `.env` and no API key.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

# Clearly-fake local defaults. Not secrets; overridable via env.
_DEFAULT_MERCHANT_A_TOKEN = "demo-merchant-a-token-local-only"
_DEFAULT_MERCHANT_B_TOKEN = "demo-merchant-b-token-local-only"
_DEFAULT_NO_MERCHANT_TOKEN = "demo-no-merchant-token-local-only"


@dataclass(frozen=True)
class StoreConfig:
    merchant_a_token: str
    merchant_b_token: str
    no_merchant_token: str


def load_config() -> StoreConfig:
    """Build config from the environment, falling back to demo defaults."""
    return StoreConfig(
        merchant_a_token=os.getenv("STORE_MERCHANT_A_TOKEN", _DEFAULT_MERCHANT_A_TOKEN),
        merchant_b_token=os.getenv("STORE_MERCHANT_B_TOKEN", _DEFAULT_MERCHANT_B_TOKEN),
        no_merchant_token=os.getenv("STORE_NO_MERCHANT_TOKEN", _DEFAULT_NO_MERCHANT_TOKEN),
    )
