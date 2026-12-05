"""One factory so the chat model provider is swappable by configuration.

Providers:
  * "fake"   -> ScriptedFakeChatModel (default; no API key, used by tests/eval)
  * "gemini" -> ChatGoogleGenerativeAI (real path; needs GOOGLE_API_KEY)
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel

from common.fake_llm import build_default_fake
from common.settings import Settings, load_settings


def get_chat_model(settings: Settings | None = None) -> BaseChatModel:
    settings = settings or load_settings()
    provider = settings.llm_provider.lower()

    if provider == "fake":
        return build_default_fake()

    if provider == "gemini":
        # Imported lazily so the fake path never requires the Google SDK/key.
        from langchain_google_genai import ChatGoogleGenerativeAI

        # temperature=0 for determinism. Note: newer Gemini flash models use
        # fixed sampling defaults and may ignore this — we still request it, and
        # determinism in tests comes from the fake LLM, not the real model.
        return ChatGoogleGenerativeAI(model=settings.gemini_model, temperature=0)

    raise ValueError(f"Unknown LLM_PROVIDER: {settings.llm_provider!r}")
