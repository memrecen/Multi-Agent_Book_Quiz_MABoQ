"""Birim testleri için .env / LLM_* ortam izolasyonu ve gerçek ağ/Ollama çağrı kilidi."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Mapping

_ENV_PREFIXES: tuple[str, ...] = ("LLM_", "LANGSMITH_", "LANGCHAIN_")
_ENV_EXACT: frozenset[str] = frozenset({
    "NVIDIA_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
})

_GUARDS_INSTALLED = False


def _is_blocked_env_key(key: str) -> bool:
    upper = key.upper()
    return upper in _ENV_EXACT or any(upper.startswith(p) for p in _ENV_PREFIXES)


def strip_llm_env(env: Mapping[str, str]) -> dict[str, str]:
    """Verilen ortam sözlüğünden LLM/API/LangSmith değişkenlerini temizle ve .env yüklemesini kapat."""
    cleaned = {k: v for k, v in env.items() if not _is_blocked_env_key(k)}
    cleaned["MABQ_DISABLE_DOTENV"] = "1"
    return cleaned


def clean_subprocess_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """Alt süreç (CLI) testleri için .env ve dış LLM_* değişkenlerinden arındırılmış env döndür."""
    env = strip_llm_env(os.environ)
    if extra:
        env.update(extra)
    return env


def _blocked_ollama_call(*args, **kwargs):
    raise AssertionError(
        "Real Ollama call blocked during unit tests. Mock ollama.chat or llm.chat explicitly."
    )


def _blocked_http_call(*args, **kwargs):
    raise AssertionError(
        "Real HTTP call blocked during unit tests. Mock httpx.post, llm._get_http_client, or llm.chat explicitly."
    )


def install_network_guards() -> None:
    """Mocklanmamış gerçek Ollama veya httpx ağ çağrılarında testi anında düşür."""
    global _GUARDS_INSTALLED
    if _GUARDS_INSTALLED:
        return

    import ollama

    ollama.chat = _blocked_ollama_call
    if hasattr(ollama, "Client"):
        ollama.Client.chat = _blocked_ollama_call

    try:
        import httpx
    except ImportError:
        httpx = None

    if httpx is not None:
        httpx.post = _blocked_http_call
        httpx.request = _blocked_http_call
        httpx.Client.send = _blocked_http_call
        httpx.AsyncClient.send = _blocked_http_call

    _GUARDS_INSTALLED = True


def install_test_isolation() -> None:
    """Mevcut süreçte .env ve dış LLM_* değişkenlerini temizle, config'i sıfırla ve ağ kilidini kur."""
    for key in list(os.environ.keys()):
        if _is_blocked_env_key(key):
            os.environ.pop(key, None)
    os.environ["MABQ_DISABLE_DOTENV"] = "1"

    if "config" in sys.modules:
        importlib.reload(sys.modules["config"])

    install_network_guards()
