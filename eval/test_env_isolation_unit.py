"""Test ortam izolasyonu (.env / LLM_* temizliği) ve gerçek ağ/Ollama engeli birim testleri."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import clean_subprocess_env, install_test_isolation, strip_llm_env  # noqa: E402

install_test_isolation()

import config  # noqa: E402
import llm  # noqa: E402


class TestEnvIsolationAndNetworkGuards(unittest.TestCase):
    def test_config_defaults_isolated_from_dotenv_and_external_env(self):
        self.assertEqual(os.environ.get("MABQ_DISABLE_DOTENV"), "1")
        self.assertEqual(config.LLM_PROVIDER, "ollama")
        self.assertEqual(config.MODEL, "qwen3:8b")
        self.assertEqual(config.LLM_API_KEY, "")
        self.assertEqual(config.ACTIVE_LLM_PRESET, "")

    def test_strip_llm_env_removes_all_llm_provider_and_tracing_keys(self):
        dirty = {
            "PATH": "/usr/bin",
            "LLM_PRESET": "nvidia3",
            "LLM_PREPARE_PRESET": "ds-flash",
            "LLM_PROVIDER": "openai_compat",
            "LLM_API_KEY": "sk-dirty",
            "NVIDIA_API_KEY": "nvapi-dirty",
            "DEEPSEEK_API_KEY": "sk-ds-dirty",
            "LANGSMITH_TRACING": "true",
            "LANGSMITH_API_KEY": "ls-dirty",
            "CUSTOM_APP_VAR": "keep_me",
        }
        cleaned = strip_llm_env(dirty)
        self.assertEqual(cleaned.get("PATH"), "/usr/bin")
        self.assertEqual(cleaned.get("CUSTOM_APP_VAR"), "keep_me")
        self.assertEqual(cleaned.get("MABQ_DISABLE_DOTENV"), "1")
        for blocked in (
            "LLM_PRESET",
            "LLM_PREPARE_PRESET",
            "LLM_PROVIDER",
            "LLM_API_KEY",
            "NVIDIA_API_KEY",
            "DEEPSEEK_API_KEY",
            "LANGSMITH_TRACING",
            "LANGSMITH_API_KEY",
        ):
            self.assertNotIn(blocked, cleaned)

    def test_subprocess_ignores_synthetic_dotenv_and_dirty_parent_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Geçici dizinde sahte .env oluştur; gerçek proje .env dosyasına dokunulmaz
            (Path(tmp) / ".env").write_text(
                "LLM_PRESET=nvidia3\n"
                "LLM_PREPARE_PRESET=ds-flash\n"
                "NVIDIA_API_KEY=nvapi-synthetic-secret\n"
                "DEEPSEEK_API_KEY=sk-synthetic-secret\n",
                encoding="utf-8",
            )
            env = clean_subprocess_env()
            env["PYTHONPATH"] = str(ROOT)
            code = (
                "import json, config; "
                "print(json.dumps({'provider': config.LLM_PROVIDER, "
                "'model': config.MODEL, 'preset': config.ACTIVE_LLM_PRESET, "
                "'api_key': config.LLM_API_KEY}))"
            )
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn('"provider": "ollama"', proc.stdout)
            self.assertIn('"model": "qwen3:8b"', proc.stdout)
            self.assertIn('"preset": ""', proc.stdout)
            self.assertIn('"api_key": ""', proc.stdout)

    def test_unmocked_ollama_call_fails_immediately_with_assertion_error(self):
        with patch.multiple(config, LLM_PROVIDER="ollama", MODEL="qwen3:8b", NUM_CTX=6144):
            with self.assertRaises(AssertionError) as ctx:
                llm.chat("hello")
        self.assertIn("Real Ollama call blocked", str(ctx.exception))

    def test_unmocked_http_call_fails_immediately_with_assertion_error(self):
        with patch.multiple(
            config,
            LLM_PROVIDER="openai_compat",
            MODEL="nvidia/nemotron-3.5-lightning-30b-a3b",
            LLM_BASE_URL="https://example.invalid/v1",
            LLM_API_KEY="sk-fake-guard-test",
            LLM_REQUEST_DELAY_SEC=0.0,
        ):
            with self.assertRaises(AssertionError) as ctx:
                llm.chat("hello")
        self.assertIn("Real HTTP call blocked", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
