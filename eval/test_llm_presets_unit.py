"""İsimli LLM model kısayolları (preset) için ağ/Ollama çağırmayan deterministik birim testleri."""

from __future__ import annotations

import importlib
import io
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import config  # noqa: E402
import prepare_book  # noqa: E402


def _reload_config_with_env(env: dict[str, str]):
    """Diskteki .env dosyasını okumadan verilen ortam değişkenleriyle config'i yeniden yükle."""
    with patch("dotenv.load_dotenv"):
        with patch.dict(os.environ, env, clear=True):
            return importlib.reload(config)


class TestLLMPresetsCatalog(unittest.TestCase):
    def tearDown(self):
        # Test sonrası config'i güvenli varsayılan lokal Ollama durumuna döndür
        _reload_config_with_env({})

    def test_all_presets_resolve_without_hardcoded_secrets(self):
        expected = {
            "local": ("ollama", "", "qwen3:8b", "", 0.0),
            "ds-flash": ("openai_compat", "https://api.deepseek.com/v1", "deepseek-flash", "DEEPSEEK_API_KEY", 0.2),
            "ds-pro": ("openai_compat", "https://api.deepseek.com/v1", "deepseek-v4-pro", "DEEPSEEK_API_KEY", 0.2),
            "nvidia1": ("openai_compat", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-super-vl-120b-a12b", "NVIDIA_API_KEY", 1.6),
            "nvidia2": ("openai_compat", "https://integrate.api.nvidia.com/v1", "deepseek-ai/deepseek-v4.1-flash", "NVIDIA_API_KEY", 1.6),
            "nvidia3": ("openai_compat", "https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-lightning-30b-a3b", "NVIDIA_API_KEY", 1.6),
        }
        self.assertEqual(set(config.LLM_PRESETS.keys()), set(expected.keys()))

        env = {
            "DEEPSEEK_API_KEY": "sk-ds-shared-secret",
            "NVIDIA_API_KEY": "nvapi-shared-secret",
        }
        with patch.dict(os.environ, env, clear=True):
            for name, (provider, base_url, model, key_env, delay) in expected.items():
                # Katalog sözlüğünün içinde şifre/anahtar değeri olmamalı
                self.assertEqual(config.LLM_PRESETS[name]["api_key_env"], key_env)
                self.assertNotIn("api_key", config.LLM_PRESETS[name])

                config.apply_llm_preset(name)
                self.assertEqual(config.LLM_PROVIDER, provider)
                self.assertEqual(config.LLM_BASE_URL, base_url)
                self.assertEqual(config.MODEL, model)
                self.assertEqual(config.LLM_REQUEST_DELAY_SEC, delay)
                self.assertEqual(config.ACTIVE_LLM_PRESET, name)
                if key_env:
                    self.assertEqual(config.LLM_API_KEY, env[key_env])
                else:
                    self.assertEqual(config.LLM_API_KEY, "")

    def test_shared_provider_keys_and_legacy_fallback(self):
        # 1) NVIDIA_API_KEY üç nvidia preset'i arasında paylaşılır
        with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-123", "LLM_API_KEY": "sk-legacy"}, clear=True):
            for p in ("nvidia1", "nvidia2", "nvidia3"):
                config.apply_llm_preset(p)
                self.assertEqual(config.LLM_API_KEY, "nvapi-123")

        # 2) Sağlayıcı anahtarı yoksa prepare profilinde LLM_PREPARE_API_KEY, genel durumda LLM_API_KEY fallback
        with patch.dict(os.environ, {"LLM_PREPARE_API_KEY": "sk-prep-legacy", "LLM_API_KEY": "sk-gen-legacy"}, clear=True):
            config.apply_llm_preset("ds-flash", profile="prepare")
            self.assertEqual(config.LLM_API_KEY, "sk-prep-legacy")
            config.apply_llm_preset("ds-pro")
            self.assertEqual(config.LLM_API_KEY, "sk-gen-legacy")

    def test_llm_preset_overrides_default_ollama_lines_without_conflict(self):
        # .env'deki varsayılan LLM_PROVIDER=ollama ve LLM_MODEL=qwen3:8b satırlarıyla çakışmamalı
        env = {
            "LLM_PROVIDER": "ollama",
            "LLM_MODEL": "qwen3:8b",
            "LLM_PRESET": "nvidia1",
            "NVIDIA_API_KEY": "nvapi-override-ok",
        }
        _reload_config_with_env(env)
        self.assertEqual(config.LLM_PROVIDER, "openai_compat")
        self.assertEqual(config.MODEL, "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertEqual(config.LLM_BASE_URL, "https://integrate.api.nvidia.com/v1")
        self.assertEqual(config.LLM_API_KEY, "nvapi-override-ok")
        self.assertEqual(config.LLM_REQUEST_DELAY_SEC, 1.6)
        self.assertEqual(config.ACTIVE_LLM_PRESET, "nvidia1")

    def test_empty_llm_preset_preserves_legacy_manual_env_behavior(self):
        env = {
            "LLM_PRESET": "",
            "LLM_PROVIDER": "openai_compat",
            "LLM_MODEL": "custom/manual-model",
            "LLM_BASE_URL": "https://example.invalid/v1",
            "LLM_API_KEY": "sk-manual-999",
            "LLM_REQUEST_DELAY_SEC": "0.75",
        }
        _reload_config_with_env(env)
        self.assertEqual(config.LLM_PROVIDER, "openai_compat")
        self.assertEqual(config.MODEL, "custom/manual-model")
        self.assertEqual(config.LLM_BASE_URL, "https://example.invalid/v1")
        self.assertEqual(config.LLM_API_KEY, "sk-manual-999")
        self.assertEqual(config.LLM_REQUEST_DELAY_SEC, 0.75)
        self.assertEqual(config.ACTIVE_LLM_PRESET, "")

    def test_prepare_profile_preset_and_field_override_precedence(self):
        _reload_config_with_env({"LLM_PROVIDER": "ollama", "LLM_MODEL": "qwen3:8b"})
        env = {
            "LLM_PREPARE_PRESET": "ds-flash",
            "DEEPSEEK_API_KEY": "sk-ds-prep",
            "LLM_PREPARE_REQUEST_DELAY_SEC": "0.5",
        }
        with patch.dict(os.environ, env, clear=True):
            applied = config.apply_llm_profile("prepare")
        self.assertTrue(applied)
        self.assertEqual(config.LLM_PROVIDER, "openai_compat")
        self.assertEqual(config.MODEL, "deepseek-flash")
        self.assertEqual(config.LLM_API_KEY, "sk-ds-prep")
        # Tekil LLM_PREPARE_* ince ayarı preset üzerine yazabilmeli
        self.assertEqual(config.LLM_REQUEST_DELAY_SEC, 0.5)

    def test_invalid_preset_raises_value_error_with_valid_list(self):
        with self.assertRaises(ValueError) as ctx:
            config.apply_llm_preset("nvidia9")
        msg = str(ctx.exception)
        self.assertIn("nvidia9", msg)
        for valid_name in ("local", "ds-flash", "ds-pro", "nvidia1", "nvidia2", "nvidia3"):
            self.assertIn(valid_name, msg)


class TestPrepareBookCLIPresets(unittest.TestCase):
    def tearDown(self):
        _reload_config_with_env({})

    def test_cli_preset_overrides_env_prepare_preset_even_if_env_invalid(self):
        # .env'de geçersiz LLM_PREPARE_PRESET olsa bile CLI --preset onu yoksayıp devreye girmeli
        env = {
            "LLM_PREPARE_PRESET": "nvidia9",
            "LLM_PREPARE_TIMEOUT_SEC": "180",
            "NVIDIA_API_KEY": "nvapi-cli-key",
        }
        argv = [
            "prepare_book.py",
            "data/books/__cli_preset_dummy__.txt",
            "--slug",
            "__cli_preset_dummy_slug__",
            "--preset",
            "nvidia1",
            "--analyze-only",
        ]
        seen: dict = {}

        def fake_analyze(book_path, title, **kwargs):
            seen["provider"] = config.LLM_PROVIDER
            seen["model"] = config.MODEL
            seen["base_url"] = config.LLM_BASE_URL
            seen["api_key"] = config.LLM_API_KEY
            seen["delay"] = config.LLM_REQUEST_DELAY_SEC
            seen["timeout"] = config.LLM_TIMEOUT_SEC
            return {"title": title, "chapters": []}

        with patch.dict(os.environ, env, clear=True):
            with patch.object(sys, "argv", argv):
                with patch.object(prepare_book, "analyze_book", side_effect=fake_analyze):
                    with patch.object(Path, "write_text"):
                        with patch.object(Path, "mkdir"):
                            with redirect_stdout(io.StringIO()):
                                prepare_book.main()

        self.assertEqual(seen["provider"], "openai_compat")
        self.assertEqual(seen["model"], "nvidia/nemotron-3.5-super-vl-120b-a12b")
        self.assertEqual(seen["base_url"], "https://integrate.api.nvidia.com/v1")
        self.assertEqual(seen["api_key"], "nvapi-cli-key")
        self.assertEqual(seen["delay"], 1.6)
        self.assertEqual(seen["timeout"], 180.0)

    def test_cli_invalid_preset_exits_cleanly_without_traceback(self):
        argv = [
            "prepare_book.py",
            "data/books/__cli_preset_dummy__.txt",
            "--preset",
            "nvidia9",
            "--analyze-only",
        ]
        err_buf = io.StringIO()
        with patch.dict(os.environ, {}, clear=True):
            with patch.object(sys, "argv", argv):
                with redirect_stderr(err_buf):
                    with self.assertRaises(SystemExit) as cm:
                        prepare_book.main()

        self.assertEqual(cm.exception.code, 1)
        err_text = err_buf.getvalue()
        self.assertIn("ERROR:", err_text)
        self.assertIn("nvidia9", err_text)
        self.assertIn("nvidia1", err_text)
        self.assertNotIn("Traceback", err_text)

    def test_cli_list_presets_works_without_book_path_and_leaks_no_secrets(self):
        secret_nv = "nvapi-SUPER-SECRET-VALUE-999"
        secret_ds = "sk-DEEPSEEK-SUPER-SECRET-888"
        out_buf = io.StringIO()
        with patch.dict(
            os.environ,
            {
                "NVIDIA_API_KEY": secret_nv,
                "DEEPSEEK_API_KEY": "",
                "LLM_PREPARE_PRESET": "nvidia9",  # --list-presets bundan etkilenmemeli
            },
            clear=True,
        ):
            with patch.object(sys, "argv", ["prepare_book.py", "--list-presets"]):
                with redirect_stdout(out_buf):
                    prepare_book.main()

        out = out_buf.getvalue()
        # Sütun başlıkları ve tüm 6 preset görünmeli
        for token in (
            "ad", "sağlayıcı", "model", "delay", "anahtar_değişkeni", "durum",
            "local", "ds-flash", "ds-pro", "nvidia1", "nvidia2", "nvidia3",
            "NVIDIA_API_KEY", "DEEPSEEK_API_KEY", "set", "missing",
        ):
            self.assertIn(token, out)
        # Gizli anahtar değerleri kesinlikle çıktıya sızmamalı
        self.assertNotIn(secret_nv, out)
        self.assertNotIn(secret_ds, out)
        self.assertNotIn("SUPER-SECRET", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
