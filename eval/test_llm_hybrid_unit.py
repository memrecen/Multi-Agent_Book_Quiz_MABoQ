"""Hibrit LLM katmanı (Ollama + OpenAI-uyumlu API) için LLM/ağ çağırmayan birim testleri."""

import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation

install_test_isolation()

import config
import llm
import prepare_book
from eval.run_eval import build_output_path
from schemas import ChapterAnalysis, Evaluation


def _make_response(status_code: int, body: dict | str, headers: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    if isinstance(body, dict):
        resp.json.return_value = body
        resp.text = json.dumps(body)
    else:
        resp.json.side_effect = ValueError("not json")
        resp.text = body
    return resp


class TestHybridLLM(unittest.TestCase):
    def setUp(self):
        # Testler arası pacing ve format/extra_body önbellek durumunu sıfırla
        llm.reset_runtime_caches()

    def _cloud_cfg(self, **overrides):
        base = {
            "LLM_PROVIDER": "openai_compat",
            "MODEL": "meta/llama-3.3-70b-instruct",
            "LLM_BASE_URL": "https://integrate.api.nvidia.com/v1/",
            "LLM_API_KEY": "sk-secret-test-999",
            "LLM_TIMEOUT_SEC": 30.0,
            "LLM_MAX_RETRIES": 3,
            "LLM_BACKOFF_BASE_SEC": 1.0,
            "LLM_BACKOFF_MAX_SEC": 10.0,
            "LLM_REQUEST_DELAY_SEC": 0.0,
            "LLM_JSON_MODE": "auto",
            "LLM_HTTP_REFERER": "",
            "LLM_APP_TITLE": "MABQ",
        }
        base.update(overrides)
        return patch.multiple(config, **base)

    def test_ollama_default_path_preserves_contract(self):
        fake_resp = {"message": {"content": "<think>internal</think>Hello child!"}}
        with patch.multiple(config, LLM_PROVIDER="ollama", MODEL="qwen3:8b", NUM_CTX=6144):
            with patch.object(llm.ollama, "chat", return_value=fake_resp) as mock_ollama:
                out = llm.chat("Hi", system="Sys", json_mode=True, temperature=0.3, think=False)

        self.assertEqual(out, "Hello child!")
        mock_ollama.assert_called_once()
        kwargs = mock_ollama.call_args.kwargs
        self.assertEqual(kwargs["model"], "qwen3:8b")
        self.assertEqual(kwargs["format"], "json")
        self.assertEqual(kwargs["think"], False)
        self.assertEqual(kwargs["options"], {"temperature": 0.3, "num_ctx": 6144})

    def test_openai_compat_success_headers_url_and_strip_think(self):
        ok_body = {
            "choices": [
                {"message": {"content": "<think>step 1</think>Great answer!"}}
            ]
        }
        with self._cloud_cfg(LLM_HTTP_REFERER="https://example.local", LLM_APP_TITLE="MABQ-Test"):
            with patch.object(llm.httpx, "post", return_value=_make_response(200, ok_body)) as mock_post:
                out = llm.chat("Question?", system="Be kind", temperature=0.4)

        self.assertEqual(out, "Great answer!")
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "https://integrate.api.nvidia.com/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer sk-secret-test-999")
        self.assertEqual(kwargs["headers"]["HTTP-Referer"], "https://example.local")
        self.assertEqual(kwargs["headers"]["X-Title"], "MABQ-Test")
        self.assertEqual(kwargs["json"]["model"], "meta/llama-3.3-70b-instruct")
        self.assertEqual(kwargs["json"]["temperature"], 0.4)
        self.assertNotIn("response_format", kwargs["json"])

    def test_missing_api_key_or_base_url_raises_without_http_call(self):
        for field in ("LLM_API_KEY", "LLM_BASE_URL"):
            with self._cloud_cfg(**{field: ""}):
                with patch.object(llm.httpx, "post") as mock_post:
                    with self.assertRaises(llm.LLMConnectionError) as ctx:
                        llm.chat("hello")
                self.assertIn(field, str(ctx.exception))
                mock_post.assert_not_called()

    def test_401_does_not_retry_and_masks_secret(self):
        leaked = "Invalid token sk-secret-test-999 for Bearer sk-secret-test-999"
        with self._cloud_cfg():
            with patch.object(llm.httpx, "post", return_value=_make_response(401, leaked)) as mock_post:
                with patch.object(llm.time, "sleep") as mock_sleep:
                    with self.assertRaises(llm.LLMConnectionError) as ctx:
                        llm.chat("hello")

        self.assertEqual(mock_post.call_count, 1)
        mock_sleep.assert_not_called()
        self.assertNotIn("sk-secret-test-999", str(ctx.exception))
        self.assertIn("***", str(ctx.exception))

    def test_429_respects_retry_after_and_recovers(self):
        r429 = _make_response(429, "rate limited", headers={"Retry-After": "3"})
        r200 = _make_response(200, {"choices": [{"message": {"content": "Recovered"}}]})
        with self._cloud_cfg():
            with patch.object(llm.httpx, "post", side_effect=[r429, r200]) as mock_post:
                with patch.object(llm.time, "sleep") as mock_sleep:
                    out = llm.chat("hello")

        self.assertEqual(out, "Recovered")
        self.assertEqual(mock_post.call_count, 2)
        mock_sleep.assert_called_once_with(3.0)

    def test_503_and_timeout_exponential_backoff_and_exhaustion(self):
        r503 = _make_response(503, "service unavailable")
        with self._cloud_cfg(LLM_MAX_RETRIES=2, LLM_BACKOFF_BASE_SEC=1.5, LLM_BACKOFF_MAX_SEC=10.0):
            with patch.object(
                llm.httpx,
                "post",
                side_effect=[httpx.ReadTimeout("timed out"), r503, r503],
            ) as mock_post:
                with patch.object(llm.time, "sleep") as mock_sleep:
                    with self.assertRaises(llm.LLMConnectionError) as ctx:
                        llm.chat("hello")

        self.assertEqual(mock_post.call_count, 3)
        self.assertEqual([c.args[0] for c in mock_sleep.call_args_list], [1.5, 3.0])
        self.assertIn("503", str(ctx.exception))

    def test_response_format_400_fallback_auto_and_json_schema(self):
        # 1) auto -> json_object 400 -> response_format olmadan başarı
        r400 = _make_response(400, "response_format unsupported")
        r200 = _make_response(
            200,
            {"choices": [{"message": {"content": '{"score": 2, "reasoning": "ok", "missing": "", "child_said_dont_know": false}'}}]},
        )
        seen_payloads = []

        def fake_post(url, **kwargs):
            seen_payloads.append(dict(kwargs["json"]))
            return r400 if len(seen_payloads) == 1 else r200

        with self._cloud_cfg(LLM_JSON_MODE="auto"):
            with patch.object(llm.httpx, "post", side_effect=fake_post):
                data = llm.chat_json("eval", schema=Evaluation, temperature=0.0)

        self.assertEqual(data["score"], 2)
        self.assertEqual(seen_payloads[0]["response_format"], {"type": "json_object"})
        self.assertNotIn("response_format", seen_payloads[1])

        # 2) json_schema -> 400 -> json_object'e düşüp başarı (yeni alt test için önbelleği sıfırla)
        llm.reset_runtime_caches()
        seen_payloads.clear()
        with self._cloud_cfg(LLM_JSON_MODE="json_schema"):
            with patch.object(llm.httpx, "post", side_effect=fake_post):
                data2 = llm.chat_json("eval", schema=Evaluation, temperature=0.0)

        self.assertEqual(data2["score"], 2)
        self.assertEqual(seen_payloads[0]["response_format"]["type"], "json_schema")
        self.assertEqual(seen_payloads[1]["response_format"], {"type": "json_object"})

    def test_chat_json_markdown_fence_and_retry_with_pydantic_schema(self):
        bad_resp = _make_response(200, {"choices": [{"message": {"content": "not json"}}]})
        fenced_valid = (
            "<think>checking</think>\n"
            "```json\n"
            + json.dumps({
                "summary": "Peter enters the garden.",
                "characters": [{"name": "Peter", "trait": "curious"}],
                "events": ["Peter sneaks under the gate."],
                "setting": "Mr. McGregor's garden",
                "emotions": ["excited"],
                "possible_lesson": "Listen to your mother.",
                "key_quotes": ["Don't go into Mr. McGregor's garden."],
            })
            + "\n```"
        )
        ok_resp = _make_response(200, {"choices": [{"message": {"content": fenced_valid}}]})
        with self._cloud_cfg():
            with patch.object(llm.httpx, "post", side_effect=[bad_resp, ok_resp]) as mock_post:
                parsed = llm.chat_json("analyze", retries=2, schema=ChapterAnalysis, temperature=0.0)

        self.assertEqual(mock_post.call_count, 2)
        self.assertEqual(parsed["setting"], "Mr. McGregor's garden")
        self.assertEqual(parsed["characters"][0]["name"], "Peter")

    def test_request_delay_pacing_sleeps_remaining_time(self):
        ok_resp = _make_response(200, {"choices": [{"message": {"content": "ok"}}]})
        # monotonic: 1. çağrı t=10.0, 2. çağrı kontrol t=10.4 (kalan 1.1s), uyku sonrası t=11.5
        with self._cloud_cfg(LLM_REQUEST_DELAY_SEC=1.5):
            with patch.object(llm.httpx, "post", return_value=ok_resp):
                with patch.object(llm.time, "monotonic", side_effect=[10.0, 10.4, 11.5]):
                    with patch.object(llm.time, "sleep") as mock_sleep:
                        llm.chat("first")
                        llm.chat("second")

        mock_sleep.assert_called_once()
        self.assertAlmostEqual(mock_sleep.call_args.args[0], 1.1, places=5)

    def test_unsupported_provider_raises_value_error(self):
        with patch.object(config, "LLM_PROVIDER", "unknown_provider"):
            with self.assertRaises(ValueError):
                llm.chat("hello")


class TestProfileAndCallers(unittest.TestCase):
    def test_apply_llm_profile_prepare_updates_model_and_provider(self):
        env = {
            "LLM_PREPARE_PROVIDER": "openai_compat",
            "LLM_PREPARE_MODEL": "deepseek/deepseek-chat",
            "LLM_PREPARE_BASE_URL": "https://openrouter.ai/api/v1",
            "LLM_PREPARE_API_KEY": "sk-prep-123",
            "LLM_PREPARE_REQUEST_DELAY_SEC": "1.25",
        }
        with patch.multiple(
            config,
            LLM_PROVIDER="ollama",
            MODEL="qwen3:8b",
            LLM_BASE_URL="",
            LLM_API_KEY="",
            LLM_REQUEST_DELAY_SEC=0.0,
        ):
            with patch.dict(os.environ, env, clear=False):
                applied = config.apply_llm_profile("prepare")
                self.assertTrue(applied)
                self.assertEqual(config.LLM_PROVIDER, "openai_compat")
                self.assertEqual(config.MODEL, "deepseek/deepseek-chat")
                self.assertEqual(config.LLM_BASE_URL, "https://openrouter.ai/api/v1")
                self.assertEqual(config.LLM_API_KEY, "sk-prep-123")
                self.assertEqual(config.LLM_REQUEST_DELAY_SEC, 1.25)

    def test_prepare_book_cli_cloud_error_message_is_provider_aware(self):
        argv = [
            "prepare_book.py",
            "data/books/peter_rabbit.txt",
            "--title",
            "Test Book",
            "--slug",
            "__nonexistent_cloud_slug__",
            "--analyze-only",
        ]
        buf = io.StringIO()
        with patch.object(config, "LLM_PROVIDER", "openai_compat"):
            with patch.object(config, "apply_llm_profile", return_value=False):
                with patch.object(sys, "argv", argv):
                    with patch.object(
                        prepare_book,
                        "analyze_book",
                        side_effect=llm.LLMConnectionError("HTTP 429"),
                    ):
                        with redirect_stderr(buf):
                            with self.assertRaises(SystemExit) as cm:
                                prepare_book.main()

        err_out = buf.getvalue()
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("ERROR: Could not reach the LLM API service (openai_compat)", err_out)
        self.assertIn("checkpoint", err_out)
        self.assertNotIn("Traceback", err_out)

    def test_run_eval_build_output_path_sanitizes_slash_in_model_name(self):
        p = build_output_path("meta/llama-3.3-70b-instruct:free", 1, "checklist", True)
        self.assertEqual(p.name, "meta_llama-3.3-70b-instruct_free_v1_checklist_para.csv")
        self.assertEqual(p.parent.name, "results")

    def test_dotenv_missing_warns_to_stderr_when_env_file_exists(self):
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "dotenv":
                raise ImportError("No module named 'dotenv'")
            return real_import(name, *args, **kwargs)

        buf = io.StringIO()
        with patch.dict(os.environ, {"MABQ_DISABLE_DOTENV": "0"}):
            with patch("builtins.__import__", side_effect=fake_import):
                with patch.object(config.os.path, "isfile", return_value=True):
                    with redirect_stderr(buf):
                        config._load_dotenv_if_available()

        err_out = buf.getvalue()
        self.assertIn("WARNING:", err_out)
        self.assertIn("python-dotenv", err_out)

    def test_dotenv_missing_silent_when_no_env_file(self):
        real_import = __import__

        def fake_import(name, *args, **kwargs):
            if name == "dotenv":
                raise ImportError("No module named 'dotenv'")
            return real_import(name, *args, **kwargs)

        buf = io.StringIO()
        with patch.dict(os.environ, {"MABQ_DISABLE_DOTENV": "0"}):
            with patch("builtins.__import__", side_effect=fake_import):
                with patch.object(config.os.path, "isfile", return_value=False):
                    with redirect_stderr(buf):
                        config._load_dotenv_if_available()

        self.assertEqual(buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
