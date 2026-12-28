"""Plan 12 hız, çağrı sayısı, telemetri, paralellik ve dayanıklılık için LLM'siz birim testleri."""

from __future__ import annotations

import importlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import config  # noqa: E402
import llm  # noqa: E402
from agents import analyzer, planner  # noqa: E402
from schemas import QuestionReview, RoundTripAnswer, SectionSummary  # noqa: E402


def _make_resp(status_code: int, body: dict | str, headers: dict | None = None) -> MagicMock:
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


def _reload_config(env: dict[str, str]):
    with patch("dotenv.load_dotenv"):
        with patch.dict(os.environ, env, clear=True):
            return importlib.reload(config)


class TestLLMSpeedAndReliability(unittest.TestCase):
    def setUp(self):
        llm.reset_runtime_caches()
        llm.reset_llm_stats()

    def tearDown(self):
        llm.reset_runtime_caches()
        llm.reset_llm_stats()
        _reload_config({})

    def _cloud_cfg(self, **overrides):
        base = {
            "LLM_PROVIDER": "openai_compat",
            "MODEL": "nvidia/nemotron-3.5-lightning-30b-a3b",
            "LLM_BASE_URL": "https://integrate.api.nvidia.com/v1",
            "LLM_API_KEY": "nvapi-SUPER-SECRET-TOKEN-12345",
            "LLM_TIMEOUT_SEC": 30.0,
            "LLM_MAX_RETRIES": 3,
            "LLM_BACKOFF_BASE_SEC": 0.01,
            "LLM_BACKOFF_MAX_SEC": 0.1,
            "LLM_REQUEST_DELAY_SEC": 0.0,
            "LLM_JSON_MODE": "auto",
            "LLM_MAX_TOKENS": 2048,
            "LLM_MAX_WORKERS": 3,
            "LLM_ENABLE_THINKING": "",
            "LLM_LOG_CALLS": False,
            "LLM_EXTRA_BODY": {"chat_template_kwargs": {"enable_thinking": False}},
            "LLM_HTTP_REFERER": "",
            "LLM_APP_TITLE": "MABQ",
        }
        base.update(overrides)
        return patch.multiple(config, **base)

    def test_response_format_downgrade_cached_across_calls(self):
        r400 = _make_resp(400, "Unsupported parameter: response_format json_object")
        r200 = _make_resp(200, {"choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}]})

        seen_payloads: list[dict] = []
        responses = [r400, r200, r200]

        def fake_post(url, *, headers, json_body, timeout):
            seen_payloads.append(dict(json_body))
            return responses.pop(0)

        with self._cloud_cfg(LLM_EXTRA_BODY={}):
            with patch.object(llm, "_http_post", side_effect=fake_post):
                out1 = llm.chat("p1", json_mode=True)
                out2 = llm.chat("p2", json_mode=True)

        self.assertEqual(out1, '{"ok": true}')
        self.assertEqual(out2, '{"ok": true}')
        self.assertEqual(len(seen_payloads), 3)
        self.assertIn("response_format", seen_payloads[0])
        self.assertNotIn("response_format", seen_payloads[1])
        # İkinci çağrı önbellekten dolayı doğrudan response_format olmadan gitmeli (tekrar 400 yok)
        self.assertNotIn("response_format", seen_payloads[2])

    def test_rejected_extra_body_warns_once_caches_and_recovers(self):
        r400 = _make_resp(400, "Unknown field: chat_template_kwargs")
        r200 = _make_resp(200, {"choices": [{"message": {"content": "OK"}, "finish_reason": "stop"}]})
        seen_payloads: list[dict] = []
        responses = [r400, r200, r200]

        def fake_post(url, *, headers, json_body, timeout):
            seen_payloads.append(dict(json_body))
            return responses.pop(0)

        err_buf = io.StringIO()
        with self._cloud_cfg():
            with patch.object(llm, "_http_post", side_effect=fake_post):
                with redirect_stderr(err_buf):
                    out1 = llm.chat("secret prompt text SHOULD NOT APPEAR")
                    out2 = llm.chat("second prompt text")

        self.assertEqual(out1, "OK")
        self.assertEqual(out2, "OK")
        self.assertEqual(len(seen_payloads), 3)
        self.assertIn("chat_template_kwargs", seen_payloads[0])
        self.assertNotIn("chat_template_kwargs", seen_payloads[1])
        self.assertNotIn("chat_template_kwargs", seen_payloads[2])

        err_text = err_buf.getvalue()
        self.assertEqual(err_text.count("WARNING:"), 1)
        self.assertNotIn("SUPER-SECRET", err_text)
        self.assertNotIn("SHOULD NOT APPEAR", err_text)

    def test_legacy_env_restores_exact_old_payload(self):
        """Zorunlu (b): LLM_MAX_WORKERS=1, LLM_ENABLE_THINKING=true, LLM_MAX_TOKENS=0 -> eski payload."""
        env = {
            "LLM_PRESET": "nvidia3",
            "NVIDIA_API_KEY": "nvapi-test-key",
            "LLM_MAX_WORKERS": "1",
            "LLM_ENABLE_THINKING": "true",
            "LLM_MAX_TOKENS": "0",
        }
        _reload_config(env)
        self.assertEqual(config.LLM_MAX_WORKERS, 1)
        self.assertEqual(config.LLM_MAX_TOKENS, 0)
        self.assertEqual(config.LLM_ENABLE_THINKING, "true")

        seen: list[dict] = []
        ok_resp = _make_resp(200, {"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]})

        def fake_post(url, *, headers, json_body, timeout):
            seen.append(dict(json_body))
            return ok_resp

        with patch.object(llm, "_http_post", side_effect=fake_post):
            llm.chat("Hello", temperature=0.2)

        self.assertEqual(len(seen), 1)
        self.assertEqual(set(seen[0].keys()), {"model", "messages", "temperature"})
        self.assertNotIn("max_tokens", seen[0])
        self.assertNotIn("chat_template_kwargs", seen[0])
        self.assertNotIn("reasoning_effort", seen[0])

    def test_thinking_true_enforces_min_4096_max_tokens(self):
        """Zorunlu (c): LLM_ENABLE_THINKING=true iken max_tokens > 0 ise en az 4096 olmalı."""
        seen: list[dict] = []
        ok_resp = _make_resp(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

        def fake_post(url, *, headers, json_body, timeout):
            seen.append(dict(json_body))
            return ok_resp

        with self._cloud_cfg(LLM_ENABLE_THINKING="true", LLM_MAX_TOKENS=2048):
            with patch.object(llm, "_http_post", side_effect=fake_post):
                llm.chat("Think deeply")

        self.assertEqual(seen[0]["max_tokens"], 4096)
        self.assertNotIn("chat_template_kwargs", seen[0])

    def test_nvidia2_experimental_thinking_flag_never_mixes_keys(self):
        """nvidia2 yalnızca chat_template_kwargs.thinking=False gönderir, enable_thinking ile karışmaz."""
        env = {"LLM_PRESET": "nvidia2", "NVIDIA_API_KEY": "nvapi-key"}
        _reload_config(env)
        self.assertTrue(config.LLM_PRESETS["nvidia2"].get("experimental_extra_body"))
        self.assertEqual(config.LLM_MAX_WORKERS, 3)

        seen: list[dict] = []
        ok_resp = _make_resp(200, {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

        def fake_post(url, *, headers, json_body, timeout):
            seen.append(dict(json_body))
            return ok_resp

        with patch.object(llm, "_http_post", side_effect=fake_post):
            llm.chat("Test")

        ctk = seen[0].get("chat_template_kwargs", {})
        self.assertEqual(ctk, {"thinking": False})
        self.assertNotIn("enable_thinking", ctk)

    def test_finish_reason_length_and_empty_content_retries_with_larger_max_tokens(self):
        truncated = _make_resp(
            200,
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "long chain of thought..."},
                        "finish_reason": "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 2048,
                    "completion_tokens_details": {"reasoning_tokens": 2048},
                },
            },
        )
        recovered = _make_resp(
            200,
            {
                "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 30,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                },
            },
        )
        seen: list[dict] = []
        resps = [truncated, recovered]

        def fake_post(url, *, headers, json_body, timeout):
            seen.append(dict(json_body))
            return resps.pop(0)

        with self._cloud_cfg(LLM_MAX_TOKENS=2048):
            with patch.object(llm, "_http_post", side_effect=fake_post):
                out = llm.chat("Give JSON", json_mode=True, stage="planner_review")

        self.assertEqual(out, '{"ok": true}')
        self.assertEqual(len(seen), 2)
        self.assertEqual(seen[0]["max_tokens"], 2048)
        self.assertEqual(seen[1]["max_tokens"], 4096)

        stats = llm.get_llm_stats()
        self.assertEqual(len(stats), 2)
        self.assertEqual(stats[0]["status"], "truncated_retry")
        self.assertEqual(stats[0]["reasoning_tokens"], 2048)
        self.assertTrue(stats[0]["has_reasoning_content"])
        self.assertEqual(stats[1]["reasoning_tokens"], 0)
        self.assertFalse(stats[1]["has_reasoning_content"])

    def test_telemetry_and_call_log_never_leak_secrets_or_prompt(self):
        """Zorunlu (d) & (g): Telemetri reasoning bilgilerini kaydeder, anahtar/prompt yazmaz."""
        ok_resp = _make_resp(
            200,
            {
                "choices": [
                    {
                        "message": {"content": "FINAL_SECRET_ANSWER", "reasoning_content": "thought"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 55,
                    "completion_tokens": 20,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                },
            },
        )
        err_buf = io.StringIO()
        with self._cloud_cfg(LLM_LOG_CALLS=True):
            with patch.object(llm, "_http_post", return_value=ok_resp):
                with redirect_stderr(err_buf):
                    llm.chat("TOP_SECRET_PROMPT_TEXT", stage="analyzer_chunk")

        summary = llm.format_llm_stats_summary()
        log_out = err_buf.getvalue()
        for text in (summary, log_out):
            self.assertNotIn("nvapi-SUPER-SECRET-TOKEN-12345", text)
            self.assertNotIn("TOP_SECRET_PROMPT_TEXT", text)
            self.assertNotIn("FINAL_SECRET_ANSWER", text)

        self.assertIn("analyzer_chunk", summary)
        self.assertIn("12", summary)  # reasoning_tokens
        self.assertIn("reason_tok=12", log_out)
        self.assertIn("reason_content=1", log_out)

    def test_httpx_client_connection_pooling_reused(self):
        """F1: Paylaşılan httpx.Client ardışık çağrılarda yeniden kullanılmalı."""
        fake_client = MagicMock()
        fake_client.post.return_value = _make_resp(
            200, {"choices": [{"message": {"content": "pooled"}, "finish_reason": "stop"}]}
        )
        with self._cloud_cfg():
            with patch.object(llm, "_get_http_client", return_value=fake_client) as mock_get:
                self.assertEqual(llm.chat("one"), "pooled")
                self.assertEqual(llm.chat("two"), "pooled")

        self.assertEqual(mock_get.call_count, 2)
        self.assertEqual(fake_client.post.call_count, 2)

    def test_thread_safe_pacer_prevents_burst_under_concurrency(self):
        """C: 4 eşzamanlı thread delay aralığına uymalı (burst yok)."""
        delay = 0.06
        timestamps: list[float] = []
        ts_lock = threading.Lock()
        barrier = threading.Barrier(4)

        def worker():
            barrier.wait()
            llm._pace_request()
            with ts_lock:
                timestamps.append(time.monotonic())

        with patch.object(config, "LLM_REQUEST_DELAY_SEC", delay):
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        timestamps.sort()
        self.assertEqual(len(timestamps), 4)
        # Toplam yayılım en az 3 * delay olmalı (küçük zamanlayıcı toleransı ile)
        self.assertGreaterEqual(timestamps[-1] - timestamps[0], delay * 2.5)


class TestParallelAnalyzerAndLazyPlanner(unittest.TestCase):
    def tearDown(self):
        _reload_config({})

    def test_analyzer_parallel_merge_fail_fast_and_checkpoint_consistent(self):
        """Zorunlu (f): Paralel merge'de bir worker hata verirse diğerleri iptal, checkpoint tutarlı."""
        big_items = [
            {"summary": f"Section {i} " + ("detail " * 260), "events": [f"e{i}"]}
            for i in range(1, 16)  # 3 grup (5+5+5) -> 3 paralel merge
        ]
        started = threading.Event()
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "test.checkpoint.json"
            ckpt_state = {"merge_levels": {}}

            def fake_chat_json(prompt, schema=None, temperature=None, stage="", **kwargs):
                if "Section 6 " in prompt:
                    started.wait(timeout=1.0)
                    raise llm.LLMConnectionError("Simulated 503 failure")
                started.set()
                return SectionSummary(
                    summary="Merged",
                    characters=[],
                    key_events=["ev"],
                    key_details=["det"],
                    themes_or_lessons=[],
                ).model_dump()

            with patch.object(config, "LLM_MAX_WORKERS", 3):
                with patch.object(analyzer, "chat_json", side_effect=fake_chat_json):
                    with self.assertRaises(llm.LLMConnectionError):
                        analyzer._reduce_analyses(
                            big_items,
                            checkpoint_state=ckpt_state,
                            checkpoint_path=ckpt_path,
                        )

            # Checkpoint yazıldıysa geçerli JSON olmalı ve bozuk/eksik anahtar içermemeli
            if ckpt_path.exists():
                loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
                self.assertIn("merge_levels", loaded)
                self.assertNotIn("L1_G2", loaded["merge_levels"])

    def test_planner_lazy_batch_review_stops_at_quota_and_is_deterministic(self):
        """D1 + Zorunlu (e): need+1 eşzamanlı review, kota dolunca durur, sıra deterministik."""
        # Her parçadan 4 seviye için birbirinden tamamen ayrı soru ve kanıtlı adaylar üret (toplam 16 aday)
        themes = [
            ("lantern", "oak tree", "wooden bridge", "rainstorm", "baker", "honey loaves", "quiet village", "evening stars"),
            ("compass", "pine hill", "stone tunnel", "snowfall", "tailor", "wool cloaks", "mountain camp", "morning sun"),
            ("whistle", "cedar brook", "iron ferry", "whirlwind", "potter", "clay pitchers", "harbor town", "autumn moon"),
            ("feather", "maple glade", "rope ladder", "thunderbolt", "miller", "barley cakes", "valley farm", "winter fire"),
        ]
        chunks = []
        for idx, (obj, loc, struct, weather, artisan, gift, place, sky) in enumerate(themes, 1):
            chunks.append({
                "id": idx,
                "text": (
                    f"Passage {idx} opens when hero discovers a bright {obj} beside the {loc}. "
                    f"Soon the old {struct} snapped during a heavy {weather} overnight. "
                    f"Next the kind {artisan} offered fresh {gift} to tired guests. "
                    f"At dusk the entire {place} sang together under the {sky}. "
                    + " ".join([f"filler{idx}_{w}" for w in range(110)])
                ),
                "analysis": {},
            })
        profile = {
            "title": "Test Book",
            "global": {
                "overall_summary": "Summary",
                "main_characters": [{"name": "Hero", "role": "protagonist"}],
                "main_idea": "Idea",
                "central_message": "Message",
                "key_details": ["bright lantern"],
            },
            "chapters": chunks,
        }

        comp_q_templates = [
            "What structure snapped during the heavy {weather}?",
            "Which passageway collapsed because of {weather}?",
            "What vessel failed while the {weather} struck?",
            "Which climbway broke apart when {weather} arrived?",
        ]

        theme_q_templates = [
            ("How did the {place} express unity beneath the {sky}?", "Joyful carols under {sky}"),
            ("What emotion filled the {place} beneath the {sky}?", "Warm gratitude beneath {sky}"),
            ("How did the {place} celebrate peace beneath the {sky}?", "Cheerful dances under {sky}"),
            ("What lesson united the {place} beneath the {sky}?", "Shared courage beneath {sky}"),
        ]

        def make_chunk_questions(cid: int) -> list[dict]:
            obj, loc, struct, weather, artisan, gift, place, sky = themes[cid - 1]
            t_q, t_ref = theme_q_templates[cid - 1]
            return [
                {
                    "level": "recall",
                    "text": f"Which bright item rested beside the {loc}?",
                    "reference_answer": f"A bright {obj}",
                    "evidence": f"hero discovers a bright {obj} beside the {loc}.",
                    "is_detail": True,
                },
                {
                    "level": "comprehension",
                    "text": comp_q_templates[cid - 1].format(weather=weather),
                    "reference_answer": f"The old {struct}",
                    "evidence": f"the old {struct} snapped during a heavy {weather} overnight.",
                    "is_detail": False,
                },
                {
                    "level": "inference",
                    "text": f"Why did the {artisan} prepare {gift} for guests?",
                    "reference_answer": f"Kindness from the {artisan}",
                    "evidence": f"the kind {artisan} offered fresh {gift} to tired guests.",
                    "is_detail": False,
                },
                {
                    "level": "theme_emotion",
                    "text": t_q.format(place=place, sky=sky),
                    "reference_answer": t_ref.format(sky=sky),
                    "evidence": f"the entire {place} sang together under the {sky}.",
                    "is_detail": False,
                },
            ]

        all_rt_words = (
            " ".join(w for t in themes for w in t)
            + " joyful carols warm gratitude cheerful dances shared courage kindness bright old"
        )

        def run_with_workers(workers: int) -> tuple[list[dict], int]:
            review_calls = 0
            lock = threading.Lock()

            def fake_chat_json(prompt, schema=None, temperature=None, stage="", **kwargs):
                nonlocal review_calls
                if stage == "planner_gen":
                    for c in chunks:
                        if f"Passage {c['id']} opens" in prompt:
                            return {"questions": make_chunk_questions(c["id"])}
                if stage == "planner_review":
                    with lock:
                        review_calls += 1
                    return QuestionReview(ok=True, problem="").model_dump()
                if stage == "planner_roundtrip":
                    return RoundTripAnswer(answerable=True, answer=all_rt_words).model_dump()
                raise AssertionError(f"Unexpected stage: {stage}")

            with patch.object(config, "LLM_MAX_WORKERS", workers):
                with patch.object(planner, "chat_json", side_effect=fake_chat_json):
                    qs = planner.plan_questions(profile)
            return qs, review_calls

        qs_seq, rev_seq = run_with_workers(1)
        qs_par, rev_par = run_with_workers(3)

        self.assertEqual(len(qs_seq), 9)
        self.assertEqual(len(qs_par), 9)
        # Deterministik seçim sırası workers=1 ve workers=3 arasında birebir aynı olmalı
        self.assertEqual([q["text"] for q in qs_seq], [q["text"] for q in qs_par])
        # Lazy review: workers=1 iken 16 aday yerine tam kota kadar (9 = 3+2+2+2) review yapılmış olmalı
        self.assertEqual(rev_seq, 9)
        # workers=3 iken need+1 kuralıyla en fazla 4+3+3+3 = 13 review (16'dan az!)
        self.assertLessEqual(rev_par, 13)

    def test_planner_run_parallel_fail_fast_propagates_error(self):
        """Zorunlu (f): _run_parallel içinde hata yutulmamalı."""
        def boom(x):
            if x == 2:
                raise llm.LLMConnectionError("worker crash")
            return x * 10

        with self.assertRaises(llm.LLMConnectionError):
            planner._run_parallel([1, 2, 3, 4], boom, max_workers=3)

    def test_local_ollama_defaults_unchanged(self):
        _reload_config({})
        self.assertEqual(config.LLM_PROVIDER, "ollama")
        self.assertEqual(config.MODEL, "qwen3:8b")
        self.assertEqual(config.NUM_CTX, 6144)
        self.assertEqual(config.CHUNK_MAX_WORDS, 550)
        self.assertEqual(config.ANALYZER_MERGE_GROUP_SIZE, 5)
        self.assertEqual(config.LLM_MAX_WORKERS, 1)
        self.assertEqual(config.LLM_MAX_TOKENS, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
