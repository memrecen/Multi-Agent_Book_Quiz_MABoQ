"""Faz 16A oturum kaydı, Markdown dışa aktarımı, bulut quiz kilidi ve low_confidence birim testleri."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import config  # noqa: E402
import scoring  # noqa: E402
import session_store  # noqa: E402


class TestCloudQuizPrivacyLock(unittest.TestCase):
    def test_default_local_ollama_is_never_blocked(self):
        with patch.multiple(config, LLM_PROVIDER="ollama", ALLOW_CLOUD_QUIZ=False):
            self.assertFalse(session_store.is_cloud_provider())
            self.assertFalse(session_store.is_cloud_quiz_blocked())

    def test_cloud_provider_blocked_when_allow_cloud_quiz_false(self):
        with patch.multiple(config, LLM_PROVIDER="openai_compat", ALLOW_CLOUD_QUIZ=False):
            self.assertTrue(session_store.is_cloud_provider())
            self.assertTrue(session_store.is_cloud_quiz_blocked())

    def test_cloud_provider_allowed_only_when_explicitly_enabled(self):
        with patch.multiple(config, LLM_PROVIDER="openai_compat", ALLOW_CLOUD_QUIZ=True):
            self.assertTrue(session_store.is_cloud_provider())
            self.assertFalse(session_store.is_cloud_quiz_blocked())

    def test_langsmith_and_langchain_tracing_blocked_when_allow_cloud_quiz_false(self):
        for var_name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
            with patch.dict(os.environ, {var_name: "true"}):
                with patch.multiple(config, LLM_PROVIDER="ollama", ALLOW_CLOUD_QUIZ=False):
                    self.assertFalse(session_store.is_cloud_provider())
                    self.assertTrue(session_store.is_tracing_enabled())
                    self.assertTrue(session_store.is_cloud_quiz_blocked())
                    self.assertTrue(any("tracing" in r.lower() for r in session_store.external_egress_reasons()))

    def test_tracing_allowed_with_reason_when_allow_cloud_quiz_true(self):
        for var_name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
            with patch.dict(os.environ, {var_name: "1"}):
                with patch.multiple(config, LLM_PROVIDER="ollama", ALLOW_CLOUD_QUIZ=True):
                    self.assertTrue(session_store.is_tracing_enabled())
                    self.assertFalse(session_store.is_cloud_quiz_blocked())
                    self.assertEqual(len(session_store.external_egress_reasons()), 1)

    def test_tracing_false_does_not_block_local_ollama(self):
        with patch.dict(os.environ, {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false"}):
            with patch.multiple(config, LLM_PROVIDER="ollama", ALLOW_CLOUD_QUIZ=False):
                self.assertFalse(session_store.is_tracing_enabled())
                self.assertFalse(session_store.is_cloud_quiz_blocked())
                self.assertEqual(session_store.external_egress_reasons(), [])


class TestSessionPersistenceAndLowConfidence(unittest.TestCase):
    def test_scoring_marks_low_confidence_for_single_question_only(self):
        history = [
            {
                "question": {"id": 1, "level": "recall", "text": "Q1", "is_detail": True},
                "answer": "A1",
                "evaluation": {"score": 2, "reasoning": "ok"},
            },
            {
                "question": {"id": 2, "level": "recall", "text": "Q2", "is_detail": True},
                "answer": "A2",
                "evaluation": {"score": 1, "reasoning": "partial"},
            },
            {
                "question": {"id": 3, "level": "theme_emotion", "text": "Q3", "is_detail": False},
                "answer": "A3",
                "evaluation": {"score": 2, "reasoning": "good"},
            },
        ]
        summary = scoring.summarize(history)
        self.assertFalse(summary["levels"]["recall"]["low_confidence"])
        self.assertEqual(summary["levels"]["recall"]["n_questions"], 2)
        self.assertTrue(summary["levels"]["theme_emotion"]["low_confidence"])
        self.assertEqual(summary["levels"]["theme_emotion"]["n_questions"], 1)

    def test_save_session_record_atomic_json_and_markdown_export(self):
        history = [
            {
                "question": {"id": 1, "level": "theme_emotion", "text": "How did Rabbit feel?", "is_detail": False},
                "answer": "Lonely and shy",
                "evaluation": {"score": 2, "reasoning": "Captured core emotion."},
            }
        ]
        summary = scoring.summarize(history)
        state = {"report": "Wonderful reading comprehension!", "history": history}
        record = session_store.build_session_record(
            "velveteen_rabbit", state, summary, session_id="abc12345", saved_at="2026-12-28T12:00:00Z"
        )

        with tempfile.TemporaryDirectory() as tmp:
            saved_path = session_store.save_session_record(record, sessions_dir=tmp)
            self.assertTrue(saved_path.exists())
            self.assertEqual(saved_path.suffix, ".json")
            self.assertIn("velveteen_rabbit", saved_path.name)
            # Geçici .tmp dosyası kalmamış olmalı
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

            loaded = json.loads(saved_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["book_slug"], "velveteen_rabbit")
            self.assertEqual(loaded["session_id"], "abc12345")
            self.assertEqual(loaded["report"], "Wonderful reading comprehension!")
            self.assertTrue(loaded["summary"]["levels"]["theme_emotion"]["low_confidence"])

        md = session_store.format_session_markdown(record)
        self.assertIn("Book Buddy Session Report", md)
        self.assertIn("Wonderful reading comprehension!", md)
        self.assertIn("low confidence: single question", md)
        self.assertIn("Lonely and shy", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
