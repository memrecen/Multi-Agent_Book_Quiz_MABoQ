"""LLM çağrısı yapmayan deterministik LangGraph Studio (studio_graph.py) birim testleri."""

from __future__ import annotations

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import graph as core_graph  # noqa: E402
import studio_graph  # noqa: E402


SAMPLE_QUESTIONS = [
    {
        "id": 1,
        "level": "recall",
        "chapter": 1,
        "text": "What color was the rabbit?",
        "reference_answer": "Spotted brown and white.",
        "evidence": "He was spotted brown and white.",
    },
    {
        "id": 2,
        "level": "comprehension",
        "chapter": 1,
        "text": "Why did the boy love the rabbit?",
        "reference_answer": "Because the rabbit stayed with him every night.",
        "evidence": "The rabbit stayed with him every night.",
    },
]


class TestLangGraphConfigAndExport(unittest.TestCase):
    def test_langgraph_json_schema_and_symbol_resolution(self):
        cfg_path = ROOT / "langgraph.json"
        self.assertTrue(cfg_path.exists(), "langgraph.json missing at project root")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertIn("dependencies", cfg)
        self.assertIn(".", cfg["dependencies"])
        self.assertEqual(cfg.get("graphs"), {"mabq": "./studio_graph.py:graph"})
        self.assertNotIn("env", cfg)

        target = cfg["graphs"]["mabq"]
        module_rel, attr_name = target.split(":", 1)
        module_name = Path(module_rel).stem
        mod = importlib.import_module(module_name)
        compiled = getattr(mod, attr_name)
        self.assertTrue(hasattr(compiled, "invoke"))
        self.assertIsNone(compiled.checkpointer)


class TestStudioGraphFlow(unittest.TestCase):
    def _write_sample_questions(self, tmp_dir: Path, slug: str = "sample_book") -> None:
        (tmp_dir / f"{slug}.json").write_text(
            json.dumps(SAMPLE_QUESTIONS, ensure_ascii=False), encoding="utf-8"
        )

    def test_first_turn_empty_input_bootstraps_and_asks_first_question(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp)
            self._write_sample_questions(qdir, "sample_book")
            with patch.object(studio_graph, "QUESTIONS_DIR", qdir), patch.object(
                studio_graph, "ask_question", return_value="Q1: What color was the rabbit?"
            ) as mock_ask, patch.object(core_graph, "evaluate") as mock_eval:
                out = studio_graph.graph.invoke({})

            self.assertEqual(out["book_slug"], "sample_book")
            self.assertEqual(len(out["questions"]), 2)
            self.assertEqual(out["idx"], 0)
            self.assertEqual(out["followups_used"], 0)
            self.assertEqual(out["current_answers"], [])
            self.assertEqual(out["child_answer"], "")
            self.assertEqual(out["history"], [])
            self.assertFalse(out["done"])
            self.assertEqual(out["bot_message"], "Q1: What color was the rabbit?")
            mock_ask.assert_called_once()
            mock_eval.assert_not_called()

    def test_multi_turn_evaluate_followup_next_finish_and_resets_child_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp)
            self._write_sample_questions(qdir, "sample_book")

            with patch.object(studio_graph, "QUESTIONS_DIR", qdir), patch.object(
                studio_graph, "ask_question", return_value="Q1: What color was the rabbit?"
            ), patch.object(
                core_graph,
                "evaluate",
                side_effect=[
                    {"score": 1, "child_said_dont_know": False, "feedback": "partial"},
                    {"score": 2, "child_said_dont_know": False, "feedback": "full"},
                    {"score": 2, "child_said_dont_know": False, "feedback": "full"},
                ],
            ), patch.object(
                core_graph, "ask_followup", return_value="Hint: think about two colors."
            ), patch.object(
                core_graph, "ask_question", return_value="Q2: Why did the boy love the rabbit?"
            ), patch.object(
                core_graph, "generate_report", return_value="Great job!"
            ):
                # Tur 1: boş başlangıç -> ilk soru
                s1 = studio_graph.graph.invoke({"book_slug": "sample_book"})
                self.assertEqual(s1["bot_message"], "Q1: What color was the rabbit?")
                self.assertEqual(s1["child_answer"], "")

                # Tur 2: kısmi cevap -> followup + child_answer sıfırlanır
                s2 = studio_graph.graph.invoke(dict(s1, child_answer="brown"))
                self.assertEqual(s2["followups_used"], 1)
                self.assertEqual(s2["bot_message"], "Hint: think about two colors.")
                self.assertEqual(s2["child_answer"], "")

                # Ara kontrol: child_answer sıfırlandığı için boş tekrar çağrısı evaluate tetiklememeli
                s2_noop = studio_graph.graph.invoke(s2)
                self.assertEqual(s2_noop["followups_used"], 1)
                self.assertEqual(s2_noop["child_answer"], "")

                # Tur 3: tam cevap -> next + child_answer sıfırlanır
                s3 = studio_graph.graph.invoke(dict(s2, child_answer="brown and white"))
                self.assertEqual(s3["idx"], 1)
                self.assertEqual(s3["followups_used"], 0)
                self.assertEqual(s3["bot_message"], "Q2: Why did the boy love the rabbit?")
                self.assertEqual(s3["child_answer"], "")
                self.assertEqual(len(s3["history"]), 1)

                # Tur 4: son soru cevabı -> finish + done=True + child_answer sıfırlanır
                s4 = studio_graph.graph.invoke(dict(s3, child_answer="it stayed every night"))
                self.assertTrue(s4["done"])
                self.assertEqual(s4["report"], "Great job!")
                self.assertEqual(s4["child_answer"], "")
                self.assertEqual(len(s4["history"]), 2)

                # Tur 5: done=True iken tekrar çağrı güvenli no-op olmalı
                s5 = studio_graph.graph.invoke(dict(s4, child_answer="extra text"))
                self.assertTrue(s5["done"])
                self.assertEqual(s5["child_answer"], "")
                self.assertEqual(len(s5["history"]), 2)

    def test_invalid_book_slug_raises_clear_file_not_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp)
            self._write_sample_questions(qdir, "sample_book")
            with patch.object(studio_graph, "QUESTIONS_DIR", qdir):
                with self.assertRaises(FileNotFoundError) as cm:
                    studio_graph.graph.invoke({"book_slug": "missing_book"})
        self.assertIn("missing_book", str(cm.exception))
        self.assertIn("sample_book", str(cm.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
