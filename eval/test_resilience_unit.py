"""FAZ 4.5 Dayanıklılık (Resilience) Katmanı ve Holdout Eval için LLM çağırmayan birim testleri."""

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import ollama

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation

install_test_isolation()

import config
import graph
import llm
import prepare_book
import scoring
from agents import evaluator, interviewer, reporter
from eval.run_eval import DEFAULT_TEST_SET, build_output_path, build_parser
from schemas import Evaluation


def _sample_question(qid: int = 1, level: str = "recall") -> dict:
    return {
        "id": qid,
        "level": level,
        "text": "What did the Hatter hold in his hands?",
        "reference_answer": "A teacup and a piece of bread-and-butter",
        "evidence": "He came in with a teacup in one hand and a piece of bread-and-butter in the other.",
        "evidence_paragraph": "He came in with a teacup in one hand and a piece of bread-and-butter in the other.",
        "chapter": 1,
        "is_detail": True,
        "evidence_verified": True,
    }


class TestLLMResilience(unittest.TestCase):
    def test_chat_wraps_connection_and_ollama_errors(self):
        for exc in (
            ConnectionError("connection refused"),
            ollama.RequestError("offline"),
            ollama.ResponseError("model not found", 404),
        ):
            with patch.object(llm.ollama, "chat", side_effect=exc):
                with self.assertRaises(llm.LLMConnectionError) as ctx:
                    llm.chat("hello")
                self.assertIsInstance(ctx.exception, ConnectionError)

    def test_chat_json_retry_raises_temperature_and_adds_feedback(self):
        seen_calls = []

        def fake_chat(prompt, **kwargs):
            seen_calls.append({"prompt": prompt, "temperature": kwargs.get("temperature")})
            if len(seen_calls) == 1:
                return "{broken json"
            return json.dumps({
                "score": 2,
                "reasoning": "Good.",
                "missing": "",
                "child_said_dont_know": False,
            })

        with patch.object(llm, "chat", side_effect=fake_chat):
            res = llm.chat_json("Evaluate this", retries=2, schema=Evaluation, temperature=0.0)

        self.assertEqual(res["score"], 2)
        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(seen_calls[0]["temperature"], 0.0)
        self.assertGreaterEqual(seen_calls[1]["temperature"], config.LLM_JSON_RETRY_TEMPERATURE)
        self.assertIn("Previous output was invalid JSON/schema", seen_calls[1]["prompt"])

    def test_chat_json_schema_failure_raises_llm_parse_error_subclass_of_value_error(self):
        # Geçerli JSON ama Evaluation şemasına aykırı (score=99)
        bad_schema = json.dumps({"score": 99, "reasoning": "x", "missing": "", "child_said_dont_know": False})
        with patch.object(llm, "chat", return_value=bad_schema) as mock_chat:
            with self.assertRaises(llm.LLMParseError) as ctx:
                llm.chat_json("Evaluate this", retries=1, schema=Evaluation, temperature=0.0)
        self.assertIsInstance(ctx.exception, ValueError)
        self.assertEqual(mock_chat.call_count, 2)

    def test_chat_json_does_not_retry_on_connection_error(self):
        with patch.object(llm, "chat", side_effect=llm.LLMConnectionError("offline")) as mock_chat:
            with self.assertRaises(llm.LLMConnectionError):
                llm.chat_json("Evaluate this", retries=2, schema=Evaluation, temperature=0.0)
        self.assertEqual(mock_chat.call_count, 1)


class TestEvaluatorResilienceAndDontKnow(unittest.TestCase):
    def test_evaluate_returns_safe_fallback_on_parse_or_connection_error(self):
        q = _sample_question()
        for err in (llm.LLMParseError("bad json"), llm.LLMConnectionError("offline")):
            with patch.object(evaluator, "chat_json", side_effect=err):
                with patch.object(config, "EVAL_VOTES", 1):
                    res = evaluator.evaluate(q, "a teacup and bread", mode="checklist")
            self.assertEqual(res["score"], 0)
            self.assertTrue(res.get("eval_failed"))
            self.assertFalse(res["child_said_dont_know"])
            self.assertIn("Evaluation unavailable", res["reasoning"])

    def test_evaluate_votes_tolerates_partial_failures(self):
        q = _sample_question()
        valid = {
            "items": [{"point": "teacup", "status": "full"}],
            "contradicts_evidence": False,
            "reasoning": "Good.",
            "missing": "",
            "child_said_dont_know": False,
        }
        with patch.object(
            evaluator,
            "chat_json",
            side_effect=[llm.LLMParseError("glitch"), valid, valid],
        ):
            with patch.object(config, "EVAL_VOTES", 3):
                res = evaluator.evaluate(q, "teacup and bread", mode="checklist")
        self.assertEqual(res["score"], 2)
        self.assertFalse(res.get("eval_failed", False))

    def test_pure_dont_know_short_circuits_without_llm(self):
        q = _sample_question()
        pure_cases = [
            "I don't know",
            "i dont know.",
            "IDK!",
            "no idea",
            "I have no idea...",
            "i dont remember",
            "I forgot",
            "not sure",
            "bilmiyorum",
        ]
        with patch.object(evaluator, "chat_json") as mock_chat:
            for ans in pure_cases:
                res = evaluator.evaluate(q, ans, mode="checklist")
                self.assertEqual(res["score"], 0, f"Yanlış puan: {ans}")
                self.assertTrue(res["child_said_dont_know"], f"dont_know bayrağı False: {ans}")
                self.assertFalse(res.get("eval_failed", False))
            mock_chat.assert_not_called()

    def test_dont_know_with_guess_or_combined_history_goes_to_llm(self):
        q = _sample_question()
        must_call_llm = [
            "I don't know, maybe he had a teacup",
            "idk maybe bread and butter",
            "not sure, maybe he lost his shoes",
            "First answer: a teacup\nAfter a hint, the child added: i dont know",
        ]
        fake_cl = {
            "items": [
                {"point": "teacup", "status": "full"},
                {"point": "bread-and-butter", "status": "missed"},
            ],
            "contradicts_evidence": False,
            "reasoning": "Mentioned teacup.",
            "missing": "bread-and-butter",
            "child_said_dont_know": False,
        }
        with patch.object(evaluator, "chat_json", return_value=fake_cl) as mock_chat:
            with patch.object(config, "EVAL_VOTES", 1):
                for ans in must_call_llm:
                    res = evaluator.evaluate(q, ans, mode="checklist")
                    self.assertEqual(res["score"], 1)
            self.assertEqual(mock_chat.call_count, len(must_call_llm))


class TestLiveSessionResilience(unittest.TestCase):
    def test_interviewer_followup_falls_back_on_connection_error(self):
        q = _sample_question(level="inference")
        with patch.object(interviewer, "chat", side_effect=llm.LLMConnectionError("offline")):
            msg = interviewer.ask_followup(q, "because it was strange")
        self.assertIn(msg, interviewer.FALLBACK_FOLLOWUPS["inference"])

    def test_reporter_falls_back_on_connection_error(self):
        history = [
            {
                "question": _sample_question(1, "recall"),
                "answer": "a teacup",
                "evaluation": {
                    "score": 2,
                    "reasoning": "Complete.",
                    "missing": "",
                    "child_said_dont_know": False,
                },
            }
        ]
        with patch.object(reporter, "chat", side_effect=llm.LLMConnectionError("offline")) as mock_chat:
            rep = reporter.generate_report(history)
        mock_chat.assert_called_once()
        self.assertIn("Offline Fallback", rep)
        self.assertIn("could not be reached", rep)
        self.assertIn("Overall:", rep)

    def test_reporter_excludes_eval_failed_from_prompt_transcript(self):
        q_ok = _sample_question(1, "recall")
        q_fail = _sample_question(2, "comprehension")
        q_fail["text"] = "FAILED_QUESTION_TEXT"
        history = [
            {
                "question": q_ok,
                "answer": "a teacup and bread-and-butter",
                "evaluation": {
                    "score": 2,
                    "reasoning": "Complete.",
                    "missing": "",
                    "child_said_dont_know": False,
                },
            },
            {
                "question": q_fail,
                "answer": "FAILED_CHILD_ANSWER",
                "evaluation": {
                    "score": 0,
                    "reasoning": "Evaluation unavailable (LLMParseError).",
                    "missing": "",
                    "child_said_dont_know": False,
                    "eval_failed": True,
                },
            },
        ]
        with patch.object(reporter, "chat", return_value="Mocked narrative report") as mock_chat:
            rep = reporter.generate_report(history)

        self.assertEqual(rep, "Mocked narrative report")
        mock_chat.assert_called_once()
        prompt_sent = mock_chat.call_args.args[0]
        self.assertIn("a teacup and bread-and-butter", prompt_sent)
        self.assertNotIn("FAILED_CHILD_ANSWER", prompt_sent)
        self.assertNotIn("FAILED_QUESTION_TEXT", prompt_sent)
        self.assertNotIn("Evaluation unavailable", prompt_sent)

    def test_reporter_skips_llm_when_all_answers_eval_failed(self):
        history = [
            {
                "question": _sample_question(1, "recall"),
                "answer": "a teacup",
                "evaluation": {
                    "score": 0,
                    "reasoning": "Evaluation unavailable (LLMConnectionError).",
                    "missing": "",
                    "child_said_dont_know": False,
                    "eval_failed": True,
                },
            },
            {
                "question": _sample_question(2, "inference"),
                "answer": "she was curious",
                "evaluation": {
                    "score": 0,
                    "reasoning": "Evaluation unavailable (LLMParseError).",
                    "missing": "",
                    "child_said_dont_know": False,
                    "eval_failed": True,
                },
            },
        ]
        with patch.object(reporter, "chat", return_value="Should not be called") as mock_chat:
            rep = reporter.generate_report(history)

        mock_chat.assert_not_called()
        self.assertIn("Offline Fallback", rep)
        self.assertIn("No answers could be automatically scored", rep)
        self.assertNotIn("could not be reached", rep)
        self.assertIn("Overall: N/A (no answers could be scored)", rep)
        self.assertIn("2 of 2 answer(s) could not be automatically scored", rep)

    def test_graph_route_skips_followup_when_eval_failed(self):
        q = _sample_question()
        # score == 1 normalde followup açar; eval_failed=True iken doğrudan next'e geçmeli
        state = {
            "questions": [q, q],
            "idx": 0,
            "followups_used": 0,
            "current_answers": ["a teacup"],
            "child_answer": "a teacup",
            "last_eval": {"score": 1, "child_said_dont_know": False, "eval_failed": True},
            "history": [],
            "bot_message": "",
            "done": False,
            "report": "",
        }
        self.assertEqual(graph.route(state), "next")

    def test_end_to_end_graph_completes_when_ollama_is_down(self):
        """Ollama tamamen kapalıyken 2 soruluk oturum çökmeden tamamlanıp yedek rapor üretmeli."""
        q1 = _sample_question(1, "recall")
        q2 = _sample_question(2, "comprehension")
        app_graph = graph.build_graph()
        state = {
            "questions": [q1, q2],
            "idx": 0,
            "followups_used": 0,
            "current_answers": [],
            "child_answer": "",
            "last_eval": {},
            "history": [],
            "bot_message": "",
            "done": False,
            "report": "",
        }
        with patch.object(llm.ollama, "chat", side_effect=ConnectionError("Ollama down")):
            with patch.object(config, "EVAL_VOTES", 1):
                state["child_answer"] = "a teacup and bread"
                state = app_graph.invoke(state)
                self.assertFalse(state["done"])
                self.assertEqual(state["idx"], 1)
                self.assertTrue(state["last_eval"].get("eval_failed"))

                state["child_answer"] = "she threw dishes"
                state = app_graph.invoke(state)
                self.assertTrue(state["done"])
                self.assertEqual(len(state["history"]), 2)
                self.assertIn("Offline Fallback", state["report"])


class TestHoldoutEvalInfrastructure(unittest.TestCase):
    def test_run_eval_parser_and_output_path_preserve_baseline(self):
        parser = build_parser()
        default_args = parser.parse_args([])
        self.assertEqual(default_args.test_set, DEFAULT_TEST_SET)

        custom_args = parser.parse_args(["--test-set", "eval/test_set_holdout.csv"])
        self.assertEqual(custom_args.test_set, "eval/test_set_holdout.csv")

        p_default = build_output_path("qwen3:8b", 1, "checklist", True, test_set_stem="test_set")
        p_holdout = build_output_path("qwen3:8b", 1, "checklist", True, test_set_stem="test_set_holdout")
        self.assertEqual(p_default.name, "qwen3_8b_v1_checklist_para.csv")
        self.assertEqual(p_holdout.name, "qwen3_8b_v1_checklist_para_test_set_holdout.csv")
        self.assertNotEqual(p_default, p_holdout)

    def test_holdout_csv_integrity_and_coverage(self):
        qpath = ROOT / "data" / "questions" / "alice_wonderland_faz4.json"
        questions = {q["id"]: q for q in json.loads(qpath.read_text(encoding="utf-8"))}

        hpath = ROOT / "eval" / "test_set_holdout.csv"
        self.assertTrue(hpath.exists())
        with hpath.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        self.assertEqual(len(rows), 28)
        expected_types = {
            "correct",
            "broken_english",
            "partial",
            "wrong",
            "irrelevant",
            "dont_know",
            "guess_without_reading",
        }
        found_types = {r["answer_type"] for r in rows}
        self.assertEqual(found_types, expected_types)

        found_levels = set()
        for r in rows:
            qid = int(r["question_id"])
            score = int(r["human_score"])
            self.assertIn(qid, questions)
            self.assertIn(score, (0, 1, 2))
            self.assertTrue(r["child_answer"].strip())
            found_levels.add(questions[qid]["level"])
            # Q8 zamir terslemesi nedeniyle yalnızca net score=0 satırlarında kullanılmalı
            if qid == 8:
                self.assertEqual(score, 0)
                self.assertIn(r["answer_type"], ("dont_know", "irrelevant"))

        self.assertEqual(found_levels, {"recall", "comprehension", "inference", "theme_emotion"})


class TestScoringAndPrepareBookCLI(unittest.TestCase):
    def test_scoring_excludes_eval_failed_items(self):
        history = [
            {
                "question": _sample_question(1, "recall"),
                "answer": "a teacup and bread-and-butter",
                "evaluation": {
                    "score": 2,
                    "reasoning": "Complete.",
                    "missing": "",
                    "child_said_dont_know": False,
                },
            },
            {
                "question": _sample_question(2, "comprehension"),
                "answer": "the cook threw pans",
                "evaluation": {
                    "score": 0,
                    "reasoning": "Evaluation unavailable (LLMConnectionError).",
                    "missing": "",
                    "child_said_dont_know": False,
                    "eval_failed": True,
                },
            },
        ]
        s = scoring.summarize(history)
        self.assertEqual(s["overall_average"], 2.0)
        self.assertEqual(s["overall_label"], "High")
        self.assertEqual(s["scored_questions"], 1)
        self.assertEqual(s["failed_count"], 1)
        self.assertEqual(s["read_signal"], "strong signs the child read the book")
        self.assertIn("recall", s["levels"])
        self.assertNotIn("comprehension", s["levels"])

    def test_scoring_all_eval_failed_returns_na_and_clean_fallback_report(self):
        history = [
            {
                "question": _sample_question(1, "recall"),
                "answer": "a teacup",
                "evaluation": {
                    "score": 0,
                    "reasoning": "Evaluation unavailable (LLMConnectionError).",
                    "missing": "",
                    "child_said_dont_know": False,
                    "eval_failed": True,
                },
            },
            {
                "question": _sample_question(2, "inference"),
                "answer": "she was curious",
                "evaluation": {
                    "score": 0,
                    "reasoning": "Evaluation unavailable (LLMParseError).",
                    "missing": "",
                    "child_said_dont_know": False,
                    "eval_failed": True,
                },
            },
        ]
        s = scoring.summarize(history)
        self.assertIsNone(s["overall_average"])
        self.assertEqual(s["overall_label"], "N/A")
        self.assertEqual(s["read_signal"], "unknown")
        self.assertEqual(s["scored_questions"], 0)
        self.assertEqual(s["failed_count"], 2)
        self.assertEqual(s["levels"], {})

        with patch.object(reporter, "chat", side_effect=llm.LLMConnectionError("offline")):
            rep = reporter.generate_report(history)
        self.assertIn("Overall: N/A (no answers could be scored)", rep)
        self.assertNotIn("None/2.00", rep)
        self.assertIn("2 of 2 answer(s) could not be automatically scored", rep)

    def test_prepare_book_cli_handles_llm_connection_error_cleanly(self):
        argv = [
            "prepare_book.py",
            "data/books/peter_rabbit.txt",
            "--title",
            "Test Book",
            "--slug",
            "__nonexistent_test_slug__",
            "--analyze-only",
        ]
        buf = io.StringIO()
        with patch.object(sys, "argv", argv):
            with patch.object(
                prepare_book,
                "analyze_book",
                side_effect=llm.LLMConnectionError("connection refused"),
            ):
                with redirect_stderr(buf):
                    with self.assertRaises(SystemExit) as cm:
                        prepare_book.main()

        err_out = buf.getvalue()
        self.assertEqual(cm.exception.code, 1)
        self.assertIn("ERROR: Could not reach the local Ollama service", err_out)
        self.assertIn("checkpoint", err_out)
        self.assertNotIn("Traceback", err_out)

    def test_prepare_book_cli_handles_plan_connection_error_and_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) ValueError (ör. checkpoint uyuşmazlığı) temiz stderr + exit 1
            argv_val = [
                "prepare_book.py",
                "data/books/peter_rabbit.txt",
                "--title",
                "Test Book",
                "--slug",
                "__nonexistent_test_slug__",
                "--analyze-only",
            ]
            buf_val = io.StringIO()
            with patch.object(sys, "argv", argv_val):
                with patch.object(
                    prepare_book,
                    "analyze_book",
                    side_effect=ValueError("Checkpoint mismatch"),
                ):
                    with redirect_stderr(buf_val):
                        with self.assertRaises(SystemExit) as cm_val:
                            prepare_book.main()
            self.assertEqual(cm_val.exception.code, 1)
            self.assertIn("ERROR: Book analysis failed: Checkpoint mismatch", buf_val.getvalue())
            self.assertNotIn("Traceback", buf_val.getvalue())

            # 2) plan_questions sırasında LLMConnectionError -> --plan-only notu + exit 1
            argv_plan = [
                "prepare_book.py",
                "--slug",
                "peter_rabbit",
                "--plan-only",
                "--overwrite",
            ]
            buf_plan = io.StringIO()
            with patch.object(sys, "argv", argv_plan):
                with patch.object(
                    prepare_book,
                    "plan_questions",
                    side_effect=llm.LLMConnectionError("offline during plan"),
                ):
                    with redirect_stderr(buf_plan):
                        with self.assertRaises(SystemExit) as cm_plan:
                            prepare_book.main()
            self.assertEqual(cm_plan.exception.code, 1)
            self.assertIn("ERROR: Could not reach the local Ollama service during question planning", buf_plan.getvalue())
            self.assertIn("--plan-only", buf_plan.getvalue())
            self.assertNotIn("Traceback", buf_plan.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
