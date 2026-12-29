"""FAZ 3 Evaluator ve Paragraf Bağlamı için LLM çağrısı yapmayan deterministik birim testleri."""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import clean_subprocess_env, install_test_isolation

install_test_isolation()

import config
import graph
from agents import evaluator, planner
from eval.run_eval import build_output_path, build_parser, enrich_questions_with_paragraphs
from schemas import ChecklistEvaluation, Evaluation, Question


def _sample_question(with_paragraph: bool = True) -> dict:
    q = {
        "id": 4,
        "level": "comprehension",
        "text": "Why did Mr. McGregor chase Peter?",
        "reference_answer": "because Peter was stealing from his garden",
        "evidence": (
            "Mr. McGregor was on his hands and knees planting out young cabbages, "
            "but he jumped up and ran after Peter, waving a rake and calling out, 'Stop thief!'"
        ),
        "chapter": 1,
        "is_detail": False,
        "evidence_verified": True,
    }
    if with_paragraph:
        q["evidence_paragraph"] = (
            "FIRST he ate some lettuces and some broad beans;\n\n"
            "AND then he ate some radishes;\n\n"
            "MR. McGREGOR was on his hands and knees planting out young cabbages, "
            "but he jumped up and ran after Peter, waving a rake and calling out, 'Stop thief!'"
        )
    return q


class TestExtractEvidenceParagraph(unittest.TestCase):
    def test_single_paragraph_exact_match(self):
        chapter = (
            "Intro paragraph about the forest.\n\n"
            "Peter wore a blue jacket with brass buttons while walking down the lane.\n\n"
            "Closing paragraph about supper."
        )
        para = planner.extract_evidence_paragraph(
            "Peter wore a blue jacket with brass buttons",
            chapter,
            target_words=10,
            max_words=30,
        )
        self.assertIn("blue jacket with brass buttons", para)
        self.assertLessEqual(len(para.split()), 30)

    def test_peter_rabbit_real_questions_and_neighbor_expansion(self):
        questions = json.loads(
            (ROOT / "data" / "questions" / "peter_rabbit.json").read_text(encoding="utf-8")
        )
        profile = json.loads(
            (ROOT / "data" / "profiles" / "peter_rabbit.json").read_text(encoding="utf-8")
        )
        chapters = {c["id"]: c["text"] for c in profile["chapters"]}

        extracted = {}
        for q in questions:
            para = planner.extract_evidence_paragraph(q["evidence"], chapters[q["chapter"]])
            self.assertTrue(para, f"Q{q['id']} için paragraf boş döndü")
            self.assertLessEqual(
                len(para.split()),
                config.EVAL_PARAGRAPH_MAX_WORDS,
                f"Q{q['id']} kelime tavanını aştı",
            )
            extracted[q["id"]] = para

        # Q4: önceki sebze yeme bağlamı dahil olmalı
        self.assertIn("radishes", extracted[4].lower())
        # Q2 ve Q5: \n\n sınırını aşan kanıtın iki yarısı da kapsanmalı
        self.assertIn("cabbages", extracted[2].lower())
        self.assertIn("potatoes", extracted[2].lower())
        self.assertIn("kertyschoo", extracted[5].lower())
        self.assertIn("jumped out of a window", extracted[5].lower())
        # Q8: sonraki paragraftaki uyarı sonucu dahil olmalı
        self.assertIn("pie", extracted[8].lower())

    def test_long_paragraph_trimmed_around_evidence(self):
        prefix = " ".join(f"Prefix sentence {i} describes the quiet garden." for i in range(40))
        target = "Suddenly Peter lost his blue jacket near the gooseberry net."
        suffix = " ".join(f"Suffix sentence {i} describes the sparrows flying." for i in range(40))
        huge_para = f"{prefix} {target} {suffix}"

        para = planner.extract_evidence_paragraph(target, huge_para, target_words=120, max_words=200)
        self.assertIn("lost his blue jacket near the gooseberry net", para)
        self.assertLessEqual(len(para.split()), 200)

    def test_missing_evidence_returns_empty(self):
        para = planner.extract_evidence_paragraph(
            "completely unrelated sentence not in text",
            "Once upon a time there were four little rabbits.",
        )
        self.assertEqual(para, "")

    def test_nfkc_ligature_and_smart_quotes(self):
        chapter = "Then he tried to ﬁnd his way; ‘Stop thief!’ shouted Mr. McGregor—very loudly."
        para = planner.extract_evidence_paragraph(
            "tried to find his way; 'Stop thief!' shouted Mr. McGregor-very loudly",
            chapter,
        )
        self.assertIn("Stop thief!", para)


class TestChecklistScoring(unittest.TestCase):
    def test_all_full_gives_2(self):
        data = {
            "items": [
                {"point": "stealing vegetables", "status": "full"},
                {"point": "in Mr. McGregor's garden", "status": "full"},
            ],
            "contradicts_evidence": False,
            "child_said_dont_know": False,
        }
        self.assertEqual(evaluator.score_checklist(data), 2)

    def test_partial_or_mixed_gives_1(self):
        mixed = {
            "items": [
                {"point": "p1", "status": "full"},
                {"point": "p2", "status": "missed"},
            ],
            "contradicts_evidence": False,
            "child_said_dont_know": False,
        }
        partial_only = {
            "items": [{"point": "p1", "status": "partial"}],
            "contradicts_evidence": False,
            "child_said_dont_know": False,
        }
        self.assertEqual(evaluator.score_checklist(mixed), 1)
        self.assertEqual(evaluator.score_checklist(partial_only), 1)

    def test_all_missed_or_empty_gives_0(self):
        missed = {
            "items": [{"point": "p1", "status": "missed"}],
            "contradicts_evidence": False,
            "child_said_dont_know": False,
        }
        empty = {"items": [], "contradicts_evidence": False, "child_said_dont_know": False}
        self.assertEqual(evaluator.score_checklist(missed), 0)
        self.assertEqual(evaluator.score_checklist(empty), 0)

    def test_dont_know_and_contradiction_override_to_0(self):
        dk = {
            "items": [{"point": "p1", "status": "full"}],
            "contradicts_evidence": False,
            "child_said_dont_know": True,
        }
        contra = {
            "items": [{"point": "p1", "status": "full"}],
            "contradicts_evidence": True,
            "child_said_dont_know": False,
        }
        self.assertEqual(evaluator.score_checklist(dk), 0)
        self.assertEqual(evaluator.score_checklist(contra), 0)


class TestEvaluatorModesAndVotes(unittest.TestCase):
    def test_empty_answer_short_circuits_without_llm(self):
        q = _sample_question()
        with patch.object(evaluator, "chat_json") as mock_chat:
            for mode in ("rubric", "checklist"):
                for ans in ("", "   \n\t "):
                    res = evaluator.evaluate(q, ans, mode=mode, use_paragraph=True)
                    self.assertEqual(res["score"], 0)
                    self.assertTrue(res["child_said_dont_know"])
            mock_chat.assert_not_called()

    def test_rubric_paragraph_toggle_and_fallback(self):
        q_with = _sample_question(with_paragraph=True)
        q_without = _sample_question(with_paragraph=False)
        fake_eval = {
            "score": 2,
            "reasoning": "Correct.",
            "missing": "",
            "child_said_dont_know": False,
        }
        with patch.object(evaluator, "chat_json", return_value=fake_eval) as mock_chat:
            with patch.object(config, "EVAL_VOTES", 1):
                evaluator.evaluate(q_with, "he ate vegetables", mode="rubric", use_paragraph=True)
                prompt_para = mock_chat.call_args.args[0]
                self.assertIn("radishes", prompt_para)
                self.assertEqual(mock_chat.call_args.kwargs["schema"], Evaluation)

                evaluator.evaluate(q_with, "he ate vegetables", mode="rubric", use_paragraph=False)
                prompt_sent = mock_chat.call_args.args[0]
                self.assertNotIn("radishes", prompt_sent)

                # evidence_paragraph yoksa evidence'a güvenli fallback
                evaluator.evaluate(q_without, "he ate vegetables", mode="rubric", use_paragraph=True)
                prompt_fb = mock_chat.call_args.args[0]
                self.assertIn("Stop thief!", prompt_fb)

    def test_checklist_mode_returns_evaluation_contract(self):
        q = _sample_question(with_paragraph=True)
        fake_cl = {
            "items": [
                {"point": "Peter was in garden", "status": "full"},
                {"point": "stealing vegetables", "status": "missed"},
            ],
            "contradicts_evidence": False,
            "reasoning": "Mentioned garden only.",
            "missing": "Stealing vegetables.",
            "child_said_dont_know": False,
        }
        with patch.object(evaluator, "chat_json", return_value=fake_cl) as mock_chat:
            with patch.object(config, "EVAL_VOTES", 1):
                res = evaluator.evaluate(q, "he was in his garden", mode="checklist", use_paragraph=True)
                self.assertEqual(mock_chat.call_args.kwargs["schema"], ChecklistEvaluation)
                self.assertEqual(res["score"], 1)
                self.assertEqual(set(res.keys()), set(Evaluation.model_fields.keys()))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            evaluator.evaluate(_sample_question(), "blue", mode="unknown")

    def test_config_defaults_use_checklist_and_paragraph(self):
        """FAZ 4 terfisi: varsayılan değerlendirme checklist + evidence_paragraph olmalı."""
        self.assertEqual(config.EVAL_MODE, "checklist")
        self.assertTrue(config.EVAL_USE_PARAGRAPH)

        q = _sample_question(with_paragraph=True)
        fake_cl = {
            "items": [{"point": "stealing from garden", "status": "full"}],
            "contradicts_evidence": False,
            "reasoning": "Complete.",
            "missing": "",
            "child_said_dont_know": False,
        }
        with patch.object(evaluator, "chat_json", return_value=fake_cl) as mock_chat:
            with patch.object(config, "EVAL_VOTES", 1):
                res = evaluator.evaluate(q, "he stole vegetables from the garden")
                self.assertEqual(mock_chat.call_args.kwargs["schema"], ChecklistEvaluation)
                self.assertIn("radishes", mock_chat.call_args.args[0])
                self.assertEqual(res["score"], 2)

    def test_eval_votes_median_selection(self):
        q = _sample_question()
        votes_rubric = [
            {"score": 0, "reasoning": "r0", "missing": "m", "child_said_dont_know": False},
            {"score": 2, "reasoning": "r2", "missing": "", "child_said_dont_know": False},
            {"score": 1, "reasoning": "r1", "missing": "m", "child_said_dont_know": False},
        ]
        with patch.object(evaluator, "chat_json", side_effect=votes_rubric) as mock_chat:
            with patch.object(config, "EVAL_VOTES", 3):
                res = evaluator.evaluate(q, "partial answer", mode="rubric")
                self.assertEqual(res["score"], 1)
                self.assertEqual(res["reasoning"], "r1")
                self.assertEqual(mock_chat.call_count, 3)
                self.assertEqual(mock_chat.call_args.kwargs["temperature"], 0.3)

        votes_checklist = [
            {
                "items": [{"point": "p", "status": "missed"}],
                "contradicts_evidence": False,
                "reasoning": "c0",
                "missing": "all",
                "child_said_dont_know": False,
            },
            {
                "items": [{"point": "p", "status": "full"}],
                "contradicts_evidence": False,
                "reasoning": "c2a",
                "missing": "",
                "child_said_dont_know": False,
            },
            {
                "items": [{"point": "p", "status": "full"}],
                "contradicts_evidence": False,
                "reasoning": "c2b",
                "missing": "",
                "child_said_dont_know": False,
            },
        ]
        with patch.object(evaluator, "chat_json", side_effect=votes_checklist):
            with patch.object(config, "EVAL_VOTES", 3):
                res = evaluator.evaluate(q, "good answer", mode="checklist")
                self.assertEqual(res["score"], 2)


class TestGraphFollowupIntegration(unittest.TestCase):
    def test_combine_and_evaluate_node_monotonic_score(self):
        self.assertEqual(graph._combine(["peter ran"]), "peter ran")
        combined = graph._combine(["peter ran", "jumped out the window"])
        self.assertIn("First answer: peter ran", combined)
        self.assertIn("After a hint, the child added: jumped out the window", combined)

        q = _sample_question()
        base_state = {
            "questions": [q],
            "idx": 0,
            "followups_used": 1,
            "current_answers": ["peter was in his garden"],
            "child_answer": "i dont know",
            "last_eval": {
                "score": 1,
                "reasoning": "first partial",
                "missing": "stealing",
                "child_said_dont_know": False,
            },
            "history": [],
            "bot_message": "",
            "done": False,
            "report": "",
        }
        # Takip cevabında evaluator 0 verse bile önceki 1 puan korunmalı
        lower_eval = {
            "score": 0,
            "reasoning": "said dont know after hint",
            "missing": "all",
            "child_said_dont_know": False,
        }
        with patch.object(graph, "evaluate", return_value=lower_eval) as mock_ev:
            out = graph.evaluate_node(base_state)
            self.assertEqual(out["last_eval"]["score"], 1)
            self.assertIn("After a hint, the child added: i dont know", mock_ev.call_args.args[1])

        # Takip cevabında puan yükselirse (1 -> 2) yeni puan alınmalı
        higher_eval = {
            "score": 2,
            "reasoning": "complete after hint",
            "missing": "",
            "child_said_dont_know": False,
        }
        with patch.object(graph, "evaluate", return_value=higher_eval):
            out = graph.evaluate_node(base_state)
            self.assertEqual(out["last_eval"]["score"], 2)

    def test_route_decisions(self):
        q = _sample_question()
        state = {
            "questions": [q, q],
            "idx": 0,
            "followups_used": 0,
            "current_answers": ["partial"],
            "child_answer": "partial",
            "last_eval": {"score": 1, "child_said_dont_know": False},
            "history": [],
            "bot_message": "",
            "done": False,
            "report": "",
        }
        self.assertEqual(graph.route(state), "followup")

        state_dk = dict(state, last_eval={"score": 0, "child_said_dont_know": True})
        self.assertEqual(graph.route(state_dk), "next")

        # Plan 23: Yanlış/uydurma cevapta (score == 0) takip sorusu açılmamalı
        state_zero_mid = dict(state, last_eval={"score": 0, "child_said_dont_know": False})
        self.assertEqual(graph.route(state_zero_mid), "next")

        state_zero_last = dict(
            state,
            idx=1,
            last_eval={"score": 0, "child_said_dont_know": False},
        )
        self.assertEqual(graph.route(state_zero_last), "finish")


class TestRunEvalHelpersAndCompatibility(unittest.TestCase):
    def test_enrich_questions_with_full_book_fallback_and_immutability(self):
        q_raw = _sample_question(with_paragraph=False)
        q_raw["chapter"] = 999  # kasıtlı yanlış bölüm -> tüm kitap fallback testi
        orig = {4: q_raw}
        profile_path = ROOT / "data" / "profiles" / "peter_rabbit.json"

        enriched = enrich_questions_with_paragraphs(orig, profile_path)
        self.assertIn("radishes", enriched[4]["evidence_paragraph"].lower())
        # Orijinal sözlük mutasyona uğramamalı
        self.assertNotIn("evidence_paragraph", orig[4])

    def test_build_output_path_never_overwrites_baseline(self):
        p_auto = build_output_path("qwen3:8b", 1, "rubric", True)
        p_tag = build_output_path("qwen3:8b", 1, "checklist", True, tag="ab_test1")
        self.assertNotEqual(p_auto.name, "qwen3_8b_v1.csv")
        self.assertEqual(p_auto.name, "qwen3_8b_v1_rubric_para.csv")
        self.assertEqual(p_tag.name, "qwen3_8b_v1_ab_test1.csv")

    def test_existing_peter_rabbit_questions_schema_backward_compatible(self):
        raw = json.loads(
            (ROOT / "data" / "questions" / "peter_rabbit.json").read_text(encoding="utf-8")
        )
        for item in raw:
            q = Question.model_validate(item)
            self.assertEqual(q.evidence_paragraph, "")

    def test_evaluator_prompt_placeholders_match(self):
        expected = {"question", "reference_answer", "evidence", "child_answer"}
        for fname in ("evaluator.txt", "evaluator_checklist.txt"):
            text = (ROOT / "prompts" / fname).read_text(encoding="utf-8")
            found = set(re.findall(r"\{\{(\w+)\}\}", text))
            self.assertEqual(found, expected, f"{fname} placeholder uyuşmazlığı")

    def test_evaluator_prompts_have_no_test_book_leakage(self):
        """Test kitabına özgü isim/nesne/olay terimleri evaluator promptlarına sızmamalı."""
        forbidden_terms = (
            "peter",
            "mcgregor",
            "rabbit",
            "benjamin",
            "bunny",
            "jacket",
            "shoes",
            "lavender",
            "tobacco",
            "cabbages",
            "potatoes",
            "radishes",
            "sneezed",
            "kertyschoo",
            "gooseberry",
        )
        pattern = re.compile(r"\b(" + "|".join(forbidden_terms) + r")\b", re.IGNORECASE)
        for fname in ("evaluator.txt", "evaluator_checklist.txt"):
            text = (ROOT / "prompts" / fname).read_text(encoding="utf-8")
            matches = pattern.findall(text)
            self.assertEqual(
                matches,
                [],
                f"{fname} içinde test kitabına özgü terim sızıntısı: {matches}",
            )

    def test_evaluator_prompts_within_word_budget(self):
        """8B modelin kural kaçırmaması için evaluator promptları <= 650 kelime kalmalı."""
        for fname in ("evaluator.txt", "evaluator_checklist.txt"):
            text = (ROOT / "prompts" / fname).read_text(encoding="utf-8")
            word_count = len(text.split())
            self.assertLessEqual(
                word_count,
                650,
                f"{fname} kelime bütçesini aştı: {word_count} > 650",
            )

    def test_run_eval_parser_defaults_and_no_use_paragraph(self):
        """run_eval.py varsayılanları config.py ile uyumlu olmalı ve --no-use-paragraph çalışmalı."""
        parser = build_parser()
        args_default = parser.parse_args([])
        self.assertEqual(args_default.mode, "checklist")
        self.assertTrue(args_default.use_paragraph)

        args_sent = parser.parse_args(["--mode", "rubric", "--no-use-paragraph"])
        self.assertEqual(args_sent.mode, "rubric")
        self.assertFalse(args_sent.use_paragraph)

        args_para = parser.parse_args(["--use-paragraph"])
        self.assertTrue(args_para.use_paragraph)

    def test_verify_questions_check_only_does_not_modify_file(self):
        """verify_questions.py --check-only hedef soru dosyasını değiştirmeden doğrulamalı."""
        qpath = ROOT / "data" / "questions" / "peter_rabbit_faz2.json"
        before = qpath.read_bytes()
        proc = subprocess.run(
            [sys.executable, str(ROOT / "verify_questions.py"), "peter_rabbit_faz2", "--check-only"],
            cwd=str(ROOT),
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("check-only (not written)", proc.stdout)
        self.assertEqual(qpath.read_bytes(), before)


if __name__ == "__main__":
    unittest.main(verbosity=2)
