"""FAZ 2 Planner için LLM çağrısı yapmayan deterministik birim ve şema testleri."""

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import clean_subprocess_env, install_test_isolation

install_test_isolation()

import config
from agents import planner
from eval.eval_pipeline import evaluate_questions
from schemas import (
    PlannerOutput,
    Question,
    QuestionReview,
    RoundTripAnswer,
    RoundTripMatch,
)


def _make_chunk(cid: int, text: str) -> dict:
    return {"id": cid, "text": text, "analysis": {}}


def _make_profile(chunks: list[dict]) -> dict:
    return {
        "title": "Synthetic Book",
        "global": {
            "overall_summary": "A synthetic test story.",
            "main_characters": [{"name": "Peter", "role": "hero"}],
            "main_idea": "Curiosity and caution.",
            "central_message": "Be careful.",
            "key_details": ["blue jacket with brass buttons"],
        },
        "chapters": chunks,
    }


def _long_text(seed_sentences: list[str], min_words: int = 135) -> str:
    base = " ".join(seed_sentences)
    filler = " The garden path wound quietly past neat rows of green lettuce and wooden fences."
    while len(base.split()) < min_words:
        base += filler
    return base


class TestPrefiltersAndEvidence(unittest.TestCase):
    def test_verify_evidence_exact_short_and_punctuation_snapping(self):
        chunk = "He found a door in a wall; but it was locked, and there was no room."

        # 5 kelimeden kısa kanıt reddedilmeli
        ok_short, _ = planner.verify_evidence("a locked door", chunk)
        self.assertFalse(ok_short)

        # Birebir eşleşme geçmeli
        ok_exact, ev_exact = planner.verify_evidence(
            "He found a door in a wall; but it was locked", chunk
        )
        self.assertTrue(ok_exact)
        self.assertEqual(ev_exact, "He found a door in a wall; but it was locked")

        # Noktalı virgül yerine virgül gelse bile orijinal metne oturtulmalı (snapping)
        ok_snap, ev_snap = planner.verify_evidence(
            "He found a door in a wall, but it was locked", chunk
        )
        self.assertTrue(ok_snap)
        self.assertEqual(ev_snap, "He found a door in a wall; but it was locked")
        self.assertIn(planner._norm(ev_snap), planner._norm(chunk))

        # Metinde olmayan kanıt reddedilmeli
        ok_fake, _ = planner.verify_evidence(
            "He discovered a golden spaceship behind the wall", chunk
        )
        self.assertFalse(ok_fake)

    def test_prefilter_rejects_bad_candidates_before_review(self):
        chunk_text = _long_text([
            "Peter wore a blue jacket with brass buttons when he entered the garden.",
            "Mr. McGregor chased Peter with a wooden rake near the cabbages.",
        ])
        profile = _make_profile([_make_chunk(1, chunk_text)])

        bad_candidates = [
            # Evet/Hayır (YES_NO_STARTS)
            {
                "level": "recall",
                "text": "Did Peter wear a blue jacket?",
                "reference_answer": "Blue jacket",
                "evidence": "Peter wore a blue jacket with brass buttons when he entered the garden.",
                "is_detail": True,
            },
            # Evet/Hayır (modal fiil)
            {
                "level": "inference",
                "text": "Could Peter escape from Mr. McGregor?",
                "reference_answer": "By running quickly",
                "evidence": "Mr. McGregor chased Peter with a wooden rake near the cabbages.",
                "is_detail": False,
            },
            # Kısa kanıt (< 5 kelime)
            {
                "level": "recall",
                "text": "What color was Peter's jacket?",
                "reference_answer": "Blue",
                "evidence": "blue jacket",
                "is_detail": True,
            },
            # Çekirdek referans cevap > 15 kelime
            {
                "level": "comprehension",
                "text": "What happened when Peter entered the garden?",
                "reference_answer": (
                    "Peter wore his brand new blue jacket with shiny brass buttons while "
                    "running quickly past the wooden fence and into the garden"
                ),
                "evidence": "Peter wore a blue jacket with brass buttons when he entered the garden.",
                "is_detail": False,
            },
            # Toplam referans cevap > 22 kelime (optional çok uzun)
            {
                "level": "comprehension",
                "text": "Why did Mr. McGregor chase Peter?",
                "reference_answer": (
                    "He saw Peter in the garden (optional: and waved a very large heavy "
                    "wooden garden rake near the green cabbages and lettuce rows)"
                ),
                "evidence": "Mr. McGregor chased Peter with a wooden rake near the cabbages.",
                "is_detail": False,
            },
            # Soru işareti eksik
            {
                "level": "recall",
                "text": "Tell me what tool Mr. McGregor used",
                "reference_answer": "A wooden rake",
                "evidence": "Mr. McGregor chased Peter with a wooden rake near the cabbages.",
                "is_detail": True,
            },
            # Yasaklı kalıp ("the child")
            {
                "level": "theme_emotion",
                "text": "How did the child feel in the garden?",
                "reference_answer": "Scared",
                "evidence": "Mr. McGregor chased Peter with a wooden rake near the cabbages.",
                "is_detail": False,
            },
        ]

        review_calls = 0

        def fake_chat_json(prompt, schema=None, **kwargs):
            nonlocal review_calls
            if schema is PlannerOutput:
                return PlannerOutput(questions=bad_candidates).model_dump()
            if schema is QuestionReview:
                review_calls += 1
                return QuestionReview(ok=True, problem="").model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        with patch.object(planner, "chat_json", side_effect=fake_chat_json):
            chosen = planner.plan_questions(profile)

        # Tüm bozuk adaylar ön filtrede elenmeli; QuestionReview hiç çağrılmamalı
        self.assertEqual(review_calls, 0)
        self.assertEqual(chosen, [])

    def test_optional_reference_answer_within_limits_passes(self):
        chunk_text = "Mr. McGregor jumped up and ran after Peter waving a rake."
        cand = {
            "level": "inference",
            "text": "Why was Peter frightened by Mr. McGregor?",
            "reference_answer": (
                "Because Mr. McGregor was angry and chasing him, "
                "(optional: he feared getting caught)"
            ),
            "evidence": "Mr. McGregor jumped up and ran after Peter waving a rake.",
        }
        ok, note = planner._prefilter_candidate(cand, chunk_text)
        self.assertTrue(ok, note)

    def test_meta_text_reference_rejected_in_prefilter(self):
        chunk_text = "Mr. McGregor jumped up and ran after Peter waving a rake."
        for phrase in ("the passage", "the text", "the excerpt", "this section"):
            cand = {
                "level": "recall",
                "text": f"What did Mr. McGregor wave in {phrase}?",
                "reference_answer": "A rake",
                "evidence": chunk_text,
            }
            ok, note = planner._prefilter_candidate(cand, chunk_text)
            self.assertFalse(ok, f"Should reject '{phrase}'")
            self.assertIn("meta-text reference", note)


class TestDeduplication(unittest.TestCase):
    def test_duplicate_evidence_and_questions_eliminated(self):
        chunk_text = _long_text([
            "He found a door in a wall; but it was locked tight.",
            "Peter lost his blue jacket near the gooseberry net in the garden.",
            "An old mouse carried peas and beans across the stone doorstep.",
        ])
        profile = _make_profile([_make_chunk(1, chunk_text)])

        cands = [
            # Q1 (recall) ve Q2 (comprehension) birebir aynı kanıtı paylaşıyor
            {
                "level": "recall",
                "text": "What did Peter find in the wall?",
                "reference_answer": "A locked door",
                "evidence": "He found a door in a wall; but it was locked tight.",
                "is_detail": True,
            },
            {
                "level": "comprehension",
                "text": "What happened after Peter found the door?",
                "reference_answer": "It was locked tight",
                "evidence": "He found a door in a wall; but it was locked tight.",
                "is_detail": False,
            },
            # Q3 alt-dizgi kanıt paylaşan kopya
            {
                "level": "recall",
                "text": "Where was the locked door located?",
                "reference_answer": "In a wall",
                "evidence": "He found a door in a wall",
                "is_detail": True,
            },
            # Q4 ve Q5 farklı kanıtlı temiz adaylar
            {
                "level": "recall",
                "text": "Where did Peter lose his blue jacket?",
                "reference_answer": "Near the gooseberry net",
                "evidence": "Peter lost his blue jacket near the gooseberry net in the garden.",
                "is_detail": True,
            },
            {
                "level": "comprehension",
                "text": "What was the old mouse carrying across the doorstep?",
                "reference_answer": "Peas and beans",
                "evidence": "An old mouse carried peas and beans across the stone doorstep.",
                "is_detail": False,
            },
        ]

        gen_calls = 0

        def fake_chat_json(prompt, schema=None, **kwargs):
            nonlocal gen_calls
            if schema is PlannerOutput:
                gen_calls += 1
                if gen_calls == 1:
                    return PlannerOutput(questions=cands).model_dump()
                return PlannerOutput(questions=[]).model_dump()
            if schema is QuestionReview:
                return QuestionReview(ok=True, problem="").model_dump()
            if schema is RoundTripAnswer:
                if "door" in prompt:
                    return RoundTripAnswer(answerable=True, answer="A locked door").model_dump()
                if "jacket" in prompt:
                    return RoundTripAnswer(answerable=True, answer="Near the gooseberry net").model_dump()
                return RoundTripAnswer(answerable=True, answer="Peas and beans").model_dump()
            if schema is RoundTripMatch:
                return RoundTripMatch(matches=True, reason="same").model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        with patch.object(planner, "chat_json", side_effect=fake_chat_json):
            chosen = planner.plan_questions(profile)

        # Q1 ve Q2'den yalnızca biri seçilmiş olmalı; toplam 3 benzersiz kanıtlı soru
        self.assertEqual(len(chosen), 3)
        qm = evaluate_questions(chosen, planner._norm(chunk_text))
        self.assertEqual(qm["duplicate_evidence_count"], 0)
        self.assertEqual(qm["evidence_reverified_rate"], 1.0)
        self.assertEqual(qm["short_evidence_count"], 0)


class TestStrictReviewAndRoundTrip(unittest.TestCase):
    def test_roundtrip_content_tokens_fastpass_synonym_judge_and_lazy_budget(self):
        chunk_text = _long_text([
            "Peter wore a blue jacket with brass buttons.",
            "Peter was dreadfully frightened when Mr. McGregor shouted loudly.",
            "Flopsy picked sweet blackberries along the sunny lane.",
            "Peter hid inside a watering can filled with cold water.",
            "Mother made warm camomile tea for Peter at bedtime.",
        ])
        profile = _make_profile([_make_chunk(1, chunk_text)])

        cands = [
            # 1) Stop-word hariç yüksek content-token örtüşmesi -> RoundTripMatch ÇAĞRILMAMALI
            {
                "level": "recall",
                "text": "What color was Peter's jacket?",
                "reference_answer": "Blue jacket",
                "evidence": "Peter wore a blue jacket with brass buttons.",
                "is_detail": True,
            },
            # 2) Eşanlamlı parafraze ("scared" vs "frightened") -> RoundTripMatch çağrılıp GEÇMELİ
            {
                "level": "theme_emotion",
                "text": "How did Peter feel when Mr. McGregor shouted?",
                "reference_answer": "Frightened",
                "evidence": "Peter was dreadfully frightened when Mr. McGregor shouted loudly.",
                "is_detail": False,
            },
            # 3) Yalnızca stop-word örtüşmesi ("in the" aynı, anlam farklı) -> RoundTripMatch reddetmeli
            {
                "level": "recall",
                "text": "Where did Flopsy pick blackberries?",
                "reference_answer": "In the dark cave",
                "evidence": "Flopsy picked sweet blackberries along the sunny lane.",
                "is_detail": True,
            },
            # 4) Round-trip answerable=False -> reddedilmeli ve sızmamalı
            {
                "level": "comprehension",
                "text": "Why did Peter climb into the watering can?",
                "reference_answer": "To hide from the gardener",
                "evidence": "Peter hid inside a watering can filled with cold water.",
                "is_detail": False,
            },
            # 5) İkinci recall adayı (3. elenince bu seçilmeli)
            {
                "level": "recall",
                "text": "What drink did Mother make for Peter at bedtime?",
                "reference_answer": "Camomile tea",
                "evidence": "Mother made warm camomile tea for Peter at bedtime.",
                "is_detail": True,
            },
        ]

        review_prompts = []
        rt_answer_calls = []
        rt_match_calls = []
        gen_calls = 0

        def fake_chat_json(prompt, schema=None, **kwargs):
            nonlocal gen_calls
            if schema is PlannerOutput:
                gen_calls += 1
                if gen_calls == 1:
                    return PlannerOutput(questions=cands).model_dump()
                return PlannerOutput(questions=[]).model_dump()
            if schema is QuestionReview:
                review_prompts.append(prompt)
                return QuestionReview(ok=True, problem="").model_dump()
            if schema is RoundTripAnswer:
                rt_answer_calls.append(prompt)
                if "jacket" in prompt:
                    return RoundTripAnswer(answerable=True, answer="A blue jacket").model_dump()
                if "shouted" in prompt:
                    return RoundTripAnswer(answerable=True, answer="He felt very scared").model_dump()
                if "Flopsy" in prompt:
                    # Yalnızca stop-word ("in", "the") örtüşür, içerik farklıdır
                    return RoundTripAnswer(answerable=True, answer="In the sunny lane").model_dump()
                if "watering can" in prompt:
                    return RoundTripAnswer(answerable=False, answer="").model_dump()
                if "bedtime" in prompt:
                    return RoundTripAnswer(answerable=True, answer="Warm camomile tea").model_dump()
                return RoundTripAnswer(answerable=False, answer="").model_dump()
            if schema is RoundTripMatch:
                rt_match_calls.append(prompt)
                if "PREDICTED ANSWER: He felt very scared" in prompt:
                    return RoundTripMatch(matches=True, reason="synonym").model_dump()
                return RoundTripMatch(matches=False, reason="cave vs lane").model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        with patch.object(planner, "chat_json", side_effect=fake_chat_json):
            chosen = planner.plan_questions(profile)

        # Reviewer promptu LEVEL bilgisini içermeli
        self.assertTrue(all("LEVEL:" in p for p in review_prompts))

        # Hızlı geçiş yapanlar (jacket, bedtime) RoundTripMatch çağırmamalı;
        # yalnızca parafraze (shouted) ve stop-word çakışması (Flopsy) hakeme gitmeli
        self.assertEqual(len(rt_match_calls), 2)
        self.assertTrue(any("scared" in p for p in rt_match_calls))
        self.assertTrue(any("sunny lane" in p for p in rt_match_calls))

        # Seçilenler: jacket, bedtime, shouted (watering can ve Flopsy elenmiş ve sızmamış olmalı)
        texts = [q["text"] for q in chosen]
        self.assertEqual(len(chosen), 3)
        self.assertIn("What color was Peter's jacket?", texts)
        self.assertIn("How did Peter feel when Mr. McGregor shouted?", texts)
        self.assertIn("What drink did Mother make for Peter at bedtime?", texts)
        self.assertNotIn("Why did Peter climb into the watering can?", texts)
        self.assertNotIn("Where did Flopsy pick blackberries?", texts)

        # Tüm seçilenler Question şemasına uymalı ve sızıntı 0 olmalı
        for q in chosen:
            Question.model_validate(q)
            self.assertTrue(q["review_ok"])
            self.assertTrue(q["roundtrip_ok"])
        qm = evaluate_questions(chosen, planner._norm(chunk_text))
        self.assertEqual(qm["review_failed_leaked_count"], 0)


class TestTargetedRetryAndZeroLeak(unittest.TestCase):
    def test_retry_fills_missing_level_and_never_leaks_rejected(self):
        ch1 = _make_chunk(
            1,
            _long_text([
                "Peter lost one shoe among the cabbages in the garden.",
                "Peter squeezed underneath the wooden gate to escape.",
            ]),
        )
        ch2 = _make_chunk(
            2,
            _long_text([
                "Peter remembered his cousin Benjamin Bunny warning him about cats.",
                "Peter felt deeply sorry after disobeying his mother's warning.",
            ]),
        )
        profile = _make_profile([ch1, ch2])

        retry_prompts = []

        def fake_chat_json(prompt, schema=None, **kwargs):
            if schema is PlannerOutput:
                # Retry promptu mu kontrol et
                if "missing level(s)" in prompt:
                    retry_prompts.append(prompt)
                    if len(retry_prompts) == 1:
                        return PlannerOutput(
                            questions=[
                                {
                                    "level": "theme_emotion",
                                    "text": "How did Peter feel after disobeying his mother?",
                                    "reference_answer": "Deeply sorry",
                                    "evidence": "Peter felt deeply sorry after disobeying his mother's warning.",
                                    "is_detail": False,
                                }
                            ]
                        ).model_dump()
                    return PlannerOutput(questions=[]).model_dump()

                # İlk tur: yalnızca recall ve reddedilecek bir inference üret
                if "cabbages" in prompt:
                    return PlannerOutput(
                        questions=[
                            {
                                "level": "recall",
                                "text": "Where did Peter lose one of his shoes?",
                                "reference_answer": "Among the cabbages",
                                "evidence": "Peter lost one shoe among the cabbages in the garden.",
                                "is_detail": True,
                            },
                            {
                                "level": "inference",
                                "text": "Why did Peter jump into the ocean?",
                                "reference_answer": "To swim away",
                                "evidence": "Peter squeezed underneath the wooden gate to escape.",
                                "is_detail": False,
                            },
                        ]
                    ).model_dump()
                return PlannerOutput(questions=[]).model_dump()

            if schema is QuestionReview:
                if "ocean" in prompt:
                    return QuestionReview(ok=False, problem="ocean not in passage").model_dump()
                return QuestionReview(ok=True, problem="").model_dump()
            if schema is RoundTripAnswer:
                if "shoes" in prompt:
                    return RoundTripAnswer(answerable=True, answer="Among the cabbages").model_dump()
                if "disobeying" in prompt:
                    return RoundTripAnswer(answerable=True, answer="Deeply sorry").model_dump()
                return RoundTripAnswer(answerable=False, answer="").model_dump()
            if schema is RoundTripMatch:
                return RoundTripMatch(matches=True, reason="ok").model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        with patch.object(planner, "chat_json", side_effect=fake_chat_json):
            chosen = planner.plan_questions(profile)

        # Retry en az 1 kez tetiklenmeli ve max PLANNER_MAX_RETRY_ROUNDS turu aşmamalı
        self.assertGreaterEqual(len(retry_prompts), 1)
        self.assertLessEqual(len(retry_prompts), config.PLANNER_MAX_RETRY_ROUNDS * 3)

        # Retry ile gelen theme_emotion seçilmeli; reddedilen "ocean" sorusu ASLA sızmamalı
        texts = [q["text"] for q in chosen]
        self.assertIn("How did Peter feel after disobeying his mother?", texts)
        self.assertNotIn("Why did Peter jump into the ocean?", texts)
        self.assertTrue(all(q["review_ok"] and q["roundtrip_ok"] for q in chosen))


class TestDynamicBudgetAndShortChunk(unittest.TestCase):
    def test_budget_for_short_medium_long_books_and_short_tail_chunk(self):
        # 1) 3 parçalık kısa kitap (son parça < 120 kelime)
        short_chunks = [
            _make_chunk(1, _long_text(["Chunk one story."], min_words=150)),
            _make_chunk(2, _long_text(["Chunk two story."], min_words=150)),
            _make_chunk(3, "Peter went home and drank camomile tea in bed."),  # 9 kelime (<120)
        ]
        plan_short = planner._select_chunks_and_budget(short_chunks)
        self.assertEqual([c["id"] for c, _ in plan_short], [1, 2, 3])
        self.assertEqual([n for _, n in plan_short], [5, 5, 2])

        # 2) 10 parçalık orta kitap
        med_chunks = [_make_chunk(i, _long_text([f"Chapter {i} event."])) for i in range(1, 11)]
        plan_med = planner._select_chunks_and_budget(med_chunks)
        self.assertEqual(len(plan_med), 10)
        total_med = sum(n for _, n in plan_med)
        self.assertGreaterEqual(total_med, 24)
        self.assertLessEqual(total_med, 32)

        # 3) 40 parçalık uzun kitap -> eşit aralıklı 10 parça (ilk ve son dahil), ~24-32 aday
        long_chunks = [_make_chunk(i, _long_text([f"Chapter {i} event."])) for i in range(1, 41)]
        plan_long = planner._select_chunks_and_budget(long_chunks)
        sampled_ids = [c["id"] for c, _ in plan_long]
        self.assertEqual(len(plan_long), config.PLANNER_MAX_CHUNKS)
        self.assertEqual(sampled_ids[0], 1)
        self.assertEqual(sampled_ids[-1], 40)
        total_long = sum(n for _, n in plan_long)
        self.assertGreaterEqual(total_long, 24)
        self.assertLessEqual(total_long, 32)


class TestPrepareBookPlanOnlyCLI(unittest.TestCase):
    def test_plan_only_guards(self):
        # Mevcut soru dosyasının üzerine --overwrite olmadan yazmayı reddetmeli
        proc_exists = subprocess.run(
            [
                sys.executable,
                str(ROOT / "prepare_book.py"),
                "--plan-only",
                "--slug",
                "peter_rabbit_auto",
            ],
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_exists.returncode, 0)
        self.assertIn("already exists", proc_exists.stderr)

        # Profil yoksa net hata vermeli
        proc_missing = subprocess.run(
            [
                sys.executable,
                str(ROOT / "prepare_book.py"),
                "--plan-only",
                "--slug",
                "nonexistent_book_slug_xyz",
            ],
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_missing.returncode, 0)
        self.assertIn("Profile file not found", proc_missing.stderr)

        # --analyze-only ve --plan-only birlikte reddedilmeli
        proc_conflict = subprocess.run(
            [
                sys.executable,
                str(ROOT / "prepare_book.py"),
                "--analyze-only",
                "--plan-only",
                "--slug",
                "nonexistent_book_slug_xyz",
            ],
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc_conflict.returncode, 0)
        self.assertIn("cannot be used together", proc_conflict.stderr)


class TestContainmentCrossLeakAndQuota(unittest.TestCase):
    def test_quota_and_num_questions_consistent_3_2_2_2(self):
        self.assertEqual(
            planner.QUOTA,
            {"recall": 3, "comprehension": 2, "inference": 2, "theme_emotion": 2},
        )
        self.assertEqual(sum(planner.QUOTA.values()), config.NUM_QUESTIONS)
        self.assertEqual(config.NUM_QUESTIONS, 9)

    def test_vr_nim3_q6_q7_caught_by_ref_containment_and_logged(self):
        profile = {
            "global": {"main_characters": [{"name": "Velveteen Rabbit"}, {"name": "Boy"}]},
            "chapters": [{"id": 6, "analysis": {"characters": ["little Rabbit"]}}],
        }
        char_tokens = planner.extract_character_tokens(profile)
        q6 = {
            "chapter": 6,
            "level": "recall",
            "text": "Where was the little Rabbit carried after being put into a sack?",
            "reference_answer": "the end of the garden behind the fowl-house",
            "evidence": "And so the little Rabbit was put into a sack and carried out to the end of the garden behind the fowl-house.",
            "is_detail": True,
        }
        q7 = {
            "chapter": 7,
            "level": "recall",
            "text": "Where did the Velveteen Rabbit lie while the Boy was asleep?",
            "reference_answer": "among the old picture-books in the corner behind the fowl-house",
            "evidence": "And while the Boy was asleep, the little Rabbit lay among the old picture-books in the corner behind the fowl-house.",
            "is_detail": True,
        }
        rule = planner.detect_overlap_reason(q6, q7, ignore_tokens=char_tokens)
        self.assertIsNotNone(rule)
        self.assertTrue(rule.startswith("ref_containment("), rule)

        buf = io.StringIO()
        with redirect_stdout(buf):
            deduped = planner._dedup_prefiltered([q6, q7], ignore_tokens=char_tokens)
        self.assertEqual(len(deduped), 1)
        log = buf.getvalue()
        self.assertIn("Dedup [ref_containment(", log)
        self.assertIn("dropped ch", log)

    def test_cross_leak_caught_and_logged(self):
        profile = {"global": {"main_characters": [{"name": "Peter"}]}, "chapters": []}
        char_tokens = planner.extract_character_tokens(profile)
        q_target = {
            "chapter": 1,
            "level": "recall",
            "text": "What blocked Peter's way out?",
            "reference_answer": "A locked wooden door",
            "evidence": "Peter saw a locked wooden door at the edge of the wall.",
            "is_detail": True,
        }
        q_leaker = {
            "chapter": 2,
            "level": "comprehension",
            "text": "Why did Peter cry beside the locked wooden door?",
            "reference_answer": "He could not squeeze underneath it",
            "evidence": "Peter began to shed big tears because he could not squeeze underneath.",
            "is_detail": False,
        }
        rule = planner.detect_overlap_reason(q_leaker, q_target, ignore_tokens=char_tokens)
        self.assertIsNotNone(rule)
        self.assertTrue(rule.startswith("cross_leak("), rule)

    def test_character_names_mr_mcgregor_ignored_and_unrelated_pair_kept(self):
        """'Mr. McGregor' ortak olan iki alakasız soru containment veya cross-leak ile elenmemeli."""
        profile = {
            "global": {
                "main_characters": [
                    {"name": "Peter Rabbit", "role": "protagonist"},
                    {"name": "Mr. McGregor", "role": "gardener"},
                ]
            },
            "chapters": [
                {"id": 1, "analysis": {"characters": ["Mr. McGregor", "Peter"]}},
            ],
        }
        char_tokens = planner.extract_character_tokens(profile)
        self.assertIn("mr", char_tokens)
        self.assertIn("mcgregor", char_tokens)

        q1 = {
            "chapter": 1,
            "level": "recall",
            "text": "What was Mr. McGregor planting in the garden?",
            "reference_answer": "Mr. McGregor planted young cabbages",
            "evidence": "Mr. McGregor was on his hands and knees planting out young cabbages.",
            "is_detail": True,
        }
        q2 = {
            "chapter": 2,
            "level": "recall",
            "text": "What tool did Mr. McGregor wave while chasing Peter?",
            "reference_answer": "Mr. McGregor waved a rake",
            "evidence": "He jumped up and ran after Peter, waving a heavy garden rake.",
            "is_detail": True,
        }
        # Karakter adları hariç ortak kelime yok -> elenmemeli
        self.assertIsNone(planner.detect_overlap_reason(q1, q2, ignore_tokens=char_tokens))
        deduped = planner._dedup_prefiltered([q1, q2], ignore_tokens=char_tokens)
        self.assertEqual(len(deduped), 2)

    def test_vr_nim3_q7_q3_not_false_positive_cross_leak(self):
        profile = {
            "global": {"main_characters": [{"name": "Velveteen Rabbit"}, {"name": "Boy"}, {"name": "Nana"}]},
            "chapters": [],
        }
        char_tokens = planner.extract_character_tokens(profile)
        q3 = {
            "chapter": 3,
            "level": "comprehension",
            "text": "Why did Nana have to look for the Velveteen Rabbit with a candle?",
            "reference_answer": "the Boy could not sleep unless the Rabbit was there",
            "evidence": "Nana had to come and look for him with the candle because the Boy could not sleep.",
            "is_detail": False,
        }
        q7 = {
            "chapter": 7,
            "level": "recall",
            "text": "Where did the Velveteen Rabbit lie while the Boy was asleep?",
            "reference_answer": "among the old picture-books in the corner behind the fowl-house",
            "evidence": "While the Boy was asleep, the little Rabbit lay among the old picture-books.",
            "is_detail": True,
        }
        self.assertIsNone(planner.detect_overlap_reason(q7, q3, ignore_tokens=char_tokens))

    def test_cross_leak_ignores_generic_words_very_and_happy(self):
        """Yalnızca 'very' veya 'happy' ortak olan alakasız sorular cross_leak ile elenmemeli."""
        profile = {
            "global": {"main_characters": [{"name": "Velveteen Rabbit"}, {"name": "Boy"}]},
            "chapters": [],
        }
        char_tokens = planner.extract_character_tokens(profile)

        # 1) 'very' vakası
        q_very_src = {
            "chapter": 1,
            "level": "inference",
            "text": "Why did the mechanical toys act very superior toward others?",
            "reference_answer": "They were full of modern ideas",
            "evidence": "The mechanical toys were very superior and full of modern ideas.",
            "is_detail": False,
        }
        q_very_dst = {
            "chapter": 7,
            "level": "theme_emotion",
            "text": "How did the Velveteen Rabbit feel in the sack?",
            "reference_answer": "very shabby",
            "evidence": "His coat had grown very shabby from years of hugging.",
            "is_detail": False,
        }
        self.assertIsNone(planner.detect_overlap_reason(q_very_src, q_very_dst, ignore_tokens=char_tokens))

        # 2) 'happy' vakası
        q_happy_src = {
            "chapter": 3,
            "level": "comprehension",
            "text": "What made the Boy happy during spring afternoons?",
            "reference_answer": "Playing in the flower garden",
            "evidence": "They had long sunlit afternoons playing in the flower garden.",
            "is_detail": False,
        }
        q_happy_dst = {
            "chapter": 8,
            "level": "theme_emotion",
            "text": "How did the Rabbit react when he leaped with the wild rabbits?",
            "reference_answer": "happy and grateful",
            "evidence": "He felt deeply happy and grateful to leap across the grass.",
            "is_detail": False,
        }
        self.assertIsNone(planner.detect_overlap_reason(q_happy_src, q_happy_dst, ignore_tokens=char_tokens))

    def test_cross_leak_still_catches_concrete_bracken_and_door(self):
        """Somut kelimeler ('bracken', 'door') cross_leak ile yakalanmaya devam etmeli."""
        profile = {
            "global": {"main_characters": [{"name": "Velveteen Rabbit"}, {"name": "Peter"}]},
            "chapters": [],
        }
        char_tokens = planner.extract_character_tokens(profile)

        # 'bracken' vakası
        q_bracken_dst = {
            "chapter": 4,
            "level": "recall",
            "text": "Where did the Velveteen Rabbit sit still while hiding?",
            "reference_answer": "in the tall bracken",
            "evidence": "He sat still in the tall bracken hoping not to be noticed.",
            "is_detail": True,
        }
        q_bracken_src = {
            "chapter": 5,
            "level": "comprehension",
            "text": "What crawled over the Rabbit's paws in the bracken?",
            "reference_answer": "Little ants crawled past",
            "evidence": "Quiet evenings in the wood when little ants ran over his paws.",
            "is_detail": False,
        }
        rule_bracken = planner.detect_overlap_reason(q_bracken_src, q_bracken_dst, ignore_tokens=char_tokens)
        self.assertIsNotNone(rule_bracken)
        self.assertTrue(rule_bracken.startswith("cross_leak("), rule_bracken)
        self.assertIn("bracken", rule_bracken)

        # 'door' vakası
        q_door_dst = {
            "chapter": 1,
            "level": "recall",
            "text": "What did Peter find in the garden wall?",
            "reference_answer": "A locked door",
            "evidence": "He found a locked door set inside the stone wall.",
            "is_detail": True,
        }
        q_door_src = {
            "chapter": 2,
            "level": "comprehension",
            "text": "Why could Peter not go through the door?",
            "reference_answer": "He was too fat to squeeze underneath",
            "evidence": "There was no room for a fat little rabbit to squeeze underneath.",
            "is_detail": False,
        }
        rule_door = planner.detect_overlap_reason(q_door_src, q_door_dst, ignore_tokens=char_tokens)
        self.assertIsNotNone(rule_door)
        self.assertTrue(rule_door.startswith("cross_leak("), rule_door)
        self.assertIn("door", rule_door)


if __name__ == "__main__":
    unittest.main(verbosity=2)
