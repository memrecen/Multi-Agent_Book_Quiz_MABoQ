"""FAZ 1 Analyzer için LLM çağrısı yapmayan deterministik birim ve şema testleri."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import clean_subprocess_env, install_test_isolation

install_test_isolation()

import config
from agents import analyzer
from eval.eval_pipeline import evaluate_profile
from schemas import ChapterAnalysis, GlobalAnalysis, SectionSummary


class TestSmartChunking(unittest.TestCase):
    def test_english_and_turkish_headings(self):
        text = (
            "CHAPTER 1: The Beginning\n\n"
            "Alice sat by the river.\n\n"
            "Chapter II - The Rabbit\n\n"
            "A white rabbit ran past.\n\n"
            "BÖLÜM 3: Orman\n\n"
            "Ormanda garip sesler vardı.\n\n"
            "Bölüm 4 - Kuyu\n\n"
            "Kuyu çok derindi.\n\n"
            "bölüm 5\n\n"
            "Küçük harfli bölüm başlığı.\n\n"
            "KISIM 6\n\n"
            "Büyük harfli kısım.\n\n"
            "Kısım 7\n\n"
            "Karma harfli kısım.\n\n"
            "kısım 8\n\n"
            "Küçük harfli kısım."
        )
        chunks = analyzer.split_book_chunks(text, max_words=550)
        self.assertEqual(len(chunks), 8)
        self.assertEqual([c["chapter_num"] for c in chunks], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual([c["id"] for c in chunks], [1, 2, 3, 4, 5, 6, 7, 8])
        self.assertEqual(chunks[0]["chapter_title"], "CHAPTER 1: The Beginning")
        self.assertEqual(chunks[2]["chapter_title"], "BÖLÜM 3: Orman")
        self.assertEqual(chunks[3]["chapter_title"], "Bölüm 4 - Kuyu")
        self.assertEqual(chunks[4]["chapter_title"], "bölüm 5")
        self.assertEqual(chunks[5]["chapter_title"], "KISIM 6")
        self.assertEqual(chunks[6]["chapter_title"], "Kısım 7")
        self.assertEqual(chunks[7]["chapter_title"], "kısım 8")
        # Başlık ilk alt parçanın metninde korunmalı
        self.assertTrue(chunks[0]["text"].startswith("CHAPTER 1: The Beginning"))

    def test_standalone_roman_numerals_and_false_positive_guard(self):
        roman_book = "I\n\nFirst chapter text.\n\nII.\n\nSecond chapter text.\n\nIII\n\nThird chapter text."
        chunks = analyzer.split_book_chunks(roman_book, max_words=550)
        self.assertEqual(len(chunks), 3)
        self.assertEqual([c["chapter_title"] for c in chunks], ["I", "II.", "III"])

        # Tek başına tek bir 'I' satırı bölüm başlığı sayılmamalı
        single_i = "Once upon a time.\n\nI\n\nStill the same story."
        chunks_single = analyzer.split_book_chunks(single_i, max_words=550)
        self.assertEqual(len(chunks_single), 1)
        self.assertEqual(chunks_single[0]["chapter_title"], "")

    def test_long_chapter_subchunking_and_peter_rabbit(self):
        para = " ".join(["word"] * 220)
        long_text = f"CHAPTER 1\n\n{para}\n\n{para}\n\n{para}"
        chunks = analyzer.split_book_chunks(long_text, max_words=500)
        self.assertEqual(len(chunks), 2)
        self.assertEqual([c["chapter_num"] for c in chunks], [1, 1])
        self.assertEqual([c["part"] for c in chunks], [1, 2])
        self.assertEqual([c["id"] for c in chunks], [1, 2])

        # Gerçek peter_rabbit.txt üzerinde yanlış başlık çıkmamalı
        pr_text = (ROOT / "data" / "books" / "peter_rabbit.txt").read_text(encoding="utf-8")
        pr_chunks = analyzer.split_book_chunks(pr_text, max_words=550)
        self.assertGreaterEqual(len(pr_chunks), 2)
        self.assertTrue(all(c["chapter_title"] == "" for c in pr_chunks))
        self.assertEqual(len(analyzer.split_chapters(pr_text, max_words=550)), len(pr_chunks))

    def test_real_alice_contents_frontmatter_and_tail_cleanup(self):
        """FAZ 4.5: Ham Alice metninde Contents 1..12 kaydırmamalı, kapak ve 7w kuyruk temizlenmeli."""
        alice_text = (ROOT / "data" / "books" / "alice_wonderland.txt").read_text(encoding="utf-8")
        chunks = analyzer.split_book_chunks(alice_text, max_words=config.CHUNK_MAX_WORDS)
        uniq_chapters = sorted({c["chapter_num"] for c in chunks})
        self.assertEqual(uniq_chapters, list(range(1, 13)))
        self.assertEqual(len(chunks), 53)
        self.assertFalse(any(c["chapter_num"] == 0 for c in chunks))
        self.assertTrue(all(len(c["text"].split()) >= config.ANALYZER_MIN_TAIL_CHUNK_WORDS for c in chunks))
        self.assertFalse(any("MILLENNIUM FULCRUM" in c["text"] for c in chunks))

    def test_frontmatter_threshold_preserves_real_prologue(self):
        """FAZ 4.5: >= 80 kelimelik gerçek ön-metin korunmalı, < 80 kelimelik kapak elenmeli."""
        prologue = " ".join(["story"] * 90)
        text_with_prologue = f"{prologue}\n\nCHAPTER 1\n\nChapter one body text."
        chunks_kept = analyzer.split_book_chunks(text_with_prologue, max_words=550)
        self.assertEqual([c["chapter_num"] for c in chunks_kept], [0, 1])

        short_cover = "Title Page\nBy Author\nContents\nCHAPTER 1\nCHAPTER 2\n\nCHAPTER 1\n\nBody one.\n\nCHAPTER 2\n\nBody two."
        chunks_drop = analyzer.split_book_chunks(short_cover, max_words=550)
        self.assertEqual([c["chapter_num"] for c in chunks_drop], [1, 2])
        self.assertFalse(any("Title Page" in c["text"] for c in chunks_drop))

    def test_reduce_analyses_single_item_passthrough(self):
        """FAZ 4.5: _reduce_analyses içinde 1 öğelik grup LLM'e gönderilmeden üst katmana taşınmalı."""
        # Her öğe ~530 token -> 5 öğe (~2650 <= 3072) tek grup, 6. öğe tek başına [5, 1] bölünür
        big_items = [
            {"summary": f"Section {i} " + ("detail " * 260), "events": [f"e{i}"]}
            for i in range(1, 7)
        ]
        merge_sizes = []

        def fake_merge(prompt, schema=None, temperature=None, **kwargs):
            # prompt içindeki JSON dizi uzunluğunu kontrol et
            start = prompt.index("SECTION ANALYSES:\n") + len("SECTION ANALYSES:\n")
            arr = json.loads(prompt[start:])
            merge_sizes.append(len(arr))
            return SectionSummary(
                summary="Merged summary.",
                characters=[],
                key_events=["merged"],
                key_details=["detail"],
                themes_or_lessons=[],
            ).model_dump()

        with patch.object(analyzer, "chat_json", side_effect=fake_merge):
            reduced, calls = analyzer._reduce_analyses(big_items)

        self.assertEqual(calls, 1)
        self.assertEqual(merge_sizes, [5])
        self.assertEqual(len(reduced), 2)
        self.assertEqual(reduced[1], big_items[5])


class TestRollingContextGroundingMapReduceCheckpoint(unittest.TestCase):
    def test_short_book_rolling_context_grounding_and_eval_compat(self):
        calls = []

        def fake_chat_json(prompt, schema=None, temperature=None, **kwargs):
            calls.append({"schema": schema, "temperature": temperature, "prompt": prompt})
            if schema is ChapterAnalysis:
                idx = sum(1 for c in calls if c["schema"] is ChapterAnalysis)
                if idx == 1:
                    return ChapterAnalysis(
                        summary="Peter sneaks into Mr. McGregor's garden and loses his shoes.",
                        characters=[
                            {"name": "Peter", "trait": "naughty"},
                            {"name": "Mr. McGregor", "trait": "angry"},
                            {"name": "GhostWizard", "trait": "invented"},
                        ],
                        events=["Peter enters the garden."],
                        setting="Mr. McGregor's garden",
                        emotions=["fear"],
                        possible_lesson="Listen to your mother.",
                        key_quotes=[
                            "blue jacket with brass buttons",
                            "completely invented quote not in book",
                        ],
                    ).model_dump()
                return ChapterAnalysis(
                    summary="Peter escapes the garden and goes home to his mother.",
                    characters=[
                        {"name": "Peter", "trait": "tired"},
                        {"name": "FakeDragon", "trait": "hallucinated"},
                    ],
                    events=["Peter returns home."],
                    setting="The fir-tree",
                    emotions=["relief"],
                    possible_lesson="Be careful.",
                    key_quotes=["bread and milk and blackberries"],
                ).model_dump()
            if schema is GlobalAnalysis:
                return GlobalAnalysis(
                    overall_summary="Peter visits Mr. McGregor's garden and safely returns home.",
                    main_characters=[
                        {"name": "Peter", "role": "protagonist"},
                        {"name": "GhostWizard", "role": "hallucinated"},
                    ],
                    main_idea="Peter disobeys and learns a lesson.",
                    central_message="Be cautious and listen to warnings.",
                    key_details=[
                        "Peter wears a blue jacket with brass buttons",
                        "A purple spaceship lands on Mars",
                    ],
                ).model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        pr_path = str(ROOT / "data" / "books" / "peter_rabbit.txt")
        with patch.object(analyzer, "chat_json", side_effect=fake_chat_json):
            profile = analyzer.analyze_book(pr_path, "The Tale of Peter Rabbit")

        # Tüm çağrılar temperature=0.0 olmalı ve kısa kitapta 0 merge çağrısı yapılmalı
        self.assertTrue(all(c["temperature"] == 0.0 for c in calls))
        self.assertEqual(profile["grounding"]["merge_calls"], 0)
        self.assertFalse(any(c["schema"] is SectionSummary for c in calls))

        # Rolling context kontrolü
        ch_prompts = [c["prompt"] for c in calls if c["schema"] is ChapterAnalysis]
        self.assertIn("first passage of the book", ch_prompts[0])
        self.assertIn("Previous passage summary:", ch_prompts[1])
        self.assertIn("Peter", ch_prompts[1])
        self.assertNotIn("GhostWizard", ch_prompts[1])

        # Grounding kontrolü
        ch1_names = [c["name"] for c in profile["chapters"][0]["analysis"]["characters"]]
        self.assertIn("Peter", ch1_names)
        self.assertNotIn("GhostWizard", ch1_names)
        self.assertEqual(
            profile["chapters"][0]["analysis"]["key_quotes"],
            ["blue jacket with brass buttons"],
        )
        main_names = [c["name"] for c in profile["global"]["main_characters"]]
        self.assertEqual(main_names, ["Peter"])
        self.assertNotIn("A purple spaceship lands on Mars", profile["global"]["key_details"])
        self.assertGreaterEqual(len(profile["global"]["key_details"]), 2)

        # eval_pipeline.evaluate_profile uyumluluğu
        metrics, _ = evaluate_profile(profile)
        self.assertEqual(metrics["missing_or_empty_fields"]["total_missing_or_empty_count"], 0)
        self.assertEqual(metrics["character_verification"]["global_main_characters"]["exact_rate"], 1.0)
        self.assertEqual(metrics["key_details_verification"]["grounded_rate"], 1.0)

    def test_long_book_triggers_map_reduce_within_ctx_budget(self):
        # 25 bölümlük sentetik uzun kitap
        chapters_txt = [
            f"CHAPTER {i}\n\nHero{i} walked through the silver forest carrying lantern{i} and found map{i}."
            for i in range(1, 26)
        ]
        book_text = "\n\n".join(chapters_txt)

        calls = []

        def fake_chat_json(prompt, schema=None, temperature=None, **kwargs):
            calls.append({"schema": schema, "temperature": temperature, "prompt": prompt})
            if schema is ChapterAnalysis:
                idx = sum(1 for c in calls if c["schema"] is ChapterAnalysis)
                return ChapterAnalysis(
                    summary=f"Hero{idx} explores the silver forest in chapter {idx} and discovers clues about the ancient map{idx} while carrying lantern{idx}. " * 4,
                    characters=[{"name": f"Hero{idx}", "trait": "curious explorer in the forest"}],
                    events=[
                        f"Hero{idx} enters the silver forest with lantern{idx}.",
                        f"Hero{idx} discovers map{idx} near the clearing.",
                    ],
                    setting="The silver forest",
                    emotions=["curiosity", "wonder"],
                    possible_lesson="Patience reveals hidden paths.",
                    key_quotes=[f"silver forest carrying lantern{idx}"],
                ).model_dump()
            if schema is SectionSummary:
                return SectionSummary(
                    summary="Several heroes explore the silver forest with lanterns and maps.",
                    characters=[{"name": "Hero1", "trait": "curious"}],
                    key_events=["Heroes explore the silver forest."],
                    key_details=["silver forest carrying lantern1"],
                    themes_or_lessons=["Patience"],
                ).model_dump()
            if schema is GlobalAnalysis:
                return GlobalAnalysis(
                    overall_summary="Heroes explore the silver forest across twenty-five chapters.",
                    main_characters=[{"name": "Hero1", "role": "explorer"}],
                    main_idea="Curiosity guides the explorers.",
                    central_message="Patience reveals hidden paths.",
                    key_details=[
                        "Hero1 walked through the silver forest carrying lantern1",
                        "Hero2 walked through the silver forest carrying lantern2",
                        "Hero3 walked through the silver forest carrying lantern3",
                    ],
                ).model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        with tempfile.TemporaryDirectory() as tmp:
            book_path = Path(tmp) / "long_book.txt"
            book_path.write_text(book_text, encoding="utf-8")
            with patch.object(analyzer, "chat_json", side_effect=fake_chat_json):
                profile = analyzer.analyze_book(str(book_path), "Long Book")

        self.assertEqual(len(profile["chapters"]), 25)
        self.assertGreater(profile["grounding"]["merge_calls"], 0)
        merge_calls = [c for c in calls if c["schema"] is SectionSummary]
        global_calls = [c for c in calls if c["schema"] is GlobalAnalysis]
        self.assertEqual(len(global_calls), 1)
        self.assertGreaterEqual(len(merge_calls), 5)
        self.assertTrue(all(c["temperature"] == 0.0 for c in calls))
        # Her merge ve global promptu NUM_CTX bütçesinin güvenle altında kalmalı
        for c in merge_calls + global_calls:
            est_tok = len(c["prompt"]) / 3.5
            self.assertLess(est_tok, config.NUM_CTX * 0.75)

    def test_checkpoint_resume_and_invalidation(self):
        book_text = "\n\n".join(
            f"CHAPTER {i}\n\nAlex meets friend{i} in town{i}." for i in range(1, 5)
        )

        with tempfile.TemporaryDirectory() as tmp:
            book_path = Path(tmp) / "ckpt_book.txt"
            ckpt_path = Path(tmp) / "ckpt.json"
            book_path.write_text(book_text, encoding="utf-8")

            # 1) İlk çalıştırma: 3. parçada kesinti simülasyonu
            first_calls = {"n": 0}

            def crash_on_third(prompt, schema=None, **kwargs):
                if schema is ChapterAnalysis:
                    first_calls["n"] += 1
                    if first_calls["n"] == 3:
                        raise RuntimeError("Simulated crash at chunk 3")
                    return ChapterAnalysis(
                        summary=f"Alex meets friend{first_calls['n']}.",
                        characters=[{"name": "Alex", "trait": "friendly"}],
                        events=[f"Alex visits town{first_calls['n']}."],
                        setting=f"town{first_calls['n']}",
                        emotions=["happy"],
                        possible_lesson="",
                        key_quotes=[f"Alex meets friend{first_calls['n']}"],
                    ).model_dump()
                raise AssertionError("Should crash before global")

            with patch.object(analyzer, "chat_json", side_effect=crash_on_third):
                with self.assertRaises(RuntimeError):
                    analyzer.analyze_book(str(book_path), "Ckpt Book", checkpoint_path=ckpt_path)

            self.assertTrue(ckpt_path.exists())
            saved = json.loads(ckpt_path.read_text(encoding="utf-8"))
            self.assertEqual(sorted(saved["chunks"].keys()), ["1", "2"])

            # 2) Model değiştiğinde resume reddedilmeli
            with patch.object(config, "MODEL", "different-model:7b"):
                with self.assertRaises(ValueError) as ctx_model:
                    analyzer.analyze_book(str(book_path), "Ckpt Book", checkpoint_path=ckpt_path)
            self.assertIn("model", str(ctx_model.exception))

            # 3) max_words değiştiğinde resume reddedilmeli
            with self.assertRaises(ValueError) as ctx_words:
                analyzer.analyze_book(
                    str(book_path), "Ckpt Book", checkpoint_path=ckpt_path, max_words=400
                )
            self.assertIn("max_words", str(ctx_words.exception))

            # 4) Aynı kitap/model/max_words ile kaldığı yerden (3 ve 4) devam etmeli
            resumed_chapter_calls = 0

            def finish_run(prompt, schema=None, **kwargs):
                nonlocal resumed_chapter_calls
                if schema is ChapterAnalysis:
                    resumed_chapter_calls += 1
                    idx = resumed_chapter_calls + 2
                    return ChapterAnalysis(
                        summary=f"Alex meets friend{idx}.",
                        characters=[{"name": "Alex", "trait": "friendly"}],
                        events=[f"Alex visits town{idx}."],
                        setting=f"town{idx}",
                        emotions=["happy"],
                        possible_lesson="",
                        key_quotes=[f"Alex meets friend{idx}"],
                    ).model_dump()
                return GlobalAnalysis(
                    overall_summary="Alex visits four towns and meets friends.",
                    main_characters=[{"name": "Alex", "role": "traveler"}],
                    main_idea="Alex makes friends.",
                    central_message="Friendship matters.",
                    key_details=[
                        "Alex meets friend1 in town1",
                        "Alex meets friend2 in town2",
                        "Alex meets friend3 in town3",
                    ],
                ).model_dump()

            with patch.object(analyzer, "chat_json", side_effect=finish_run):
                profile = analyzer.analyze_book(
                    str(book_path), "Ckpt Book", checkpoint_path=ckpt_path
                )

            self.assertEqual(resumed_chapter_calls, 2)
            self.assertEqual(len(profile["chapters"]), 4)
            # Temiz bitişte checkpoint silinmiş olmalı
            self.assertFalse(ckpt_path.exists())

    def test_alice_like_12_chapter_50_chunk_stress_pipeline(self):
        """12 bölümlü / ~50 parçalı Alice-benzeri uzun kitapta chunking, Map-Reduce ve eval_pipeline stres testi."""
        romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
        para_template = (
            "WonderHero{idx} walked past the tall hedge carrying silver key{idx} and met "
            "TalkingHare{idx} beside the quiet tea table while reading curious notes about "
            "the garden door and listening carefully to every strange riddle spoken nearby. "
        )
        # Her paragraf ~140 kelime; bölüm başına 16 paragraf -> ~2.240 kelime/bölüm -> ~26.800 kelime toplam (~48-52 parça)
        sections = []
        for idx, rom in enumerate(romans, 1):
            para = (para_template.format(idx=idx) * 4).strip()
            body = "\n\n".join([para] * 16)
            sections.append(f"CHAPTER {rom}.\nSubtitle {idx}\n\n{body}")
        book_text = "\n\n".join(sections)

        chunks = analyzer.split_book_chunks(book_text, max_words=config.CHUNK_MAX_WORDS)
        uniq_chapters = sorted({c["chapter_num"] for c in chunks})
        self.assertEqual(uniq_chapters, list(range(1, 13)))
        self.assertGreaterEqual(len(chunks), 45)
        self.assertLessEqual(len(chunks), 55)
        self.assertTrue(all(c["chapter_title"].startswith("CHAPTER ") for c in chunks))
        self.assertTrue(all(len(c["text"].split()) >= 100 for c in chunks))

        calls = []

        def fake_chat_json(prompt, schema=None, temperature=None, **kwargs):
            calls.append({"schema": schema, "temperature": temperature, "prompt": prompt})
            if schema is ChapterAnalysis:
                idx = sum(1 for c in calls if c["schema"] is ChapterAnalysis)
                ch_i = chunks[idx - 1]["chapter_num"]
                return ChapterAnalysis(
                    summary=f"WonderHero{ch_i} meets TalkingHare{ch_i} near the tea table with key{ch_i}. " * 3,
                    characters=[{"name": f"WonderHero{ch_i}", "trait": "curious"}],
                    events=[f"WonderHero{ch_i} carries silver key{ch_i}."],
                    setting="The garden",
                    emotions=["curiosity"],
                    possible_lesson="Stay observant.",
                    key_quotes=[f"carrying silver key{ch_i} and met TalkingHare{ch_i}"],
                ).model_dump()
            if schema is SectionSummary:
                return SectionSummary(
                    summary="WonderHero travels through twelve chapters meeting TalkingHare and collecting keys.",
                    characters=[{"name": "WonderHero1", "trait": "curious"}],
                    key_events=["WonderHero explores the garden."],
                    key_details=["carrying silver key1 and met TalkingHare1"],
                    themes_or_lessons=["Stay observant."],
                ).model_dump()
            if schema is GlobalAnalysis:
                return GlobalAnalysis(
                    overall_summary="WonderHero explores twelve chapters of a curious garden.",
                    main_characters=[{"name": "WonderHero1", "role": "explorer"}],
                    main_idea="Curiosity leads through strange riddles.",
                    central_message="Stay observant.",
                    key_details=[
                        "WonderHero1 walked past the tall hedge carrying silver key1",
                        "WonderHero6 walked past the tall hedge carrying silver key6",
                        "WonderHero12 walked past the tall hedge carrying silver key12",
                    ],
                ).model_dump()
            raise AssertionError(f"Unexpected schema: {schema}")

        with tempfile.TemporaryDirectory() as tmp:
            book_path = Path(tmp) / "alice_like.txt"
            book_path.write_text(book_text, encoding="utf-8")
            with patch.object(analyzer, "chat_json", side_effect=fake_chat_json):
                profile = analyzer.analyze_book(str(book_path), "Alice-Like Stress Book")

        self.assertEqual(len(profile["chapters"]), len(chunks))
        self.assertGreater(profile["grounding"]["merge_calls"], 0)
        merge_and_global = [c for c in calls if c["schema"] in (SectionSummary, GlobalAnalysis)]
        self.assertGreaterEqual(len(merge_and_global), 2)
        for c in merge_and_global:
            self.assertLess(len(c["prompt"]) / 3.5, config.NUM_CTX * 0.75)

        metrics, _ = evaluate_profile(profile)
        self.assertEqual(metrics["unique_chapter_count"], 12)
        self.assertEqual(
            metrics["grounding_summary"]["merge_calls"],
            profile["grounding"]["merge_calls"],
        )
        self.assertEqual(metrics["missing_or_empty_fields"]["total_missing_or_empty_count"], 0)

    def test_prepare_book_refuses_overwrite_without_flag(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(ROOT / "prepare_book.py"),
                str(ROOT / "data" / "books" / "peter_rabbit.txt"),
                "--title",
                "The Tale of Peter Rabbit",
                "--slug",
                "peter_rabbit_auto",
                "--analyze-only",
            ],
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("already exists", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
