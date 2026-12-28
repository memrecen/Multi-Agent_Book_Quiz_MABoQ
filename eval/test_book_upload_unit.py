"""TXT/PDF yükleme, içerik hash önbelleği, checkpoint devamı, ilerleme çubuğu ve gizlilik birim testleri."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import book_io  # noqa: E402
import config  # noqa: E402
import prepare_book  # noqa: E402
from agents import analyzer, planner  # noqa: E402
from pypdf import PdfWriter  # noqa: E402


def _make_blank_pdf_bytes() -> bytes:
    """Metin katmanı olmayan (taranmış benzeri) geçerli boş PDF baytları üret."""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestBookIO(unittest.TestCase):
    def test_extract_txt_utf8_bom_and_cp1254(self):
        raw_utf8 = "\ufeffChapter 1\r\nOnce upon a time a small fox lived in the forest.".encode("utf-8")
        text = book_io.extract_text_from_bytes("fox.txt", raw_utf8)
        self.assertIn("Chapter 1\nOnce upon a time", text)
        self.assertFalse(text.startswith("\ufeff"))

        raw_cp1254 = "Küçük tilki ormanda güneşli bir günde yürüyordu.".encode("cp1254")
        text_tr = book_io.extract_text_from_bytes("tilki.txt", raw_cp1254)
        self.assertIn("Küçük tilki", text_tr)

    def test_extract_scanned_blank_pdf_raises_clear_error(self):
        pdf_bytes = _make_blank_pdf_bytes()
        with self.assertRaises(ValueError) as ctx:
            book_io.extract_text_from_bytes("scanned.pdf", pdf_bytes)
        msg = str(ctx.exception).lower()
        self.assertIn("ocr", msg)
        self.assertIn("scanned", msg)

    def test_extract_text_pdf_pages_joined(self):
        fake_page_1 = MagicMock()
        fake_page_1.extract_text.return_value = "Chapter 1\nAlice followed the white rabbit down the hole."
        fake_page_2 = MagicMock()
        fake_page_2.extract_text.return_value = "Chapter 2\nShe found a tiny golden key on the glass table."
        fake_reader = MagicMock()
        fake_reader.is_encrypted = False
        fake_reader.pages = [fake_page_1, fake_page_2]

        with patch("pypdf.PdfReader", return_value=fake_reader):
            text = book_io.extract_text_from_bytes("alice.pdf", b"%PDF-1.4 fake")
        self.assertIn("Alice followed the white rabbit", text)
        self.assertIn("tiny golden key", text)

    def test_extract_encrypted_pdf_raises_error(self):
        fake_reader = MagicMock()
        fake_reader.is_encrypted = True
        fake_reader.decrypt.return_value = 0

        with patch("pypdf.PdfReader", return_value=fake_reader):
            with self.assertRaises(ValueError) as ctx:
                book_io.extract_text_from_bytes("locked.pdf", b"%PDF-1.4 fake")
        self.assertIn("encrypted", str(ctx.exception).lower())

    def test_unsupported_and_empty_inputs(self):
        with self.assertRaises(ValueError):
            book_io.extract_text_from_bytes("book.docx", b"hello")
        with self.assertRaises(ValueError):
            book_io.extract_text_from_bytes("empty.txt", b"   \n\t ")


class TestUploadSlugAndHashReuse(unittest.TestCase):
    def test_derive_upload_slug_format(self):
        h = "abcdef1234567890" * 4
        self.assertEqual(
            prepare_book.derive_upload_slug("Şeker Portakalı.pdf", h),
            "up_seker_portakali_abcdef12",
        )
        self.assertEqual(
            prepare_book.derive_upload_slug("---.pdf", h),
            "up_book_abcdef12",
        )

    def test_same_hash_reused_full_without_llm_calls(self):
        sample_text = "Chapter 1\n\nA brave little sparrow built a warm nest in the oak tree."
        h = analyzer._compute_book_hash(sample_text)
        expected_slug = prepare_book.derive_upload_slug("sparrow.txt", h)
        sample_q = [{"id": 1, "level": "recall", "chapter": 1, "text": "Where did the sparrow build a nest?"}]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            profiles_dir = base / "profiles"
            questions_dir = base / "questions"
            checkpoints_dir = profiles_dir / ".checkpoints"
            profiles_dir.mkdir(parents=True)
            questions_dir.mkdir(parents=True)

            (profiles_dir / f"{expected_slug}.json").write_text(
                json.dumps({"title": "Sparrow", "book_sha256": h, "chapters": [], "global": {}}),
                encoding="utf-8",
            )
            (questions_dir / f"{expected_slug}.json").write_text(
                json.dumps(sample_q), encoding="utf-8"
            )

            events: list[tuple[str, float, str]] = []
            with patch.object(prepare_book, "analyze_book") as mock_analyze:
                with patch.object(prepare_book, "plan_questions") as mock_plan:
                    res = prepare_book.prepare_book(
                        text=sample_text,
                        source_name="renamed_copy.pdf",
                        reuse_if_same_hash=True,
                        progress_callback=lambda s, f, m: events.append((s, f, m)),
                        profiles_dir=profiles_dir,
                        questions_dir=questions_dir,
                        checkpoints_dir=checkpoints_dir,
                    )

            mock_analyze.assert_not_called()
            mock_plan.assert_not_called()
            self.assertEqual(res["status"], "reused_full")
            self.assertEqual(res["slug"], expected_slug)
            self.assertEqual(res["questions"], sample_q)
            self.assertTrue(any(s == "cache" and f == 1.0 for s, f, _ in events))

    def test_profile_exists_without_questions_skips_analyzer(self):
        sample_text = "Chapter 1\n\nThe old clockmaker repaired the silver watch before midnight."
        h = analyzer._compute_book_hash(sample_text)
        slug = prepare_book.derive_upload_slug("clockmaker.txt", h)
        planned_q = [{"id": 1, "level": "recall", "chapter": 1, "text": "What did the clockmaker repair?"}]

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            profiles_dir = base / "profiles"
            questions_dir = base / "questions"
            checkpoints_dir = profiles_dir / ".checkpoints"
            profiles_dir.mkdir(parents=True)

            (profiles_dir / f"{slug}.json").write_text(
                json.dumps({"title": "Clockmaker", "book_sha256": h, "chapters": [], "global": {}}),
                encoding="utf-8",
            )

            with patch.object(prepare_book, "analyze_book") as mock_analyze:
                with patch.object(prepare_book, "plan_questions", return_value=planned_q) as mock_plan:
                    res = prepare_book.prepare_book(
                        text=sample_text,
                        source_name="clockmaker.txt",
                        reuse_if_same_hash=True,
                        profiles_dir=profiles_dir,
                        questions_dir=questions_dir,
                        checkpoints_dir=checkpoints_dir,
                    )

            mock_analyze.assert_not_called()
            mock_plan.assert_called_once()
            self.assertEqual(res["status"], "reused_profile")
            self.assertEqual(res["questions"], planned_q)
            self.assertTrue((questions_dir / f"{slug}.json").exists())

    def test_zero_questions_does_not_write_empty_questions_file(self):
        sample_text = "Chapter 1\n\nShort story about a cat sitting by the window."
        h = analyzer._compute_book_hash(sample_text)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            profiles_dir = base / "profiles"
            questions_dir = base / "questions"
            checkpoints_dir = profiles_dir / ".checkpoints"

            fake_profile = {"title": "Cat", "book_sha256": h, "chapters": [], "global": {}}
            with patch.object(prepare_book, "analyze_book", return_value=fake_profile):
                with patch.object(prepare_book, "plan_questions", return_value=[]):
                    res = prepare_book.prepare_book(
                        text=sample_text,
                        source_name="cat.txt",
                        reuse_if_same_hash=True,
                        profiles_dir=profiles_dir,
                        questions_dir=questions_dir,
                        checkpoints_dir=checkpoints_dir,
                    )

            self.assertEqual(res["questions"], [])
            self.assertIsNone(res["questions_path"])
            self.assertFalse((questions_dir / f"{res['slug']}.json").exists())

    def test_checkpoint_found_by_hash_even_when_renamed(self):
        sample_text = "Chapter 1\n\nA sailor crossed the calm blue sea in a wooden boat."
        h = analyzer._compute_book_hash(sample_text)

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            profiles_dir = base / "profiles"
            questions_dir = base / "questions"
            checkpoints_dir = profiles_dir / ".checkpoints"
            checkpoints_dir.mkdir(parents=True)

            existing_ckpt = checkpoints_dir / f"up_original_{h[:8]}.checkpoint.json"
            existing_ckpt.write_text(
                json.dumps({"book_sha256": h, "chunks": {"1": {}}}),
                encoding="utf-8",
            )

            captured_ckpt: list[Path] = []

            def fake_analyze(book_path, title, **kwargs):
                captured_ckpt.append(kwargs["checkpoint_path"])
                return {"title": title, "book_sha256": h, "chapters": [], "global": {}}

            with patch.object(prepare_book, "analyze_book", side_effect=fake_analyze):
                with patch.object(prepare_book, "plan_questions", return_value=[{"id": 1}]):
                    prepare_book.prepare_book(
                        text=sample_text,
                        source_name="different_name.pdf",
                        reuse_if_same_hash=True,
                        profiles_dir=profiles_dir,
                        questions_dir=questions_dir,
                        checkpoints_dir=checkpoints_dir,
                    )

            self.assertEqual(captured_ckpt, [existing_ckpt])


class TestProgressCallbacks(unittest.TestCase):
    def test_analyzer_progress_callback_and_book_sha256(self):
        text = (
            "Chapter 1\n\nTom planted sunflowers along the garden fence.\n\n"
            "Chapter 2\n\nIn summer the tall yellow sunflowers bloomed brightly."
        )
        events: list[tuple[str, float, str]] = []

        def fake_chat_json(prompt, schema=None, temperature=0.0, stage=""):
            if stage == "analyzer_chunk":
                return {
                    "summary": "Summary of the chapter.",
                    "characters": [{"name": "Tom", "role": "gardener"}],
                    "key_events": ["Tom planted sunflowers"],
                    "key_details": ["sunflowers"],
                    "notable_quotes": ["Tom planted sunflowers along the garden fence."],
                }
            return {
                "overall_summary": "Tom grows sunflowers.",
                "main_characters": [{"name": "Tom", "role": "gardener"}],
                "themes": ["patience"],
                "moral_or_lesson": "Care brings growth.",
                "setting": "Garden",
                "tone": "warm",
            }

        with patch.object(analyzer, "chat_json", side_effect=fake_chat_json):
            profile = analyzer.analyze_book(
                None,
                "Sunflowers",
                text=text,
                progress_callback=lambda s, f, m: events.append((s, f, m)),
            )

        self.assertEqual(profile["book_sha256"], analyzer._compute_book_hash(text))
        self.assertGreaterEqual(len(events), 4)
        self.assertTrue(all(s == "analyzer" and 0.0 <= f <= 1.0 for s, f, _ in events))
        self.assertEqual(events[-1][1], 1.0)

    def test_planner_chunk_by_chunk_progress_runs_on_main_thread(self):
        main_tid = threading.get_ident()
        callback_tids: list[int] = []
        events: list[tuple[str, float, str]] = []

        profile = {
            "title": "Demo",
            "global": {"overall_summary": "A short demo story.", "main_characters": ["Mia"]},
            "chapters": [
                {"id": 1, "text": "Mia found a shiny red marble under the old wooden bench in the park."},
                {"id": 2, "text": "Mia gave the shiny red marble to her little brother Leo at home."},
                {"id": 3, "text": "Leo smiled warmly and thanked Mia for sharing the bright red marble."},
            ],
        }

        def fake_chat_json(prompt, schema=None, temperature=0.0, stage=""):
            if stage == "planner_gen":
                return {"questions": []}
            return {"questions": []}

        def cb(stage: str, frac: float, msg: str) -> None:
            callback_tids.append(threading.get_ident())
            events.append((stage, frac, msg))

        with patch.object(config, "LLM_MAX_WORKERS", 2):
            with patch.object(planner, "chat_json", side_effect=fake_chat_json):
                planner.plan_questions(profile, progress_callback=cb)

        # Tüm callback'ler yalnızca ana iş parçacığında çalışmalı
        self.assertTrue(all(tid == main_tid for tid in callback_tids))
        gen_events = [e for e in events if "Generating candidate questions" in e[2]]
        # Başlangıç (0/3) + her parça tamamlandıkça (1/3, 2/3, 3/3) = 4 ilerleme olayı
        self.assertEqual(len(gen_events), 4)
        self.assertEqual(events[-1][1], 1.0)


class TestAppPrivacyAndGitignore(unittest.TestCase):
    def test_app_keeps_privacy_lock_before_upload_and_never_applies_prepare_profile(self):
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn('apply_llm_profile("prepare")', app_src)
        self.assertNotIn("apply_llm_profile('prepare')", app_src)

        lock_pos = app_src.index("if is_cloud_quiz_blocked():")
        stop_pos = app_src.index("st.stop()", lock_pos)
        upload_pos = app_src.index("st.file_uploader(")
        self.assertLess(lock_pos, stop_pos)
        self.assertLess(stop_pos, upload_pos)

    def test_gitignore_covers_uploaded_books_and_checkpoints(self):
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        self.assertIn("data/profiles/up_*.json", gitignore)
        self.assertIn("data/questions/up_*.json", gitignore)
        self.assertIn("data/profiles/.checkpoints/", gitignore)


if __name__ == "__main__":
    unittest.main()
