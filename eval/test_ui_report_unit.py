"""Plan 20: Daire grafik puan hesabı, inline SVG/CSS tema, kitap başlığı/filtre ve önizleme birim testleri."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import config  # noqa: E402
import scoring  # noqa: E402
import ui_preview  # noqa: E402
import ui_theme  # noqa: E402


class TestComputeScoreRings(unittest.TestCase):
    def test_exact_points_and_excludes_eval_failed(self):
        history = [
            {"question": {"level": "recall"}, "evaluation": {"score": 2}},
            {"question": {"level": "recall"}, "evaluation": {"score": 1}},
            {"question": {"level": "recall"}, "evaluation": {"score": 0, "eval_failed": True}},
            {"question": {"level": "comprehension"}, "evaluation": {"score": 2}},
            {"question": {"level": "comprehension"}, "evaluation": {"score": 2}},
            {"question": {"level": "inference"}, "evaluation": {"score": 1}},
            {"question": {"level": "theme_emotion"}, "evaluation": {"score": 0, "eval_failed": True}},
        ]
        rings = scoring.compute_score_rings(history)

        self.assertEqual(rings["levels"]["recall"]["score_text"], "3/4")
        self.assertEqual(rings["levels"]["recall"]["points"], 3)
        self.assertEqual(rings["levels"]["recall"]["max_points"], 4)
        self.assertEqual(rings["levels"]["recall"]["band"], "high")

        self.assertEqual(rings["levels"]["comprehension"]["score_text"], "4/4")
        self.assertEqual(rings["levels"]["comprehension"]["band"], "high")

        self.assertEqual(rings["levels"]["inference"]["score_text"], "1/2")
        self.assertEqual(rings["levels"]["inference"]["band"], "medium")
        self.assertTrue(rings["levels"]["inference"]["low_confidence"])

        self.assertEqual(rings["levels"]["theme_emotion"]["score_text"], "Not scored")
        self.assertIsNone(rings["levels"]["theme_emotion"]["points"])
        self.assertEqual(rings["levels"]["theme_emotion"]["band"], "unscored")

        self.assertEqual(rings["overall"]["score_text"], "8/10")
        self.assertEqual(rings["scored_questions"], 5)
        self.assertEqual(rings["failed_count"], 2)

    def test_all_unscored_returns_not_scored_everywhere(self):
        history = [
            {"question": {"level": "recall"}, "evaluation": {"score": 0, "eval_failed": True}},
            {"question": {"level": "inference"}, "evaluation": {"score": 0, "eval_failed": True}},
        ]
        rings = scoring.compute_score_rings(history)
        self.assertEqual(rings["overall"]["score_text"], "Not scored")
        self.assertEqual(rings["overall"]["band"], "unscored")
        for lv in scoring.LEVELS:
            self.assertEqual(rings["levels"][lv]["score_text"], "Not scored")
            self.assertEqual(rings["levels"][lv]["band"], "unscored")


class TestThemeAndReportSvg(unittest.TestCase):
    def test_no_external_urls_fonts_images_or_cdn(self):
        css = ui_theme.build_theme_css()
        hero = ui_theme.build_hero_html()
        prog = ui_theme.build_quiz_progress_html(2, 9, "The Tale of Peter Rabbit")
        rings = scoring.compute_score_rings(
            ui_preview.build_preview_payload("report_mixed")["state"]["history"]
        )
        dashboard = ui_theme.build_report_dashboard_html(rings, book_title="The Velveteen Rabbit")

        combined = "\n".join([css, hero, prog, dashboard]).lower()
        for forbidden in ("http://", "https://", "@import", "<link", "<img", "cdn."):
            self.assertNotIn(forbidden, combined, f"Forbidden external reference found: {forbidden}")

    def test_dashboard_has_five_required_ring_titles_and_points_not_percent(self):
        payload = ui_preview.build_preview_payload("report_mixed")
        rings = scoring.compute_score_rings(payload["state"]["history"])
        html_out = ui_theme.build_report_dashboard_html(rings, book_title=payload["book_title"])

        for expected_title in (
            "Overall reading",
            "Remembering details",
            "Understanding the story",
            "Reading between the lines",
            "Feelings and message",
        ):
            self.assertIn(expected_title, html_out)

        self.assertIn(">3/4<", html_out)
        self.assertIn(">10/16<", html_out)
        # SVG <text> düğümlerinde yüzde (%) bulunmamalı
        svg_texts = re.findall(r"<text[^>]*>([^<]+)</text>", html_out)
        self.assertEqual(len(svg_texts), 5)
        for txt in svg_texts:
            self.assertNotIn("%", txt)

    def test_low_score_dashboard_is_gentle_and_has_no_red_or_fail_language(self):
        payload = ui_preview.build_preview_payload("report_low")
        rings = scoring.compute_score_rings(payload["state"]["history"])
        html_out = ui_theme.build_report_dashboard_html(rings, book_title=payload["book_title"])
        lower = html_out.lower()

        for harsh in ("fail", "failed", "poor", "bad", "#ff0000", "#dc2626", "#ef4444", "#e63946"):
            self.assertNotIn(harsh, lower)
        self.assertIn("#5b8def", lower)
        self.assertIn("good try", lower)


class TestBookTitlesAndReadyBooksFilter(unittest.TestCase):
    def test_resolve_book_title_uses_profile_then_humanizes_slug(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "vr_plan16.json").write_text(
                json.dumps({"title": "Velveteen Rabbit"}), encoding="utf-8"
            )
            (pdir / "empty_title.json").write_text(
                json.dumps({"title": "   "}), encoding="utf-8"
            )
            self.assertEqual(ui_theme.resolve_book_title("vr_plan16", pdir), "Velveteen Rabbit")
            self.assertEqual(ui_theme.resolve_book_title("empty_title", pdir), "Empty Title")
            self.assertEqual(
                ui_theme.resolve_book_title("up_the_secret_of_lost_echo_valley_e80e6e4a", pdir),
                "The Secret Of Lost Echo Valley",
            )

    def test_list_ready_books_hides_test_variants_without_deleting(self):
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp) / "questions"
            pdir = Path(tmp) / "profiles"
            qdir.mkdir()
            pdir.mkdir()
            for slug, title in (
                ("peter_rabbit", "The Tale of Peter Rabbit"),
                ("peter_rabbit_auto", "The Tale of Peter Rabbit"),
                ("vr_plan16", "Velveteen Rabbit"),
                ("vr_ds_flash", "Velveteen Rabbit"),
            ):
                (qdir / f"{slug}.json").write_text("[]", encoding="utf-8")
                (pdir / f"{slug}.json").write_text(json.dumps({"title": title}), encoding="utf-8")

            visible = ui_theme.list_ready_books(
                qdir, pdir, hidden_slugs={"peter_rabbit_auto", "vr_ds_flash"}, show_all=False
            )
            self.assertEqual([b["slug"] for b in visible], ["peter_rabbit", "vr_plan16"])
            self.assertEqual([b["display_name"] for b in visible], ["The Tale of Peter Rabbit", "Velveteen Rabbit"])

            all_books = ui_theme.list_ready_books(
                qdir, pdir, hidden_slugs={"peter_rabbit_auto", "vr_ds_flash"}, show_all=True
            )
            self.assertEqual(len(all_books), 4)
            # Çoğul aynı başlıklarda bile ekranda ham slug görünmemeli
            for b in all_books:
                self.assertNotIn("_", b["display_name"])

    def test_workspace_ready_books_hide_known_test_variants_and_show_clean_titles(self):
        books = ui_theme.list_ready_books(
            ROOT / "data" / "questions",
            ROOT / "data" / "profiles",
            show_all=False,
        )
        slugs = {b["slug"] for b in books}
        for hidden in config.HIDDEN_READY_BOOK_SLUGS:
            self.assertNotIn(hidden, slugs)
        for b in books:
            self.assertNotIn("_", b["display_name"])
            self.assertTrue(b["display_name"].strip())


class TestPreviewScenariosAndSafety(unittest.TestCase):
    def test_all_preview_scenarios_render_without_llm(self):
        for key in ui_preview.PREVIEW_SCENARIOS:
            payload = ui_preview.build_preview_payload(key)
            self.assertIn(payload["mode"], {"home", "quiz", "report"})
            if payload["mode"] == "quiz":
                bar = ui_theme.build_quiz_progress_html(
                    payload["state"]["idx"],
                    len(payload["state"]["questions"]),
                    payload["book_title"],
                )
                self.assertIn("Question 3 of 9", bar)
            elif payload["mode"] == "report":
                rings = scoring.compute_score_rings(payload["state"]["history"])
                dash = ui_theme.build_report_dashboard_html(rings, book_title=payload["book_title"])
                self.assertIn("<svg", dash)

    def test_app_preview_block_does_not_mutate_live_session_state(self):
        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        # preview_active bloğu canlı session_state anahtarlarına atama yapmamalı
        start = app_src.index("if preview_active:")
        end = app_src.index("save_locally = st.checkbox")
        preview_block = app_src[start:end]
        for live_key in (
            "session_state.state =",
            "session_state.chat =",
            "session_state.graph =",
            "session_state.book_slug =",
            "session_state.book_title =",
            "session_state.saved_session_record =",
        ):
            self.assertNotIn(live_key, preview_block)


if __name__ == "__main__":
    unittest.main(verbosity=2)
