"""Plan 20, 21 & 22: DOMPurify-güvenli CSS, yerel baykuş görselleri, 1+2+2 çocuk & 1+3+2 ebeveyn daireleri, PDF ve önizleme birim testleri."""

from __future__ import annotations

import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import install_test_isolation  # noqa: E402

install_test_isolation()

import config  # noqa: E402
import pdf_report  # noqa: E402
import scoring  # noqa: E402
import ui_preview  # noqa: E402
import ui_theme  # noqa: E402
from agents import reporter  # noqa: E402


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


class TestComputeParentPercentages(unittest.TestCase):
    def test_one_plus_five_percentages_and_excludes_eval_failed(self):
        history = [
            {"question": {"level": "recall", "is_detail": True}, "evaluation": {"score": 2}},
            {"question": {"level": "recall", "is_detail": True}, "evaluation": {"score": 1}},
            {"question": {"level": "recall", "is_detail": True}, "evaluation": {"score": 0, "eval_failed": True}},
            {"question": {"level": "comprehension", "is_detail": False}, "evaluation": {"score": 2}},
            {"question": {"level": "inference", "is_detail": False}, "evaluation": {"score": 1}},
            {"question": {"level": "theme_emotion", "is_detail": False}, "evaluation": {"score": 0, "eval_failed": True}},
        ]
        pm = scoring.compute_parent_percentages(history)

        # Toplam puanlanan: 4 soru -> 2+1+2+1 = 6/8 = %75
        self.assertEqual(pm["overall"]["percent"], 75)
        self.assertEqual(pm["overall"]["percent_text"], "75%")
        self.assertEqual(pm["scored_questions"], 4)
        self.assertEqual(pm["failed_count"], 2)

        # Book Reading Verification (is_detail=True, eval_failed hariç): 2+1 = 3/4 = %75
        self.assertEqual(pm["reading_verification"]["percent"], 75)
        self.assertEqual(pm["reading_verification"]["percent_text"], "75%")
        self.assertEqual(pm["reading_verification"]["signal"], "strong signs the child read the book")

        self.assertEqual(pm["levels"]["recall"]["percent"], 75)
        self.assertEqual(pm["levels"]["comprehension"]["percent"], 100)
        self.assertTrue(pm["levels"]["comprehension"]["low_confidence"])
        self.assertEqual(pm["levels"]["inference"]["percent"], 50)
        self.assertIsNone(pm["levels"]["theme_emotion"]["percent"])
        self.assertEqual(pm["levels"]["theme_emotion"]["percent_text"], "Not scored")

    def test_all_failed_parent_percentages_are_not_scored(self):
        history = [
            {"question": {"level": "recall", "is_detail": True}, "evaluation": {"score": 0, "eval_failed": True}},
        ]
        pm = scoring.compute_parent_percentages(history)
        self.assertIsNone(pm["overall"]["percent"])
        self.assertEqual(pm["overall"]["percent_text"], "Not scored")
        self.assertEqual(pm["reading_verification"]["percent_text"], "Not scored")
        self.assertEqual(pm["reading_verification"]["signal"], "unknown")


class TestThemePureCssRingsAndChat(unittest.TestCase):
    def test_no_external_urls_and_no_svg_tags_anywhere(self):
        payload = ui_preview.build_preview_payload("report_mixed")
        rings = scoring.compute_score_rings(payload["state"]["history"])
        pm = scoring.compute_parent_percentages(payload["state"]["history"])

        parts = [
            ui_theme.build_theme_css(),
            ui_theme.build_ring_animation_css(),
            ui_theme.build_sidebar_brand_html(),
            ui_theme.build_hero_html(),
            ui_theme.build_welcome_empty_state_html(),
            ui_theme.build_quiz_progress_html(2, 9, "The Tale of Peter Rabbit"),
            ui_theme.render_chat_bubble_html("assistant", "Great job!\nWhat happened next?"),
            ui_theme.render_chat_bubble_html("user", "Peter hid in a watering can."),
            ui_theme.render_thinking_bubble_html(),
            ui_theme.build_report_dashboard_html(rings, book_title="The Velveteen Rabbit"),
            ui_theme.build_parent_rings_dashboard_html(pm),
        ]
        combined = "\n".join(parts)
        lower = combined.lower()
        for forbidden in ("http://", "https://", "@import", "<link", "cdn.", "<svg", "</svg>"):
            self.assertNotIn(forbidden, lower, f"Forbidden reference/tag found: {forbidden}")

        # Tüm <img> etiketleri yalnızca yerel data:image/png;base64,... kaynağı kullanmalı
        img_srcs = re.findall(r'<img[^>]+src="([^"]+)"', combined, flags=re.IGNORECASE)
        self.assertGreater(len(img_srcs), 0)
        for src in img_srcs:
            self.assertTrue(src.startswith("data:image/png;base64,"))

    def test_theme_css_is_dompurify_safe_and_centered(self):
        theme_css = ui_theme.build_theme_css()
        self.assertTrue(theme_css.startswith("<style>"))
        self.assertTrue(theme_css.endswith("</style>"))
        inner_css = theme_css[len("<style>") : -len("</style>")]
        # Streamlit 1.67 DOMPurify SAFE_FOR_XML /<[/\w!]/ eşleşmesi olmamalı
        self.assertIsNone(
            re.search(r"<[/\w!]", inner_css),
            "build_theme_css() must not contain /<[/\\w!]/ so DOMPurify never strips <style>",
        )
        self.assertIn('[data-testid="stMainBlockContainer"]', theme_css)
        self.assertIn("padding-top: 4.5rem;", theme_css)
        self.assertIn('[data-testid="stBottomBlockContainer"]', theme_css)
        self.assertIn("max-width: 760px", theme_css)
        self.assertIn('[data-testid="stElementContainer"]:has(.mabq-quiz-bar)', theme_css)
        self.assertIn("position: sticky;", theme_css)
        # Sol panel en alta yaslama ve renkli toggle durumları
        self.assertIn('[data-testid="stSidebarContent"]', theme_css)
        self.assertIn('[data-testid="stSidebarUserContent"]', theme_css)
        self.assertIn("margin-top: auto;", theme_css)
        self.assertIn('label[data-selected]:has(input[role="switch"])', theme_css)
        self.assertIn('label:not([data-selected]):has(input[role="switch"])', theme_css)
        self.assertIn("background-color: #1F7A6F !important;", theme_css)
        self.assertIn("background-color: #CBD5E1 !important;", theme_css)

        brand_html = ui_theme.build_sidebar_brand_html()
        self.assertIn("Book Buddy", brand_html)
        self.assertIn("data:image/png;base64,", brand_html)
        self.assertNotIn("Choose or upload a story", brand_html)

        anim_css = ui_theme.build_ring_animation_css()
        self.assertTrue(anim_css.startswith("<style>"))
        self.assertTrue(anim_css.endswith("</style>"))
        self.assertNotIn("\n", anim_css)
        self.assertIn("@property --mabq-p", anim_css)
        self.assertIn('[data-testid="stExpanderDetails"]:not([inert])', anim_css)

    def test_child_dashboard_one_two_two_and_zero_numbers_or_percent(self):
        for scenario in ("report_high", "report_mixed", "report_low", "report_not_scored"):
            payload = ui_preview.build_preview_payload(scenario)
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

            # 1 + 2 + 2 yerleşim sınıfları
            self.assertEqual(html_out.count('class="mabq-child-row-1"'), 1)
            self.assertEqual(html_out.count('class="mabq-child-row-2"'), 2)
            self.assertNotIn("<svg", html_out.lower())

            values = re.findall(r'class="mabq-css-ring-value"[^>]*>([^<]+)</span>', html_out)
            self.assertEqual(len(values), 5)
            for val in values:
                self.assertNotIn("%", val)
                self.assertIsNone(re.search(r"\d", val), f"Child ring should have no digits: {val}")
                self.assertTrue(val.strip())

    def test_parent_dashboard_one_three_two_percent_and_points_inside_ring(self):
        payload = ui_preview.build_preview_payload("report_mixed")
        pm = scoring.compute_parent_percentages(payload["state"]["history"])
        html_out = ui_theme.build_parent_rings_dashboard_html(pm)
        anim_css = ui_theme.build_ring_animation_css()

        for expected_title in (
            "Overall Reading &amp; Comprehension",
            "Book Reading Verification",
            "Remembering Details",
            "Understanding the Story",
            "Reading Between the Lines",
            "Feelings &amp; Main Idea",
        ):
            self.assertIn(expected_title, html_out)

        # 1 + 3 + 2 yerleşim sınıfları
        self.assertEqual(html_out.count('class="mabq-parent-row-1"'), 1)
        self.assertEqual(html_out.count('class="mabq-parent-row-3"'), 1)
        self.assertEqual(html_out.count('class="mabq-parent-row-2"'), 1)

        self.assertIn("mabq-parent-ring-animated", html_out)
        self.assertIn("--mabq-target-deg:", html_out)
        self.assertIn("background:conic-gradient(", html_out)
        self.assertIn("@property --mabq-p", anim_css)
        self.assertIn('[data-testid="stExpanderDetails"]:not([inert])', anim_css)

        values = re.findall(r'class="mabq-css-ring-value"[^>]*>([^<]+)</span>', html_out)
        self.assertEqual(len(values), 6)
        self.assertTrue(all(v.endswith("%") for v in values))

        # Puan oranı halka içinde yer almalı ve halka dışında tekrarlanmamalı
        pts_values = re.findall(r'class="mabq-css-ring-pts"[^>]*>([^<]+)</span>', html_out)
        self.assertEqual(len(pts_values), 6)
        self.assertIn("10/16 pts", pts_values)
        self.assertIn("3/4 pts", pts_values)
        subs = re.findall(r'class="mabq-parent-sub"[^>]*>([^<]+)</div>', html_out)
        for sub in subs:
            self.assertNotIn("pts", sub)

        # Tüm puanlanmayan senaryoda Not scored gösterilmeli, pts olmamalı
        unscored_payload = ui_preview.build_preview_payload("report_not_scored")
        unscored_pm = scoring.compute_parent_percentages(unscored_payload["state"]["history"])
        unscored_html = ui_theme.build_parent_rings_dashboard_html(unscored_pm)
        unscored_vals = re.findall(r'class="mabq-css-ring-value"[^>]*>([^<]+)</span>', unscored_html)
        self.assertEqual(unscored_vals, ["Not scored"] * 6)
        self.assertNotIn('class="mabq-css-ring-pts"', unscored_html)

    def test_owl_local_images_base64_and_missing_file_fallback(self):
        owl_uri = ui_theme.load_local_image_data_uri("owl.png", max_size=96)
        think_uri = ui_theme.load_local_image_data_uri("owl_thinking.png", max_size=96)
        self.assertTrue(owl_uri.startswith("data:image/png;base64,"))
        self.assertTrue(think_uri.startswith("data:image/png;base64,"))
        self.assertNotEqual(owl_uri, think_uri)
        # Bellek içi küçültme sayesinde 4.2MB ham dosyadan çok daha küçük olmalı (<100 KB)
        self.assertLess(len(owl_uri), 100_000)
        self.assertLess(len(think_uri), 100_000)

        self.assertIn("data:image/png;base64,", ui_theme.build_hero_html())
        self.assertIn("data:image/png;base64,", ui_theme.build_welcome_empty_state_html())

        # Diskte olmayan dosya için çökmeden temiz fallback dönmeli
        with tempfile.TemporaryDirectory() as tmp:
            missing_uri = ui_theme.load_local_image_data_uri("owl.png", assets_dir=tmp)
            self.assertEqual(missing_uri, "")
            fallback_html = ui_theme.render_owl_img_html("owl.png", size=40, assets_dir=tmp)
            self.assertIn("mabq-owl-fallback", fallback_html)
            self.assertNotIn("<img", fallback_html)

    def test_low_score_dashboard_is_gentle_and_has_no_red_or_fail_language(self):
        payload = ui_preview.build_preview_payload("report_low")
        rings = scoring.compute_score_rings(payload["state"]["history"])
        html_out = ui_theme.build_report_dashboard_html(rings, book_title=payload["book_title"])
        lower = html_out.lower()

        for harsh in ("fail", "failed", "poor", "bad", "#ff0000", "#dc2626", "#ef4444", "#e63946"):
            self.assertNotIn(harsh, lower)
        self.assertIn("#5b8def", lower)
        self.assertIn("keep exploring", lower)

    def test_chat_bubbles_alignment_owl_avatar_newlines_and_xss_escape(self):
        bot_html = ui_theme.render_chat_bubble_html(
            "assistant", "Great job!\nWhat did <script>alert(1)</script> happen?"
        )
        self.assertIn("mabq-chat-row-bot", bot_html)
        self.assertIn("justify-content:flex-start", bot_html)
        self.assertIn("data:image/png;base64,", bot_html)
        self.assertIn("Great job!<br>What did", bot_html)
        self.assertNotIn("<script>", bot_html)
        self.assertIn("&lt;script&gt;", bot_html)

        user_html = ui_theme.render_chat_bubble_html("user", "He ran home!")
        self.assertIn("mabq-chat-row-user", user_html)
        self.assertIn("justify-content:flex-end", user_html)
        self.assertIn("🧒", user_html)

        think_html = ui_theme.render_thinking_bubble_html()
        self.assertIn("data:image/png;base64,", think_html)
        self.assertIn("Book Buddy is thinking...", think_html)
        self.assertEqual(think_html.count('class="mabq-thinking-dot"'), 3)

        report_wait_html = ui_theme.render_thinking_bubble_html("Preparing your reading report...")
        self.assertIn("Preparing your reading report...", report_wait_html)
        self.assertIn("data:image/png;base64,", report_wait_html)


class TestParentPdfReport(unittest.TestCase):
    def test_pdf_bytes_valid_unicode_safe_and_strips_raw_markdown(self):
        payload = ui_preview.build_preview_payload("report_mixed")
        pm = scoring.compute_parent_percentages(payload["state"]["history"])
        tricky_report = (
            "### Overall Impression\n"
            "Great engagement with — “The Velveteen Rabbit” 🦉📚.\n\n"
            "### Strengths\n"
            "- **Remembering Details (High):** Recalled Chapter 1 details clearly.\n"
            "- **Understanding the Story (High):** Explained *bedtime* routine.\n"
        )
        pdf_bytes = pdf_report.build_parent_report_pdf(
            book_title="The Velveteen Rabbit 🦉 — Special Edition",
            parent_metrics=pm,
            report_text=tricky_report,
            saved_at="2026-12-28T12:00:00Z",
            session_id="testpdf1",
        )
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 500)

        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertGreaterEqual(len(reader.pages), 1)
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        self.assertIn("Overall Reading & Comprehension", extracted)
        self.assertIn("Book Reading Verification", extracted)
        self.assertIn("Remembering Details", extracted)
        self.assertIn("Chapter 1", extracted)
        # Ham Markdown işaretleri ve iç içe parantez PDF metnine sızmamalı
        self.assertNotIn("###", extracted)
        self.assertNotIn("**", extracted)
        self.assertNotIn("((", extracted)
        self.assertNotIn("))", extracted)
        self.assertIn("10/16 - Medium", extracted)

    def test_pdf_prevents_orphan_heading_at_page_bottom(self):
        payload = ui_preview.build_preview_payload("report_mixed")
        pm = scoring.compute_parent_percentages(payload["state"]["history"])
        # İlk sayfayı neredeyse dolduracak uzunlukta gövde + sonda yeni bölüm başlığı
        filler_bullets = "\n".join(
            f"- **Remembering Details (High):** Detailed observation number {i} explaining how the child remembered the nursery scenes and chapter moments clearly."
            for i in range(1, 14)
        )
        long_report = (
            "### Overall Impression\n"
            "The child engaged warmly with the story across several chapters.\n\n"
            f"### Strengths\n{filler_bullets}\n\n"
            "### Reading Tips for Home\n"
            "- Pause after Chapter 2 to ask why the Skin Horse spoke softly.\n"
            "- Talk together about the story's ending message.\n"
        )
        pdf_bytes = pdf_report.build_parent_report_pdf(
            book_title="The Velveteen Rabbit",
            parent_metrics=pm,
            report_text=long_report,
            saved_at="2026-12-29T12:00:00Z",
            session_id="orphan01",
        )
        reader = PdfReader(io.BytesIO(pdf_bytes))
        self.assertGreaterEqual(len(reader.pages), 2)
        p1_text = reader.pages[0].extract_text() or ""
        p2_text = reader.pages[1].extract_text() or ""
        # Başlık 1. sayfa dibinde yetim kalmamalı; gövdesiyle birlikte 2. sayfada yer almalı
        if "Reading Tips for Home" in p1_text:
            self.assertIn("Pause after Chapter 2", p1_text)
        else:
            self.assertIn("Reading Tips for Home", p2_text)
            self.assertIn("Pause after Chapter 2", p2_text)


class TestReporterChapterContext(unittest.TestCase):
    def test_reporter_passes_chapter_into_prompt_transcript(self):
        history = [
            {
                "question": {
                    "id": 1,
                    "level": "recall",
                    "text": "What did Peter lose?",
                    "chapter": 3,
                    "is_detail": True,
                },
                "answer": "His shoes.",
                "evaluation": {"score": 2, "reasoning": "Accurate."},
            }
        ]
        with patch.object(reporter, "chat", return_value="### Overall Impression\nGreat!") as mock_chat:
            out = reporter.generate_report(history)

        self.assertIn("Overall Impression", out)
        prompt_sent = mock_chat.call_args.args[0]
        self.assertIn('"chapter": 3', prompt_sent)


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


class TestPreviewScenariosAndAppStructure(unittest.TestCase):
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
                self.assertNotIn("<svg", dash.lower())
                self.assertIn("mabq-css-ring", dash)

                pm = scoring.compute_parent_percentages(payload["state"]["history"])
                parent_dash = ui_theme.build_parent_rings_dashboard_html(pm)
                self.assertIn("Overall Reading &amp; Comprehension", parent_dash)
                pdf_bytes = pdf_report.build_parent_report_pdf(
                    payload["book_title"], pm, payload["state"]["report"]
                )
                self.assertTrue(pdf_bytes.startswith(b"%PDF-"))

    def test_app_layout_privacy_lock_order_and_removed_technical_controls(self):
        import graph as core_graph

        self.assertEqual(ui_theme.slugify_filename("The Velveteen Rabbit"), "the_velveteen_rabbit")
        self.assertEqual(
            ui_theme.slugify_filename("Alice's Adventures in Wonderland"),
            "alices_adventures_in_wonderland",
        )
        self.assertEqual(ui_theme.slugify_filename("   ", fallback="session"), "session")
        self.assertNotIn("🐛", core_graph.FINISH_THANK_YOU_MSG)

        app_src = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertIn('layout="wide"', app_src)
        self.assertIn("st.html(build_theme_css())", app_src)
        self.assertIn("st.markdown(build_ring_animation_css(), unsafe_allow_html=True)", app_src)
        self.assertIn("with st.sidebar:", app_src)
        self.assertIn('st.tabs(["Ready Books", "Upload"])', app_src)
        self.assertIn("Download PDF", app_src)
        self.assertIn('stream_mode="updates"', app_src)
        self.assertIn("Preparing your reading report...", app_src)
        self.assertIn('st.expander("Conversation history", expanded=False)', app_src)
        self.assertIn("slugify_filename(book_title", app_src)
        self.assertIn("save_locally = st.toggle(", app_src)
        self.assertIn('"Save session locally"', app_src)
        self.assertIn("disabled=save_toggle_disabled", app_src)
        self.assertNotIn("st.checkbox(", app_src)

        # Gizlilik kilidi sidebar'dan önce çalışmalı
        self.assertLess(
            app_src.index("is_cloud_quiz_blocked()"),
            app_src.index("with st.sidebar:"),
        )

        # Teknik sekmeler ve JSON/Markdown butonları UI'dan kaldırılmış olmalı
        for removed in (
            "Scores (computed by code)",
            "Raw evaluation log",
            "Download JSON",
            "Download Markdown",
        ):
            self.assertNotIn(removed, app_src)

        # Önizleme bloğu canlı session_state anahtarlarına atama yapmamalı
        start = app_src.index("# Önizleme modu (?preview=1)")
        end = app_src.index("# Canlı oturum ana alanı")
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
