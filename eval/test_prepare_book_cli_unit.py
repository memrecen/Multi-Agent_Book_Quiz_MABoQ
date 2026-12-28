"""LLM çağrısı yapmayan deterministik prepare_book.py CLI birim testleri."""

from __future__ import annotations

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval._test_env import clean_subprocess_env, install_test_isolation  # noqa: E402

install_test_isolation()

import prepare_book  # noqa: E402


class TestDeriveHelpers(unittest.TestCase):
    def test_derive_slug_standard_and_special_chars(self):
        self.assertEqual(prepare_book.derive_slug("data/books/wizard_of_oz.txt"), "wizard_of_oz")
        self.assertEqual(
            prepare_book.derive_slug("data/books/The-Secret  Garden (1911)!.txt"),
            "the_secret_garden_1911",
        )
        self.assertEqual(prepare_book.derive_slug("___a---b___.txt"), "a_b")

    def test_derive_slug_turkish_ascii_normalization(self):
        self.assertEqual(prepare_book.derive_slug("Şeker_Portakalı.txt"), "seker_portakali")
        self.assertEqual(prepare_book.derive_slug("IŞIK_ÜLKESİ_Çağrı-Öyküsü.txt"), "isik_ulkesi_cagri_oykusu")

    def test_derive_slug_empty_raises_value_error(self):
        with self.assertRaises(ValueError):
            prepare_book.derive_slug("---.txt")
        with self.assertRaises(ValueError):
            prepare_book.derive_slug("!!!___.txt")

    def test_derive_title_readable_title_case(self):
        self.assertEqual(prepare_book.derive_title("data/books/wizard_of_oz.txt"), "Wizard Of Oz")
        self.assertEqual(prepare_book.derive_title("velveteen-rabbit_v2.txt"), "Velveteen Rabbit V2")
        self.assertEqual(prepare_book.derive_title("__secret---garden__.txt"), "Secret Garden")


class TestPrepareBookCLIOptionalArgs(unittest.TestCase):
    def test_normal_mode_derives_slug_and_title_and_prints_info(self):
        argv = ["prepare_book.py", "data/books/__nonexistent_wizard_of_oz__.txt", "--analyze-only"]
        out_buf = io.StringIO()
        captured: dict = {}

        def fake_analyze(book_path, title, **kwargs):
            captured["book_path"] = book_path
            captured["title"] = title
            captured["checkpoint_path"] = kwargs.get("checkpoint_path")
            return {"title": title, "chapters": []}

        with patch.object(sys, "argv", argv):
            with patch.object(prepare_book, "analyze_book", side_effect=fake_analyze):
                with patch.object(Path, "write_text"):
                    with patch.object(Path, "mkdir"):
                        with redirect_stdout(out_buf):
                            prepare_book.main()

        self.assertEqual(captured["book_path"], "data/books/__nonexistent_wizard_of_oz__.txt")
        self.assertEqual(captured["title"], "Nonexistent Wizard Of Oz")
        self.assertEqual(
            captured["checkpoint_path"],
            Path("data/profiles/.checkpoints/nonexistent_wizard_of_oz.checkpoint.json"),
        )
        stdout = out_buf.getvalue()
        self.assertIn("Derived: slug='nonexistent_wizard_of_oz', title='Nonexistent Wizard Of Oz'", stdout)

    def test_partial_override_only_slug_or_only_title(self):
        # Yalnızca --slug verildiğinde sadece title türetilmeli
        argv_only_slug = [
            "prepare_book.py",
            "data/books/secret_garden.txt",
            "--slug",
            "__custom_cli_test_slug__",
            "--analyze-only",
        ]
        out1 = io.StringIO()
        captured1: dict = {}

        def fake_analyze1(book_path, title, **kwargs):
            captured1["title"] = title
            captured1["checkpoint_path"] = kwargs.get("checkpoint_path")
            return {"title": title}

        with patch.object(sys, "argv", argv_only_slug):
            with patch.object(prepare_book, "analyze_book", side_effect=fake_analyze1):
                with patch.object(Path, "write_text"):
                    with patch.object(Path, "mkdir"):
                        with redirect_stdout(out1):
                            prepare_book.main()

        self.assertEqual(captured1["title"], "Secret Garden")
        self.assertEqual(
            captured1["checkpoint_path"],
            Path("data/profiles/.checkpoints/__custom_cli_test_slug__.checkpoint.json"),
        )
        self.assertIn("Derived: title='Secret Garden'", out1.getvalue())
        self.assertNotIn("slug=", out1.getvalue())

        # Yalnızca --title verildiğinde sadece slug türetilmeli
        argv_only_title = [
            "prepare_book.py",
            "data/books/__cli_test_velveteen__.txt",
            "--title",
            "The Velveteen Rabbit",
            "--analyze-only",
        ]
        out2 = io.StringIO()
        captured2: dict = {}

        def fake_analyze2(book_path, title, **kwargs):
            captured2["title"] = title
            captured2["checkpoint_path"] = kwargs.get("checkpoint_path")
            return {"title": title}

        with patch.object(sys, "argv", argv_only_title):
            with patch.object(prepare_book, "analyze_book", side_effect=fake_analyze2):
                with patch.object(Path, "write_text"):
                    with patch.object(Path, "mkdir"):
                        with redirect_stdout(out2):
                            prepare_book.main()

        self.assertEqual(captured2["title"], "The Velveteen Rabbit")
        self.assertEqual(
            captured2["checkpoint_path"],
            Path("data/profiles/.checkpoints/cli_test_velveteen.checkpoint.json"),
        )
        self.assertIn("Derived: slug='cli_test_velveteen'", out2.getvalue())
        self.assertNotIn("title=", out2.getvalue())

    def test_plan_only_still_requires_slug(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "prepare_book.py"), "--plan-only"],
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("--slug is required when --plan-only is set", proc.stderr)

    def test_normal_mode_requires_book_path(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "prepare_book.py")],
            env=clean_subprocess_env(),
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("book_path is required", proc.stderr)

    def test_empty_derived_slug_fails_cleanly(self):
        err_buf = io.StringIO()
        with patch.object(sys, "argv", ["prepare_book.py", "data/books/---.txt", "--analyze-only"]):
            with redirect_stderr(err_buf):
                with self.assertRaises(SystemExit) as cm:
                    prepare_book.main()
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("Could not derive a valid --slug", err_buf.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
