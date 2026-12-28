import argparse
import json
import re
import sys
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

import config
import llm
from agents.analyzer import _compute_book_hash, analyze_book
from agents.planner import plan_questions
from book_io import extract_text_from_path
from llm import LLMConnectionError

PROFILES_DIR = Path("data/profiles")
QUESTIONS_DIR = Path("data/questions")
CHECKPOINTS_DIR = Path("data/profiles/.checkpoints")


def derive_slug(book_path: str) -> str:
    """Kitap dosya adından güvenli, ASCII küçük harfli slug türet."""
    stem = Path(book_path).stem
    # Türkçe noktasız 'ı' ve noktalı 'İ' karakterlerini NFKD öncesi dönüştür
    normalized = stem.replace("ı", "i").replace("İ", "i").lower()
    ascii_text = unicodedata.normalize("NFKD", normalized).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text).strip("_")
    if not slug:
        raise ValueError(
            f"Could not derive a valid --slug from '{book_path}'. Please specify --slug explicitly."
        )
    return slug


def derive_upload_slug(filename: str, content_hash: str) -> str:
    """Yüklenen kitap için 'up_{ad}_{hash8}' biçiminde çakışmasız slug türet."""
    try:
        base = derive_slug(filename)
    except ValueError:
        base = "book"
    short_hash = str(content_hash).strip().lower()[:8]
    return f"up_{base}_{short_hash}"


def derive_title(book_path: str) -> str:
    """Kitap dosya adından okunaklı (title-case) başlık türet."""
    stem = Path(book_path).stem
    cleaned = " ".join(re.sub(r"[_-]+", " ", stem).split())
    return cleaned.title() if cleaned else stem


def find_prepared_by_hash(
    book_sha256: str,
    *,
    profiles_dir: Path = PROFILES_DIR,
    questions_dir: Path = QUESTIONS_DIR,
) -> tuple[str | None, Path | None, Path | None]:
    """Aynı içerik hash'ine sahip mevcut profil/soru dosyasını bul."""
    if not book_sha256 or not profiles_dir.exists():
        return None, None, None
    for profile_path in sorted(profiles_dir.glob("*.json")):
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("book_sha256") == book_sha256:
            slug = profile_path.stem
            q_path = questions_dir / f"{slug}.json"
            return slug, profile_path, (q_path if q_path.exists() else None)
    return None, None, None


def find_checkpoint_by_hash(
    book_sha256: str,
    *,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
) -> Path | None:
    """Aynı içerik hash'ine sahip yarım kalmış checkpoint dosyasını bul."""
    if not book_sha256 or not checkpoints_dir.exists():
        return None
    for ckpt_path in sorted(checkpoints_dir.glob("*.checkpoint.json")):
        try:
            data = json.loads(ckpt_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("book_sha256") == book_sha256:
            return ckpt_path
    return None


def _call_analyze(
    book_path: str | Path | None,
    title: str,
    *,
    checkpoint_path: Path,
    resume: bool,
    keep_checkpoint: bool,
    text: str | None = None,
    progress_callback: Callable[[str, float, str], None] | None = None,
) -> dict:
    """Mevcut mock test imzalarıyla uyumlu olacak şekilde analyze_book çağır."""
    kwargs: dict = {
        "checkpoint_path": checkpoint_path,
        "resume": resume,
        "keep_checkpoint": keep_checkpoint,
    }
    if text is not None:
        kwargs["text"] = text
    if progress_callback is not None:
        kwargs["progress_callback"] = progress_callback
    return analyze_book(book_path, title, **kwargs)


def _call_plan(
    profile: dict,
    *,
    progress_callback: Callable[[str, float, str], None] | None = None,
) -> list[dict]:
    """Mevcut mock test imzalarıyla uyumlu olacak şekilde plan_questions çağır."""
    if progress_callback is not None:
        return plan_questions(profile, progress_callback=progress_callback)
    return plan_questions(profile)


def prepare_book(
    book_path: str | Path | None = None,
    *,
    title: str | None = None,
    slug: str | None = None,
    text: str | None = None,
    source_name: str | None = None,
    overwrite: bool = False,
    resume: bool = True,
    keep_checkpoint: bool = False,
    analyze_only: bool = False,
    plan_only: bool = False,
    reuse_if_same_hash: bool = False,
    progress_callback: Callable[[str, float, str], None] | None = None,
    profiles_dir: Path = PROFILES_DIR,
    questions_dir: Path = QUESTIONS_DIR,
    checkpoints_dir: Path = CHECKPOINTS_DIR,
) -> dict:
    """Kitabı analiz et, soru setini üret ve diske kaydet (CLI ve app.py ortak akışı)."""
    if analyze_only and plan_only:
        raise ValueError("--analyze-only and --plan-only cannot be used together.")

    if plan_only:
        if not slug or not slug.strip():
            raise ValueError("--slug is required when --plan-only is set.")
        slug = slug.strip()
        profile_path = profiles_dir / f"{slug}.json"
        questions_path = questions_dir / f"{slug}.json"
        if not overwrite and questions_path.exists():
            raise FileExistsError(
                f"Target file already exists (use --overwrite or a different --slug): {questions_path}"
            )
        if not profile_path.exists():
            raise FileNotFoundError(f"Profile file not found for --plan-only: {profile_path}")
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        print(f"Loaded existing profile: {profile_path}")
        try:
            questions = _call_plan(profile, progress_callback=progress_callback)
        except ValueError as err:
            raise ValueError(f"Question planning failed: {err}") from err
        questions_path.parent.mkdir(parents=True, exist_ok=True)
        questions_path.write_text(
            json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {
            "slug": slug,
            "title": str(profile.get("title", "")),
            "profile_path": profile_path,
            "questions_path": questions_path,
            "questions": questions,
            "status": "planned_only",
            "book_sha256": str(profile.get("book_sha256", "")),
        }

    # Hash tabanlı yeniden kullanım modu (app.py yükleme akışı)
    book_sha256 = ""
    checkpoint_path: Path | None = None
    if reuse_if_same_hash:
        if text is None:
            if book_path is None:
                raise ValueError("Either book_path or text must be provided.")
            text = extract_text_from_path(book_path)
        book_sha256 = _compute_book_hash(text)

        matched_slug, matched_profile, matched_questions = find_prepared_by_hash(
            book_sha256, profiles_dir=profiles_dir, questions_dir=questions_dir
        )
        if matched_slug and matched_questions and matched_questions.exists():
            try:
                cached_questions = json.loads(matched_questions.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached_questions = []
            if isinstance(cached_questions, list) and cached_questions:
                if progress_callback is not None:
                    progress_callback(
                        "cache",
                        1.0,
                        "Book was already prepared earlier; loading saved questions.",
                    )
                cached_title = title or matched_slug
                if matched_profile and matched_profile.exists():
                    try:
                        cached_title = str(
                            json.loads(matched_profile.read_text(encoding="utf-8")).get("title", cached_title)
                        )
                    except (OSError, ValueError):
                        pass
                return {
                    "slug": matched_slug,
                    "title": cached_title,
                    "profile_path": matched_profile,
                    "questions_path": matched_questions,
                    "questions": cached_questions,
                    "status": "reused_full",
                    "book_sha256": book_sha256,
                }

        if matched_slug and matched_profile and matched_profile.exists():
            profile = json.loads(matched_profile.read_text(encoding="utf-8"))
            if progress_callback is not None:
                progress_callback(
                    "analyzer",
                    1.0,
                    "Found existing book analysis; skipping to question planning.",
                )
            if analyze_only:
                return {
                    "slug": matched_slug,
                    "title": str(profile.get("title", title or matched_slug)),
                    "profile_path": matched_profile,
                    "questions_path": None,
                    "questions": [],
                    "status": "reused_profile",
                    "book_sha256": book_sha256,
                }
            try:
                questions = _call_plan(profile, progress_callback=progress_callback)
            except ValueError as err:
                raise ValueError(f"Question planning failed: {err}") from err
            questions_path = questions_dir / f"{matched_slug}.json"
            saved_q_path: Path | None = None
            if questions:
                questions_path.parent.mkdir(parents=True, exist_ok=True)
                questions_path.write_text(
                    json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                saved_q_path = questions_path
            return {
                "slug": matched_slug,
                "title": str(profile.get("title", title or matched_slug)),
                "profile_path": matched_profile,
                "questions_path": saved_q_path,
                "questions": questions,
                "status": "reused_profile",
                "book_sha256": book_sha256,
            }

        name_hint = source_name or (str(book_path) if book_path is not None else (title or "book"))
        if not slug or not slug.strip():
            slug = derive_upload_slug(name_hint, book_sha256)
        else:
            slug = slug.strip()
        if not title or not title.strip():
            title = derive_title(name_hint)
        else:
            title = title.strip()

        if resume:
            checkpoint_path = find_checkpoint_by_hash(
                book_sha256, checkpoints_dir=checkpoints_dir
            )
    else:
        if not book_path and text is None:
            raise ValueError("book_path is required unless --plan-only is set.")
        name_hint = source_name or str(book_path)
        if not slug or not slug.strip():
            slug = derive_slug(name_hint)
        else:
            slug = slug.strip()
        if not title or not title.strip():
            title = derive_title(name_hint)
        else:
            title = title.strip()

    profile_path = profiles_dir / f"{slug}.json"
    questions_path = questions_dir / f"{slug}.json"
    if checkpoint_path is None:
        checkpoint_path = checkpoints_dir / f"{slug}.checkpoint.json"

    if not overwrite and not reuse_if_same_hash:
        targets = [profile_path] if analyze_only else [profile_path, questions_path]
        existing = [p for p in targets if p.exists()]
        if existing:
            paths = ", ".join(str(p) for p in existing)
            raise FileExistsError(
                f"Target file already exists (use --overwrite or a different --slug): {paths}"
            )

    try:
        profile = _call_analyze(
            book_path,
            title,
            checkpoint_path=checkpoint_path,
            resume=resume,
            keep_checkpoint=keep_checkpoint,
            text=text,
            progress_callback=progress_callback,
        )
    except ValueError as err:
        raise ValueError(f"Book analysis failed: {err}") from err
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved profile to: {profile_path}")

    if analyze_only:
        return {
            "slug": slug,
            "title": title,
            "profile_path": profile_path,
            "questions_path": None,
            "questions": [],
            "status": "analyzed_only",
            "book_sha256": str(profile.get("book_sha256", book_sha256)),
        }

    try:
        questions = _call_plan(profile, progress_callback=progress_callback)
    except ValueError as err:
        raise ValueError(f"Question planning failed: {err}") from err
    saved_q_path = None
    if questions or not reuse_if_same_hash:
        questions_path.parent.mkdir(parents=True, exist_ok=True)
        questions_path.write_text(
            json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        saved_q_path = questions_path

    return {
        "slug": slug,
        "title": title,
        "profile_path": profile_path,
        "questions_path": saved_q_path,
        "questions": questions,
        "status": "prepared",
        "book_sha256": str(profile.get("book_sha256", book_sha256)),
    }


def _print_llm_summary(run_t0: float) -> None:
    """Çalıştırma sonunda gizli-bilgisiz LLM çağrı/süre/token özet tablosunu yazdır."""
    wall_s = time.monotonic() - run_t0
    stats = llm.get_llm_stats()
    print(f"\n=== LLM Run Summary (wall={wall_s:.2f}s, provider={config.LLM_PROVIDER}, model={config.MODEL}, workers={config.LLM_MAX_WORKERS}) ===")
    if stats:
        print(llm.format_llm_stats_summary(stats))
    else:
        print("LLM Stats: no calls recorded.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitabı analiz et ve soru setini hazırla")
    parser.add_argument("book_path", nargs="?")
    parser.add_argument(
        "--title",
        help="Kitap başlığı (verilmezse dosya adından türetilir)",
    )
    parser.add_argument(
        "--slug",
        help="Çıktı dosyaları için kısa ad (normal modda verilmezse dosya adından türetilir; --plan-only için zorunlu)",
    )
    parser.add_argument(
        "--preset",
        help="Kullanılacak LLM kısayolu (örn. local, ds-flash, ds-pro, nvidia1, nvidia2, nvidia3); .env ayarlarını geçersiz kılar",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="Mevcut LLM kısayollarını (anahtar değeri sızdırmadan) listele ve çık",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Hedef profil/soru dosyası zaten varsa üzerine yaz",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Varsa mevcut checkpoint dosyasını yoksay ve baştan başla",
    )
    parser.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="Analiz tamamlandığında checkpoint dosyasını silme",
    )
    parser.add_argument(
        "--analyze-only",
        action="store_true",
        help="Yalnızca kitap analizini çalıştır, soru üretimini atla",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Mevcut data/profiles/{slug}.json dosyasından yalnızca soru üretimini çalıştır",
    )
    args = parser.parse_args()

    if args.list_presets:
        print(config.format_llm_presets())
        return

    try:
        config.apply_llm_profile("prepare", ignore_preset=bool(args.preset))
        if args.preset:
            config.apply_llm_preset(args.preset, profile="prepare")
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

    if args.analyze_only and args.plan_only:
        print("ERROR: --analyze-only and --plan-only cannot be used together.", file=sys.stderr)
        sys.exit(1)

    if args.plan_only:
        if not args.slug or not args.slug.strip():
            parser.error("--slug is required when --plan-only is set.")
    else:
        if not args.book_path:
            parser.error("book_path is required unless --plan-only is set.")

        derived_notes: list[str] = []
        if not args.slug or not args.slug.strip():
            try:
                args.slug = derive_slug(args.book_path)
            except ValueError as err:
                parser.error(str(err))
            derived_notes.append(f"slug='{args.slug}'")

        if not args.title or not args.title.strip():
            args.title = derive_title(args.book_path)
            derived_notes.append(f"title='{args.title}'")

        if derived_notes:
            print(f"Derived: {', '.join(derived_notes)}")

    llm.reset_llm_stats()
    run_t0 = time.monotonic()

    profile_path = PROFILES_DIR / f"{args.slug}.json"
    checkpoint_path = CHECKPOINTS_DIR / f"{args.slug}.checkpoint.json"

    try:
        result = prepare_book(
            args.book_path,
            title=args.title,
            slug=args.slug,
            overwrite=args.overwrite,
            resume=not args.no_resume,
            keep_checkpoint=args.keep_checkpoint,
            analyze_only=args.analyze_only,
            plan_only=args.plan_only,
        )
    except (FileExistsError, FileNotFoundError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)
    except LLMConnectionError as err:
        in_planning = bool(args.plan_only or profile_path.exists())
        stage_name = "question planning" if in_planning else "book analysis"
        stage_hint = (
            f"Your book profile is saved at '{profile_path}'; you can resume question generation with --plan-only."
            if in_planning
            else f"Any completed chunks are preserved in checkpoint '{checkpoint_path}'; re-run the same command to resume."
        )
        if config.LLM_PROVIDER == "ollama":
            print(
                f"ERROR: Could not reach the local Ollama service during {stage_name}: {err}\n"
                f"Make sure Ollama is running. {stage_hint}",
                file=sys.stderr,
            )
        else:
            print(
                f"ERROR: Could not reach the LLM API service ({config.LLM_PROVIDER}) during {stage_name}: {err}\n"
                f"Check your API settings and connection. {stage_hint}",
                file=sys.stderr,
            )
        sys.exit(1)
    except ValueError as err:
        print(f"ERROR: {err}", file=sys.stderr)
        sys.exit(1)

    if args.analyze_only:
        _print_llm_summary(run_t0)
        return

    for q in result["questions"]:
        flags = []
        if not q["evidence_verified"]:
            flags.append("EVIDENCE NOT FOUND")
        if not q["review_ok"]:
            flags.append("REVIEW: " + q["review_note"])
        if not q.get("roundtrip_ok", True):
            flags.append("ROUNDTRIP FAILED")
        tail = f"  [{'; '.join(flags)}]" if flags else ""
        print(f"{q['id']}. [{q['level']}] (ch {q['chapter']}) {q['text']}{tail}")
    _print_llm_summary(run_t0)
    print("\nReview data/questions/*.json manually before using it.")


if __name__ == "__main__":
    main()

# Çalıştırma (kısa): python prepare_book.py data/books/wizard_of_oz.txt
# Çalıştırma (tam):  python prepare_book.py data/books/peter_rabbit.txt
# --title "The Tale of Peter Rabbit" --slug peter_rabbit_faz1
