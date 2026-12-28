import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import config
import llm
from agents.analyzer import analyze_book
from agents.planner import plan_questions
from llm import LLMConnectionError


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


def derive_title(book_path: str) -> str:
    """Kitap dosya adından okunaklı (title-case) başlık türet."""
    stem = Path(book_path).stem
    cleaned = " ".join(re.sub(r"[_-]+", " ", stem).split())
    return cleaned.title() if cleaned else stem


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

    profile_path = Path(f"data/profiles/{args.slug}.json")
    questions_path = Path(f"data/questions/{args.slug}.json")

    if not args.overwrite:
        if args.plan_only:
            targets = [questions_path]
        elif args.analyze_only:
            targets = [profile_path]
        else:
            targets = [profile_path, questions_path]
        existing = [p for p in targets if p.exists()]
        if existing:
            paths = ", ".join(str(p) for p in existing)
            print(
                f"ERROR: Target file already exists (use --overwrite or a different --slug): {paths}",
                file=sys.stderr,
            )
            sys.exit(1)

    llm.reset_llm_stats()
    run_t0 = time.monotonic()

    if args.plan_only:
        if not profile_path.exists():
            print(
                f"ERROR: Profile file not found for --plan-only: {profile_path}",
                file=sys.stderr,
            )
            sys.exit(1)
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        print(f"Loaded existing profile: {profile_path}")
    else:
        checkpoint_path = Path(f"data/profiles/.checkpoints/{args.slug}.checkpoint.json")
        try:
            profile = analyze_book(
                args.book_path,
                args.title,
                checkpoint_path=checkpoint_path,
                resume=not args.no_resume,
                keep_checkpoint=args.keep_checkpoint,
            )
        except LLMConnectionError as err:
            if config.LLM_PROVIDER == "ollama":
                print(
                    f"ERROR: Could not reach the local Ollama service during book analysis: {err}\n"
                    f"Make sure Ollama is running. Any completed chunks are preserved in "
                    f"checkpoint '{checkpoint_path}'; re-run the same command to resume.",
                    file=sys.stderr,
                )
            else:
                print(
                    f"ERROR: Could not reach the LLM API service ({config.LLM_PROVIDER}) during book analysis: {err}\n"
                    f"Check your API settings and connection. Any completed chunks are preserved in "
                    f"checkpoint '{checkpoint_path}'; re-run the same command to resume.",
                    file=sys.stderr,
                )
            sys.exit(1)
        except ValueError as err:
            print(f"ERROR: Book analysis failed: {err}", file=sys.stderr)
            sys.exit(1)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        profile_path.write_text(
            json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Saved profile to: {profile_path}")

        if args.analyze_only:
            _print_llm_summary(run_t0)
            return

    try:
        questions = plan_questions(profile)
    except LLMConnectionError as err:
        if config.LLM_PROVIDER == "ollama":
            print(
                f"ERROR: Could not reach the local Ollama service during question planning: {err}\n"
                f"Make sure Ollama is running. Your book profile is saved at '{profile_path}'; "
                f"you can resume question generation with --plan-only.",
                file=sys.stderr,
            )
        else:
            print(
                f"ERROR: Could not reach the LLM API service ({config.LLM_PROVIDER}) during question planning: {err}\n"
                f"Check your API settings and connection. Your book profile is saved at '{profile_path}'; "
                f"you can resume question generation with --plan-only.",
                file=sys.stderr,
            )
        sys.exit(1)
    except ValueError as err:
        print(f"ERROR: Question planning failed: {err}", file=sys.stderr)
        sys.exit(1)
    questions_path.parent.mkdir(parents=True, exist_ok=True)
    questions_path.write_text(
        json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    for q in questions:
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
