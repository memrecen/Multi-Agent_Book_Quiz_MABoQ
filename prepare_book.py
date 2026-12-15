import argparse
import json
import sys
from pathlib import Path

from agents.analyzer import analyze_book
from agents.planner import plan_questions
from llm import LLMConnectionError


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitabı analiz et ve soru setini hazırla")
    parser.add_argument("book_path", nargs="?")
    parser.add_argument("--title")
    parser.add_argument("--slug", required=True)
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

    if args.analyze_only and args.plan_only:
        print("ERROR: --analyze-only and --plan-only cannot be used together.", file=sys.stderr)
        sys.exit(1)

    if not args.plan_only and (not args.book_path or not args.title):
        parser.error("book_path and --title are required unless --plan-only is set.")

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
            print(
                f"ERROR: Could not reach the local Ollama service during book analysis: {err}\n"
                f"Make sure Ollama is running. Any completed chunks are preserved in "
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
            return

    try:
        questions = plan_questions(profile)
    except LLMConnectionError as err:
        print(
            f"ERROR: Could not reach the local Ollama service during question planning: {err}\n"
            f"Make sure Ollama is running. Your book profile is saved at '{profile_path}'; "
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
    print("\nReview data/questions/*.json manually before using it.")


if __name__ == "__main__":
    main()

# Çalıştırma: python prepare_book.py data/books/peter_rabbit.txt
# --title "The Tale of Peter Rabbit" --slug peter_rabbit_faz1
