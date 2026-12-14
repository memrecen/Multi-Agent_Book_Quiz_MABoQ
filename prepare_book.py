import argparse
import json
import sys
from pathlib import Path

from agents.analyzer import analyze_book
from agents.planner import plan_questions


def main() -> None:
    parser = argparse.ArgumentParser(description="Kitabı analiz et ve soru setini hazırla")
    parser.add_argument("book_path")
    parser.add_argument("--title", required=True)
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
    args = parser.parse_args()

    profile_path = Path(f"data/profiles/{args.slug}.json")
    questions_path = Path(f"data/questions/{args.slug}.json")

    if not args.overwrite:
        existing = [p for p in ([profile_path] if args.analyze_only else [profile_path, questions_path]) if p.exists()]
        if existing:
            paths = ", ".join(str(p) for p in existing)
            print(
                f"ERROR: Target file already exists (use --overwrite or a different --slug): {paths}",
                file=sys.stderr,
            )
            sys.exit(1)

    checkpoint_path = Path(f"data/profiles/.checkpoints/{args.slug}.checkpoint.json")
    profile = analyze_book(
        args.book_path,
        args.title,
        checkpoint_path=checkpoint_path,
        resume=not args.no_resume,
        keep_checkpoint=args.keep_checkpoint,
    )
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved profile to: {profile_path}")

    if args.analyze_only:
        return

    questions = plan_questions(profile)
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
        tail = f"  [{'; '.join(flags)}]" if flags else ""
        print(f"{q['id']}. [{q['level']}] (ch {q['chapter']}) {q['text']}{tail}")
    print("\nReview data/questions/*.json manually before using it.")


if __name__ == "__main__":
    main()

# Çalıştırma: python prepare_book.py data/books/peter_rabbit.txt
# --title "The Tale of Peter Rabbit" --slug peter_rabbit_faz1
