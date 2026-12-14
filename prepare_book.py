import argparse
import json
from pathlib import Path

from agents.analyzer import analyze_book
from agents.planner import plan_questions

parser = argparse.ArgumentParser()
parser.add_argument("book_path")
parser.add_argument("--title", required=True)
parser.add_argument("--slug", required=True)
args = parser.parse_args()

profile = analyze_book(args.book_path, args.title)
Path("data/profiles").mkdir(parents=True, exist_ok=True)
Path(f"data/profiles/{args.slug}.json").write_text(
    json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8")

questions = plan_questions(profile)
Path("data/questions").mkdir(parents=True, exist_ok=True)
Path(f"data/questions/{args.slug}.json").write_text(
    json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")

for q in questions:
    flags = []
    if not q["evidence_verified"]:
        flags.append("EVIDENCE NOT FOUND")
    if not q["review_ok"]:
        flags.append("REVIEW: " + q["review_note"])
    tail = f"  [{'; '.join(flags)}]" if flags else ""
    print(f"{q['id']}. [{q['level']}] (ch {q['chapter']}) {q['text']}{tail}")
print("\nReview data/questions/*.json manually before using it.")

#Çalıştırma: python prepare_book.py data/books/peter_rabbit.txt 
# --title "The Tale of Peter Rabbit" --slug peter_rabbit