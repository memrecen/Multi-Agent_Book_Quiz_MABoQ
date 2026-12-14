import json

import config
from llm import chat, render
from scoring import summarize


def _clean(answer: str) -> str:
    """İç etiketleri kaldır, çocuğun sözlerini olduğu gibi bırak."""
    return (answer.replace("First answer: ", "")
                  .replace("\nAfter a hint, the child added: ", " / "))


def generate_report(history: list[dict]) -> str:
    summary = summarize(history)
    compact = [{"level": h["question"]["level"], "question": h["question"]["text"],
                "child_answer": _clean(h["answer"]), "score": h["evaluation"]["score"],
                "note": h["evaluation"]["reasoning"]} for h in history]
    prompt = render("reporter", language=config.OUTPUT_LANGUAGE,
                    summary=json.dumps(summary, indent=2),
                    transcript=json.dumps(compact, indent=2, ensure_ascii=False))
    return chat(prompt, temperature=0.4)