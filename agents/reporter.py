import json

import config
from llm import LLMConnectionError, chat, render
from scoring import summarize


def _clean(answer: str) -> str:
    """İç etiketleri kaldır, çocuğun sözlerini olduğu gibi bırak."""
    return (answer.replace("First answer: ", "")
                  .replace("\nAfter a hint, the child added: ", " / "))


def _fallback_report(summary: dict, history: list[dict]) -> str:
    """Lokal LLM ulaşılamadığında kodla hesaplanan özetten okunaklı yedek rapor üret."""
    if summary.get("overall_average") is None:
        overall_line = f"Overall: {summary['overall_label']} (no answers could be scored)"
    else:
        overall_line = (
            f"Overall: {summary['overall_label']} "
            f"(average {summary['overall_average']}/2.00)"
        )

    lines = [
        "Reading Session Summary (Offline Fallback)",
        "",
        "Note: The local language model could not be reached, so this report shows "
        "the code-computed summary directly.",
        "",
        overall_line,
        f"Reading signal: {summary['read_signal']}",
        "",
        "Breakdown by skill:",
    ]
    levels = summary.get("levels", {})
    if levels:
        for lv, info in levels.items():
            lines.append(
                f"- {lv}: {info['label']} (average {info['average']}/2.00, "
                f"n={info['n_questions']})"
            )
    else:
        lines.append("- No scored categories available.")

    failed_count = summary.get(
        "failed_count",
        sum(1 for h in history if h.get("evaluation", {}).get("eval_failed")),
    )
    if failed_count:
        lines.append("")
        lines.append(
            f"Warning: {failed_count} of {len(history)} answer(s) could not be "
            "automatically scored due to a model error."
        )
    return "\n".join(lines)


def generate_report(history: list[dict]) -> str:
    summary = summarize(history)
    compact = [{"level": h["question"]["level"], "question": h["question"]["text"],
                "child_answer": _clean(h["answer"]), "score": h["evaluation"]["score"],
                "note": h["evaluation"]["reasoning"]} for h in history]
    prompt = render("reporter", language=config.OUTPUT_LANGUAGE,
                    summary=json.dumps(summary, indent=2),
                    transcript=json.dumps(compact, indent=2, ensure_ascii=False))
    try:
        return chat(prompt, temperature=0.4)
    except LLMConnectionError:
        return _fallback_report(summary, history)