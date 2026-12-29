import json

import config
from llm import LLMConnectionError, chat, render
from scoring import summarize


def _clean(answer: str) -> str:
    """İç etiketleri kaldır, çocuğun sözlerini olduğu gibi bırak."""
    return (answer.replace("First answer: ", "")
                  .replace("\nAfter a hint, the child added: ", " / "))


def _fallback_report(
    summary: dict,
    history: list[dict],
    *,
    reason: str = "connection",
) -> str:
    """LLM çağrılamadığında veya puanlanan cevap olmadığında kodla özet rapor üret."""
    if summary.get("overall_average") is None:
        overall_line = f"Overall: {summary['overall_label']} (no answers could be scored)"
    else:
        overall_line = (
            f"Overall: {summary['overall_label']} "
            f"(average {summary['overall_average']}/2.00)"
        )

    if reason == "no_scored":
        note_line = (
            "Note: No answers could be automatically scored, so this report shows "
            "the code-computed summary directly without calling the language model."
        )
    else:
        note_line = (
            "Note: The language model could not be reached, so this report shows "
            "the code-computed summary directly."
        )

    lines = [
        "Reading Session Summary (Offline Fallback)",
        "",
        note_line,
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
    scored_history = [
        h for h in history
        if not h.get("evaluation", {}).get("eval_failed")
    ]
    if not scored_history:
        return _fallback_report(summary, history, reason="no_scored")

    compact = []
    for h in scored_history:
        q = h["question"]
        item = {
            "level": q["level"],
            "question": q["text"],
            "child_answer": _clean(h["answer"]),
            "score": h["evaluation"]["score"],
            "note": h["evaluation"]["reasoning"],
        }
        if q.get("chapter") is not None:
            item["chapter"] = q["chapter"]
        compact.append(item)
    prompt = render("reporter", language=config.OUTPUT_LANGUAGE,
                    summary=json.dumps(summary, indent=2),
                    transcript=json.dumps(compact, indent=2, ensure_ascii=False))
    try:
        return chat(prompt, temperature=0.4)
    except LLMConnectionError:
        return _fallback_report(summary, history, reason="connection")