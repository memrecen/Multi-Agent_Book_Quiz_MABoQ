from collections import defaultdict

LEVELS = ["recall", "comprehension", "inference", "theme_emotion"]


def label(avg: float) -> str:
    if avg >= 1.5:
        return "High"
    if avg >= 0.75:
        return "Medium"
    return "Low"


def summarize(history: list[dict]) -> dict:
    """history item: {question: {...}, answer: str, evaluation: {...}}"""
    by_level = defaultdict(list)
    detail_scores = []
    all_scores = []
    failed_count = 0

    for h in history:
        ev = h.get("evaluation", {})
        if ev.get("eval_failed"):
            failed_count += 1
            continue
        s = ev["score"]
        all_scores.append(s)
        by_level[h["question"]["level"]].append(s)
        if h["question"].get("is_detail"):
            detail_scores.append(s)

    levels = {}
    for lv in LEVELS:
        if by_level[lv]:
            avg = sum(by_level[lv]) / len(by_level[lv])
            n_q = len(by_level[lv])
            levels[lv] = {
                "average": round(avg, 2),
                "label": label(avg),
                "n_questions": n_q,
                "low_confidence": n_q < 2,
            }

    scored_questions = len(all_scores)
    if scored_questions == 0:
        overall_average = None
        overall_label = "N/A"
        read_signal = "unknown"
    else:
        overall = sum(all_scores) / scored_questions
        overall_average = round(overall, 2)
        overall_label = label(overall)
        detail_avg = sum(detail_scores) / len(detail_scores) if detail_scores else None
        if detail_avg is None:
            read_signal = "unknown"
        elif detail_avg >= 1.5:
            read_signal = "strong signs the child read the book"
        elif detail_avg >= 0.75:
            read_signal = "mixed signs"
        else:
            read_signal = "weak signs; specific details were not recalled"

    return {
        "levels": levels,
        "overall_average": overall_average,
        "overall_label": overall_label,
        "read_signal": read_signal,
        "scored_questions": scored_questions,
        "failed_count": failed_count,
    }