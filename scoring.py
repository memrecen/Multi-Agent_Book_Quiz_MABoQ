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
    for h in history:
        s = h["evaluation"]["score"]
        by_level[h["question"]["level"]].append(s)
        if h["question"].get("is_detail"):
            detail_scores.append(s)

    levels = {}
    for lv in LEVELS:
        if by_level[lv]:
            avg = sum(by_level[lv]) / len(by_level[lv])
            levels[lv] = {"average": round(avg, 2), "label": label(avg),
                          "n_questions": len(by_level[lv])}

    all_scores = [h["evaluation"]["score"] for h in history]
    overall = sum(all_scores) / len(all_scores) if all_scores else 0
    detail_avg = sum(detail_scores) / len(detail_scores) if detail_scores else None

    if detail_avg is None:
        read_signal = "unknown"
    elif detail_avg >= 1.5:
        read_signal = "strong signs the child read the book"
    elif detail_avg >= 0.75:
        read_signal = "mixed signs"
    else:
        read_signal = "weak signs; specific details were not recalled"

    return {"levels": levels, "overall_average": round(overall, 2),
            "overall_label": label(overall), "read_signal": read_signal}