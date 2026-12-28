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


def _ring_entry(scores: list[int]) -> dict:
    """Tek bir kategori veya genel toplam için daire grafik puan verisini üret."""
    n_q = len(scores)
    if n_q == 0:
        return {
            "points": None,
            "max_points": 0,
            "n_questions": 0,
            "score_text": "Not scored",
            "band": "unscored",
            "ratio": 0.0,
            "low_confidence": False,
        }
    points = sum(scores)
    max_points = 2 * n_q
    avg = points / n_q
    return {
        "points": points,
        "max_points": max_points,
        "n_questions": n_q,
        "score_text": f"{points}/{max_points}",
        "band": label(avg).lower(),
        "ratio": points / max_points if max_points > 0 else 0.0,
        "low_confidence": n_q < 2,
    }


def compute_score_rings(history: list[dict]) -> dict:
    """Rapor ekranındaki daire grafikler için koddan kesin puan/azami puan hesapla.

    - eval_failed=True kayıtları ne paya ne paydaya dahil edilmez.
    - Her puanlanan soru 0..2 puan (en fazla 2 puan) taşır.
    - Puanlanan soru yoksa score_text='Not scored' ve band='unscored' döner.
    """
    by_level: dict[str, list[int]] = {lv: [] for lv in LEVELS}
    all_scores: list[int] = []
    failed_count = 0

    for item in history or []:
        ev = item.get("evaluation") or {}
        if ev.get("eval_failed"):
            failed_count += 1
            continue
        raw_score = ev.get("score")
        if raw_score is None:
            continue
        score = max(0, min(2, int(raw_score)))
        all_scores.append(score)
        lv = (item.get("question") or {}).get("level")
        if lv in by_level:
            by_level[lv].append(score)

    return {
        "overall": _ring_entry(all_scores),
        "levels": {lv: _ring_entry(by_level[lv]) for lv in LEVELS},
        "scored_questions": len(all_scores),
        "failed_count": failed_count,
    }
