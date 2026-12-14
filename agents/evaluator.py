import statistics

import config
from llm import chat_json, render
from schemas import ChecklistEvaluation, Evaluation

VALID_MODES = ("rubric", "checklist")


def score_checklist(data: dict) -> int:
    """ChecklistEvaluation çıktısından deterministik 0/1/2 puanı hesapla."""
    if data.get("child_said_dont_know") or data.get("contradicts_evidence"):
        return 0

    items = data.get("items") or []
    if not items:
        return 0

    statuses = [str(it.get("status", "missed")).strip().lower() for it in items]
    if all(s == "full" for s in statuses):
        return 2
    if any(s in ("full", "partial") for s in statuses):
        return 1
    return 0


def _build_evidence_text(question: dict, use_paragraph: bool) -> str:
    """use_paragraph açık ve evidence_paragraph doluysa paragraf bağlamını döndür."""
    if use_paragraph:
        para = str(question.get("evidence_paragraph", "")).strip()
        if para:
            return para
    return str(question.get("evidence", "")).strip()


def evaluate(
    question: dict,
    child_answer: str,
    *,
    mode: str | None = None,
    use_paragraph: bool | None = None,
) -> dict:
    active_mode = (config.EVAL_MODE if mode is None else mode).strip().lower()
    if active_mode not in VALID_MODES:
        raise ValueError(f"Unsupported evaluator mode: {active_mode!r}")

    active_para = config.EVAL_USE_PARAGRAPH if use_paragraph is None else bool(use_paragraph)

    if not child_answer.strip():
        return Evaluation(
            score=0,
            reasoning="Empty answer.",
            missing="Everything.",
            child_said_dont_know=True,
        ).model_dump()

    evidence_text = _build_evidence_text(question, active_para)
    prompt_name = "evaluator" if active_mode == "rubric" else "evaluator_checklist"
    prompt = render(
        prompt_name,
        question=question["text"],
        reference_answer=question["reference_answer"],
        evidence=evidence_text,
        child_answer=child_answer,
    )

    temp = 0.0 if config.EVAL_VOTES == 1 else 0.3
    results = []
    for _ in range(config.EVAL_VOTES):
        if active_mode == "rubric":
            raw = chat_json(prompt, temperature=temp, schema=Evaluation)
            results.append(raw)
        else:
            raw = chat_json(prompt, temperature=temp, schema=ChecklistEvaluation)
            ev = Evaluation(
                score=score_checklist(raw),
                reasoning=raw["reasoning"],
                missing=raw["missing"],
                child_said_dont_know=raw["child_said_dont_know"],
            ).model_dump()
            results.append(ev)

    if len(results) == 1:
        return results[0]
    median = int(statistics.median(r["score"] for r in results))
    chosen = next(r for r in results if r["score"] == median)
    return chosen