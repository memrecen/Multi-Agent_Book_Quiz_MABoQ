import re
import statistics

import config
from llm import LLMConnectionError, LLMParseError, chat_json, render
from schemas import ChecklistEvaluation, Evaluation

VALID_MODES = ("rubric", "checklist")

# Yalnızca tek başına / ek tahmin içermeden söylenen saf "bilmiyorum" kalıpları
_PURE_DONT_KNOW_PHRASES = frozenset({
    "i dont know",
    "dont know",
    "i do not know",
    "do not know",
    "idk",
    "dunno",
    "no idea",
    "i have no idea",
    "have no idea",
    "no clue",
    "i have no clue",
    "not sure",
    "im not sure",
    "i am not sure",
    "i dont remember",
    "dont remember",
    "i do not remember",
    "i forgot",
    "forgot",
    "pass",
    "bilmiyorum",
    "hatırlamıyorum",
    "hatirlamiyorum",
    "fikrim yok",
})


def _is_pure_dont_know(answer: str) -> bool:
    """Cevap yalnızca saf bir 'bilmiyorum' ifadesiyse True döndür (ek tahmin varsa False)."""
    cleaned = re.sub(r"['’`]", "", answer.strip().lower())
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)
    norm = " ".join(cleaned.split())
    return bool(norm) and norm in _PURE_DONT_KNOW_PHRASES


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

    if _is_pure_dont_know(child_answer):
        return Evaluation(
            score=0,
            reasoning="Child indicated they did not know.",
            missing="Answer to the question.",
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
    last_err: Exception | None = None
    for _ in range(config.EVAL_VOTES):
        try:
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
        except (LLMConnectionError, LLMParseError) as e:
            last_err = e

    if not results:
        # LLM bağlantı veya JSON/şema hatasında oturumu çökertmeden güvenli yedek döndür
        err_name = type(last_err).__name__ if last_err is not None else "UnknownError"
        return {
            "score": 0,
            "reasoning": f"Evaluation unavailable ({err_name}).",
            "missing": "",
            "child_said_dont_know": False,
            "eval_failed": True,
        }

    if len(results) == 1:
        return results[0]
    median = int(statistics.median(r["score"] for r in results))
    chosen = next(r for r in results if r["score"] == median)
    return chosen