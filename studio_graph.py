"""LangGraph Studio (`langgraph dev`) için ince graf sarmalayıcısı.

`graph.py` içindeki çekirdek düğümleri (`evaluate_node`, `route`, `followup_node`,
`next_node`, `finish_node`) ve `app.py` sözleşmesini değiştirmeden yeniden kullanır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import END, StateGraph

from agents.interviewer import ask_question
from graph import evaluate_node, finish_node, followup_node, next_node, route

QUESTIONS_DIR = Path("data/questions")


class StudioState(TypedDict, total=False):
    book_slug: str
    questions: list[dict]
    idx: int
    followups_used: int
    current_answers: list[str]
    child_answer: str
    last_eval: dict
    history: list[dict]
    bot_message: str
    done: bool
    report: str


def load_questions_for_slug(
    book_slug: str | None, questions_dir: Path | None = None
) -> tuple[str, list[dict]]:
    """Verilen slug veya varsayılan ilk kitap için soru listesini yükle."""
    base_dir = questions_dir if questions_dir is not None else QUESTIONS_DIR
    available = sorted(p.stem for p in base_dir.glob("*.json"))
    if not available:
        raise FileNotFoundError(
            f"No question files found in '{base_dir}'. Run prepare_book.py first."
        )

    slug = (book_slug or "").strip() or available[0]
    path = base_dir / f"{slug}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Question file not found for book_slug='{slug}': {path}. "
            f"Available slugs: {', '.join(available)}"
        )

    questions = json.loads(path.read_text(encoding="utf-8"))
    if not questions:
        raise ValueError(f"Question file '{path}' is empty.")
    return slug, questions


def prepare_turn_node(state: StudioState) -> dict:
    """Studio oturumu için eksik state alanlarını doldur ve ilk turda ilk soruyu sor."""
    if state.get("done"):
        return {"child_answer": ""}

    updates: dict = {}
    questions = state.get("questions")
    if not questions:
        slug, questions = load_questions_for_slug(state.get("book_slug"))
        updates["book_slug"] = slug
        updates["questions"] = questions

    idx = state.get("idx", 0)
    if "idx" not in state:
        updates["idx"] = idx
    if "followups_used" not in state:
        updates["followups_used"] = 0
    if "current_answers" not in state:
        updates["current_answers"] = []
    if "last_eval" not in state:
        updates["last_eval"] = {}
    if "history" not in state:
        updates["history"] = []
    if "done" not in state:
        updates["done"] = False
    if "report" not in state:
        updates["report"] = ""
    if "child_answer" not in state:
        updates["child_answer"] = ""

    answer = (state.get("child_answer") or "").strip()
    if not answer and not state.get("bot_message"):
        updates["bot_message"] = ask_question(questions[idx])

    return updates


def route_after_prepare(state: StudioState) -> str:
    """Cevap yoksa (ilk tur) veya oturum bittiyse END'e, cevap varsa evaluate'e yönlendir."""
    if state.get("done"):
        return END
    if not (state.get("child_answer") or "").strip():
        return END
    return "evaluate"


def _followup_studio(state: StudioState) -> dict:
    out = followup_node(state)  # type: ignore[arg-type]
    out["child_answer"] = ""
    return out


def _next_studio(state: StudioState) -> dict:
    out = next_node(state)  # type: ignore[arg-type]
    out["child_answer"] = ""
    return out


def _finish_studio(state: StudioState) -> dict:
    out = finish_node(state)  # type: ignore[arg-type]
    out["child_answer"] = ""
    return out


def build_studio_graph():
    """LangGraph Studio (`langgraph dev`) için checkpointer'sız derlenmiş graf."""
    g = StateGraph(StudioState)
    g.add_node("prepare_turn", prepare_turn_node)
    g.add_node("evaluate", evaluate_node)
    g.add_node("followup", _followup_studio)
    g.add_node("next", _next_studio)
    g.add_node("finish", _finish_studio)

    g.set_entry_point("prepare_turn")
    g.add_conditional_edges(
        "prepare_turn",
        route_after_prepare,
        {"evaluate": "evaluate", END: END},
    )
    g.add_conditional_edges(
        "evaluate",
        route,
        {"followup": "followup", "next": "next", "finish": "finish"},
    )
    for node_name in ("followup", "next", "finish"):
        g.add_edge(node_name, END)
    return g.compile()


graph = build_studio_graph()
