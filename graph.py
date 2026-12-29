from typing import TypedDict

from langgraph.graph import StateGraph, END

import config
from agents.evaluator import evaluate
from agents.interviewer import ask_question, ask_followup
from agents.reporter import generate_report


class State(TypedDict):
    questions: list[dict]
    idx: int
    followups_used: int
    current_answers: list[str]   # soru + takip cevapları
    child_answer: str            # bu turda gelen yeni cevap
    last_eval: dict
    history: list[dict]
    bot_message: str
    done: bool
    report: str


def _combine(answers: list[str]) -> str:
    """İlk cevabı ve ipucundan sonraki cevapları net etiketlerle birleştir."""
    if len(answers) == 1:
        return answers[0]
    return (f"First answer: {answers[0]}\n"
            f"After a hint, the child added: {' / '.join(answers[1:])}")


def _record(state: State) -> list[dict]:
    q = state["questions"][state["idx"]]
    entry = {"question": q, "answer": _combine(state["current_answers"]),
             "evaluation": state["last_eval"]}
    return state["history"] + [entry]


def evaluate_node(state: State) -> dict:
    prev_answers = state["current_answers"]
    answers = prev_answers + [state["child_answer"]]
    q = state["questions"][state["idx"]]
    ev = evaluate(q, _combine(answers))
    # Takip cevabı puanı yükseltebilir ama düşüremez
    if prev_answers and state["last_eval"] and state["last_eval"]["score"] > ev["score"]:
        ev = state["last_eval"]
    return {"current_answers": answers, "last_eval": ev}


FINISH_THANK_YOU_MSG = (
    "Thank you for chatting about the book! "
    "You did a wonderful job sharing your thoughts."
)


def route(state: State) -> str:
    ev = state["last_eval"]
    # Yalnızca kısmi doğru cevapta (score == 1) takip sorusu aç; yanlış/uydurma (0) cevapta sıradaki soruya geç
    if (ev["score"] == 1 and not ev["child_said_dont_know"]
            and not ev.get("eval_failed", False)
            and state["followups_used"] < config.MAX_FOLLOWUPS):
        return "followup"
    if state["idx"] + 1 < len(state["questions"]):
        return "next"
    return "finish"


def followup_node(state: State) -> dict:
    q = state["questions"][state["idx"]]
    msg = ask_followup(q, _combine(state["current_answers"]))
    return {"followups_used": state["followups_used"] + 1, "bot_message": msg}


def next_node(state: State) -> dict:
    history = _record(state)
    new_idx = state["idx"] + 1
    msg = ask_question(state["questions"][new_idx],
                       prev_score=state["last_eval"]["score"])
    return {"history": history, "idx": new_idx, "followups_used": 0,
            "current_answers": [], "bot_message": msg}


def finish_node(state: State) -> dict:
    history = _record(state)
    report = generate_report(history)
    return {"history": history, "report": report, "done": True,
            "bot_message": FINISH_THANK_YOU_MSG}


def build_graph():
    g = StateGraph(State)
    g.add_node("evaluate", evaluate_node)
    g.add_node("followup", followup_node)
    g.add_node("next", next_node)
    g.add_node("finish", finish_node)
    g.set_entry_point("evaluate")
    g.add_conditional_edges("evaluate", route,
                            {"followup": "followup", "next": "next", "finish": "finish"})
    for n in ("followup", "next", "finish"):
        g.add_edge(n, END)
    return g.compile()