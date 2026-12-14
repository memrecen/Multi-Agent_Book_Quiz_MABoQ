import statistics

import config
from llm import chat_json, render
from schemas import Evaluation


def evaluate(question: dict, child_answer: str) -> dict:
    if not child_answer.strip():
        return Evaluation(score=0, reasoning="Empty answer.", missing="Everything.",
                          child_said_dont_know=True).model_dump()

    prompt = render("evaluator", question=question["text"],
                    reference_answer=question["reference_answer"],
                    evidence=question["evidence"], child_answer=child_answer)

    results = []
    for _ in range(config.EVAL_VOTES):
        raw = chat_json(prompt, temperature=0.0 if config.EVAL_VOTES == 1 else 0.3,
                        schema=Evaluation)
        results.append(raw)

    if len(results) == 1:
        return results[0]
    median = int(statistics.median(r["score"] for r in results))
    chosen = next(r for r in results if r["score"] == median)
    return chosen