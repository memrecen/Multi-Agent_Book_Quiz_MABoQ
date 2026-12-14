import json
import unicodedata

from pydantic import ValidationError

import config
from llm import chat_json, render
from schemas import PlannerOutput, Question, QuestionReview

# Kitap başına hedef soru dağılımı
QUOTA = {"recall": 3, "comprehension": 2, "inference": 2, "theme_emotion": 1}
DEFAULTS = {"reference_answer": "", "evidence": "", "is_detail": False}


def _norm(s: str) -> str:
    """Ligatür, tırnak, tire, boşluk, büyük/küçük harf farklarını yok et."""
    s = unicodedata.normalize("NFKC", s)   # ﬁ -> fi, ﬂ -> fl
    s = (s.replace("’", "'").replace("‘", "'")
          .replace("“", '"').replace("”", '"')
          .replace("—", "-").replace("–", "-"))
    return " ".join(s.split()).lower()


def _generate_candidates(profile: dict) -> list[dict]:
    summary = json.dumps(profile["global"], ensure_ascii=False)
    candidates = []
    for chunk in profile["chapters"]:
        data = chat_json(render("planner", n=config.CANDIDATES_PER_CHUNK,
                                profile=summary, chapter_text=chunk["text"]),
                         temperature=0.4, schema=PlannerOutput)
        norm_chunk = _norm(chunk["text"])
        count = 0
        for q in data.get("questions", []):
            for key, default in DEFAULTS.items():
                if q.get(key) is None:
                    q[key] = default
            q["chapter"] = chunk["id"]
            ev = _norm(str(q["evidence"]))
            q["evidence_verified"] = bool(ev) and ev in norm_chunk
            try:
                cand = Question(id=0, **{k: v for k, v in q.items() if k != "id"}).model_dump()
            except ValidationError:
                continue   # level/text bozuksa at
            candidates.append(cand)
            count += 1
        print(f"Chunk {chunk['id']}: {count} candidate questions")
    return candidates


def _review(cand: dict, chunk_text: str) -> tuple[bool, str]:
    prompt = render("question_review", chapter_text=chunk_text, question=cand["text"],
                    reference_answer=cand["reference_answer"], evidence=cand["evidence"])
    try:
        r = chat_json(prompt, temperature=0.0, schema=QuestionReview)
        return bool(r.get("ok", False)), str(r.get("problem", ""))
    except ValueError:
        return False, "review failed"


def _pick(pool: list[dict], need: int, chosen: list[dict], prefer_detail: bool) -> list[dict]:
    """Bölümlere yayarak seç; az soru seçilmiş bölüme öncelik ver."""
    pool, picked = list(pool), []
    while pool and len(picked) < need:
        def used(c):
            return sum(1 for x in chosen + picked if x["chapter"] == c["chapter"])
        pool.sort(key=lambda c: (used(c), not (prefer_detail and c["is_detail"])))
        picked.append(pool.pop(0))
    return picked


def plan_questions(profile: dict) -> list[dict]:
    chunk_text = {c["id"]: c["text"] for c in profile["chapters"]}
    candidates = _generate_candidates(profile)

    # Denetçi sadece kanıtı doğrulanan adayları inceler (zaman kazanır)
    for c in candidates:
        if c["evidence_verified"]:
            c["review_ok"], c["review_note"] = _review(c, chunk_text[c["chapter"]])
        else:
            c["review_ok"], c["review_note"] = False, "evidence not found in passage"

    n_all = len(candidates)
    n_verified = sum(c["evidence_verified"] for c in candidates)
    n_ok = sum(c["evidence_verified"] and c["review_ok"] for c in candidates)
    print(f"\nCandidates: {n_all} | evidence verified: {n_verified} | "
          f"also approved by reviewer: {n_ok}")

    tiers = [
        [c for c in candidates if c["evidence_verified"] and c["review_ok"]],
        [c for c in candidates if c["evidence_verified"] and not c["review_ok"]],
    ]
    chosen = []
    for level, need in QUOTA.items():
        for tier in tiers:
            if need <= 0:
                break
            pool = [c for c in tier if c["level"] == level]
            got = _pick(pool, need, chosen, prefer_detail=(level == "recall"))
            chosen += got
            need -= len(got)
        if need > 0:
            print(f"WARNING: could not find {need} more '{level}' question(s).")

    chosen.sort(key=lambda c: c["chapter"])   # kitap sırasına göre sor
    for i, c in enumerate(chosen, 1):
        c["id"] = i
    return chosen