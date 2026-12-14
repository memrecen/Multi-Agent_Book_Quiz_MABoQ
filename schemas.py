from typing import Literal
from pydantic import BaseModel

Level = Literal["recall", "comprehension", "inference", "theme_emotion"]

class Question(BaseModel):
    id: int
    level: Level
    text: str
    reference_answer: str
    evidence: str
    chapter: int = 1
    is_detail: bool = False          # kitabı okumadan tahmin edilemeyecek detay sorusu mu
    evidence_verified: bool = False  # evidence bölümde birebir geçiyor mu
    review_ok: bool = True           # denetçi onayladı mı
    review_note: str = ""            # denetçinin itirazı (varsa)

class Evaluation(BaseModel):
    score: Literal[0, 1, 2]
    reasoning: str
    missing: str
    child_said_dont_know: bool