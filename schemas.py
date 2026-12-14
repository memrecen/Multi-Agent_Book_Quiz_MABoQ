from typing import Literal
from pydantic import BaseModel

Level = Literal["recall", "comprehension", "inference", "theme_emotion"]

class Question(BaseModel):
    id: int
    level: Level
    text: str
    reference_answer: str
    evidence: str
    evidence_paragraph: str = ""     # kanıtın geçtiği paragraf/komşu pencere bağlamı (FAZ 3)
    chapter: int = 1
    is_detail: bool = False          # kitabı okumadan tahmin edilemeyecek detay sorusu mu
    evidence_verified: bool = False  # evidence bölümde birebir geçiyor mu
    review_ok: bool = True           # denetçi onayladı mı
    review_note: str = ""            # denetçinin itirazı (varsa)
    roundtrip_ok: bool = True        # gidiş-dönüş (soru+kanıt -> cevap) testi geçti mi
    roundtrip_answer: str = ""       # gidiş-dönüş testinde kanıttan üretilen kısa cevap

class Evaluation(BaseModel):
    score: Literal[0, 1, 2]
    reasoning: str
    missing: str
    child_said_dont_know: bool


class ChecklistItem(BaseModel):
    point: str
    status: Literal["full", "partial", "missed"]


class ChecklistEvaluation(BaseModel):
    items: list[ChecklistItem]
    contradicts_evidence: bool = False
    reasoning: str
    missing: str
    child_said_dont_know: bool


# --- Analyzer, Planner ve Reviewer LLM çıktı şemaları ---

class CharacterTrait(BaseModel):
    name: str
    trait: str


class ChapterAnalysis(BaseModel):
    summary: str
    characters: list[CharacterTrait]
    events: list[str]
    setting: str
    emotions: list[str]
    possible_lesson: str = ""
    key_quotes: list[str] = []


class MainCharacter(BaseModel):
    name: str
    role: str


class SectionSummary(BaseModel):
    summary: str
    characters: list[CharacterTrait]
    key_events: list[str]
    key_details: list[str]
    themes_or_lessons: list[str] = []


class GlobalAnalysis(BaseModel):
    overall_summary: str
    main_characters: list[MainCharacter]
    main_idea: str
    central_message: str
    key_details: list[str]


class QuestionDraft(BaseModel):
    level: Level
    text: str
    reference_answer: str
    evidence: str
    is_detail: bool = False


class PlannerOutput(BaseModel):
    questions: list[QuestionDraft]


class QuestionReview(BaseModel):
    ok: bool
    problem: str = ""


class RoundTripAnswer(BaseModel):
    answerable: bool
    answer: str = ""


class RoundTripMatch(BaseModel):
    matches: bool
    reason: str = ""
