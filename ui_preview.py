"""Gerçek LLM çalıştırmadan tüm ekran ve puan senaryolarını önizleme verileri.

Önizleme modu bellek içi örnek veriler döndürür; diske yazmaz ve aktif gerçek oturuma dokunmaz.
"""

from __future__ import annotations

import json
from pathlib import Path

from scoring import summarize
from session_store import build_session_record
from ui_theme import resolve_book_title

PREVIEW_SCENARIOS: dict[str, str] = {
    "home": "Upload & Ready Books (Home)",
    "quiz_mid": "Quiz Screen (Mid-session)",
    "report_high": "Report — High Scores (15/16)",
    "report_mixed": "Report — Mixed Scores (e.g. 3/4)",
    "report_low": "Report — Low Scores (Gentle)",
    "report_partial_failed": "Report — Partial eval_failed",
    "report_not_scored": "Report — All Not Scored",
}


def _make_item(
    qid: int,
    level: str,
    text: str,
    answer: str,
    score: int,
    *,
    is_detail: bool = False,
    eval_failed: bool = False,
    reasoning: str = "Sample evaluation note.",
) -> dict:
    ev = {
        "score": score,
        "reasoning": reasoning,
        "missing": "",
        "child_said_dont_know": False,
    }
    if eval_failed:
        ev["eval_failed"] = True
    return {
        "question": {
            "id": qid,
            "level": level,
            "text": text,
            "is_detail": is_detail,
        },
        "answer": answer,
        "evaluation": ev,
    }


def build_preview_payload(scenario_key: str) -> dict:
    """Seçilen önizleme senaryosu için ekran türü ve sahte verileri üret (0 LLM çağrısı)."""
    if scenario_key == "home":
        return {"mode": "home", "book_title": "The Velveteen Rabbit"}

    if scenario_key == "quiz_mid":
        questions = [
            {"id": i, "level": "recall", "text": f"Sample question {i}"}
            for i in range(1, 10)
        ]
        chat = [
            ("assistant", "Hi there! Let's talk about The Velveteen Rabbit. What two colors were the Rabbit's coat?"),
            ("user", "He was brown and white with pink ears!"),
            ("assistant", "Nice memory! Now tell me, why did the Velveteen Rabbit feel shy in the nursery at first?"),
            ("user", "Because the other toys were shiny and boasted about being mechanical."),
            ("assistant", "That makes a lot of sense! What did the Skin Horse tell the Rabbit about becoming Real?"),
        ]
        return {
            "mode": "quiz",
            "book_title": "The Velveteen Rabbit",
            "state": {
                "questions": questions,
                "idx": 2,
                "done": False,
                "history": [],
                "report": "",
            },
            "chat": chat,
        }

    if scenario_key == "report_high":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 2, is_detail=True),
            _make_item(2, "recall", "Who gave the Boy the Rabbit?", "It was in his Christmas stocking.", 2, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana look for the Rabbit with a candle?", "The Boy couldn't sleep without him.", 2),
            _make_item(4, "comprehension", "Why did the other toys look down on the Rabbit?", "They were modern and mechanical.", 2),
            _make_item(5, "inference", "Why didn't the Rabbit mind getting shabby?", "Because the Boy loved him so much.", 2),
            _make_item(6, "inference", "Why did the Rabbit wish he hadn't asked if the Skin Horse was Real?", "He didn't want to hurt his feelings.", 1),
            _make_item(7, "theme_emotion", "How did the Rabbit feel when he was loved?", "Warm, happy, and safe.", 2),
            _make_item(8, "theme_emotion", "What does the story say makes a toy Real?", "Being truly loved for a long time.", 2),
        ]
        report = (
            "**Teacher & Parent Preview Report (High)**\n\n"
            "The child showed strong recall of specific story details, clear understanding of character "
            "motivations, and thoughtful reflection on the central theme of love and becoming Real."
        )
    elif scenario_key == "report_mixed":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 2, is_detail=True),
            _make_item(2, "recall", "Where did the Boy make a nest?", "In the bed covers.", 1, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana look for the Rabbit?", "The Boy wanted him at bedtime.", 2),
            _make_item(4, "comprehension", "Why did the toys boast?", "They had springs.", 2),
            _make_item(5, "inference", "Why didn't the Rabbit notice his fur wearing off?", "He was happy playing.", 1),
            _make_item(6, "inference", "Why was the Skin Horse wise?", "He lived in the nursery a long time.", 1),
            _make_item(7, "theme_emotion", "How did the Rabbit feel at the end?", "Happy to be real.", 1),
            _make_item(8, "theme_emotion", "What is the main message?", "I'm not sure.", 0),
        ]
        report = (
            "**Teacher & Parent Preview Report (Mixed)**\n\n"
            "The child recalled key details well (3/4) and understood character actions clearly (4/4). "
            "Inferential questions (2/4) and theme discussion (1/4) are great areas to chat about together."
        )
    elif scenario_key == "report_low":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Maybe blue?", 0, is_detail=True),
            _make_item(2, "recall", "Who was the oldest toy?", "A horse.", 1, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana look for the Rabbit?", "I don't know.", 0),
            _make_item(4, "comprehension", "Why did the Rabbit hide?", "He was scared.", 1),
            _make_item(5, "inference", "Why didn't the Rabbit mind being shabby?", "I forget.", 0),
            _make_item(6, "inference", "Why did the Skin Horse smile?", "He was nice.", 0),
            _make_item(7, "theme_emotion", "How did the Rabbit feel?", "Sad.", 1),
            _make_item(8, "theme_emotion", "What does being Real mean?", "I'm not sure.", 0),
        ]
        report = (
            "**Teacher & Parent Preview Report (Low — Gentle UI)**\n\n"
            "The child recalled a few general elements but struggled with specific details and deeper themes. "
            "Re-reading a favorite chapter together and pausing to talk about characters can help."
        )
    elif scenario_key == "report_partial_failed":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 2, is_detail=True),
            _make_item(2, "recall", "Where did the Boy sleep?", "In the nursery.", 1, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana bring a candle?", "To find the Rabbit.", 2),
            _make_item(4, "comprehension", "Why were the mechanical toys proud?", "Because they moved.", 0, eval_failed=True, reasoning="Fallback: connection lost."),
            _make_item(5, "inference", "Why didn't the Rabbit mind being shabby?", "He was loved.", 2),
            _make_item(6, "theme_emotion", "How did the Rabbit feel?", "Happy.", 0, eval_failed=True, reasoning="Fallback: invalid output."),
        ]
        report = (
            "**Teacher & Parent Preview Report (Partial eval_failed)**\n\n"
            "Two answers could not be automatically scored and were excluded from the ring totals. "
            "Feelings and message had no scored answers, so its ring displays 'Not scored'."
        )
    else:  # report_not_scored
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 0, eval_failed=True),
            _make_item(2, "comprehension", "Why did Nana bring a candle?", "To find the Rabbit.", 0, eval_failed=True),
            _make_item(3, "inference", "Why did the Skin Horse smile?", "He was kind.", 0, eval_failed=True),
            _make_item(4, "theme_emotion", "What is the message?", "Love makes you real.", 0, eval_failed=True),
        ]
        report = (
            "Reading Session Summary (Offline Fallback)\n\n"
            "Note: No answers could be automatically scored, so every ring shows 'Not scored'."
        )

    summary = summarize(history)
    state = {"history": history, "report": report, "done": True}
    record = build_session_record(
        "velveteen_rabbit",
        state,
        summary,
        session_id="preview01",
        saved_at="2026-12-28T12:00:00Z",
    )
    return {
        "mode": "report",
        "book_slug": "velveteen_rabbit",
        "book_title": "The Velveteen Rabbit",
        "state": state,
        "summary": summary,
        "record": record,
    }


def list_saved_session_files(
    sessions_dir: str | Path = Path("data/sessions"),
    profiles_dir: str | Path = Path("data/profiles"),
) -> list[dict[str, str]]:
    """Önizleme modunda isteğe bağlı olarak yerel kayıtlı oturumları listele (slug yerine başlık)."""
    s_dir = Path(sessions_dir)
    if not s_dir.is_dir():
        return []
    out: list[dict[str, str]] = []
    for path in sorted(s_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or "history" not in data:
            continue
        slug = str(data.get("book_slug") or "")
        title = resolve_book_title(slug, profiles_dir=profiles_dir)
        saved_at = str(data.get("saved_at") or "").replace("T", " ").replace("Z", " UTC")
        label = f"Saved: {title} ({saved_at})" if saved_at else f"Saved: {title}"
        out.append({"path": str(path), "title": title, "label": label})
    return out


def load_saved_session_preview(
    session_path: str | Path,
    profiles_dir: str | Path = Path("data/profiles"),
) -> dict:
    """Kayıtlı oturum JSON dosyasından salt-okunur önizleme verisi oluştur."""
    data = json.loads(Path(session_path).read_text(encoding="utf-8"))
    history = list(data.get("history") or [])
    report = str(data.get("report") or "")
    slug = str(data.get("book_slug") or "")
    title = resolve_book_title(slug, profiles_dir=profiles_dir)
    summary = data.get("summary") or summarize(history)
    state = {"history": history, "report": report, "done": True}
    return {
        "mode": "report",
        "book_slug": slug,
        "book_title": title,
        "state": state,
        "summary": summary,
        "record": data,
    }
