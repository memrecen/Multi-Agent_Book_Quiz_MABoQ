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
    "home": "Welcome & Sidebar (Home)",
    "quiz_mid": "Quiz Screen (Owl Chat & Thinking)",
    "report_high": "Report — High Scores (94% / 15/16)",
    "report_mixed": "Report — Mixed Scores (63% / 10/16)",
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
    chapter: int = 1,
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
            "chapter": chapter,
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
            (
                "assistant",
                "Hi there! Let's talk about The Velveteen Rabbit.\n"
                "What two colors were the Rabbit's coat?",
            ),
            ("user", "He was brown and white with pink ears!"),
            (
                "assistant",
                "Nice memory!\n"
                "Why did the Velveteen Rabbit feel shy in the nursery at first?",
            ),
            ("user", "Because the other toys were shiny and boasted about being mechanical."),
            (
                "assistant",
                "That makes a lot of sense!\n"
                "What did the Skin Horse tell the Rabbit about becoming Real?",
            ),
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
            "show_thinking": True,
        }

    if scenario_key == "report_high":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 2, chapter=1, is_detail=True),
            _make_item(2, "recall", "Who gave the Boy the Rabbit?", "It was in his Christmas stocking.", 2, chapter=1, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana look for the Rabbit with a candle?", "The Boy couldn't sleep without him.", 2, chapter=2),
            _make_item(4, "comprehension", "Why did the other toys look down on the Rabbit?", "They were modern and mechanical.", 2, chapter=1),
            _make_item(5, "inference", "Why didn't the Rabbit mind getting shabby?", "Because the Boy loved him so much.", 2, chapter=3),
            _make_item(6, "inference", "Why did the Rabbit wish he hadn't asked if the Skin Horse was Real?", "He didn't want to hurt his feelings.", 1, chapter=2),
            _make_item(7, "theme_emotion", "How did the Rabbit feel when he was loved?", "Warm, happy, and safe.", 2, chapter=3),
            _make_item(8, "theme_emotion", "What does the story say makes a toy Real?", "Being truly loved for a long time.", 2, chapter=4),
        ]
        report = (
            "### Overall Impression\n"
            "The child engaged warmly with *The Velveteen Rabbit* and showed strong signs of having read the book carefully. "
            "Answers were specific, thoughtful, and connected directly to key moments across the chapters.\n\n"
            "### Strengths\n"
            "- **Remembering Details (High):** Recalled concrete details from Chapter 1 clearly, such as \"Brown and white\" and \"Christmas stocking.\"\n"
            "- **Understanding the Story (High):** Explained character motives well in Chapters 1 and 2, noting \"The Boy couldn't sleep without him.\"\n"
            "- **Reading Between the Lines (High):** Connected the Rabbit's feelings to the Boy's love in Chapter 3.\n"
            "- **Feelings & Main Idea (High):** Captured the central theme in Chapter 4 with \"Being truly loved for a long time.\"\n\n"
            "### Areas to Grow\n"
            "- In Chapter 2, gently explore why the Skin Horse spoke softly about his own past to deepen perspective-taking.\n\n"
            "### Reading Tips for Home\n"
            "- Ask \"How might another character see this moment?\" during favorite chapters.\n"
            "- Celebrate how clearly your child remembers small visual details from the story."
        )
    elif scenario_key == "report_mixed":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 2, chapter=1, is_detail=True),
            _make_item(2, "recall", "Where did the Boy make a nest?", "In the bed covers.", 1, chapter=2, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana look for the Rabbit?", "The Boy wanted him at bedtime.", 2, chapter=2),
            _make_item(4, "comprehension", "Why did the toys boast?", "They had springs.", 2, chapter=1),
            _make_item(5, "inference", "Why didn't the Rabbit notice his fur wearing off?", "He was happy playing.", 1, chapter=3),
            _make_item(6, "inference", "Why was the Skin Horse wise?", "He lived in the nursery a long time.", 1, chapter=2),
            _make_item(7, "theme_emotion", "How did the Rabbit feel at the end?", "Happy to be real.", 1, chapter=4),
            _make_item(8, "theme_emotion", "What is the main message?", "I'm not sure.", 0, chapter=4),
        ]
        report = (
            "### Overall Impression\n"
            "The child followed the main plot closely and showed strong signs of having read the story. "
            "Recall and story comprehension were clear, while deeper themes and hidden feelings needed a little extra support.\n\n"
            "### Strengths\n"
            "- **Remembering Details (High):** Remembered specific details from Chapters 1 and 2, saying \"Brown and white\" and \"In the bed covers.\"\n"
            "- **Understanding the Story (High):** Clearly explained cause and effect in Chapter 2 (\"The Boy wanted him at bedtime\").\n"
            "- **Reading Between the Lines (Medium):** Gave reasonable clues in Chapters 2 and 3, such as \"He lived in the nursery a long time.\"\n\n"
            "### Areas to Grow\n"
            "- **Feelings & Main Idea (Low):** In Chapter 4, the child felt unsure about the bigger message (\"I'm not sure\"), which is a great place to talk together.\n\n"
            "### Reading Tips for Home\n"
            "- After finishing a chapter, ask \"What lesson do you think the character learned?\"\n"
            "- Pause on emotional moments in Chapter 3 and Chapter 4 to name how the characters might feel."
        )
    elif scenario_key == "report_low":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Maybe blue?", 0, chapter=1, is_detail=True),
            _make_item(2, "recall", "Who was the oldest toy?", "A horse.", 1, chapter=1, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana look for the Rabbit?", "I don't know.", 0, chapter=2),
            _make_item(4, "comprehension", "Why did the Rabbit hide?", "He was scared.", 1, chapter=3),
            _make_item(5, "inference", "Why didn't the Rabbit mind being shabby?", "I forget.", 0, chapter=3),
            _make_item(6, "inference", "Why did the Skin Horse smile?", "He was nice.", 0, chapter=2),
            _make_item(7, "theme_emotion", "How did the Rabbit feel?", "Sad.", 1, chapter=4),
            _make_item(8, "theme_emotion", "What does being Real mean?", "I'm not sure.", 0, chapter=4),
        ]
        report = (
            "### Overall Impression\n"
            "The child remembered a few general elements from the story, though specific details were hard to recall, "
            "pointing to weak signs that the full book was recently read or remembered closely.\n\n"
            "### Strengths\n"
            "- Stayed willing to share ideas and named basic emotions like \"He was scared\" (Chapter 3) and \"Sad\" (Chapter 4).\n\n"
            "### Areas to Grow\n"
            "- **Remembering Details (Low):** In Chapter 1, specific details like the Rabbit's coat color were guessed (\"Maybe blue?\").\n"
            "- **Understanding the Story (Low):** Needed support recalling why Nana searched for the Rabbit in Chapter 2.\n"
            "- **Reading Between the Lines (Low):** Found it tricky to explain character motivations in Chapters 2 and 3.\n"
            "- **Feelings & Main Idea (Low):** Needed help putting the central message of Chapter 4 into words.\n\n"
            "### Reading Tips for Home\n"
            "- Re-read one short chapter together and pause every few pages to retell what just happened.\n"
            "- Point to small details in Chapter 1 and ask your child to picture the scene aloud."
        )
    elif scenario_key == "report_partial_failed":
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 2, chapter=1, is_detail=True),
            _make_item(2, "recall", "Where did the Boy sleep?", "In the nursery.", 1, chapter=2, is_detail=True),
            _make_item(3, "comprehension", "Why did Nana bring a candle?", "To find the Rabbit.", 2, chapter=2),
            _make_item(4, "comprehension", "Why were the mechanical toys proud?", "Because they moved.", 0, chapter=1, eval_failed=True, reasoning="Fallback: connection lost."),
            _make_item(5, "inference", "Why didn't the Rabbit mind being shabby?", "He was loved.", 2, chapter=3),
            _make_item(6, "theme_emotion", "How did the Rabbit feel?", "Happy.", 0, chapter=4, eval_failed=True, reasoning="Fallback: invalid output."),
        ]
        report = (
            "### Overall Impression\n"
            "The child answered the scored questions thoughtfully and showed strong signs of reading the story. "
            "Two answers could not be automatically scored and were left out of the totals.\n\n"
            "### Strengths\n"
            "- **Remembering Details (High):** Recalled \"Brown and white\" from Chapter 1 and \"In the nursery\" from Chapter 2.\n"
            "- **Understanding the Story (High, preliminary — 1 scored question):** Explained why Nana brought a candle in Chapter 2.\n"
            "- **Reading Between the Lines (High, preliminary — 1 scored question):** Noted \"He was loved\" in Chapter 3.\n\n"
            "### Areas to Grow\n"
            "- Because Feelings & Main Idea had no scored answers, chat together about how the Rabbit felt at the end of Chapter 4.\n\n"
            "### Reading Tips for Home\n"
            "- Invite your child to retell their favorite part of Chapter 3 in their own words.\n"
            "- Ask one open question about the ending to explore the story's message together."
        )
    else:  # report_not_scored
        history = [
            _make_item(1, "recall", "What colors were the Rabbit's coat?", "Brown and white.", 0, chapter=1, eval_failed=True),
            _make_item(2, "comprehension", "Why did Nana bring a candle?", "To find the Rabbit.", 0, chapter=2, eval_failed=True),
            _make_item(3, "inference", "Why did the Skin Horse smile?", "He was kind.", 0, chapter=2, eval_failed=True),
            _make_item(4, "theme_emotion", "What is the message?", "Love makes you real.", 0, chapter=4, eval_failed=True),
        ]
        report = (
            "Reading Session Summary (Offline Fallback)\n\n"
            "Note: No answers could be automatically scored, so every circle shows 'Not scored'."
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
