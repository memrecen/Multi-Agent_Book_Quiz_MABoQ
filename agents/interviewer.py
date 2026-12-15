import random

from llm import LLMConnectionError, chat, render

# Tepki cümlesi zeka gerektirmiyor: kod seçer (hızlı, çeşitli, güvenli).
REACTIONS = {
    None: ["Hi there! Let's chat about the book! 📚", "Hello! I can't wait to hear about your book! 🐛"],
    2: ["Great job!", "Nice one!", "Well done!", "You remember it well!", "Super! 🌟"],
    1: ["Good try!", "You're on the right track!", "Nice thinking!"],
    0: ["That's okay, thanks for trying!", "No worries, let's keep going!", "That's alright, it can be tricky!"],
}

# LLM güvenli bir takip sorusu üretemezse kullanılır (cevap sızdırmaz).
FALLBACK_FOLLOWUPS = {
    "recall": ["Hmm, can you think of one more detail?", "Take your time. What else do you remember?"],
    "comprehension": ["Can you tell me a little more about that?", "What else do you remember about that part?"],
    "inference": ["Interesting! Why do you think so?", "Can you explain a bit more?"],
    "theme_emotion": ["Can you tell me more? Why do you think the story teaches that?",
                      "What do you think the story wants us to remember?"],
}

YES_NO_STARTS = ("did", "do", "does", "is", "was", "were", "are",
                 "has", "have", "had", "will", "would")


def _system() -> str:
    return render("interviewer_system")


def ask_question(q: dict, prev_score: int | None = None) -> str:
    pool = REACTIONS.get(prev_score, REACTIONS[0])
    return f"{random.choice(pool)}\n\n{q['text']}"


def ask_followup(q: dict, child_answer: str) -> str:
    fallback_pool = FALLBACK_FOLLOWUPS.get(q.get("level", "recall"), FALLBACK_FOLLOWUPS["recall"])
    try:
        msg = chat(render("interviewer_followup", question=q["text"],
                          child_answer=child_answer),
                   system=_system(), temperature=0.5).strip().split("\n")[0]
    except LLMConnectionError:
        return random.choice(fallback_pool)
    words = msg.split()
    first = words[0].lower().strip("\"'¿") if words else ""
    # Güvenlik kontrolü: soru değilse, evet/hayır sorusuysa veya uzunsa yedeğe geç
    if ("?" not in msg or first in YES_NO_STARTS or len(words) > 25
            or "the child" in msg.lower()):
        return random.choice(fallback_pool)
    return msg