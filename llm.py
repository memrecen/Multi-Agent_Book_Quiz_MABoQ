import json
import re
from pathlib import Path

import ollama

import config

PROMPT_DIR = Path(__file__).parent / "prompts"


def render(name: str, **variables) -> str:
    """Load prompts/<name>.txt and replace {{var}} placeholders."""
    text = (PROMPT_DIR / f"{name}.txt").read_text(encoding="utf-8")
    for key, value in variables.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def chat(prompt: str, system: str | None = None, json_mode: bool = False,
         temperature: float = 0.2, think: bool = False) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    resp = ollama.chat(
        model=config.MODEL,
        messages=messages,
        format="json" if json_mode else None,
        think=think,   # Qwen3 için; desteklemeyen modelde hata verirse bu satırı sil
        options={"temperature": temperature, "num_ctx": config.NUM_CTX},
    )
    return _strip_think(resp["message"]["content"])


def chat_json(prompt: str, retries: int = 2, **kwargs) -> dict:
    last_err = None
    for _ in range(retries + 1):
        try:
            return json.loads(chat(prompt, json_mode=True, **kwargs))
        except json.JSONDecodeError as e:
            last_err = e
    raise ValueError(f"Model did not return valid JSON: {last_err}")