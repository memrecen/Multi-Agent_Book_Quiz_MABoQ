import json
import re
from pathlib import Path

import ollama
from pydantic import BaseModel, ValidationError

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
         json_schema: dict | None = None, temperature: float = 0.2,
         think: bool = False) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    fmt = json_schema if json_schema is not None else ("json" if json_mode else None)
    resp = ollama.chat(
        model=config.MODEL,
        messages=messages,
        format=fmt,
        think=think,   # Qwen3 için; desteklemeyen modelde hata verirse bu satırı sil
        options={"temperature": temperature, "num_ctx": config.NUM_CTX},
    )
    return _strip_think(resp["message"]["content"])


def chat_json(prompt: str, retries: int = 2,
              schema: type[BaseModel] | None = None, **kwargs) -> dict:
    json_schema = schema.model_json_schema() if schema is not None else None
    last_err = None
    for _ in range(retries + 1):
        try:
            raw = chat(prompt, json_mode=True, json_schema=json_schema, **kwargs)
            data = json.loads(raw)
            if schema is not None:
                return schema.model_validate(data).model_dump()
            return data
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
    raise ValueError(f"Model did not return valid JSON/schema: {last_err}")