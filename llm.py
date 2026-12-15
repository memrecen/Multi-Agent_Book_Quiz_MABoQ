import json
import re
from pathlib import Path

import ollama
from pydantic import BaseModel, ValidationError

import config

try:
    import httpx
    _HTTPX_ERRORS: tuple[type[BaseException], ...] = (httpx.HTTPError,)
except ImportError:
    _HTTPX_ERRORS = ()

PROMPT_DIR = Path(__file__).parent / "prompts"


class LLMConnectionError(ConnectionError):
    """Ollama servisine ulaşılamadığında veya API isteği başarısız olduğunda fırlatılır."""


class LLMParseError(ValueError):
    """Model geçerli JSON veya Pydantic şeması döndüremediğinde fırlatılır (ValueError uyumlu)."""


_OLLAMA_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
    ollama.RequestError,
    ollama.ResponseError,
) + _HTTPX_ERRORS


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
    try:
        resp = ollama.chat(
            model=config.MODEL,
            messages=messages,
            format=fmt,
            think=think,   # Qwen3 için; desteklemeyen modelde hata verirse bu satırı sil
            options={"temperature": temperature, "num_ctx": config.NUM_CTX},
        )
    except _OLLAMA_ERRORS as e:
        raise LLMConnectionError(f"Ollama request failed ({type(e).__name__}): {e}") from e
    return _strip_think(resp["message"]["content"])


def chat_json(prompt: str, retries: int = 2,
              schema: type[BaseModel] | None = None, **kwargs) -> dict:
    json_schema = schema.model_json_schema() if schema is not None else None
    base_temp = kwargs.pop("temperature", 0.2)
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        # Retry turlarında temperature=0.0 takılmasını kır ve kısa hata düzeltme notu ekle
        if attempt == 0:
            cur_temp = base_temp
            cur_prompt = prompt
        else:
            cur_temp = max(base_temp, config.LLM_JSON_RETRY_TEMPERATURE)
            short_err = str(last_err).splitlines()[0][:240] if last_err else "invalid JSON"
            cur_prompt = (
                f"{prompt}\n\n"
                f"[Previous output was invalid JSON/schema: {short_err}. "
                f"Return ONLY valid JSON matching the required schema.]"
            )
        try:
            raw = chat(
                cur_prompt,
                json_mode=True,
                json_schema=json_schema,
                temperature=cur_temp,
                **kwargs,
            )
            data = json.loads(raw)
            if schema is not None:
                return schema.model_validate(data).model_dump()
            return data
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
    raise LLMParseError(f"Model did not return valid JSON/schema: {last_err}") from last_err