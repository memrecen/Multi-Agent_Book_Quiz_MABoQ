import atexit
import copy
import datetime
import email.utils
import json
import re
import sys
import threading
import time
from pathlib import Path

import ollama
from pydantic import BaseModel, ValidationError

import config

try:
    import httpx
    _HTTPX_ERRORS: tuple[type[BaseException], ...] = (httpx.HTTPError,)
except ImportError:
    httpx = None  # type: ignore[assignment]
    _HTTPX_ERRORS = ()

PROMPT_DIR = Path(__file__).parent / "prompts"

_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_EXTRA_BODY_MANAGED_KEYS = frozenset({"chat_template_kwargs", "reasoning_effort", "thinking"})

# Thread-safe hız sınırlama, bağlantı havuzu, format/extra_body önbelleği ve telemetri durumları
_PACE_LOCK = threading.Lock()
_LAST_REQUEST_TS: float | None = None

_HTTP_CLIENT_LOCK = threading.Lock()
_HTTP_CLIENT: "httpx.Client | None" = None

_CACHE_LOCK = threading.Lock()
_RESPONSE_FORMAT_CACHE: dict[tuple[str, str], str] = {}
_EXTRA_BODY_DISABLED_CACHE: dict[tuple[str, str], set[str]] = {}
_EXTRA_BODY_WARNED: set[tuple[str, str]] = set()

_STATS_LOCK = threading.Lock()
_CALL_STATS: list[dict] = []


class LLMConnectionError(ConnectionError):
    """LLM servisine (Ollama veya bulut API) ulaşılamadığında veya istek başarısız olduğunda fırlatılır."""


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
    return re.sub(r"<think>.*?(?:</think>|$)", "", text, flags=re.S).strip()


def _extract_json_text(text: str) -> str:
    """Markdown kod bloğu (```json ... ```) veya çevre boşlukları temizleyip ham JSON metnini döndür."""
    cleaned = _strip_think(text)
    fence = re.match(r"^```(?:json)?\s*\n?(.*?)\n?```$", cleaned, flags=re.S | re.I)
    if fence:
        return fence.group(1).strip()
    return cleaned


def _sanitize_error_text(text: str, secret: str = "") -> str:
    """Hata mesajlarından API anahtarı ve Bearer belirteçlerini maskele."""
    out = str(text)
    if secret:
        out = out.replace(secret, "***")
    out = re.sub(r"(?i)(Bearer\s+)\S+", r"\1***", out)
    return out


def _parse_retry_after(value: str | None) -> float | None:
    """HTTP Retry-After başlığını (saniye veya HTTP-date) saniye cinsine çevir."""
    if not value or not value.strip():
        return None
    raw = value.strip()
    try:
        secs = float(raw)
        return max(0.0, secs)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        delta = (dt - datetime.datetime.now(datetime.timezone.utc)).total_seconds()
        return max(0.0, delta)
    except (TypeError, ValueError, OverflowError):
        return None


def _close_http_client() -> None:
    """Paylaşılan httpx.Client bağlantısını güvenli şekilde kapat."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is not None:
            try:
                _HTTP_CLIENT.close()
            except Exception:
                pass
            _HTTP_CLIENT = None


atexit.register(_close_http_client)


def _get_http_client():
    """Keep-alive bağlantı yeniden kullanımı için thread-safe httpx.Client döndür."""
    global _HTTP_CLIENT
    with _HTTP_CLIENT_LOCK:
        if _HTTP_CLIENT is None:
            limits = httpx.Limits(max_connections=20, max_keepalive_connections=10)
            _HTTP_CLIENT = httpx.Client(limits=limits)
        return _HTTP_CLIENT


def _http_post(url: str, *, headers: dict, json_body: dict, timeout: float):
    """Paylaşılan httpx.Client üzerinden POST at; birim testlerde httpx.post patch edildiyse uyumlu kal."""
    if getattr(httpx.post, "__module__", "").startswith("unittest.mock"):
        return httpx.post(url, headers=headers, json=json_body, timeout=timeout)
    return _get_http_client().post(url, headers=headers, json=json_body, timeout=timeout)


def reset_runtime_caches() -> None:
    """Pacing, response_format ve extra_body önbelleklerini sıfırla (özellikle testler için)."""
    global _LAST_REQUEST_TS
    with _PACE_LOCK:
        _LAST_REQUEST_TS = None
    with _CACHE_LOCK:
        _RESPONSE_FORMAT_CACHE.clear()
        _EXTRA_BODY_DISABLED_CACHE.clear()
        _EXTRA_BODY_WARNED.clear()


def reset_llm_stats() -> None:
    """Biriken çağrı telemetri kayıtlarını temizle."""
    with _STATS_LOCK:
        _CALL_STATS.clear()


def get_llm_stats() -> list[dict]:
    """Kayıtlı çağrı telemetrisinin kopyasını döndür (API anahtarı veya prompt metni içermez)."""
    with _STATS_LOCK:
        return [dict(item) for item in _CALL_STATS]


def _record_call_stat(
    *,
    stage: str,
    provider: str,
    model: str,
    status: str,
    elapsed_sec: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    reasoning_tokens: int = 0,
    has_reasoning_content: bool = False,
    finish_reason: str = "",
    retries: int = 0,
) -> None:
    """Tek bir LLM çağrısının gizli-bilgisiz telemetrisini kaydet ve isteğe bağlı logla."""
    entry = {
        "stage": stage or "default",
        "provider": provider,
        "model": model,
        "status": status,
        "elapsed_sec": round(max(0.0, float(elapsed_sec)), 3),
        "prompt_tokens": int(prompt_tokens or 0),
        "completion_tokens": int(completion_tokens or 0),
        "reasoning_tokens": int(reasoning_tokens or 0),
        "has_reasoning_content": bool(has_reasoning_content),
        "finish_reason": str(finish_reason or ""),
        "retries": int(retries or 0),
    }
    with _STATS_LOCK:
        _CALL_STATS.append(entry)
    if config.LLM_LOG_CALLS:
        # Kesinlikle API anahtarı veya prompt/cevap metni yazılmaz
        print(
            f"[LLM] stage={entry['stage']} model={entry['model']} status={entry['status']} "
            f"t={entry['elapsed_sec']:.2f}s tok={entry['prompt_tokens']}/{entry['completion_tokens']} "
            f"reason_tok={entry['reasoning_tokens']} reason_content={int(entry['has_reasoning_content'])} "
            f"finish={entry['finish_reason'] or '-'} retries={entry['retries']}",
            file=sys.stderr,
        )


def format_llm_stats_summary(stats: list[dict] | None = None) -> str:
    """Telemetri kayıtlarını aşama bazlı özet tablo metnine dönüştür."""
    records = get_llm_stats() if stats is None else stats
    if not records:
        return "LLM Stats: no calls recorded."

    by_stage: dict[str, dict] = {}
    order: list[str] = []
    for r in records:
        st = str(r.get("stage") or "default")
        if st not in by_stage:
            order.append(st)
            by_stage[st] = {
                "calls": 0,
                "ok": 0,
                "retries": 0,
                "elapsed": 0.0,
                "prompt_tok": 0,
                "comp_tok": 0,
                "reason_tok": 0,
                "reason_cnt": 0,
            }
        agg = by_stage[st]
        agg["calls"] += 1
        if str(r.get("status", "")) in ("200", "ok"):
            agg["ok"] += 1
        agg["retries"] += int(r.get("retries", 0) or 0)
        agg["elapsed"] += float(r.get("elapsed_sec", 0.0) or 0.0)
        agg["prompt_tok"] += int(r.get("prompt_tokens", 0) or 0)
        agg["comp_tok"] += int(r.get("completion_tokens", 0) or 0)
        agg["reason_tok"] += int(r.get("reasoning_tokens", 0) or 0)
        if r.get("has_reasoning_content"):
            agg["reason_cnt"] += 1

    headers = (
        "stage", "calls", "ok", "retries", "total_s", "avg_s",
        "prompt_tok", "comp_tok", "reason_tok", "reason_cnt",
    )
    rows: list[tuple[str, ...]] = []
    tot = {
        "calls": 0, "ok": 0, "retries": 0, "elapsed": 0.0,
        "prompt_tok": 0, "comp_tok": 0, "reason_tok": 0, "reason_cnt": 0,
    }
    for st in order:
        a = by_stage[st]
        avg_s = a["elapsed"] / a["calls"] if a["calls"] else 0.0
        rows.append((
            st,
            str(a["calls"]),
            str(a["ok"]),
            str(a["retries"]),
            f"{a['elapsed']:.2f}",
            f"{avg_s:.2f}",
            str(a["prompt_tok"]),
            str(a["comp_tok"]),
            str(a["reason_tok"]),
            str(a["reason_cnt"]),
        ))
        for k in tot:
            tot[k] += a[k]

    tot_avg = tot["elapsed"] / tot["calls"] if tot["calls"] else 0.0
    rows.append((
        "TOTAL",
        str(tot["calls"]),
        str(tot["ok"]),
        str(tot["retries"]),
        f"{tot['elapsed']:.2f}",
        f"{tot_avg:.2f}",
        str(tot["prompt_tok"]),
        str(tot["comp_tok"]),
        str(tot["reason_tok"]),
        str(tot["reason_cnt"]),
    ))

    widths = [max(len(headers[i]), *(len(r[i]) for r in rows)) for i in range(len(headers))]
    fmt = lambda cols: " | ".join(cols[i].ljust(widths[i]) for i in range(len(cols)))
    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt(headers), sep, *(fmt(r) for r in rows[:-1]), sep, fmt(rows[-1])]
    return "\n".join(lines)


def _pace_request() -> None:
    """LLM_REQUEST_DELAY_SEC > 0 ise thread-safe rezervasyonlu hız sınırlama uygula."""
    global _LAST_REQUEST_TS
    delay = float(config.LLM_REQUEST_DELAY_SEC)
    if delay <= 0.0:
        with _PACE_LOCK:
            _LAST_REQUEST_TS = time.monotonic()
        return

    with _PACE_LOCK:
        now = time.monotonic()
        if _LAST_REQUEST_TS is None:
            target = now
        else:
            target = max(now, _LAST_REQUEST_TS + delay)
        _LAST_REQUEST_TS = target
        wait = target - now

    # Bekleme kilidin dışında yapılır; böylece I/O paralelliği korunurken 40 RPM aşılmaz
    if wait > 0.0:
        time.sleep(wait)


def _push_pace_cooldown(wait_sec: float) -> None:
    """HTTP 429 / Retry-After sonrası diğer iş parçacıklarının da beklemesi için slotu ileri it."""
    global _LAST_REQUEST_TS
    if wait_sec <= 0.0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        delay = max(0.0, float(config.LLM_REQUEST_DELAY_SEC))
        floor_ts = (now + wait_sec) - delay
        if _LAST_REQUEST_TS is None or floor_ts > _LAST_REQUEST_TS:
            _LAST_REQUEST_TS = floor_ts


def _build_response_format(
    json_mode: bool,
    json_schema: dict | None,
    mode: str,
) -> dict | None:
    if not json_mode and json_schema is None:
        return None
    if mode == "none":
        return None
    if mode == "json_schema" and json_schema is not None:
        return {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": json_schema},
        }
    return {"type": "json_object"}


def _effective_json_mode(cache_key: tuple[str, str], configured_mode: str) -> str:
    """Önbelleğe alınmış response_format düşürmesi varsa uygula."""
    with _CACHE_LOCK:
        cached = _RESPONSE_FORMAT_CACHE.get(cache_key)
    if cached is None:
        return configured_mode
    if cached == "none":
        return "none"
    if cached == "json_object" and configured_mode == "json_schema":
        return "json_object"
    return configured_mode


def _resolve_extra_body_and_max_tokens(
    cache_key: tuple[str, str],
    model: str,
) -> tuple[dict, int]:
    """Preset/env kurallarına göre extra_body ve max_tokens değerlerini güvenli biçimde hesapla."""
    extra = copy.deepcopy(config.LLM_EXTRA_BODY) if isinstance(config.LLM_EXTRA_BODY, dict) else {}
    think_flag = str(config.LLM_ENABLE_THINKING).strip().lower()

    if think_flag in ("true", "1", "yes", "on"):
        # Thinking açık: kapatma bayraklarını kaldır (eski payload uyumu için boş dict'leri de sil)
        ctk = extra.get("chat_template_kwargs")
        if isinstance(ctk, dict):
            ctk.pop("enable_thinking", None)
            ctk.pop("thinking", None)
            if not ctk:
                extra.pop("chat_template_kwargs", None)
        extra.pop("reasoning_effort", None)
        extra.pop("thinking", None)
    elif think_flag in ("false", "0", "no", "off"):
        ctk = extra.get("chat_template_kwargs")
        if isinstance(ctk, dict):
            if "thinking" in ctk:
                ctk["thinking"] = False
                ctk.pop("enable_thinking", None)
            else:
                ctk["enable_thinking"] = False
                ctk.pop("thinking", None)
        else:
            if "deepseek-v4.1-flash" in model.lower():
                extra["chat_template_kwargs"] = {"thinking": False}
            else:
                extra["chat_template_kwargs"] = {"enable_thinking": False}

    # Güvenlik değişmezi: enable_thinking ve thinking aynı istekte asla birlikte gönderilmez
    ctk = extra.get("chat_template_kwargs")
    if isinstance(ctk, dict) and "enable_thinking" in ctk and "thinking" in ctk:
        if "deepseek-v4.1-flash" in model.lower():
            ctk.pop("enable_thinking", None)
        else:
            ctk.pop("thinking", None)

    # Daha önce 400/422 ile reddedilen extra_body anahtarlarını önbellekten düş
    with _CACHE_LOCK:
        disabled_keys = set(_EXTRA_BODY_DISABLED_CACHE.get(cache_key, set()))
    for k in disabled_keys:
        extra.pop(k, None)

    max_tokens = max(0, int(config.LLM_MAX_TOKENS))
    # Thinking açıkken max_tokens > 0 ise en az 4096 olsun (reasoning token'ları bütçeden yer);
    # max_tokens == 0 ise eski davranış korunarak payload'a max_tokens eklenmez.
    if think_flag in ("true", "1", "yes", "on") and max_tokens > 0 and max_tokens < 4096:
        max_tokens = 4096

    return extra, max_tokens


def _extract_openai_content(data: dict) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMConnectionError("OpenAI-compatible API returned empty or invalid 'choices'.")
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        raise LLMConnectionError("OpenAI-compatible API response missing 'message' object.")
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, list):
        parts = [
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") in (None, "text")
        ]
        return "".join(parts)
    return str(content)


def _extract_openai_meta(data: dict) -> tuple[str, bool, int, int, int]:
    """Yanıttan finish_reason, reasoning_content varlığı ve token sayaçlarını çıkar."""
    choices = data.get("choices")
    finish_reason = ""
    has_reasoning = False
    if isinstance(choices, list) and choices and isinstance(choices[0], dict):
        finish_reason = str(choices[0].get("finish_reason") or "")
        msg = choices[0].get("message")
        if isinstance(msg, dict):
            has_reasoning = bool(msg.get("reasoning_content") or msg.get("reasoning"))

    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    comp_tok = int(usage.get("completion_tokens") or 0)
    details = usage.get("completion_tokens_details")
    reason_tok = 0
    if isinstance(details, dict) and details.get("reasoning_tokens") is not None:
        reason_tok = int(details.get("reasoning_tokens") or 0)
    elif usage.get("reasoning_tokens") is not None:
        reason_tok = int(usage.get("reasoning_tokens") or 0)

    return finish_reason, has_reasoning, prompt_tok, comp_tok, reason_tok


def _chat_ollama(
    messages: list[dict],
    *,
    json_mode: bool,
    json_schema: dict | None,
    temperature: float,
    think: bool,
    stage: str = "",
) -> str:
    fmt = json_schema if json_schema is not None else ("json" if json_mode else None)
    t0 = time.perf_counter()
    try:
        resp = ollama.chat(
            model=config.MODEL,
            messages=messages,
            format=fmt,
            think=think,   # Qwen3 için; desteklemeyen modelde hata verirse bu satırı sil
            options={"temperature": temperature, "num_ctx": config.NUM_CTX},
        )
    except _OLLAMA_ERRORS as e:
        _record_call_stat(
            stage=stage,
            provider="ollama",
            model=config.MODEL,
            status="error",
            elapsed_sec=time.perf_counter() - t0,
        )
        raise LLMConnectionError(f"Ollama request failed ({type(e).__name__}): {e}") from e

    elapsed = time.perf_counter() - t0
    raw_content = resp["message"]["content"]
    has_reasoning = bool(
        (isinstance(resp.get("message"), dict) and resp["message"].get("thinking"))
        or ("<think>" in str(raw_content))
    )
    _record_call_stat(
        stage=stage,
        provider="ollama",
        model=config.MODEL,
        status="ok",
        elapsed_sec=elapsed,
        prompt_tokens=int(resp.get("prompt_eval_count") or 0) if isinstance(resp, dict) else 0,
        completion_tokens=int(resp.get("eval_count") or 0) if isinstance(resp, dict) else 0,
        has_reasoning_content=has_reasoning,
        finish_reason=str(resp.get("done_reason") or "") if isinstance(resp, dict) else "",
    )
    return _strip_think(raw_content)


def _chat_openai_compat(
    messages: list[dict],
    *,
    json_mode: bool,
    json_schema: dict | None,
    temperature: float,
    stage: str = "",
) -> str:
    if httpx is None:
        raise LLMConnectionError("httpx is required for provider 'openai_compat'.")

    base_url = str(config.LLM_BASE_URL).strip()
    api_key = str(config.LLM_API_KEY).strip()
    if not base_url:
        raise LLMConnectionError("LLM_BASE_URL is not configured for provider 'openai_compat'.")
    if not api_key:
        raise LLMConnectionError("LLM_API_KEY is not configured for provider 'openai_compat'.")

    norm_base = base_url.rstrip("/")
    url = f"{norm_base}/chat/completions"
    cache_key = (norm_base, config.MODEL)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if str(config.LLM_HTTP_REFERER).strip():
        headers["HTTP-Referer"] = str(config.LLM_HTTP_REFERER).strip()
    if str(config.LLM_APP_TITLE).strip():
        headers["X-Title"] = str(config.LLM_APP_TITLE).strip()

    json_mode_cfg = str(config.LLM_JSON_MODE).strip().lower()
    eff_json_mode = _effective_json_mode(cache_key, json_mode_cfg)
    extra_body, max_tokens = _resolve_extra_body_and_max_tokens(cache_key, config.MODEL)

    payload: dict = {
        "model": config.MODEL,
        "messages": messages,
        "temperature": temperature,
    }
    if max_tokens > 0:
        payload["max_tokens"] = max_tokens
    for k, v in extra_body.items():
        if k not in payload:
            payload[k] = v

    resp_fmt = _build_response_format(json_mode, json_schema, eff_json_mode)
    if resp_fmt is not None:
        payload["response_format"] = resp_fmt

    max_retries = max(0, int(config.LLM_MAX_RETRIES))
    backoff_base = max(0.0, float(config.LLM_BACKOFF_BASE_SEC))
    backoff_max = max(backoff_base, float(config.LLM_BACKOFF_MAX_SEC))
    timeout_sec = float(config.LLM_TIMEOUT_SEC)

    attempt = 0
    truncation_retried = False
    while attempt <= max_retries:
        _pace_request()
        t0 = time.perf_counter()
        try:
            resp = _http_post(url, headers=headers, json_body=payload, timeout=timeout_sec)
        except (httpx.TimeoutException, httpx.TransportError) as e:
            elapsed = time.perf_counter() - t0
            _record_call_stat(
                stage=stage,
                provider="openai_compat",
                model=config.MODEL,
                status=f"net_err:{type(e).__name__}",
                elapsed_sec=elapsed,
                retries=attempt,
            )
            if attempt < max_retries:
                wait = min(backoff_max, backoff_base * (2 ** attempt))
                time.sleep(wait)
                attempt += 1
                continue
            msg = _sanitize_error_text(
                f"OpenAI-compatible API request failed ({type(e).__name__}): {e}",
                api_key,
            )
            raise LLMConnectionError(msg) from e

        elapsed = time.perf_counter() - t0
        status = resp.status_code
        if 200 <= status < 300:
            try:
                data = resp.json()
            except ValueError as e:
                _record_call_stat(
                    stage=stage,
                    provider="openai_compat",
                    model=config.MODEL,
                    status="non_json",
                    elapsed_sec=elapsed,
                    retries=attempt,
                )
                raise LLMConnectionError(
                    f"OpenAI-compatible API returned non-JSON body (HTTP {status})."
                ) from e

            raw_content = _extract_openai_content(data)
            cleaned = _strip_think(raw_content)
            finish_reason, has_reasoning, p_tok, c_tok, r_tok = _extract_openai_meta(data)

            # finish_reason="length" veya reasoning dolu ama content boşsa 1 kez max_tokens büyütüp tekrar dene
            is_truncated = (finish_reason == "length") or (not cleaned and has_reasoning)
            if is_truncated and not truncation_retried:
                _record_call_stat(
                    stage=stage,
                    provider="openai_compat",
                    model=config.MODEL,
                    status="truncated_retry",
                    elapsed_sec=elapsed,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    reasoning_tokens=r_tok,
                    has_reasoning_content=has_reasoning,
                    finish_reason=finish_reason,
                    retries=attempt,
                )
                cur_mt = int(payload.get("max_tokens") or 0)
                payload["max_tokens"] = min(max(cur_mt * 2, 4096), 8192)
                truncation_retried = True
                continue

            _record_call_stat(
                stage=stage,
                provider="openai_compat",
                model=config.MODEL,
                status="200",
                elapsed_sec=elapsed,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                reasoning_tokens=r_tok,
                has_reasoning_content=has_reasoning,
                finish_reason=finish_reason,
                retries=attempt,
            )
            return cleaned

        # 400/422: reddedilen extra_body (chat_template_kwargs / reasoning_effort / thinking)
        # veya reddedilen response_format için otomatik düşürme + (base_url, model) önbellekleme
        if status in (400, 422):
            body_low = (resp.text or "").lower()
            present_extra = [k for k in _EXTRA_BODY_MANAGED_KEYS if k in payload]
            mentions_resp_fmt = any(tok in body_low for tok in ("response_format", "json_schema", "json_object"))

            if present_extra and not mentions_resp_fmt:
                for k in present_extra:
                    payload.pop(k, None)
                with _CACHE_LOCK:
                    _EXTRA_BODY_DISABLED_CACHE.setdefault(cache_key, set()).update(present_extra)
                    should_warn = cache_key not in _EXTRA_BODY_WARNED
                    if should_warn:
                        _EXTRA_BODY_WARNED.add(cache_key)
                if should_warn:
                    print(
                        f"WARNING: Model '{config.MODEL}' rejected extra_body keys {present_extra} "
                        f"(HTTP {status}); disabled for subsequent calls.",
                        file=sys.stderr,
                    )
                _record_call_stat(
                    stage=stage,
                    provider="openai_compat",
                    model=config.MODEL,
                    status=f"{status}_extra_body_fallback",
                    elapsed_sec=elapsed,
                    retries=attempt,
                )
                continue

            if "response_format" in payload and json_mode_cfg in ("auto", "json_schema"):
                cur_type = payload["response_format"].get("type")
                if cur_type == "json_schema":
                    payload["response_format"] = {"type": "json_object"}
                    with _CACHE_LOCK:
                        _RESPONSE_FORMAT_CACHE[cache_key] = "json_object"
                else:
                    payload.pop("response_format", None)
                    with _CACHE_LOCK:
                        _RESPONSE_FORMAT_CACHE[cache_key] = "none"
                _record_call_stat(
                    stage=stage,
                    provider="openai_compat",
                    model=config.MODEL,
                    status=f"{status}_resp_fmt_fallback",
                    elapsed_sec=elapsed,
                    retries=attempt,
                )
                continue

            if present_extra:
                for k in present_extra:
                    payload.pop(k, None)
                with _CACHE_LOCK:
                    _EXTRA_BODY_DISABLED_CACHE.setdefault(cache_key, set()).update(present_extra)
                    should_warn = cache_key not in _EXTRA_BODY_WARNED
                    if should_warn:
                        _EXTRA_BODY_WARNED.add(cache_key)
                if should_warn:
                    print(
                        f"WARNING: Model '{config.MODEL}' rejected extra_body keys {present_extra} "
                        f"(HTTP {status}); disabled for subsequent calls.",
                        file=sys.stderr,
                    )
                _record_call_stat(
                    stage=stage,
                    provider="openai_compat",
                    model=config.MODEL,
                    status=f"{status}_extra_body_fallback",
                    elapsed_sec=elapsed,
                    retries=attempt,
                )
                continue

        if status in _RETRYABLE_STATUS_CODES:
            _record_call_stat(
                stage=stage,
                provider="openai_compat",
                model=config.MODEL,
                status=f"{status}_retry",
                elapsed_sec=elapsed,
                retries=attempt,
            )
            if attempt < max_retries:
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
                if retry_after is not None:
                    wait = min(backoff_max, retry_after)
                else:
                    wait = min(backoff_max, backoff_base * (2 ** attempt))
                if status == 429:
                    _push_pace_cooldown(wait)
                time.sleep(wait)
                attempt += 1
                continue
            snippet = _sanitize_error_text(resp.text[:300], api_key)
            raise LLMConnectionError(
                f"OpenAI-compatible API HTTP {status} after {max_retries + 1} attempts: {snippet}"
            )

        # 401/403/404 ve diğer kalıcı istemci hatalarında retry yapma
        _record_call_stat(
            stage=stage,
            provider="openai_compat",
            model=config.MODEL,
            status=f"{status}_err",
            elapsed_sec=elapsed,
            retries=attempt,
        )
        snippet = _sanitize_error_text(resp.text[:300], api_key)
        raise LLMConnectionError(f"OpenAI-compatible API HTTP {status}: {snippet}")

    raise LLMConnectionError("OpenAI-compatible API request exhausted retries.")


def chat(prompt: str, system: str | None = None, json_mode: bool = False,
         json_schema: dict | None = None, temperature: float = 0.2,
         think: bool = False, stage: str = "") -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    provider = str(config.LLM_PROVIDER).strip().lower()
    if provider == "ollama":
        return _chat_ollama(
            messages,
            json_mode=json_mode,
            json_schema=json_schema,
            temperature=temperature,
            think=think,
            stage=stage,
        )
    if provider == "openai_compat":
        return _chat_openai_compat(
            messages,
            json_mode=json_mode,
            json_schema=json_schema,
            temperature=temperature,
            stage=stage,
        )
    raise ValueError(
        f"Unsupported LLM_PROVIDER: {config.LLM_PROVIDER!r}. Expected 'ollama' or 'openai_compat'."
    )


def chat_json(prompt: str, retries: int = 2,
              schema: type[BaseModel] | None = None,
              stage: str = "", **kwargs) -> dict:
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
                stage=stage,
                **kwargs,
            )
            data = json.loads(_extract_json_text(raw))
            if schema is not None:
                return schema.model_validate(data).model_dump()
            return data
        except (json.JSONDecodeError, ValidationError) as e:
            last_err = e
    raise LLMParseError(f"Model did not return valid JSON/schema: {last_err}") from last_err
