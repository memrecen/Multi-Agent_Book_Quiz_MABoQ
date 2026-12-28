"""Yerel oturum kaydı, Markdown dışa aktarımı ve bulut quiz gizlilik kilidi yardımcıları."""

from __future__ import annotations

import datetime
import json
import os
import re
import uuid
from pathlib import Path

import config


_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def is_cloud_provider() -> bool:
    """Aktif LLM sağlayıcısı lokal Ollama dışında bir bulut API ise True döndür."""
    return str(config.LLM_PROVIDER).strip().lower() != "ollama"


def is_tracing_enabled() -> bool:
    """LANGSMITH_TRACING veya LANGCHAIN_TRACING_V2 açık ise True döndür."""
    for var_name in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        if os.getenv(var_name, "").strip().lower() in _TRUTHY_ENV:
            return True
    return False


def external_egress_reasons() -> list[str]:
    """Canlı quiz verilerinin dış sunucuya gitmesine yol açan aktif ayarları listele."""
    reasons: list[str] = []
    if is_cloud_provider():
        reasons.append(f"cloud LLM provider (`{config.LLM_PROVIDER}` / `{config.MODEL}`)")
    if is_tracing_enabled():
        reasons.append("LangSmith/LangChain tracing (`LANGSMITH_TRACING` / `LANGCHAIN_TRACING_V2`)")
    return reasons


def is_cloud_quiz_blocked() -> bool:
    """Bulut sağlayıcı veya tracing aktifken ALLOW_CLOUD_QUIZ kapalıysa canlı quiz'i engelle."""
    return bool(external_egress_reasons()) and not bool(config.ALLOW_CLOUD_QUIZ)


def _safe_slug(slug: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(slug or "session")).strip("_")
    return cleaned or "session"


def build_session_record(
    book_slug: str,
    state: dict,
    summary: dict,
    *,
    session_id: str | None = None,
    saved_at: str | None = None,
) -> dict:
    """Tamamlanan quiz oturumundan yapılandırılmış JSON kaydı oluştur."""
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "session_id": session_id or uuid.uuid4().hex[:8],
        "saved_at": saved_at or now_utc,
        "book_slug": str(book_slug),
        "provider": str(config.LLM_PROVIDER),
        "model": str(config.MODEL),
        "summary": summary,
        "report": str(state.get("report", "")),
        "history": list(state.get("history", [])),
    }


def save_session_record(
    record: dict,
    sessions_dir: str | Path | None = None,
) -> Path:
    """Oturum kaydını yerel diske atomik (geçici dosya + os.replace) olarak yaz."""
    target_dir = Path(config.SESSIONS_DIR if sessions_dir is None else sessions_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = _safe_slug(record.get("book_slug", "session"))
    sid = _safe_slug(str(record.get("session_id", ""))[:12] or uuid.uuid4().hex[:8])
    out_path = target_dir / f"{ts}_{slug}_{sid}.json"
    tmp_path = target_dir / f".{out_path.name}.tmp"

    payload = json.dumps(record, indent=2, ensure_ascii=False)
    tmp_path.write_text(payload, encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def format_session_markdown(record: dict) -> str:
    """Oturum kaydını ebeveyn/öğretmen için indirilebilir Markdown raporuna dönüştür."""
    summary = record.get("summary") or {}
    lines = [
        f"# Book Buddy Session Report — {record.get('book_slug', '')}",
        "",
        f"- **Date (UTC):** {record.get('saved_at', '')}",
        f"- **Session ID:** `{record.get('session_id', '')}`",
        f"- **Provider / Model:** `{record.get('provider', '')}` / `{record.get('model', '')}`",
        f"- **Overall:** {summary.get('overall_label', 'N/A')} (average: {summary.get('overall_average')})",
        f"- **Reading Signal:** {summary.get('read_signal', 'unknown')}",
        "",
        "## Narrative Report",
        "",
        str(record.get("report", "")).strip() or "_No report available._",
        "",
        "## Scores by Level",
        "",
    ]
    levels = summary.get("levels") or {}
    if levels:
        for lv, info in levels.items():
            low_note = " *(low confidence: single question)*" if info.get("low_confidence") else ""
            lines.append(
                f"- **{lv}:** {info.get('label')} "
                f"(average {info.get('average')}/2.00, n={info.get('n_questions')}){low_note}"
            )
    else:
        lines.append("- No scored categories available.")

    lines.extend(["", "## Question & Answer Log", ""])
    for idx, item in enumerate(record.get("history") or [], 1):
        q = item.get("question") or {}
        ev = item.get("evaluation") or {}
        status = "eval_failed" if ev.get("eval_failed") else f"score={ev.get('score')}/2"
        lines.append(f"### {idx}. [{q.get('level', '')}] {q.get('text', '')}")
        lines.append(f"- **Child's answer:** {item.get('answer', '')}")
        lines.append(f"- **Evaluation:** {status} — {ev.get('reasoning', '')}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"
