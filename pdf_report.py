"""Ebeveyn/öğretmen raporu için hafif, saf Python (fpdf2) PDF üreticisi."""

from __future__ import annotations

import re

from fpdf import FPDF
from fpdf.enums import XPos, YPos

from scoring import LEVELS

PARENT_PDF_LABELS: dict[str, str] = {
    "overall": "Overall Reading & Comprehension",
    "reading_verification": "Book Reading Verification",
    "recall": "Remembering Details",
    "comprehension": "Understanding the Story",
    "inference": "Reading Between the Lines",
    "theme_emotion": "Feelings & Main Idea",
}

_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": " - ",
    "\u2026": "...",
    "\u2022": "-",
    "\u00a0": " ",
    "\u200b": "",
    # Türkçe karakterler için standart Latin-1 Helvetica güvenli eşlemeler
    "ğ": "g",
    "Ğ": "G",
    "ş": "s",
    "Ş": "S",
    "ı": "i",
    "İ": "I",
}

_BOLD_SPLIT_RE = re.compile(r"(\*\*[^*]+\*\*)")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^[-*]\s+(.*)$")
_NUMBERED_RE = re.compile(r"^(\d+\.)\s+(.*)$")


def _sanitize_pdf_text(text: str) -> str:
    """Yerleşik Helvetica fontunun desteklemediği Unicode/emoji karakterlerini güvenle temizle."""
    raw = str(text or "")
    for src, dst in _UNICODE_REPLACEMENTS.items():
        raw = raw.replace(src, dst)
    # Latin-1 dışı kalan tüm emoji ve özel sembolleri düşür
    cleaned = raw.encode("latin-1", "ignore").decode("latin-1")
    return cleaned


def _strip_inline_code_and_italics(text: str) -> str:
    """Satır içi tek yıldız ve backtick işaretlerini temizle (çift yıldız ** korunur)."""
    text = text.replace("`", "")
    # Tek yıldızlı *italik* parçalarını ham yıldız bırakmadan düz metne çevir
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)
    return text


def _write_rich_line(
    pdf: FPDF,
    text: str,
    *,
    font_size: int = 10,
    line_height: float = 5.6,
    base_color: tuple[int, int, int] = (31, 41, 55),
) -> None:
    """Satır içindeki **kalın** parçaları gerçek kalın fontla yaz, ham ** bırakma."""
    prepared = _strip_inline_code_and_italics(_sanitize_pdf_text(text))
    parts = _BOLD_SPLIT_RE.split(prepared)
    pdf.set_text_color(*base_color)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            pdf.set_font("Helvetica", "B", font_size)
            pdf.write(line_height, part[2:-2])
        else:
            pdf.set_font("Helvetica", "", font_size)
            pdf.write(line_height, part.replace("**", ""))
    pdf.ln(line_height)


def _ensure_heading_space(pdf: FPDF, min_space_mm: float = 28.0) -> None:
    """Başlık basmadan önce sayfada yeterli boşluk yoksa yeni sayfaya geçerek yetim başlığı önle."""
    remaining = pdf.h - pdf.b_margin - pdf.get_y()
    if remaining < min_space_mm:
        pdf.add_page()


def _render_markdown_body(pdf: FPDF, report_text: str) -> None:
    """Yazılı rapordaki Markdown başlık, kalın metin ve maddeleri temiz biçimde PDF'e bas."""
    base_left = pdf.l_margin
    lines = str(report_text or "").replace("\r\n", "\n").split("\n")
    if not any(line.strip() for line in lines):
        pdf.set_font("Helvetica", "I", 10)
        pdf.set_text_color(75, 85, 99)
        pdf.multi_cell(0, 6, "No written report available.")
        return

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            pdf.ln(2.5)
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            level = len(heading_match.group(1))
            title_txt = _sanitize_pdf_text(heading_match.group(2).replace("**", "").strip())
            pdf.ln(2.5)
            _ensure_heading_space(pdf)
            pdf.set_font("Helvetica", "B", 12 if level <= 2 else 11)
            pdf.set_text_color(20, 107, 94)
            pdf.multi_cell(0, 6.5, title_txt)
            pdf.set_text_color(31, 41, 55)
            continue

        # Tek başına kalın başlık satırı (örn. **Strengths**)
        if stripped.startswith("**") and stripped.endswith("**") and stripped.count("**") == 2:
            heading_txt = _sanitize_pdf_text(stripped[2:-2].strip())
            pdf.ln(2.0)
            _ensure_heading_space(pdf)
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_text_color(20, 107, 94)
            pdf.multi_cell(0, 6.2, heading_txt)
            pdf.set_text_color(31, 41, 55)
            continue

        bullet_match = _BULLET_RE.match(stripped)
        if bullet_match:
            item_text = bullet_match.group(1).strip()
            pdf.set_x(base_left + 3)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(31, 122, 111)
            pdf.write(5.6, "- ")
            pdf.set_left_margin(base_left + 7)
            _write_rich_line(pdf, item_text, font_size=10, line_height=5.6)
            pdf.set_left_margin(base_left)
            pdf.ln(0.8)
            continue

        num_match = _NUMBERED_RE.match(stripped)
        if num_match:
            prefix = num_match.group(1)
            item_text = num_match.group(2).strip()
            pdf.set_x(base_left + 2)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(31, 122, 111)
            pdf.write(5.6, f"{prefix} ")
            pdf.set_left_margin(base_left + 8)
            _write_rich_line(pdf, item_text, font_size=10, line_height=5.6)
            pdf.set_left_margin(base_left)
            pdf.ln(0.8)
            continue

        pdf.set_x(base_left)
        _write_rich_line(pdf, stripped, font_size=10, line_height=5.6)
        pdf.ln(0.8)


def _format_score_detail(entry: dict) -> str:
    """PDF tablosunda her kategori için puan ve güven notunu biçimlendir."""
    if entry.get("percent") is None:
        return "Not scored"
    pts = entry.get("points")
    mx = entry.get("max_points")
    band = str(entry.get("band") or "").capitalize()
    base = f"{pts}/{mx} ({band})" if pts is not None and mx else band
    if entry.get("low_confidence"):
        return f"{base}, 1 question"
    return base


def _format_overall_summary(entry: dict) -> str:
    """Genel özet kutusu için iç içe parantezsiz temiz özet metni üret."""
    if entry.get("percent") is None:
        return "Not scored"
    pct_str = _sanitize_pdf_text(entry.get("percent_text", "Not scored"))
    pts = entry.get("points")
    mx = entry.get("max_points")
    band = str(entry.get("band") or "").capitalize()
    parts = [pct_str]
    if pts is not None and mx:
        parts.append(f"{pts}/{mx} - {band}" if band else f"{pts}/{mx}")
    elif band:
        parts.append(band)
    if entry.get("low_confidence"):
        parts.append("1 question")
    return "  |  ".join(parts)


def build_parent_report_pdf(
    book_title: str,
    parent_metrics: dict,
    report_text: str,
    *,
    saved_at: str = "",
    session_id: str = "",
) -> bytes:
    """Ebeveyn/öğretmen yüzdelik özetini ve yazılı raporu temiz bir PDF bayt dizisine çevir."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_margins(16, 16, 16)
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    safe_book = _sanitize_pdf_text(book_title or "Untitled Book").strip() or "Untitled Book"

    # Üst başlık bloğu
    pdf.set_fill_color(237, 248, 244)
    pdf.set_draw_color(183, 228, 216)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(20, 107, 94)
    pdf.cell(0, 10, "Book Buddy - Parent & Teacher Reading Report", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, border="LTR")

    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(31, 41, 55)
    pdf.cell(0, 8, f"Book: {safe_book}", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, border="LR")

    meta_parts: list[str] = []
    if saved_at:
        meta_parts.append(f"Date: {_sanitize_pdf_text(saved_at).replace('T', ' ').replace('Z', ' UTC')}")
    if session_id:
        meta_parts.append(f"Session: {_sanitize_pdf_text(session_id)}")
    if meta_parts:
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(75, 85, 99)
        pdf.cell(0, 6.5, "  |  ".join(meta_parts), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, border="LBR")
    else:
        pdf.cell(0, 2, "", new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True, border="LBR")

    pdf.ln(5)

    # 1 + 5 Yüzdelik Özet Bölümü
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 107, 94)
    pdf.cell(0, 7, "Reading & Comprehension Overview", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.ln(1)

    overall = parent_metrics.get("overall") or {"percent": None, "percent_text": "Not scored"}
    rv = parent_metrics.get("reading_verification") or {"percent": None, "percent_text": "Not scored"}
    levels = parent_metrics.get("levels") or {}

    # Genel özet kutusu (iç içe parantez olmadan)
    pdf.set_fill_color(255, 248, 231)
    pdf.set_draw_color(232, 223, 206)
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_text_color(31, 41, 55)
    overall_summary = _format_overall_summary(overall)
    pdf.cell(
        0,
        9,
        f"  {PARENT_PDF_LABELS['overall']}: {overall_summary}",
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
        fill=True,
        border=1,
    )
    pdf.ln(3)

    # 5 Kategori Tablosu
    rows = [
        (PARENT_PDF_LABELS["reading_verification"], rv),
        *((PARENT_PDF_LABELS[lv], levels.get(lv) or {"percent": None, "percent_text": "Not scored"}) for lv in LEVELS),
    ]

    col_w_label = 88
    col_w_pct = 30
    col_w_detail = 60

    pdf.set_fill_color(246, 239, 226)
    pdf.set_draw_color(220, 212, 196)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_text_color(31, 41, 55)
    pdf.cell(col_w_label, 7.5, "  Skill Area", border=1, fill=True)
    pdf.cell(col_w_pct, 7.5, "Score", border=1, align="C", fill=True)
    pdf.cell(col_w_detail, 7.5, "  Details", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)

    pdf.set_font("Helvetica", "", 9.5)
    for idx, (label_text, entry) in enumerate(rows):
        fill = idx % 2 == 1
        pdf.set_fill_color(252, 250, 245)
        pct_str = _sanitize_pdf_text(entry.get("percent_text", "Not scored"))
        detail_str = _sanitize_pdf_text(_format_score_detail(entry))
        pdf.cell(col_w_label, 7.2, f"  {label_text}", border=1, fill=fill)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(col_w_pct, 7.2, pct_str, border=1, align="C", fill=fill)
        pdf.set_font("Helvetica", "", 9.5)
        pdf.cell(col_w_detail, 7.2, f"  {detail_str}", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=fill)

    signal = str(rv.get("signal") or "").strip()
    if signal and signal != "unknown":
        pdf.ln(2.5)
        pdf.set_font("Helvetica", "I", 9.5)
        pdf.set_text_color(75, 85, 99)
        pdf.multi_cell(0, 5.2, f"Reading verification note: {_sanitize_pdf_text(signal)}.")

    failed_n = int(parent_metrics.get("failed_count") or 0)
    if failed_n > 0:
        pdf.ln(1.5)
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(75, 85, 99)
        pdf.multi_cell(
            0,
            5.0,
            f"Note: {failed_n} answer(s) could not be automatically scored due to a temporary "
            "model/connection issue and were excluded from the percentages above.",
        )

    pdf.ln(5)

    # Yazılı Ebeveyn Raporu
    _ensure_heading_space(pdf, min_space_mm=32.0)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(20, 107, 94)
    pdf.cell(0, 7, "Written Summary for Parents & Teachers", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_draw_color(183, 228, 216)
    y_line = pdf.get_y()
    pdf.line(pdf.l_margin, y_line, pdf.w - pdf.r_margin, y_line)
    pdf.ln(3)

    _render_markdown_body(pdf, report_text)

    return bytes(pdf.output())
