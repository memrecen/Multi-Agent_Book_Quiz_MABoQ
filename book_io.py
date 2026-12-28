"""TXT ve metin katmanlı PDF dosyalarından metin çıkarma yardımcıları (OCR yok)."""

from __future__ import annotations

import io
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset({".txt", ".pdf"})
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB üst sınır
MIN_PDF_ALPHA_CHARS = 20
MIN_PDF_WORDS = 10


def _normalize_newlines(text: str) -> str:
    """Satır sonlarını LF biçimine normalize et."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _has_readable_text(text: str, *, min_alpha: int, min_words: int) -> bool:
    """Çıkarılan metinde en az belirlenen harf ve kelime sayısı olup olmadığını kontrol et."""
    stripped = text.strip()
    if not stripped:
        return False
    alpha_chars = sum(1 for ch in stripped if ch.isalpha())
    words = len(stripped.split())
    return alpha_chars >= min_alpha and words >= min_words


def _extract_pdf_text(data: bytes) -> str:
    """Metin katmanı içeren PDF baytlarından sayfa metinlerini çıkar; taranmış PDF'te hata ver."""
    try:
        from pypdf import PdfReader
    except ImportError as err:
        raise RuntimeError(
            "PDF support requires 'pypdf'. Install it with: pip install pypdf"
        ) from err

    try:
        reader = PdfReader(io.BytesIO(data))
    except Exception as err:
        raise ValueError(
            f"Could not read the PDF file (it may be corrupted or invalid): {err}"
        ) from err

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception:
            decrypted = 0
        if not decrypted:
            raise ValueError(
                "This PDF is password-protected/encrypted and cannot be read."
            )

    page_texts: list[str] = []
    for page in reader.pages:
        try:
            extracted = page.extract_text() or ""
        except Exception as err:
            raise ValueError(
                f"Failed to extract text from a page in this PDF: {err}"
            ) from err
        cleaned = extracted.strip()
        if cleaned:
            page_texts.append(cleaned)

    full_text = _normalize_newlines("\n\n".join(page_texts)).strip()
    if not _has_readable_text(
        full_text, min_alpha=MIN_PDF_ALPHA_CHARS, min_words=MIN_PDF_WORDS
    ):
        raise ValueError(
            "No readable text could be extracted from this PDF (it may be a scanned or "
            "image-only PDF). OCR is not supported; please upload a text-based PDF or a TXT file."
        )
    return full_text


def _extract_txt_text(data: bytes) -> str:
    """TXT baytlarını UTF-8 (BOM dahil) veya cp1254 ile çöz."""
    text: str | None = None
    for encoding in ("utf-8-sig", "cp1254"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(
            "Could not decode the TXT file. Please save it as UTF-8 and try again."
        )
    cleaned = _normalize_newlines(text).strip()
    if not cleaned:
        raise ValueError("The TXT file is empty and contains no readable text.")
    return cleaned


def extract_text_from_bytes(filename: str, data: bytes) -> str:
    """Yüklenen TXT veya metinli PDF dosyasının baytlarından metin çıkar."""
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext or '(none)'}'. Please upload a .txt or .pdf file."
        )
    if not data:
        raise ValueError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        mb = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise ValueError(f"File is too large (maximum allowed size is {mb} MB).")

    if ext == ".pdf":
        return _extract_pdf_text(data)
    return _extract_txt_text(data)


def extract_text_from_path(book_path: str | Path) -> str:
    """Diskteki TXT veya metinli PDF dosyasından metin çıkar."""
    path = Path(book_path)
    if not path.exists():
        raise ValueError(f"Book file not found: {path}")
    ext = path.suffix.lower()
    if ext == ".pdf":
        return _extract_pdf_text(path.read_bytes())
    # Mevcut .txt akışı ile geriye dönük uyumluluğu koru (utf-8-sig + cp1254)
    return _extract_txt_text(path.read_bytes())
