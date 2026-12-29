"""İlkokul dostu tema CSS, yerel baykuş görselleri, sağ/sol sohbet baloncukları ve saf CSS daire grafikler.

Sıfır dış kaynak: dış font, harici resim, CDN veya Streamlit DOMPurify tarafından kırpılan <svg> kullanılmaz.
"""

from __future__ import annotations

import base64
import html
import io
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import config
from scoring import LEVELS

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

CATEGORY_TITLES: dict[str, str] = {
    "overall": "Overall reading",
    "recall": "Remembering details",
    "comprehension": "Understanding the story",
    "inference": "Reading between the lines",
    "theme_emotion": "Feelings and message",
}

PARENT_RING_TITLES: dict[str, str] = {
    "overall": "Overall Reading & Comprehension",
    "reading_verification": "Book Reading Verification",
    "recall": "Remembering Details",
    "comprehension": "Understanding the Story",
    "inference": "Reading Between the Lines",
    "theme_emotion": "Feelings & Main Idea",
}

# Çocuk dostu, kırmızı ve yargılayıcı dil içermeyen renk/metin eşlemesi (WCAG AA uyumlu)
BAND_STYLES: dict[str, dict[str, str]] = {
    "high": {
        "arc": "#2A9D8F",
        "text": "#146B5E",
        "pill_bg": "#E6F6F3",
        "ring_overall": "Super Reader!",
        "ring_label": "Great job!",
        "caption": "Awesome work!",
        "parent_caption": "Strong",
        "banner": "Awesome reading! You remembered so much about this story.",
    },
    "medium": {
        "arc": "#E9A825",
        "text": "#925800",
        "pill_bg": "#FEF6E2",
        "ring_overall": "Growing Strong!",
        "ring_label": "Nice work!",
        "caption": "Keep going!",
        "parent_caption": "Developing",
        "banner": "Nice work! You picked up lots of great parts from the book.",
    },
    "low": {
        "arc": "#5B8DEF",
        "text": "#2B5EA8",
        "pill_bg": "#EAF2FF",
        "ring_overall": "Keep Exploring!",
        "ring_label": "Good try!",
        "caption": "You've got this!",
        "parent_caption": "Needs support",
        "banner": "Thanks for reading with me! Every story gets clearer when we explore it together.",
    },
    "unscored": {
        "arc": "#CBD5E1",
        "text": "#526071",
        "pill_bg": "#F1F5F9",
        "ring_overall": "Great try!",
        "ring_label": "Not scored yet",
        "caption": "Thanks for reading!",
        "parent_caption": "Not scored",
        "banner": "Thanks for chatting about the book! We couldn't score these answers automatically right now.",
    },
}

_HEX_SUFFIX_RE = re.compile(r"_[0-9a-fA-F]{8}$")
_NON_ALNUM_SEP_RE = re.compile(r"[_-]+")
_FILENAME_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def slugify_filename(title: str, fallback: str = "session") -> str:
    """Kitap başlığından güvenli, küçük harfli ve alt çizgili dosya adı öneki üret."""
    raw = str(title or "").strip().lower()
    raw = raw.replace("'", "").replace("\u2019", "")
    # Türkçe karakterler için temel ASCII eşleme
    for src, dst in (("ğ", "g"), ("ş", "s"), ("ı", "i"), ("ö", "o"), ("ü", "u"), ("ç", "c")):
        raw = raw.replace(src, dst)
    slug = _FILENAME_CLEAN_RE.sub("_", raw).strip("_")
    return slug or fallback


@lru_cache(maxsize=16)
def _load_png_data_uri_cached(path_str: str, max_size: int) -> str:
    """Yerel PNG dosyasını bellek içinde ölçekleyip base64 data URI döndür (disk dosyasına dokunmaz)."""
    path = Path(path_str)
    if not path.is_file():
        return ""
    try:
        raw_bytes = path.read_bytes()
    except OSError:
        return ""

    encoded_bytes = raw_bytes
    if max_size > 0:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(raw_bytes)) as img:
                rgba = img.convert("RGBA")
                rgba.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                buf = io.BytesIO()
                rgba.save(buf, format="PNG", optimize=True)
                encoded_bytes = buf.getvalue()
        except Exception:
            encoded_bytes = raw_bytes

    b64 = base64.b64encode(encoded_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def load_local_image_data_uri(
    filename: str,
    *,
    max_size: int = 96,
    assets_dir: str | Path | None = None,
) -> str:
    """assets/ içindeki yerel PNG görseli için data:image/png;base64,... URI üret; yoksa boş string döner."""
    base_dir = Path(assets_dir) if assets_dir is not None else _ASSETS_DIR
    target = (base_dir / filename).resolve()
    return _load_png_data_uri_cached(str(target), int(max_size))


def render_owl_img_html(
    filename: str = "owl.png",
    *,
    size: int = 44,
    alt: str = "Book Buddy Owl",
    rounded: bool = True,
    assets_dir: str | Path | None = None,
) -> str:
    """Yerel baykuş görselini <img> olarak döndür; dosya yoksa çökmeyen temiz fallback ver."""
    safe_alt = html.escape(alt)
    # Retina 2x netlik için hedef pikselin 2 katı (en az 96, en fazla 192)
    target_px = max(96, min(192, int(size) * 2))
    data_uri = load_local_image_data_uri(filename, max_size=target_px, assets_dir=assets_dir)
    radius = "50%" if rounded else "16px"

    if data_uri:
        return (
            f'<img src="{data_uri}" alt="{safe_alt}" width="{size}" height="{size}" '
            f'style="width:{size}px;height:{size}px;object-fit:contain;display:block;'
            f'border-radius:{radius};flex-shrink:0;" />'
        )

    fallback_font = max(18, int(size * 0.62))
    return (
        f'<span class="mabq-owl-fallback" role="img" aria-label="{safe_alt}" '
        f'style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:{size}px;height:{size}px;font-size:{fallback_font}px;line-height:1;">🦉</span>'
    )


def humanize_slug(slug: str) -> str:
    """Profil başlığı bulunamadığında slug'dan okunaklı kitap başlığı türet."""
    raw = str(slug or "").strip()
    if not raw:
        return "Untitled Book"
    if raw.startswith("up_") and len(raw) > 3:
        raw = raw[3:]
    raw = _HEX_SUFFIX_RE.sub("", raw)
    words = [w for w in _NON_ALNUM_SEP_RE.sub(" ", raw).split() if w]
    if not words:
        return "Untitled Book"
    return " ".join(w.capitalize() for w in words)


def resolve_book_title(
    slug: str,
    profiles_dir: str | Path = Path("data/profiles"),
) -> str:
    """Profil JSON'undaki `title` alanını oku; yoksa slug'dan okunaklı başlık türet."""
    slug_clean = str(slug or "").strip()
    if not slug_clean:
        return "Untitled Book"
    profile_path = Path(profiles_dir) / f"{slug_clean}.json"
    if profile_path.is_file():
        try:
            data = json.loads(profile_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = None
        if isinstance(data, dict):
            title = str(data.get("title") or "").strip()
            if title:
                return title
    return humanize_slug(slug_clean)


def list_ready_books(
    questions_dir: str | Path = Path("data/questions"),
    profiles_dir: str | Path = Path("data/profiles"),
    *,
    hidden_slugs: Iterable[str] | None = None,
    show_all: bool | None = None,
) -> list[dict[str, str]]:
    """Hazır kitapları okunaklı başlıklarıyla listele; ayar açıksa test sürümlerini gizle."""
    q_dir = Path(questions_dir)
    if not q_dir.is_dir():
        return []

    include_all = config.SHOW_ALL_READY_BOOKS if show_all is None else bool(show_all)
    hidden = (
        config.HIDDEN_READY_BOOK_SLUGS
        if hidden_slugs is None
        else frozenset(str(s).strip() for s in hidden_slugs if str(s).strip())
    )

    entries: list[dict[str, str]] = []
    for path in sorted(q_dir.glob("*.json")):
        slug = path.stem
        if not include_all and slug in hidden:
            continue
        title = resolve_book_title(slug, profiles_dir=profiles_dir)
        entries.append({"slug": slug, "title": title, "display_name": title})

    entries.sort(key=lambda item: (item["title"].casefold(), item["slug"]))

    # Aynı başlığa sahip birden fazla görünür kitap varsa slug göstermeden numaralandır
    title_counts: dict[str, int] = {}
    for item in entries:
        key = item["title"].casefold()
        title_counts[key] = title_counts.get(key, 0) + 1

    seen_counts: dict[str, int] = {}
    for item in entries:
        key = item["title"].casefold()
        if title_counts[key] > 1:
            seen_counts[key] = seen_counts.get(key, 0) + 1
            if seen_counts[key] > 1:
                item["display_name"] = f"{item['title']} ({seen_counts[key]})"

    return entries


def build_theme_css() -> str:
    """DOMPurify-güvenli ana tema CSS bloğu (/<[/\\w!]/ içermez; st.html ile güvenle enjekte edilir)."""
    return """
<style>
@keyframes mabqBounce {
    0%, 80%, 100% { transform: translateY(0); opacity: 0.45; }
    40% { transform: translateY(-5px); opacity: 1; }
}

:root {
    --mabq-bg: #FFFDF7;
    --mabq-sand: #F6EFE2;
    --mabq-sidebar: #FAF4E6;
    --mabq-card: #FFFFFF;
    --mabq-border: #E8DFCE;
    --mabq-text: #1F2937;
    --mabq-muted: #4B5563;
    --mabq-primary: #1F7A6F;
    --mabq-primary-hover: #176158;
    --mabq-bot-bg: #EDF8F4;
    --mabq-bot-border: #B7E4D8;
    --mabq-user-bg: #EAF4FF;
    --mabq-user-border: #BBD9FA;
}

/* Yumuşak pastel arka plan (dış URL / CDN yok, yüksek okunabilirlik) */
.stApp {
    background-color: var(--mabq-bg);
    background-image:
        radial-gradient(circle at 6% 12%, rgba(254, 243, 199, 0.55) 0, rgba(254, 243, 199, 0) 24%),
        radial-gradient(circle at 94% 16%, rgba(209, 250, 229, 0.50) 0, rgba(209, 250, 229, 0) 26%),
        radial-gradient(circle at 92% 86%, rgba(224, 242, 254, 0.55) 0, rgba(224, 242, 254, 0) 25%),
        radial-gradient(circle at 8% 84%, rgba(252, 231, 243, 0.42) 0, rgba(252, 231, 243, 0) 24%);
    color: var(--mabq-text);
    font-family: "Trebuchet MS", "Segoe UI", system-ui, -apple-system, sans-serif;
}

.stApp p, .stApp li, .stApp label, .stApp span {
    color: var(--mabq-text);
}

/* Sidebar açıkken de kapalıyken de ortalı sabit maksimum genişlik (Streamlit 1.67 DOM) */
[data-testid="stMainBlockContainer"],
[data-testid="stBottomBlockContainer"] {
    max-width: 760px !important;
    margin-left: auto !important;
    margin-right: auto !important;
}

[data-testid="stMainBlockContainer"] {
    padding-top: 4.5rem;
    padding-bottom: 3rem;
}

/* Sol Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--mabq-sidebar);
    border-right: 2px solid var(--mabq-border);
}

[data-testid="stSidebarContent"] {
    display: flex;
    flex-direction: column;
}

[data-testid="stSidebarUserContent"] {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}

[data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] {
    flex: 1 1 auto;
    display: flex;
    flex-direction: column;
}

/* En alta yaslı Save session locally kaydırmalı anahtarı */
[data-testid="stSidebarUserContent"] > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:has(input[role="switch"]) {
    margin-top: auto;
    padding-top: 12px;
    border-top: 1px solid var(--mabq-border);
}

/* Açık (sağa kaydırılmış): canlı teal/yeşil ray ve koyu okunaklı etiket */
[data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected]:has(input[role="switch"]) > div:not([data-testid="stWidgetLabel"]) {
    background-color: #1F7A6F !important;
}

[data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected]:has(input[role="switch"]) > div:not([data-testid="stWidgetLabel"]) > div {
    background-color: #FFFFFF !important;
}

[data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected]:has(input[role="switch"]) [data-testid="stWidgetLabel"] p {
    color: #146B5E !important;
    font-weight: 700;
}

/* Kapalı (sola kaydırılmış): sönük gri ray ve soluk/pasif etiket */
[data-testid="stSidebar"] [data-testid="stCheckbox"] label:not([data-selected]):has(input[role="switch"]) > div:not([data-testid="stWidgetLabel"]) {
    background-color: #CBD5E1 !important;
}

[data-testid="stSidebar"] [data-testid="stCheckbox"] label:not([data-selected]):has(input[role="switch"]) > div:not([data-testid="stWidgetLabel"]) > div {
    background-color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-testid="stCheckbox"] label:not([data-selected]):has(input[role="switch"]) [data-testid="stWidgetLabel"] p {
    color: #6B7280 !important;
    opacity: 0.78;
    font-weight: 600;
}

/* Kilitli (quiz veya önizleme sırasında disabled) durumunda hafif soluklaştırma */
[data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-disabled]:has(input[role="switch"]) {
    opacity: 0.72;
}

[data-testid="stSidebar"] .stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background-color: #EFE6D3;
    padding: 4px;
    border-radius: 12px;
}

[data-testid="stSidebar"] .stTabs [data-baseweb="tab"] {
    padding: 6px 10px;
    font-size: 0.9rem;
    font-weight: 700;
    border-radius: 9px;
}

.mabq-sidebar-brand {
    background: linear-gradient(135deg, #FFF8E7 0%, #EDF8F4 100%);
    border: 1.5px solid var(--mabq-border);
    border-radius: 16px;
    padding: 12px 14px;
    margin-bottom: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
}

.mabq-sidebar-brand-title {
    font-size: 1.12rem;
    font-weight: 800;
    color: var(--mabq-text);
    margin: 0;
}

/* Karşılama başlık kartı */
.mabq-hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #FFF8E7 0%, #EDF8F4 100%);
    border: 2px solid var(--mabq-border);
    border-radius: 22px;
    padding: 16px 22px;
    margin-bottom: 12px;
    box-shadow: 0 4px 14px rgba(31, 41, 55, 0.05);
}

.mabq-hero-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 14px;
}

.mabq-hero-left {
    display: flex;
    align-items: center;
    gap: 14px;
}

.mabq-hero-title {
    margin: 0;
    font-size: 1.75rem;
    font-weight: 800;
    color: var(--mabq-text);
    letter-spacing: -0.01em;
}

.mabq-hero-sub {
    margin: 4px 0 0 0;
    font-size: 0.95rem;
    color: var(--mabq-muted);
}

.mabq-hero-deco {
    font-size: 1.25rem;
    letter-spacing: 0.22rem;
    opacity: 0.88;
    user-select: none;
    white-space: nowrap;
}

.mabq-welcome-card {
    background-color: var(--mabq-card);
    border: 2px dashed #CFE2DA;
    border-radius: 22px;
    padding: 28px 24px;
    margin-top: 14px;
    text-align: center;
    box-shadow: 0 3px 12px rgba(31, 41, 55, 0.04);
}

.mabq-welcome-owl {
    display: flex;
    justify-content: center;
    margin-bottom: 12px;
}

.mabq-welcome-title {
    margin: 0 0 6px 0;
    font-size: 1.3rem;
    font-weight: 800;
    color: var(--mabq-text);
}

.mabq-welcome-text {
    margin: 0;
    font-size: 1rem;
    color: var(--mabq-muted);
}

.mabq-welcome-stickers {
    margin-top: 14px;
    font-size: 1.15rem;
    letter-spacing: 0.45rem;
    opacity: 0.8;
    user-select: none;
}

.mabq-preview-bar {
    background-color: #FEF6E2;
    border: 2px dashed #E9A825;
    border-radius: 14px;
    padding: 10px 14px;
    margin-bottom: 12px;
    font-size: 0.92rem;
    color: var(--mabq-text);
}

/* Butonlar ve dosya yükleme */
.stButton > button, .stDownloadButton > button {
    border-radius: 14px;
    font-weight: 700;
    padding: 0.48rem 1rem;
    border: 1.5px solid var(--mabq-border);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}

.stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
    background-color: var(--mabq-primary);
    color: #FFFFFF;
    border-color: var(--mabq-primary);
}

.stButton > button[kind="primary"] *, .stDownloadButton > button[kind="primary"] * {
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
    background-color: var(--mabq-primary-hover);
    border-color: var(--mabq-primary-hover);
}

[data-testid="stFileUploader"] section {
    background-color: var(--mabq-card);
    border: 2px dashed #94B8B0;
    border-radius: 14px;
    padding: 10px;
}

/* Quiz ilerleme çubuğu (sayfa kaydırılırken üstte sabit kalır) */
[data-testid="stElementContainer"]:has(.mabq-quiz-bar) {
    position: sticky;
    top: 3.75rem;
    z-index: 90;
    background-color: var(--mabq-bg);
    padding-top: 4px;
    padding-bottom: 4px;
}

.mabq-quiz-bar {
    background-color: var(--mabq-card);
    border: 2px solid var(--mabq-border);
    border-radius: 16px;
    padding: 12px 16px;
    margin: 4px 0 8px 0;
    box-shadow: 0 4px 12px rgba(31, 41, 55, 0.07);
}

.mabq-quiz-bar-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 8px;
}

.mabq-quiz-book {
    font-size: 1.06rem;
    font-weight: 800;
    color: var(--mabq-text);
}

.mabq-quiz-step {
    font-size: 0.9rem;
    font-weight: 700;
    color: #146B5E;
    background-color: #E6F6F3;
    padding: 3px 11px;
    border-radius: 999px;
}

.mabq-quiz-track {
    width: 100%;
    height: 10px;
    background-color: #EDE6D6;
    border-radius: 999px;
    overflow: hidden;
}

.mabq-quiz-fill {
    height: 100%;
    background: linear-gradient(90deg, #2A9D8F 0%, #52B788 100%);
    border-radius: 999px;
}

/* Sağ/Sol baykuşlu sohbet baloncukları */
.mabq-chat-row {
    display: flex;
    align-items: flex-end;
    gap: 10px;
    margin: 10px 0;
    width: 100%;
}

.mabq-chat-row-bot {
    justify-content: flex-start;
}

.mabq-chat-row-user {
    justify-content: flex-end;
}

.mabq-chat-avatar {
    width: 46px;
    height: 46px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    overflow: hidden;
    box-shadow: 0 2px 6px rgba(31, 41, 55, 0.08);
    user-select: none;
}

.mabq-chat-avatar-bot {
    background-color: #DCF4EC;
    border: 2px solid #9AD8C6;
    padding: 2px;
}

.mabq-chat-avatar-user {
    background-color: #DCEEFF;
    border: 2px solid #9BC4F5;
    font-size: 1.35rem;
}

.mabq-chat-bubble {
    max-width: 75%;
    padding: 12px 16px;
    border-radius: 18px;
    line-height: 1.5;
    font-size: 1rem;
    color: var(--mabq-text);
    box-shadow: 0 2px 8px rgba(31, 41, 55, 0.06);
    word-wrap: break-word;
}

.mabq-chat-bubble-bot {
    background-color: var(--mabq-bot-bg);
    border: 1.5px solid var(--mabq-bot-border);
    border-bottom-left-radius: 6px;
}

.mabq-chat-bubble-user {
    background-color: var(--mabq-user-bg);
    border: 1.5px solid var(--mabq-user-border);
    border-bottom-right-radius: 6px;
}

.mabq-chat-sender {
    font-size: 0.78rem;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    margin-bottom: 4px;
}

.mabq-chat-sender-bot {
    color: #146B5E;
}

.mabq-chat-sender-user {
    color: #2B5EA8;
    text-align: right;
}

.mabq-chat-text {
    color: var(--mabq-text);
}

/* Düşünme animasyonu (zıplayan 3 nokta) */
.mabq-thinking-wrap {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    color: #146B5E;
    font-weight: 700;
    font-size: 0.96rem;
}

.mabq-thinking-dots {
    display: inline-flex;
    align-items: center;
    gap: 4px;
}

.mabq-thinking-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background-color: #2A9D8F;
    display: inline-block;
    animation: mabqBounce 1.2s infinite ease-in-out;
}

.mabq-thinking-dot:nth-child(2) {
    animation-delay: 0.18s;
}

.mabq-thinking-dot:nth-child(3) {
    animation-delay: 0.36s;
}

/* Çocuk görünümü: 1 + 2 + 2 saf CSS daire grafik panosu */
.mabq-report-shell {
    background-color: var(--mabq-card);
    border: 2px solid var(--mabq-border);
    border-radius: 22px;
    padding: 20px 20px 24px 20px;
    margin: 12px 0 16px 0;
    box-shadow: 0 4px 14px rgba(31, 41, 55, 0.06);
}

.mabq-report-header {
    text-align: center;
    background: linear-gradient(135deg, #FFF7E0 0%, #EAF8F4 100%);
    border-radius: 16px;
    padding: 16px 18px;
    margin-bottom: 18px;
    border: 1.5px solid var(--mabq-border);
}

.mabq-report-kicker {
    font-size: 0.9rem;
    font-weight: 700;
    color: #146B5E;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    margin: 0 0 4px 0;
}

.mabq-report-book {
    font-size: 1.4rem;
    font-weight: 800;
    color: var(--mabq-text);
    margin: 0 0 6px 0;
}

.mabq-report-encourage {
    font-size: 1.02rem;
    color: var(--mabq-text);
    margin: 0;
}

.mabq-child-row-1 {
    display: flex;
    justify-content: center;
    margin-bottom: 16px;
}

.mabq-child-row-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    max-width: 560px;
    margin: 0 auto 14px auto;
}

.mabq-child-row-2:last-child {
    margin-bottom: 0;
}

.mabq-ring-card {
    background-color: #FFFDF9;
    border: 1.5px solid var(--mabq-border);
    border-radius: 18px;
    padding: 16px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    min-width: 0;
    box-sizing: border-box;
}

.mabq-ring-card-overall {
    width: 260px;
    max-width: 100%;
    background-color: #FFFFFF;
    border: 2px solid #CFE8E1;
    padding: 18px 24px;
}

/* Saf CSS halka (conic-gradient + iç beyaz maske) */
.mabq-css-ring {
    position: relative;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: inset 0 0 0 1px rgba(31, 41, 55, 0.04);
    flex-shrink: 0;
}

.mabq-css-ring-inner {
    border-radius: 50%;
    background-color: #FFFFFF;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 6px;
    box-sizing: border-box;
    box-shadow: 0 1px 4px rgba(31, 41, 55, 0.06);
}

.mabq-css-ring-value {
    font-weight: 800;
    line-height: 1.15;
}

.mabq-css-ring-pts {
    font-weight: 700;
    line-height: 1.15;
    margin-top: 2px;
    color: #4B5563;
}

.mabq-ring-title {
    margin: 10px 0 6px 0;
    font-size: 0.96rem;
    font-weight: 800;
    color: var(--mabq-text);
    line-height: 1.25;
}

.mabq-ring-pill {
    display: inline-block;
    font-size: 0.8rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
}

/* Ebeveyn/Öğretmen 1 + 3 + 2 Animasyonlu Yüzdelik Daire Panosu */
.mabq-parent-shell {
    background-color: #FFFDF9;
    border: 1.5px solid var(--mabq-border);
    border-radius: 18px;
    padding: 16px 14px 18px 14px;
    margin: 8px 0 16px 0;
}

.mabq-parent-heading {
    text-align: center;
    font-size: 1.02rem;
    font-weight: 800;
    color: #146B5E;
    margin: 0 0 14px 0;
}

.mabq-parent-row-1 {
    display: flex;
    justify-content: center;
    margin-bottom: 14px;
}

.mabq-parent-row-3 {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 12px;
}

.mabq-parent-row-2 {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px;
    max-width: 440px;
    margin: 0 auto;
}

.mabq-parent-card {
    background-color: #FFFFFF;
    border: 1.5px solid var(--mabq-border);
    border-radius: 16px;
    padding: 12px 8px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    min-width: 0;
    box-sizing: border-box;
}

.mabq-parent-card-overall {
    width: 280px;
    max-width: 100%;
    border: 2px solid #B7E4D8;
    padding: 14px 20px;
}

.mabq-parent-sub {
    margin-top: 4px;
    font-size: 0.76rem;
    color: var(--mabq-muted);
}

@media (max-width: 640px) {
    .mabq-child-row-2,
    .mabq-parent-row-3,
    .mabq-parent-row-2 {
        grid-template-columns: 1fr;
    }
    .mabq-chat-bubble {
        max-width: 86%;
    }
    .mabq-hero-deco {
        display: none;
    }
}
</style>
""".strip()


def build_ring_animation_css() -> str:
    """Ebeveyn halka 0% -> hedef % animasyonu için izole <style> bloğu (st.markdown için boş satırsız/girintisiz)."""
    return (
        "<style>"
        "@property --mabq-p{syntax:'<angle>';inherits:false;initial-value:0deg;}"
        "@keyframes mabqFillRing{from{--mabq-p:0deg;}to{--mabq-p:var(--mabq-target-deg);}}"
        "@supports (background: conic-gradient(red 0deg, blue 1deg)){"
        "[data-testid=\"stExpanderDetails\"]:not([inert]) .mabq-parent-ring-animated,"
        "details[open] .mabq-parent-ring-animated{"
        "--mabq-p:var(--mabq-target-deg);"
        "background:conic-gradient(var(--mabq-arc-color) 0deg var(--mabq-p),#E8E2D5 var(--mabq-p) 360deg) !important;"
        "animation:mabqFillRing 1.1s cubic-bezier(0.22,1,0.36,1) forwards;"
        "}"
        "}"
        "</style>"
    )


def build_sidebar_brand_html() -> str:
    """Sol sidebar üstünde yerel baykuş görselli sade Book Buddy başlığı."""
    owl_html = render_owl_img_html("owl.png", size=44, alt="Book Buddy Owl", rounded=True)
    return (
        '<div class="mabq-sidebar-brand" style="display:flex;align-items:center;justify-content:center;gap:10px;">'
        f"{owl_html}"
        '<p class="mabq-sidebar-brand-title" style="margin:0;">Book Buddy</p>'
        "</div>"
    )


def build_hero_html() -> str:
    """Tüm ekranların üstünde görünen yerel baykuşlu Book Buddy başlık kartı."""
    owl_html = render_owl_img_html("owl.png", size=58, alt="Book Buddy Owl", rounded=True)
    return (
        '<div class="mabq-hero">'
        '<div class="mabq-hero-row" style="display:flex;align-items:center;justify-content:space-between;gap:14px;">'
        '<div class="mabq-hero-left" style="display:flex;align-items:center;gap:14px;">'
        f"{owl_html}"
        "<div>"
        '<h1 class="mabq-hero-title">Book Buddy</h1>'
        '<p class="mabq-hero-sub">Pick a story from the left sidebar or upload your own, then let\'s chat about what you read!</p>'
        "</div>"
        "</div>"
        '<div class="mabq-hero-deco" aria-hidden="true">☁️ ⭐ 📖 🌸</div>'
        "</div>"
        "</div>"
    )


def build_welcome_empty_state_html() -> str:
    """Henüz bir quiz oturumu başlatılmadığında ana alanda gösterilen yerel baykuşlu karşılama kartı."""
    owl_html = render_owl_img_html("owl.png", size=112, alt="Book Buddy Owl", rounded=False)
    return (
        '<div class="mabq-welcome-card">'
        f'<div class="mabq-welcome-owl" style="display:flex;justify-content:center;margin-bottom:12px;">{owl_html}</div>'
        '<h2 class="mabq-welcome-title">Ready for a reading adventure?</h2>'
        '<p class="mabq-welcome-text">'
        "Choose a book from <strong>Ready Books</strong> or upload a TXT/PDF story in the left sidebar, "
        "then click <strong>Start session</strong>!"
        "</p>"
        '<div class="mabq-welcome-stickers" aria-hidden="true">📖 ☁️ ⭐ 🍃 🌸</div>'
        "</div>"
    )


def build_quiz_progress_html(current_idx: int, total: int, book_title: str) -> str:
    """Quiz ekranında kitap başlığını ve kaçıncı soruda olunduğunu gösteren ilerleme kartı."""
    safe_title = html.escape(str(book_title or "Your Story"))
    total_safe = max(1, int(total))
    step_num = max(1, min(total_safe, int(current_idx) + 1))
    width_pct = round((step_num / total_safe) * 100, 1)
    return (
        '<div class="mabq-quiz-bar">'
        '<div class="mabq-quiz-bar-top" style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px;">'
        f'<span class="mabq-quiz-book">📖 {safe_title}</span>'
        f'<span class="mabq-quiz-step">Question {step_num} of {total_safe}</span>'
        "</div>"
        '<div class="mabq-quiz-track" style="width:100%;height:10px;background-color:#EDE6D6;border-radius:999px;overflow:hidden;">'
        f'<div class="mabq-quiz-fill" style="width:{width_pct}%;height:100%;background:linear-gradient(90deg,#2A9D8F 0%,#52B788 100%);border-radius:999px;"></div>'
        "</div>"
        "</div>"
    )


def render_chat_bubble_html(role: str, text: str) -> str:
    """Book Buddy (solda, yeşil, owl.png) veya çocuk (sağda, mavi, 🧒) için sohbet baloncuğu."""
    is_user = str(role).strip().lower() == "user"
    safe_text = html.escape(str(text or "")).replace("\r\n", "\n").replace("\n", "<br>")

    if is_user:
        return (
            '<div class="mabq-chat-row mabq-chat-row-user" '
            'style="display:flex;align-items:flex-end;justify-content:flex-end;gap:10px;margin:10px 0;width:100%;">'
            '<div class="mabq-chat-bubble mabq-chat-bubble-user" '
            'style="max-width:75%;padding:12px 16px;border-radius:18px;border-bottom-right-radius:6px;'
            'background-color:#EAF4FF;border:1.5px solid #BBD9FA;box-shadow:0 2px 8px rgba(31,41,55,0.06);">'
            '<div class="mabq-chat-sender mabq-chat-sender-user" style="text-align:right;color:#2B5EA8;">You</div>'
            f'<div class="mabq-chat-text">{safe_text}</div>'
            "</div>"
            '<div class="mabq-chat-avatar mabq-chat-avatar-user" aria-hidden="true" '
            'style="width:46px;height:46px;border-radius:50%;display:flex;align-items:center;'
            'justify-content:center;background:#DCEEFF;border:2px solid #9BC4F5;flex-shrink:0;">🧒</div>'
            "</div>"
        )

    owl_avatar = render_owl_img_html("owl.png", size=40, alt="Book Buddy", rounded=True)
    return (
        '<div class="mabq-chat-row mabq-chat-row-bot" '
        'style="display:flex;align-items:flex-end;justify-content:flex-start;gap:10px;margin:10px 0;width:100%;">'
        '<div class="mabq-chat-avatar mabq-chat-avatar-bot" '
        'style="width:46px;height:46px;border-radius:50%;display:flex;align-items:center;'
        f'justify-content:center;background:#DCF4EC;border:2px solid #9AD8C6;flex-shrink:0;overflow:hidden;">{owl_avatar}</div>'
        '<div class="mabq-chat-bubble mabq-chat-bubble-bot" '
        'style="max-width:75%;padding:12px 16px;border-radius:18px;border-bottom-left-radius:6px;'
        'background-color:#EDF8F4;border:1.5px solid #B7E4D8;box-shadow:0 2px 8px rgba(31,41,55,0.06);">'
        '<div class="mabq-chat-sender mabq-chat-sender-bot" style="color:#146B5E;">Book Buddy</div>'
        f'<div class="mabq-chat-text">{safe_text}</div>'
        "</div>"
        "</div>"
    )


def render_thinking_bubble_html(message: str = "Book Buddy is thinking...") -> str:
    """Model yanıt üretirken sol tarafta owl_thinking.png + zıplayan 3 noktalı düşünme balonu."""
    safe_msg = html.escape(str(message or "Book Buddy is thinking..."))
    thinking_owl = render_owl_img_html(
        "owl_thinking.png", size=42, alt="Book Buddy thinking", rounded=True
    )
    return (
        '<div class="mabq-chat-row mabq-chat-row-bot" '
        'style="display:flex;align-items:flex-end;justify-content:flex-start;gap:10px;margin:10px 0;width:100%;">'
        '<div class="mabq-chat-avatar mabq-chat-avatar-bot" '
        'style="width:46px;height:46px;border-radius:50%;display:flex;align-items:center;'
        f'justify-content:center;background:#DCF4EC;border:2px solid #9AD8C6;flex-shrink:0;overflow:hidden;">{thinking_owl}</div>'
        '<div class="mabq-chat-bubble mabq-chat-bubble-bot" '
        'style="max-width:75%;padding:12px 16px;border-radius:18px;border-bottom-left-radius:6px;'
        'background-color:#EDF8F4;border:1.5px solid #B7E4D8;box-shadow:0 2px 8px rgba(31,41,55,0.06);">'
        '<div class="mabq-chat-sender mabq-chat-sender-bot" style="color:#146B5E;">Book Buddy</div>'
        '<div class="mabq-thinking-wrap" style="display:inline-flex;align-items:center;gap:8px;color:#146B5E;font-weight:700;">'
        f"<span>{safe_msg}</span>"
        '<span class="mabq-thinking-dots" aria-hidden="true">'
        '<span class="mabq-thinking-dot"></span>'
        '<span class="mabq-thinking-dot"></span>'
        '<span class="mabq-thinking-dot"></span>'
        "</span>"
        "</div>"
        "</div>"
        "</div>"
    )


def render_score_ring_html(
    title: str,
    score_text: str,
    ratio: float,
    band: str,
    *,
    size: int = 124,
    is_overall: bool = False,
) -> str:
    """Çocuk görünümü için saf HTML+CSS içi boş daire (sıfır sayı ve sıfır yüzde; yalnızca cesaretlendirici metin)."""
    del score_text  # Çocuk ekranında sayısal oran/yüzde gösterilmez
    style = BAND_STYLES.get(band, BAND_STYLES["unscored"])
    inner_label = style["ring_overall"] if is_overall else style["ring_label"]

    safe_title = html.escape(title)
    safe_inner = html.escape(inner_label)
    safe_caption = html.escape(style["caption"])
    aria_label = html.escape(f"{title}: {inner_label}")

    thickness = 14 if is_overall else 12
    inner_size = max(56, size - (thickness * 2))

    if band == "unscored":
        ring_bg = "#E8E2D5"
    else:
        clamped = max(0.0, min(1.0, float(ratio)))
        # 0 puan alan çocuğa boş halka yerine yumuşak mavi başlangıç yayı göster
        visual_ratio = 0.12 if clamped == 0.0 else max(0.12, clamped)
        deg = round(visual_ratio * 360.0, 1)
        ring_bg = f"conic-gradient({style['arc']} 0deg {deg}deg, #E8E2D5 {deg}deg 360deg)"

    font_size = 16 if is_overall else 13
    card_cls = "mabq-ring-card mabq-ring-card-overall" if is_overall else "mabq-ring-card"

    return (
        f'<div class="{card_cls}" style="min-width:0;box-sizing:border-box;">'
        f'<div class="mabq-css-ring" role="img" aria-label="{aria_label}" '
        f'style="width:{size}px;height:{size}px;border-radius:50%;display:flex;align-items:center;'
        f'justify-content:center;background:{ring_bg};">'
        f'<div class="mabq-css-ring-inner" '
        f'style="width:{inner_size}px;height:{inner_size}px;border-radius:50%;background:#FFFFFF;'
        f'display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:8px;box-sizing:border-box;">'
        f'<span class="mabq-css-ring-value" style="font-size:{font_size}px;color:{style["text"]};font-weight:800;line-height:1.18;">'
        f"{safe_inner}</span>"
        "</div>"
        "</div>"
        f'<div class="mabq-ring-title">{safe_title}</div>'
        f'<span class="mabq-ring-pill" style="background:{style["pill_bg"]};color:{style["text"]};">'
        f"{safe_caption}</span>"
        "</div>"
    )


def build_report_dashboard_html(rings: dict, book_title: str = "") -> str:
    """Çocuk görünümü için 1 + 2 + 2 yerleşimli, sıfır sayılı ve sıfır yüzdeli cesaretlendirici pano."""
    overall = rings.get("overall") or {
        "score_text": "Not scored",
        "ratio": 0.0,
        "band": "unscored",
    }
    overall_band = overall.get("band", "unscored")
    overall_style = BAND_STYLES.get(overall_band, BAND_STYLES["unscored"])

    safe_book = html.escape(str(book_title or "Your Story"))
    safe_banner = html.escape(overall_style["banner"])

    overall_card = render_score_ring_html(
        CATEGORY_TITLES["overall"],
        overall.get("score_text", "Not scored"),
        overall.get("ratio", 0.0),
        overall_band,
        size=152,
        is_overall=True,
    )

    levels = rings.get("levels") or {}

    def _level_card(lv: str) -> str:
        entry = levels.get(lv) or {
            "score_text": "Not scored",
            "ratio": 0.0,
            "band": "unscored",
        }
        return render_score_ring_html(
            CATEGORY_TITLES[lv],
            entry.get("score_text", "Not scored"),
            entry.get("ratio", 0.0),
            entry.get("band", "unscored"),
            size=124,
            is_overall=False,
        )

    row2_html = _level_card("recall") + _level_card("comprehension")
    row3_html = _level_card("inference") + _level_card("theme_emotion")

    return (
        '<div class="mabq-report-shell">'
        '<div class="mabq-report-header">'
        '<p class="mabq-report-kicker">★ Reading Adventure Complete ★</p>'
        f'<h2 class="mabq-report-book">{safe_book}</h2>'
        f'<p class="mabq-report-encourage">{safe_banner}</p>'
        "</div>"
        f'<div class="mabq-child-row-1" style="display:flex;justify-content:center;margin-bottom:16px;">{overall_card}</div>'
        '<div class="mabq-child-row-2" '
        f'style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;max-width:560px;margin:0 auto 14px auto;">{row2_html}</div>'
        '<div class="mabq-child-row-2" '
        f'style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px;max-width:560px;margin:0 auto;">{row3_html}</div>'
        "</div>"
    )


def render_parent_percent_ring_html(
    title: str,
    entry: dict,
    *,
    size: int = 114,
    is_overall: bool = False,
) -> str:
    """Ebeveyn görünümü için animasyonlu + statik fallback'li donut halka (içte yüzde + puan oranı alt alta)."""
    band = str(entry.get("band") or "unscored")
    style = BAND_STYLES.get(band, BAND_STYLES["unscored"])
    pct = entry.get("percent")
    pct_text = str(entry.get("percent_text") or "Not scored")

    safe_title = html.escape(title)
    safe_pct = html.escape(pct_text)

    points = entry.get("points")
    max_points = entry.get("max_points")
    pts_text = (
        f"{points}/{max_points} pts"
        if pct is not None and points is not None and max_points
        else ""
    )
    aria_suffix = f"{pct_text} ({pts_text})" if pts_text else pct_text
    aria_label = html.escape(f"{title}: {aria_suffix}")

    thickness = 14 if is_overall else 11
    inner_size = max(56, size - (thickness * 2))

    if pct is None or band == "unscored":
        ring_cls = "mabq-css-ring"
        ring_style = (
            f"width:{size}px;height:{size}px;border-radius:50%;display:flex;"
            "align-items:center;justify-content:center;background:#E8E2D5;"
        )
        font_size = 13 if is_overall else 11
    else:
        clamped_pct = max(0, min(100, int(pct)))
        deg = round((clamped_pct / 100.0) * 360.0, 1)
        ring_cls = "mabq-css-ring mabq-parent-ring-animated"
        ring_style = (
            f"width:{size}px;height:{size}px;border-radius:50%;display:flex;"
            "align-items:center;justify-content:center;"
            f"--mabq-target-deg:{deg}deg;--mabq-arc-color:{style['arc']};"
            f"background:conic-gradient({style['arc']} 0deg {deg}deg, #E8E2D5 {deg}deg 360deg);"
        )
        font_size = 24 if is_overall else 19

    pts_font = 12 if is_overall else 10
    pts_inner_html = (
        f'<span class="mabq-css-ring-pts" style="font-size:{pts_font}px;color:#4B5563;font-weight:700;margin-top:2px;">'
        f"{html.escape(pts_text)}</span>"
        if pts_text
        else ""
    )

    card_cls = "mabq-parent-card mabq-parent-card-overall" if is_overall else "mabq-parent-card"
    # Puan oranı halka içinde yer aldığı için dışta tekrar basılmaz; yalnızca 1 soruluk ön uyarı notu korunur
    sub_html = (
        '<div class="mabq-parent-sub">1 question</div>'
        if entry.get("low_confidence")
        else ""
    )

    return (
        f'<div class="{card_cls}" style="min-width:0;box-sizing:border-box;">'
        f'<div class="{ring_cls}" role="img" aria-label="{aria_label}" style="{ring_style}">'
        f'<div class="mabq-css-ring-inner" '
        f'style="width:{inner_size}px;height:{inner_size}px;border-radius:50%;background:#FFFFFF;'
        f'display:flex;flex-direction:column;align-items:center;justify-content:center;text-align:center;padding:4px;box-sizing:border-box;">'
        f'<span class="mabq-css-ring-value" style="font-size:{font_size}px;color:{style["text"]};font-weight:800;line-height:1.1;">'
        f"{safe_pct}</span>"
        f"{pts_inner_html}"
        "</div>"
        "</div>"
        f'<div class="mabq-ring-title">{safe_title}</div>'
        f'<span class="mabq-ring-pill" style="background:{style["pill_bg"]};color:{style["text"]};">'
        f"{html.escape(style['parent_caption'])}</span>"
        f"{sub_html}"
        "</div>"
    )


def build_parent_rings_dashboard_html(parent_metrics: dict) -> str:
    """Ebeveyn/öğretmen bölümü için 1 + 3 + 2 yerleşimli animasyonlu yüzdelik daire panosu."""
    overall = parent_metrics.get("overall") or {
        "percent": None,
        "percent_text": "Not scored",
        "band": "unscored",
    }
    rv = parent_metrics.get("reading_verification") or {
        "percent": None,
        "percent_text": "Not scored",
        "band": "unscored",
        "signal": "unknown",
    }
    levels = parent_metrics.get("levels") or {}

    def _lv(name: str) -> dict:
        return levels.get(name) or {"percent": None, "percent_text": "Not scored", "band": "unscored"}

    overall_card = render_parent_percent_ring_html(
        PARENT_RING_TITLES["overall"],
        overall,
        size=148,
        is_overall=True,
    )

    row2_cards = (
        render_parent_percent_ring_html(
            PARENT_RING_TITLES["reading_verification"], rv, size=114, is_overall=False
        )
        + render_parent_percent_ring_html(
            PARENT_RING_TITLES["recall"], _lv("recall"), size=114, is_overall=False
        )
        + render_parent_percent_ring_html(
            PARENT_RING_TITLES["comprehension"], _lv("comprehension"), size=114, is_overall=False
        )
    )

    row3_cards = (
        render_parent_percent_ring_html(
            PARENT_RING_TITLES["inference"], _lv("inference"), size=114, is_overall=False
        )
        + render_parent_percent_ring_html(
            PARENT_RING_TITLES["theme_emotion"], _lv("theme_emotion"), size=114, is_overall=False
        )
    )

    return (
        '<div class="mabq-parent-shell">'
        '<div class="mabq-parent-heading">Parent &amp; Teacher Score Breakdown</div>'
        f'<div class="mabq-parent-row-1" style="display:flex;justify-content:center;margin-bottom:14px;">{overall_card}</div>'
        '<div class="mabq-parent-row-3" '
        f'style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-bottom:12px;">{row2_cards}</div>'
        '<div class="mabq-parent-row-2" '
        f'style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;max-width:440px;margin:0 auto;">{row3_cards}</div>'
        "</div>"
    )
