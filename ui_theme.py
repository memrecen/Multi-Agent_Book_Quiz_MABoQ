"""İlkokul dostu tema CSS, inline SVG daire grafikleri ve okunaklı kitap başlığı yardımcıları.

Sıfır yeni bağımlılık: dış font, harici resim veya CDN kullanılmaz.
"""

from __future__ import annotations

import html
import json
import math
import re
from pathlib import Path
from typing import Iterable

import config
from scoring import LEVELS

CATEGORY_TITLES: dict[str, str] = {
    "overall": "Overall reading",
    "recall": "Remembering details",
    "comprehension": "Understanding the story",
    "inference": "Reading between the lines",
    "theme_emotion": "Feelings and message",
}

# Çocuk dostu, kırmızı ve yargılayıcı dil içermeyen renk/metin eşlemesi (WCAG AA doğrulandı)
BAND_STYLES: dict[str, dict[str, str]] = {
    "high": {
        "arc": "#2A9D8F",
        "text": "#146B5E",
        "pill_bg": "#E6F6F3",
        "caption": "Great job!",
        "banner": "Awesome reading! You remembered so much about this story.",
    },
    "medium": {
        "arc": "#E9A825",
        "text": "#925800",
        "pill_bg": "#FEF6E2",
        "caption": "Growing strong!",
        "banner": "Nice work! You picked up lots of great parts from the book.",
    },
    "low": {
        "arc": "#5B8DEF",
        "text": "#2B5EA8",
        "pill_bg": "#EAF2FF",
        "caption": "Good try — keep reading!",
        "banner": "Thanks for reading with me! Every story gets clearer when we explore it together.",
    },
    "unscored": {
        "arc": "#CBD5E1",
        "text": "#526071",
        "pill_bg": "#F1F5F9",
        "caption": "Not scored yet",
        "banner": "Thanks for chatting about the book! We couldn't score these answers automatically right now.",
    },
}

_HEX_SUFFIX_RE = re.compile(r"_[0-9a-fA-F]{8}$")
_NON_ALNUM_SEP_RE = re.compile(r"[_-]+")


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
    """Yükleme, quiz ve rapor ekranlarının tamamını kapsayan inline CSS bloğu üret."""
    return """
<style>
:root {
    --mabq-bg: #FFFDF7;
    --mabq-sand: #F6EFE2;
    --mabq-card: #FFFFFF;
    --mabq-border: #E8DFCE;
    --mabq-text: #1F2937;
    --mabq-muted: #4B5563;
    --mabq-primary: #1F7A6F;
    --mabq-primary-hover: #176158;
    --mabq-accent: #F4A261;
    --mabq-bot-bg: #EDF8F4;
    --mabq-bot-border: #B7E4D8;
    --mabq-user-bg: #EAF4FF;
    --mabq-user-border: #BBD9FA;
}

.stApp {
    background-color: var(--mabq-bg);
    color: var(--mabq-text);
    font-family: "Trebuchet MS", "Segoe UI", system-ui, -apple-system, sans-serif;
}

.stApp p, .stApp li, .stApp label, .stApp span {
    color: var(--mabq-text);
}

.mabq-hero {
    background: linear-gradient(135deg, #FFF8E7 0%, #EDF8F4 100%);
    border: 2px solid var(--mabq-border);
    border-radius: 20px;
    padding: 18px 22px;
    margin-bottom: 14px;
    box-shadow: 0 3px 10px rgba(31, 41, 55, 0.05);
}

.mabq-hero-title {
    margin: 0;
    font-size: 1.9rem;
    font-weight: 800;
    color: var(--mabq-text);
    letter-spacing: -0.01em;
}

.mabq-hero-sub {
    margin: 6px 0 0 0;
    font-size: 1rem;
    color: var(--mabq-muted);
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

/* Sekmeler, butonlar ve dosya yükleme alanı */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: var(--mabq-sand);
    padding: 6px;
    border-radius: 14px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 8px 16px;
    font-weight: 700;
    color: var(--mabq-text);
}

.stTabs [aria-selected="true"] {
    background-color: var(--mabq-card);
    border-bottom: 3px solid var(--mabq-primary);
}

.stButton > button, .stDownloadButton > button {
    border-radius: 14px;
    font-weight: 700;
    padding: 0.5rem 1.1rem;
    border: 1.5px solid var(--mabq-border);
    transition: transform 0.12s ease, box-shadow 0.12s ease;
}

.stButton > button[kind="primary"] {
    background-color: var(--mabq-primary);
    color: #FFFFFF;
    border-color: var(--mabq-primary);
}

.stButton > button[kind="primary"] * {
    color: #FFFFFF;
}

.stButton > button[kind="primary"]:hover {
    background-color: var(--mabq-primary-hover);
    border-color: var(--mabq-primary-hover);
}

[data-testid="stFileUploader"] section {
    background-color: var(--mabq-card);
    border: 2px dashed #94B8B0;
    border-radius: 16px;
    padding: 12px;
}

/* Quiz ilerleme çubuğu ve sohbet baloncukları */
.mabq-quiz-bar {
    background-color: var(--mabq-card);
    border: 2px solid var(--mabq-border);
    border-radius: 16px;
    padding: 12px 16px;
    margin: 10px 0 14px 0;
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
    font-size: 1.05rem;
    font-weight: 800;
    color: var(--mabq-text);
}

.mabq-quiz-step {
    font-size: 0.9rem;
    font-weight: 700;
    color: #146B5E;
    background-color: #E6F6F3;
    padding: 3px 10px;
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

[data-testid="stChatMessage"] {
    border-radius: 18px;
    padding: 12px 16px;
    margin-bottom: 10px;
    border: 1.5px solid var(--mabq-bot-border);
    background-color: var(--mabq-bot-bg);
}

[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background-color: var(--mabq-user-bg);
    border-color: var(--mabq-user-border);
}

/* Rapor ekranı daire grafik panosu */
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

.mabq-overall-wrap {
    display: flex;
    justify-content: center;
    margin-bottom: 18px;
}

.mabq-ring-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
}

@media (max-width: 600px) {
    .mabq-ring-grid {
        grid-template-columns: 1fr;
    }
}

.mabq-ring-card {
    background-color: #FFFDF9;
    border: 1.5px solid var(--mabq-border);
    border-radius: 18px;
    padding: 14px 12px;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
}

.mabq-ring-card-overall {
    min-width: 240px;
    background-color: #FFFFFF;
    border: 2px solid #CFE8E1;
    padding: 16px 24px;
}

.mabq-ring-title {
    margin: 8px 0 4px 0;
    font-size: 1rem;
    font-weight: 800;
    color: var(--mabq-text);
}

.mabq-ring-pill {
    display: inline-block;
    font-size: 0.84rem;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
}
</style>
""".strip()


def build_hero_html() -> str:
    """Tüm ekranların üstünde görünen sıcak Book Buddy karşılama başlığı."""
    return (
        '<div class="mabq-hero">'
        '<h1 class="mabq-hero-title">📚 Book Buddy</h1>'
        '<p class="mabq-hero-sub">Pick a story or upload your own, then let\'s chat about what you read!</p>'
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
        '<div class="mabq-quiz-bar-top">'
        f'<span class="mabq-quiz-book">📖 {safe_title}</span>'
        f'<span class="mabq-quiz-step">Question {step_num} of {total_safe}</span>'
        "</div>"
        '<div class="mabq-quiz-track">'
        f'<div class="mabq-quiz-fill" style="width: {width_pct}%;"></div>'
        "</div>"
        "</div>"
    )


def render_ring_svg(
    title: str,
    score_text: str,
    ratio: float,
    band: str,
    *,
    size: int = 120,
    is_overall: bool = False,
) -> str:
    """Tek bir inline SVG daire grafik kartı üret (yüzde yok, yalnızca puan veya 'Not scored')."""
    style = BAND_STYLES.get(band, BAND_STYLES["unscored"])
    safe_title = html.escape(title)
    safe_score = html.escape(score_text)
    safe_caption = html.escape(style["caption"])
    aria_label = html.escape(f"{title}: {score_text}")

    cx = size / 2
    cy = size / 2
    stroke_w = 13 if is_overall else 11
    radius = (size / 2) - stroke_w
    circumference = 2.0 * math.pi * radius

    arc_svg = ""
    if band != "unscored":
        clamped = max(0.0, min(1.0, float(ratio)))
        # 0 puan alan çocuğa boş halka yerine küçük, yumuşak mavi başlangıç yayı göster
        visual_ratio = 0.08 if clamped == 0.0 else max(0.08, clamped)
        dash_len = round(circumference * visual_ratio, 2)
        gap_len = round(circumference, 2)
        arc_svg = (
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
            f'fill="none" stroke="{style["arc"]}" stroke-width="{stroke_w}" '
            f'stroke-linecap="round" '
            f'stroke-dasharray="{dash_len} {gap_len}" '
            f'transform="rotate(-90 {cx:.1f} {cy:.1f})" />'
        )

    is_not_scored = score_text.strip().lower() == "not scored"
    if is_not_scored:
        font_size = 14 if is_overall else 13
    else:
        font_size = 26 if is_overall else 22

    card_cls = "mabq-ring-card mabq-ring-card-overall" if is_overall else "mabq-ring-card"

    return (
        f'<div class="{card_cls}">'
        f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" '
        f'role="img" aria-label="{aria_label}">'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{radius:.1f}" '
        f'fill="none" stroke="#E8E2D5" stroke-width="{stroke_w}" />'
        f"{arc_svg}"
        f'<text x="{cx:.1f}" y="{cy:.1f}" text-anchor="middle" '
        f'dominant-baseline="central" font-size="{font_size}" font-weight="800" '
        f'fill="{style["text"]}">{safe_score}</text>'
        "</svg>"
        f'<div class="mabq-ring-title">{safe_title}</div>'
        f'<span class="mabq-ring-pill" style="background:{style["pill_bg"]};color:{style["text"]};">'
        f"{safe_caption}</span>"
        "</div>"
    )


def build_report_dashboard_html(rings: dict, book_title: str = "") -> str:
    """Rapor ekranı için üst cesaretlendirici kart + Overall + 4 kategori dairesi HTML'i üret."""
    overall = rings.get("overall") or {
        "score_text": "Not scored",
        "ratio": 0.0,
        "band": "unscored",
    }
    overall_band = overall.get("band", "unscored")
    overall_style = BAND_STYLES.get(overall_band, BAND_STYLES["unscored"])

    safe_book = html.escape(str(book_title or "Your Story"))
    safe_banner = html.escape(overall_style["banner"])

    overall_card = render_ring_svg(
        CATEGORY_TITLES["overall"],
        overall.get("score_text", "Not scored"),
        overall.get("ratio", 0.0),
        overall_band,
        size=148,
        is_overall=True,
    )

    levels = rings.get("levels") or {}
    category_cards: list[str] = []
    for lv in LEVELS:
        entry = levels.get(lv) or {
            "score_text": "Not scored",
            "ratio": 0.0,
            "band": "unscored",
        }
        category_cards.append(
            render_ring_svg(
                CATEGORY_TITLES[lv],
                entry.get("score_text", "Not scored"),
                entry.get("ratio", 0.0),
                entry.get("band", "unscored"),
                size=120,
                is_overall=False,
            )
        )

    return (
        '<div class="mabq-report-shell">'
        '<div class="mabq-report-header">'
        '<p class="mabq-report-kicker">★ Reading Adventure Complete ★</p>'
        f'<h2 class="mabq-report-book">{safe_book}</h2>'
        f'<p class="mabq-report-encourage">{safe_banner}</p>'
        "</div>"
        f'<div class="mabq-overall-wrap">{overall_card}</div>'
        f'<div class="mabq-ring-grid">{"".join(category_cards)}</div>'
        "</div>"
    )
