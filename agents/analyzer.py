import hashlib
import json
import re
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import config
from agents.planner import _norm
from book_io import extract_text_from_path
from llm import chat_json, render
from schemas import ChapterAnalysis, GlobalAnalysis, SectionSummary

# İngilizce ve Türkçe bölüm başlığı kalıpları (Türkçe büyük/küçük harfler açıkça tanımlı)
_EXPLICIT_HEADING_RE = re.compile(
    r"^(?:"
    r"[Cc][Hh][Aa][Pp][Tt][Ee][Rr]|"
    r"[Pp][Aa][Rr][Tt]|"
    r"[Bb][Öö][Ll][Üü][Mm]|"
    r"[Kk][Iıİi][Ss][Iıİi][Mm]"
    r")\s+(?:\d+|[IVXLCDM]+)\b"
    r"(?:\s*[:.\-—–]\s*.*|\s+[A-ZÇĞİÖŞÜ].*)?$"
)
_STANDALONE_ROMAN_RE = re.compile(r"^(?=[IVXLCDM]+\.?$)[IVXLCDM]{1,7}\.?$")
_HEADING_MAX_LEN = 80
_CHECKPOINT_VERSION = 1

# eval/eval_pipeline.py ile uyumlu stop-word kümesi
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "in", "into", "is", "it", "its", "of",
    "on", "or", "out", "she", "so", "some", "that", "the", "their", "them",
    "then", "there", "they", "this", "to", "up", "was", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "after", "about",
}


def _tokens(text: str) -> list[str]:
    """Normalize edilmiş metinden kelime listesi çıkar."""
    return re.findall(r"[a-z0-9çğıöşü']+", _norm(text))


def _content_tokens(text: str) -> list[str]:
    """Stop-word dışındaki anlamlı kelimeleri döndür."""
    return [t for t in _tokens(text) if t not in _STOPWORDS and len(t) > 1]


def _is_explicit_heading(line: str) -> bool:
    s = line.strip()
    return bool(s) and len(s) <= _HEADING_MAX_LEN and bool(_EXPLICIT_HEADING_RE.match(s))


def _is_standalone_roman(line: str) -> bool:
    s = line.strip()
    return bool(s) and len(s) <= 10 and bool(_STANDALONE_ROMAN_RE.match(s))


def _detect_chapters(text: str) -> list[dict]:
    """Metindeki gerçek bölüm başlıklarını algıla ve bölümlere ayır."""
    lines = text.splitlines()
    # Tek satırlık Roma rakamı yanlış pozitiflerini (ör. 'I' zamiri) önlemek için
    # metinde en az 2 farklı tek satırlık Roma rakamı satırı bulunmasını şart koş
    roman_set = {ln.strip().rstrip(".") for ln in lines if _is_standalone_roman(ln)}
    allow_roman = len(roman_set) >= 2

    def _is_heading(line: str) -> bool:
        return _is_explicit_heading(line) or (allow_roman and _is_standalone_roman(line))

    raw_sections: list[tuple[str, str]] = []
    cur_title = ""
    cur_lines: list[str] = []
    seen_heading = False

    for line in lines:
        if _is_heading(line):
            body = "\n".join(cur_lines).strip()
            # Yalnızca gövdesi olan blokları sakla; arka arkaya gelen gövdesiz başlıklar
            # (ör. İçindekiler / Contents tablosu) bölüm sayacını artırmaz.
            if body:
                raw_sections.append((cur_title, body))
            seen_heading = True
            cur_title = line.strip()
            cur_lines = []
        else:
            cur_lines.append(line)

    tail = "\n".join(cur_lines).strip()
    if seen_heading:
        if tail:
            raw_sections.append((cur_title, tail))
    else:
        full_body = text.strip()
        if full_body:
            raw_sections.append(("", full_body))

    sections: list[dict] = []
    if not seen_heading:
        for title, body in raw_sections:
            sections.append({
                "chapter_num": 1,
                "chapter_title": title,
                "body": body,
            })
    else:
        chapter_num = 0
        for title, body in raw_sections:
            if title:
                chapter_num += 1
                sec_num = chapter_num
            else:
                sec_num = 0
            sections.append({
                "chapter_num": sec_num,
                "chapter_title": title,
                "body": body,
            })

    return sections


def _split_long_paragraph(para: str, max_words: int) -> list[str]:
    """Tek bir paragraf aşırı uzunsa cümle sınırlarından böl."""
    if len(para.split()) <= int(max_words * 1.5):
        return [para]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
    pieces, cur, n = [], [], 0
    for s in sentences:
        w = len(s.split())
        if cur and n + w > max_words:
            pieces.append(" ".join(cur))
            cur, n = [], 0
        cur.append(s)
        n += w
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def split_book_chunks(text: str, max_words: int = config.CHUNK_MAX_WORDS) -> list[dict]:
    """Önce gerçek bölüm sınırlarından böl, uzun bölümleri paragraf sınırından alt parçalara ayır."""
    sections = _detect_chapters(text)
    all_chunks: list[dict] = []
    chunk_id = 0

    for sec in sections:
        # İlk bölümden önceki çok kısa kapak/baskı/içindekiler ön-metnini analiz dışı bırak
        if (
            sec["chapter_num"] == 0
            and len(sec["body"].split()) < config.ANALYZER_MIN_FRONTMATTER_WORDS
        ):
            continue

        title = sec["chapter_title"]
        raw_paras = [p.strip() for p in re.split(r"\n\s*\n", sec["body"]) if p.strip()]
        paras: list[str] = []
        for p in raw_paras:
            paras.extend(_split_long_paragraph(p, max_words))

        if not paras:
            if title:
                chunk_id += 1
                all_chunks.append({
                    "id": chunk_id,
                    "chapter_num": sec["chapter_num"],
                    "chapter_title": title,
                    "part": 1,
                    "text": title,
                })
            continue

        sec_chunks: list[str] = []
        cur, n = [], 0
        for p in paras:
            w = len(p.split())
            if cur and n + w > max_words:
                sec_chunks.append("\n\n".join(cur))
                cur, n = [], 0
            cur.append(p)
            n += w
        if cur:
            sec_chunks.append("\n\n".join(cur))

        # Bölüm sonundaki çok kısa kuyruk parçalarını (ör. yıldız ayırıcı, THE END) bir önceki parçaya ekle
        while (
            len(sec_chunks) >= 2
            and len(sec_chunks[-1].split()) < config.ANALYZER_MIN_TAIL_CHUNK_WORDS
        ):
            tail_piece = sec_chunks.pop()
            sec_chunks[-1] = f"{sec_chunks[-1]}\n\n{tail_piece}"

        for part_idx, body_chunk in enumerate(sec_chunks, 1):
            chunk_id += 1
            chunk_text = f"{title}\n\n{body_chunk}" if (title and part_idx == 1) else body_chunk
            all_chunks.append({
                "id": chunk_id,
                "chapter_num": sec["chapter_num"],
                "chapter_title": title,
                "part": part_idx,
                "text": chunk_text,
            })

    return all_chunks


def split_chapters(text: str, max_words: int = config.CHUNK_MAX_WORDS) -> list[str]:
    """Geriye dönük uyumlu sarmalayıcı: yalnızca parça metinlerini döndürür."""
    return [c["text"] for c in split_book_chunks(text, max_words=max_words)]


def _build_rolling_context(
    prev_analysis: dict | None,
    known_characters: list[str],
    chapter_title: str = "",
) -> str:
    """Bir önceki parçanın kısa özetini ve aktif karakterleri tavan altında derle."""
    parts: list[str] = []
    if chapter_title:
        parts.append(f"Current chapter heading: {chapter_title}")
    if prev_analysis is None:
        parts.append("None (this is the first passage of the book).")
    else:
        prev_sum = str(prev_analysis.get("summary", "")).strip()
        if prev_sum:
            parts.append(f"Previous passage summary: {prev_sum}")
        if known_characters:
            recent = known_characters[-12:]
            parts.append("Active characters so far: " + ", ".join(recent))
    ctx = "\n".join(parts)
    if len(ctx) > config.ROLLING_CONTEXT_MAX_CHARS:
        ctx = ctx[: config.ROLLING_CONTEXT_MAX_CHARS - 3].rstrip() + "..."
    return ctx


def _name_in_text(raw_name: str, norm_text: str) -> bool:
    """Karakter adının normalize metinde birebir veya parça bazlı geçip geçmediğini kontrol et."""
    name = _norm(str(raw_name))
    if not name:
        return False
    if name in norm_text:
        return True
    parts = [p.strip() for p in re.split(r",|\band\b|\bve\b", name) if p.strip()]
    return bool(parts) and all(p in norm_text for p in parts)


def _verify_chapter_analysis(
    analysis: dict,
    norm_chunk: str,
    known_norm_chars: set[str],
) -> tuple[dict, dict]:
    """Bölüm analizindeki karakter adlarını ve birebir alıntıları metne göre doğrula."""
    cleaned = dict(analysis)
    verified_chars = []
    dropped_chars = []

    for ch in analysis.get("characters", []):
        name = str(ch.get("name", "")).strip()
        n_name = _norm(name)
        if not n_name:
            continue
        if _name_in_text(name, norm_chunk) or n_name in known_norm_chars:
            verified_chars.append(ch)
        else:
            dropped_chars.append(name)

    verified_quotes = []
    dropped_quotes = []
    for q in analysis.get("key_quotes", []):
        q_str = str(q).strip()
        n_q = _norm(q_str)
        if n_q and n_q in norm_chunk:
            verified_quotes.append(q_str)
        elif q_str:
            dropped_quotes.append(q_str)

    cleaned["characters"] = verified_chars
    cleaned["key_quotes"] = verified_quotes
    stats = {
        "characters_kept": len(verified_chars),
        "characters_dropped": dropped_chars,
        "quotes_kept": len(verified_quotes),
        "quotes_dropped": dropped_quotes,
    }
    return cleaned, stats


def _detail_coverage(detail: str, norm_book: str, book_token_set: set[str]) -> tuple[bool, float]:
    """Bir key_details öğesi için birebir eşleşme ve content-token kapsama oranı döndür."""
    norm_d = _norm(detail)
    if norm_d and norm_d in norm_book:
        return True, 1.0
    c_tokens = _content_tokens(detail)
    if not c_tokens:
        return False, 0.0
    matched = sum(1 for t in c_tokens if t in book_token_set)
    return False, matched / len(c_tokens)


def _verify_global_analysis(
    global_info: dict,
    norm_book: str,
    book_token_set: set[str],
    chapters: list[dict],
) -> tuple[dict, dict]:
    """Global analizdeki main_characters ve key_details alanlarını tam kitap metnine göre doğrula."""
    cleaned = dict(global_info)

    # 1) main_characters doğrulama
    kept_main = []
    dropped_main = []
    for mc in global_info.get("main_characters", []):
        name = str(mc.get("name", "")).strip()
        if name and _name_in_text(name, norm_book):
            kept_main.append(mc)
        elif name:
            dropped_main.append(name)

    if not kept_main:
        # Hepsi elenirse doğrulanmış bölüm karakterlerinden en sık geçenleri yedek olarak al
        counts: Counter[str] = Counter()
        traits: dict[str, str] = {}
        for ch in chapters:
            for c in (ch.get("analysis") or {}).get("characters", []):
                cname = str(c.get("name", "")).strip()
                if cname and _name_in_text(cname, norm_book):
                    counts[cname] += 1
                    traits.setdefault(cname, str(c.get("trait", "")))
        for cname, _ in counts.most_common(5):
            kept_main.append({"name": cname, "role": traits.get(cname, "")})

    cleaned["main_characters"] = kept_main

    # 2) key_details doğrulama
    kept_details: list[str] = []
    dropped_details: list[dict] = []
    scored_orig: list[tuple[float, str]] = []

    for d in global_info.get("key_details", []):
        d_str = str(d).strip()
        if not d_str:
            continue
        is_exact, cov = _detail_coverage(d_str, norm_book, book_token_set)
        scored_orig.append((cov, d_str))
        if is_exact or cov >= config.KEY_DETAIL_MIN_COVERAGE:
            kept_details.append(d_str)
        else:
            dropped_details.append({"text": d_str, "token_coverage": round(cov, 4)})

    # Kalan key_details < 3 ise doğrulanmış bölüm alıntılarından tamamla
    supplemented_from_quotes: list[str] = []
    if len(kept_details) < 3:
        seen_norm = {_norm(x) for x in kept_details}
        for ch in chapters:
            for q in (ch.get("analysis") or {}).get("key_quotes", []):
                nq = _norm(q)
                if nq and nq not in seen_norm and nq in norm_book:
                    kept_details.append(q)
                    supplemented_from_quotes.append(q)
                    seen_norm.add(nq)
                    if len(kept_details) >= 3:
                        break
            if len(kept_details) >= 3:
                break

    # Hiç öğe kalmadıysa zorunlu alanı boş bırakmamak için en yüksek kapsamalı özgün öğeyi koru
    if not kept_details and scored_orig:
        scored_orig.sort(key=lambda x: x[0], reverse=True)
        kept_details.append(scored_orig[0][1])

    cleaned["key_details"] = kept_details
    report = {
        "main_characters_kept": len(kept_main),
        "main_characters_dropped": dropped_main,
        "key_details_kept": len(kept_details),
        "key_details_dropped": dropped_details,
        "key_details_supplemented_from_quotes": supplemented_from_quotes,
    }
    return cleaned, report


def _estimate_tokens(text: str) -> float:
    """Muhafazakâr token tahmini (karakter / 3.5)."""
    return len(text) / 3.5


def _compact_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _reduce_input_budget() -> int:
    return min(config.ANALYZER_MAX_INPUT_TOKENS, int(config.NUM_CTX * 0.55))


def _partition_for_merge(items: list[dict], max_group_size: int, budget: int) -> list[list[dict]]:
    """Analiz listesini hem grup boyutu hem token bütçesi sınırına göre böl."""
    groups: list[list[dict]] = []
    cur: list[dict] = []
    for item in items:
        candidate = cur + [item]
        if cur and (len(candidate) > max_group_size or _estimate_tokens(_compact_json(candidate)) > budget):
            groups.append(cur)
            cur = [item]
        else:
            cur = candidate
    if cur:
        groups.append(cur)
    return groups


def _compute_book_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _save_checkpoint_atomic(path: Path, state: dict) -> None:
    """Checkpoint dosyasını geçici dosyaya yazıp atomik olarak değiştir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _load_checkpoint(
    path: Path,
    book_sha256: str,
    max_words: int,
    model: str,
) -> dict | None:
    """Mevcut checkpoint'i yükle ve kitap/ayar/model uyumluluğunu doğrula."""
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    mismatches = []
    if data.get("book_sha256") != book_sha256:
        mismatches.append("book_sha256 (kaynak kitap metni değişmiş)")
    if data.get("max_words") != max_words:
        mismatches.append(f"max_words ({data.get('max_words')} != {max_words})")
    if data.get("model") != model:
        mismatches.append(f"model ({data.get('model')} != {model})")
    if mismatches:
        raise ValueError(
            "Checkpoint mevcut çalıştırmayla uyuşmuyor: "
            + ", ".join(mismatches)
            + ". Sıfırdan başlamak için --no-resume kullanın veya farklı --slug seçin."
        )
    return data


def _reduce_analyses(
    analyses: list[dict],
    checkpoint_state: dict | None = None,
    checkpoint_path: Path | None = None,
    progress_callback: Callable[[str, float, str], None] | None = None,
) -> tuple[list[dict], int]:
    """Girdi bütçeyi aşıyorsa analizleri hiyerarşik Map-Reduce ile ara özetlere indirge."""
    budget = _reduce_input_budget()
    current = list(analyses)
    merge_calls = 0
    level = 1

    while len(current) > 1 and _estimate_tokens(_compact_json(current)) > budget:
        groups = _partition_for_merge(current, config.ANALYZER_MERGE_GROUP_SIZE, budget)
        if len(groups) >= len(current):
            # Tek tek öğeler bile küçülemiyorsa sonsuz döngüyü önle
            break

        results: dict[int, dict] = {}
        pending: list[tuple[int, str, list[dict]]] = []
        for g_idx, group in enumerate(groups, 1):
            key = f"L{level}_G{g_idx}"
            if len(group) == 1:
                # Tek öğeli grubu LLM'e tekrar göndermeden doğrudan üst katmana taşı
                print(f"Pass-through section {key} (1 item)")
                results[g_idx] = group[0]
                continue
            cached = (
                checkpoint_state["merge_levels"].get(key)
                if checkpoint_state is not None
                else None
            )
            if cached is not None:
                results[g_idx] = cached
                print(f"Resumed merge {key}")
            else:
                pending.append((g_idx, key, group))

        max_workers = max(1, int(config.LLM_MAX_WORKERS))
        if max_workers > 1 and len(pending) > 1:
            ckpt_lock = threading.Lock()
            abort_event = threading.Event()

            def _merge_one(g_idx: int, key: str, group: list[dict]) -> tuple[int, str, dict]:
                merged = chat_json(
                    render("analyzer_merge", section_analyses=_compact_json(group)),
                    schema=SectionSummary,
                    temperature=0.0,
                    stage="analyzer_merge",
                )
                if checkpoint_state is not None and checkpoint_path is not None:
                    with ckpt_lock:
                        if not abort_event.is_set():
                            checkpoint_state["merge_levels"][key] = merged
                            _save_checkpoint_atomic(checkpoint_path, checkpoint_state)
                return g_idx, key, merged

            executor = ThreadPoolExecutor(max_workers=min(max_workers, len(pending)))
            futures = [
                executor.submit(_merge_one, g_idx, key, group)
                for g_idx, key, group in pending
            ]
            try:
                done_merges = 0
                for fut in as_completed(futures):
                    g_idx, key, merged = fut.result()
                    results[g_idx] = merged
                    merge_calls += 1
                    done_merges += 1
                    print(f"Merged section {key} ({len(groups[g_idx - 1])} items)")
                    if progress_callback is not None:
                        progress_callback(
                            "analyzer",
                            0.82 + 0.08 * (done_merges / max(1, len(pending))),
                            f"Summarizing sections (level {level}, {done_merges}/{len(pending)})...",
                        )
            except BaseException:
                # Bir worker hata fırlatırsa bekleyenleri iptal et, checkpoint'i bozma ve hatayı yükselt
                abort_event.set()
                for f in futures:
                    f.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
                raise
            else:
                executor.shutdown(wait=True)
        else:
            for done_merges, (g_idx, key, group) in enumerate(pending, 1):
                merged = chat_json(
                    render("analyzer_merge", section_analyses=_compact_json(group)),
                    schema=SectionSummary,
                    temperature=0.0,
                    stage="analyzer_merge",
                )
                merge_calls += 1
                print(f"Merged section {key} ({len(group)} items)")
                if checkpoint_state is not None and checkpoint_path is not None:
                    checkpoint_state["merge_levels"][key] = merged
                    _save_checkpoint_atomic(checkpoint_path, checkpoint_state)
                results[g_idx] = merged
                if progress_callback is not None:
                    progress_callback(
                        "analyzer",
                        0.82 + 0.08 * (done_merges / max(1, len(pending))),
                        f"Summarizing sections (level {level}, {done_merges}/{len(pending)})...",
                    )

        current = [results[idx] for idx in range(1, len(groups) + 1)]
        level += 1

    return current, merge_calls


def analyze_book(
    book_path: str | Path | None,
    title: str,
    checkpoint_path: str | Path | None = None,
    resume: bool = True,
    keep_checkpoint: bool = False,
    max_words: int = config.CHUNK_MAX_WORDS,
    *,
    text: str | None = None,
    progress_callback: Callable[[str, float, str], None] | None = None,
) -> dict:
    if text is None:
        if book_path is None:
            raise ValueError("Either book_path or text must be provided.")
        text = extract_text_from_path(book_path)
    book_sha256 = _compute_book_hash(text)
    raw_chunks = split_book_chunks(text, max_words=max_words)
    if not raw_chunks:
        raise ValueError("Book text is empty after splitting into chunks.")

    total_chunks = len(raw_chunks)
    if progress_callback is not None:
        progress_callback("analyzer", 0.0, f"Starting analysis ({total_chunks} chunks)...")

    ckpt_path = Path(checkpoint_path) if checkpoint_path is not None else None
    ckpt_state: dict | None = None
    if ckpt_path is not None:
        if resume and ckpt_path.exists():
            ckpt_state = _load_checkpoint(ckpt_path, book_sha256, max_words, config.MODEL)
        if ckpt_state is None:
            ckpt_state = {
                "version": _CHECKPOINT_VERSION,
                "book_sha256": book_sha256,
                "model": config.MODEL,
                "num_ctx": config.NUM_CTX,
                "max_words": max_words,
                "title": title,
                "total_chunks": len(raw_chunks),
                "chunks": {},
                "chunk_grounding": {},
                "merge_levels": {},
            }

    chapters: list[dict] = []
    chapter_grounding_log: list[dict] = []
    known_char_list: list[str] = []
    known_norm_chars: set[str] = set()
    prev_analysis: dict | None = None

    for chunk in raw_chunks:
        cid = chunk["id"]
        cid_key = str(cid)
        norm_chunk = _norm(chunk["text"])

        if ckpt_state is not None and cid_key in ckpt_state["chunks"]:
            analysis = ckpt_state["chunks"][cid_key]
            g_stats = ckpt_state.get("chunk_grounding", {}).get(cid_key, {})
            print(f"Resumed chunk {cid}/{total_chunks}")
            if progress_callback is not None:
                progress_callback(
                    "analyzer",
                    0.05 + 0.75 * (cid / max(1, total_chunks)),
                    f"Resumed chunk {cid}/{total_chunks} from checkpoint",
                )
        else:
            prev_ctx = _build_rolling_context(
                prev_analysis, known_char_list, chunk["chapter_title"]
            )
            raw_analysis = chat_json(
                render(
                    "analyzer_chapter",
                    previous_context=prev_ctx,
                    chapter_text=chunk["text"],
                ),
                schema=ChapterAnalysis,
                temperature=0.0,
                stage="analyzer_chunk",
            )
            analysis, g_stats = _verify_chapter_analysis(
                raw_analysis, norm_chunk, known_norm_chars
            )
            if ckpt_state is not None and ckpt_path is not None:
                ckpt_state["chunks"][cid_key] = analysis
                ckpt_state["chunk_grounding"][cid_key] = g_stats
                _save_checkpoint_atomic(ckpt_path, ckpt_state)
            print(
                f"Analyzed chunk {cid}/{total_chunks} "
                f"(ch {chunk['chapter_num']} part {chunk['part']})"
            )
            if progress_callback is not None:
                progress_callback(
                    "analyzer",
                    0.05 + 0.75 * (cid / max(1, total_chunks)),
                    f"Analyzed chunk {cid}/{total_chunks}",
                )

        for ch in analysis.get("characters", []):
            cname = str(ch.get("name", "")).strip()
            n_cname = _norm(cname)
            if n_cname and n_cname not in known_norm_chars:
                known_norm_chars.add(n_cname)
                known_char_list.append(cname)

        prev_analysis = analysis
        chapter_grounding_log.append({"chunk_id": cid, **g_stats})
        chapters.append({
            "id": cid,
            "chapter_num": chunk["chapter_num"],
            "chapter_title": chunk["chapter_title"],
            "part": chunk["part"],
            "text": chunk["text"],
            "analysis": analysis,
        })

    # Hiyerarşik özetleme (kısa kitaplarda tek adım, uzun kitaplarda Map-Reduce)
    reduced_items, merge_calls = _reduce_analyses(
        [c["analysis"] for c in chapters],
        checkpoint_state=ckpt_state,
        checkpoint_path=ckpt_path,
        progress_callback=progress_callback,
    )
    if progress_callback is not None:
        progress_callback("analyzer", 0.92, "Building overall book summary...")
    global_raw = chat_json(
        render("analyzer_global", chapter_analyses=_compact_json(reduced_items)),
        schema=GlobalAnalysis,
        temperature=0.0,
        stage="analyzer_global",
    )

    full_book_raw = "\n\n".join(c["text"] for c in chapters)
    norm_book = _norm(full_book_raw)
    book_token_set = set(_tokens(full_book_raw))
    global_info, global_grounding = _verify_global_analysis(
        global_raw, norm_book, book_token_set, chapters
    )

    if ckpt_path is not None and ckpt_path.exists() and not keep_checkpoint:
        ckpt_path.unlink()

    if progress_callback is not None:
        progress_callback("analyzer", 1.0, "Book analysis complete.")

    return {
        "title": title,
        "book_sha256": book_sha256,
        "chapters": chapters,
        "global": global_info,
        "grounding": {
            "merge_calls": merge_calls,
            "chapter_checks": chapter_grounding_log,
            "global_check": global_grounding,
        },
    }
