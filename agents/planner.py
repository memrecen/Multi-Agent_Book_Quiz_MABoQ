import json
import re
import unicodedata

from pydantic import ValidationError

import config
from agents.interviewer import YES_NO_STARTS
from llm import chat_json, render
from schemas import (
    PlannerOutput,
    Question,
    QuestionReview,
    RoundTripAnswer,
    RoundTripMatch,
)

# Kitap başına hedef soru dağılımı
QUOTA = {"recall": 3, "comprehension": 2, "inference": 2, "theme_emotion": 1}
DEFAULTS = {"reference_answer": "", "evidence": "", "is_detail": False}

EXTENDED_YES_NO_STARTS = tuple(YES_NO_STARTS) + ("can", "could", "should", "may", "might")

# Round-trip hızlı geçişinde edat/bağlaç örtüşmesini dışlamak için stop-word kümesi
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "in", "into", "is", "it", "its", "of",
    "on", "or", "out", "she", "so", "some", "that", "the", "their", "them",
    "then", "there", "they", "this", "to", "up", "was", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "after", "about", "because",
}

_TOKEN_RE = re.compile(r"[a-z0-9çğıöşü']+")
_RAW_WORD_RE = re.compile(r"[A-Za-z0-9ÇĞİÖŞÜçğıöşü'’‘]+")
_OPTIONAL_RE = re.compile(r"\(\s*optional:.*?\)", flags=re.I)


def _norm(s: str) -> str:
    """Ligatür, tırnak, tire, boşluk, büyük/küçük harf farklarını yok et."""
    s = unicodedata.normalize("NFKC", s)   # ﬁ -> fi, ﬂ -> fl
    s = (s.replace("’", "'").replace("‘", "'")
          .replace("“", '"').replace("”", '"')
          .replace("—", "-").replace("–", "-"))
    return " ".join(s.split()).lower()


def _tokens(text: str) -> list[str]:
    """Normalize edilmiş metinden kelime listesi çıkar."""
    return _TOKEN_RE.findall(_norm(text))


def _content_tokens(text: str) -> list[str]:
    """Stop-word dışındaki anlamlı kelimeleri (ve sayıları) döndür."""
    return [
        t for t in _tokens(text)
        if t not in STOPWORDS and (len(t) > 1 or t.isdigit())
    ]


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def _strip_optional(ref_answer: str) -> str:
    """Referans cevaptaki '(optional: ...)' parantez notunu çıkar."""
    return _OPTIONAL_RE.sub("", ref_answer).strip().rstrip(",;").strip()


def verify_evidence(
    evidence: str,
    text: str,
    min_words: int | None = None,
) -> tuple[bool, str]:
    """Kanıtı doğrula (>= min_words) ve noktalama farkı varsa metindeki birebir aralığa oturt."""
    min_w = config.PLANNER_MIN_EVIDENCE_WORDS if min_words is None else min_words
    cleaned = str(evidence or "").strip().strip('"\'“”‘’').strip()
    if not cleaned or len(cleaned.split()) < min_w:
        return False, cleaned

    norm_ev = _norm(cleaned)
    norm_text = _norm(text)
    if norm_ev and norm_ev in norm_text:
        return True, cleaned

    # Noktalama/tırnak kaymalarında kelime dizisini parçadaki orijinal aralığa oturt (snapping)
    ev_words = _tokens(cleaned)
    if len(ev_words) < min_w:
        return False, cleaned

    nfkc_text = unicodedata.normalize("NFKC", text)
    matches = list(_RAW_WORD_RE.finditer(nfkc_text))
    text_words = [_norm(m.group(0)) for m in matches]

    m_len = len(ev_words)
    for i in range(len(text_words) - m_len + 1):
        if text_words[i : i + m_len] == ev_words:
            start = matches[i].start()
            end = matches[i + m_len - 1].end()
            snapped = nfkc_text[start:end].strip()
            if len(snapped.split()) >= min_w and _norm(snapped) in norm_text:
                return True, snapped

    return False, cleaned


_PARA_SPLIT_RE = re.compile(r"\n\s*\n+")
_SENT_SPAN_RE = re.compile(r"[^.!?]+[.!?]+(?:\s+|$)|[^.!?]+$")


def _word_key(token: str) -> str:
    """Kelime eşleşmesi için normalize edip baş/son tek tırnakları temizle."""
    return _norm(token).strip("'")


def _find_evidence_span(cleaned_evidence: str, nfkc_text: str) -> tuple[int, int] | None:
    """Kanıtın NFKC normalize edilmiş bölüm metnindeki (start, end) karakter aralığını bul."""
    ev_words = [w for w in (_word_key(t) for t in _tokens(cleaned_evidence)) if w]
    if not ev_words:
        return None

    word_spans = []
    for m in _RAW_WORD_RE.finditer(nfkc_text):
        key = _word_key(m.group(0))
        if key:
            word_spans.append((m.start(), m.end(), key))

    m_len = len(ev_words)
    for i in range(len(word_spans) - m_len + 1):
        if all(word_spans[i + j][2] == ev_words[j] for j in range(m_len)):
            return word_spans[i][0], word_spans[i + m_len - 1][1]
    return None


def _trim_long_block(block: str, rel_start: int, rel_end: int, max_words: int) -> str:
    """Çok uzun tek paragrafı kanıtı merkezde tutarak cümle/kelime tavanına kırp."""
    if len(block.split()) <= max_words:
        return block.strip()

    sents = [
        (m.start(), m.end(), m.group(0).strip())
        for m in _SENT_SPAN_RE.finditer(block)
        if m.group(0).strip()
    ]
    if not sents:
        return " ".join(block.split()[:max_words])

    hit_indices = [
        idx for idx, (s, e, _) in enumerate(sents)
        if e > rel_start and s < rel_end
    ]
    if not hit_indices:
        return " ".join(block.split()[:max_words])

    left, right = hit_indices[0], hit_indices[-1]

    def _joined(l_idx: int, r_idx: int) -> str:
        return " ".join(sents[k][2] for k in range(l_idx, r_idx + 1))

    # Kanıtı kapsayan cümlelerin etrafına tavanı aşmadan önceki/sonraki cümleleri ekle
    while True:
        added = False
        if left > 0 and len(_joined(left - 1, right).split()) <= max_words:
            left -= 1
            added = True
        if right + 1 < len(sents) and len(_joined(left, right + 1).split()) <= max_words:
            right += 1
            added = True
        if not added:
            break

    result = _joined(left, right)
    if len(result.split()) <= max_words:
        return result

    # Tek bir cümle bile max_words'ten uzunsa kanıtı merkezde tutarak kelime penceresine kırp
    words = list(re.finditer(r"\S+", block))
    ev_word_idxs = [idx for idx, m in enumerate(words) if m.end() > rel_start and m.start() < rel_end]
    if not ev_word_idxs:
        return " ".join(block.split()[:max_words])
    center = (ev_word_idxs[0] + ev_word_idxs[-1]) // 2
    half = max_words // 2
    w_start = max(0, center - half)
    w_end = min(len(words), w_start + max_words)
    w_start = max(0, w_end - max_words)
    return " ".join(words[k].group(0) for k in range(w_start, w_end))


def extract_evidence_paragraph(
    evidence: str,
    chapter_text: str,
    target_words: int | None = None,
    max_words: int | None = None,
) -> str:
    """Kanıtın geçtiği paragrafı (kısa bloklarda komşu paragraflarla genişleterek) çıkar."""
    target_w = config.EVAL_PARAGRAPH_TARGET_WORDS if target_words is None else target_words
    max_w = config.EVAL_PARAGRAPH_MAX_WORDS if max_words is None else max_words

    cleaned = str(evidence or "").strip().strip('"\'“”‘’').strip()
    if not cleaned or not chapter_text:
        return ""

    nfkc_text = unicodedata.normalize("NFKC", chapter_text)
    span = _find_evidence_span(cleaned, nfkc_text)
    if span is None:
        return ""
    ev_start, ev_end = span

    # Paragraf aralıklarını (\n\n+ ile bölünmüş) çıkar
    paras: list[tuple[int, int, str]] = []
    pos = 0
    for sep in _PARA_SPLIT_RE.finditer(nfkc_text):
        seg = nfkc_text[pos : sep.start()]
        if seg.strip():
            paras.append((pos, sep.start(), seg.strip()))
        pos = sep.end()
    tail = nfkc_text[pos:]
    if tail.strip():
        paras.append((pos, len(nfkc_text), tail.strip()))

    if not paras:
        return ""

    hit_paras = [
        idx for idx, (p_s, p_e, _) in enumerate(paras)
        if p_e > ev_start and p_s < ev_end
    ]
    if not hit_paras:
        return ""

    left, right = hit_paras[0], hit_paras[-1]

    def _word_count(l_idx: int, r_idx: int) -> int:
        return sum(len(paras[k][2].split()) for k in range(l_idx, r_idx + 1))

    # Kısa paragraflarda hedef kelime penceresine ulaşana kadar önceki/sonraki paragrafı ekle
    while _word_count(left, right) < target_w:
        added = False
        if left > 0 and _word_count(left - 1, right) <= max_w:
            left -= 1
            added = True
        if _word_count(left, right) < target_w and right + 1 < len(paras):
            if _word_count(left, right + 1) <= max_w:
                right += 1
                added = True
        if not added:
            break

    joined = "\n\n".join(paras[k][2] for k in range(left, right + 1))
    if len(joined.split()) <= max_w:
        return joined

    # Kanıtı kapsayan blok tek başına max_w'yi aşıyorsa kanıt merkezli kırp
    raw_block = nfkc_text[paras[left][0] : paras[right][1]]
    return _trim_long_block(raw_block, ev_start - paras[left][0], ev_end - paras[left][0], max_w)


def _prefilter_candidate(cand: dict, chunk_text: str) -> tuple[bool, str]:
    """LLM denetçisinden önce çalışan ucuz deterministik ön filtreler."""
    q_text = str(cand.get("text", "")).strip()
    ref_raw = str(cand.get("reference_answer", "")).strip()

    if not q_text or not ref_raw:
        cand["evidence_verified"] = False
        return False, "prefilter: empty question or reference_answer"

    if "?" not in q_text:
        cand["evidence_verified"] = False
        return False, "prefilter: missing question mark"

    first_word = q_text.split()[0].lower().strip("\"'¿¡(")
    if first_word in EXTENDED_YES_NO_STARTS:
        cand["evidence_verified"] = False
        return False, f"prefilter: yes/no question ({first_word})"

    low_q = q_text.lower()
    if "the child" in low_q or "the character" in low_q:
        cand["evidence_verified"] = False
        return False, "prefilter: generic phrasing"

    core_ref = _strip_optional(ref_raw)
    if not core_ref:
        cand["evidence_verified"] = False
        return False, "prefilter: empty core reference_answer"
    if len(core_ref.split()) > config.PLANNER_MAX_REF_WORDS:
        cand["evidence_verified"] = False
        return False, f"prefilter: reference_answer core > {config.PLANNER_MAX_REF_WORDS} words"
    if len(ref_raw.split()) > config.PLANNER_MAX_REF_WORDS_TOTAL:
        cand["evidence_verified"] = False
        return False, f"prefilter: reference_answer total > {config.PLANNER_MAX_REF_WORDS_TOTAL} words"

    ok_ev, snapped_ev = verify_evidence(str(cand.get("evidence", "")), chunk_text)
    cand["evidence"] = snapped_ev
    cand["evidence_verified"] = ok_ev
    if not ok_ev:
        if len(snapped_ev.split()) < config.PLANNER_MIN_EVIDENCE_WORDS:
            return False, f"prefilter: evidence < {config.PLANNER_MIN_EVIDENCE_WORDS} words"
        return False, "prefilter: evidence not found in passage"

    return True, ""


def _is_duplicate_pair(a: dict, b: dict) -> bool:
    """İki aday yüksek örtüşmeli kanıt veya soru metni paylaşıyor mu kontrol et."""
    ev_a = _norm(str(a.get("evidence", "")))
    ev_b = _norm(str(b.get("evidence", "")))
    if ev_a and ev_b:
        if ev_a == ev_b or ev_a in ev_b or ev_b in ev_a:
            return True
        if _jaccard(set(_tokens(ev_a)), set(_tokens(ev_b))) >= config.PLANNER_DEDUP_EVIDENCE_JACCARD:
            return True

    q_a = _norm(str(a.get("text", "")))
    q_b = _norm(str(b.get("text", "")))
    if q_a and q_b:
        if q_a == q_b:
            return True
        if _jaccard(set(_tokens(q_a)), set(_tokens(q_b))) >= config.PLANNER_DEDUP_QUESTION_JACCARD:
            return True

    return False


def _dedup_prefiltered(candidates: list[dict]) -> list[dict]:
    """Review öncesi: aynı seviyedeki kanıt/soru kopyalarını ve birebir soru tekrarlarını ele."""
    kept: list[dict] = []
    # Önce is_detail=True (recall için) ve daha zengin kanıtlı adayları öne al
    ordered = sorted(
        candidates,
        key=lambda c: (not bool(c.get("is_detail")), -len(str(c.get("evidence", "")).split())),
    )
    for cand in ordered:
        dup = False
        for existing in kept:
            if cand["level"] == existing["level"] and _is_duplicate_pair(cand, existing):
                dup = True
                break
            q_a = _norm(str(cand.get("text", "")))
            q_b = _norm(str(existing.get("text", "")))
            if q_a and q_b and (
                q_a == q_b
                or _jaccard(set(_tokens(q_a)), set(_tokens(q_b))) >= config.PLANNER_DEDUP_QUESTION_JACCARD
            ):
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


def _select_chunks_and_budget(chapters: list[dict]) -> list[tuple[dict, int]]:
    """Kitap uzunluğuna göre dengeli parça örneklemesi ve parça başına aday bütçesi hesapla."""
    n = len(chapters)
    if n == 0:
        return []

    if n <= 5:
        selected = list(chapters)
        base_per_chunk = config.CANDIDATES_PER_CHUNK
    elif n <= config.PLANNER_MAX_CHUNKS:
        selected = list(chapters)
        base_per_chunk = max(
            2,
            min(config.CANDIDATES_PER_CHUNK, round(config.PLANNER_TARGET_CANDIDATES / n)),
        )
    else:
        k = max(2, config.PLANNER_MAX_CHUNKS)
        indices = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})
        selected = [chapters[i] for i in indices]
        base_per_chunk = max(
            2,
            min(config.CANDIDATES_PER_CHUNK, round(config.PLANNER_TARGET_CANDIDATES / len(selected))),
        )

    plan: list[tuple[dict, int]] = []
    for chunk in selected:
        word_count = len(str(chunk.get("text", "")).split())
        per_chunk = (
            min(base_per_chunk, config.PLANNER_SHORT_CHUNK_MAX_CANDIDATES)
            if word_count < config.PLANNER_SHORT_CHUNK_WORDS
            else base_per_chunk
        )
        plan.append((chunk, per_chunk))
    return plan


def _parse_and_prefilter(
    raw_questions: list[dict],
    chunk: dict,
    allowed_levels: set[str] | None = None,
) -> tuple[list[dict], int]:
    """Ham LLM adaylarını Pydantic ile doğrula ve deterministik ön filtreden geçir."""
    passed: list[dict] = []
    total_valid = 0
    for q in raw_questions:
        item = dict(q)
        for key, default in DEFAULTS.items():
            if item.get(key) is None:
                item[key] = default
        item["chapter"] = chunk["id"]
        if allowed_levels is not None and item.get("level") not in allowed_levels:
            continue
        try:
            cand = Question(id=0, **{k: v for k, v in item.items() if k != "id"}).model_dump()
        except ValidationError:
            continue
        total_valid += 1
        ok_pre, note = _prefilter_candidate(cand, chunk["text"])
        if ok_pre:
            passed.append(cand)
        else:
            cand["review_ok"] = False
            cand["review_note"] = note
            cand["roundtrip_ok"] = False
    return passed, total_valid


def _generate_candidates(profile: dict) -> tuple[list[dict], set[int], int]:
    """Dinamik bütçe ile ilk tur aday sorularını üret ve ön filtreden geçir."""
    summary = json.dumps(profile["global"], ensure_ascii=False)
    plan = _select_chunks_and_budget(profile["chapters"])
    sampled_ids: set[int] = set()
    prefiltered: list[dict] = []
    total_raw = 0

    for chunk, n_req in plan:
        sampled_ids.add(chunk["id"])
        try:
            data = chat_json(
                render("planner", n=n_req, profile=summary, chapter_text=chunk["text"]),
                temperature=0.4,
                schema=PlannerOutput,
            )
        except ValueError:
            print(f"Chunk {chunk['id']}: generation failed")
            continue
        passed, n_valid = _parse_and_prefilter(data.get("questions", []), chunk)
        total_raw += n_valid
        prefiltered.extend(passed)
        print(f"Chunk {chunk['id']}: {n_valid} candidates (requested {n_req}, prefiltered {len(passed)})")

    return prefiltered, sampled_ids, total_raw


def _review(cand: dict, chunk_text: str) -> tuple[bool, str]:
    prompt = render(
        "question_review",
        chapter_text=chunk_text,
        question=cand["text"],
        level=cand["level"],
        reference_answer=cand["reference_answer"],
        evidence=cand["evidence"],
    )
    try:
        r = chat_json(prompt, temperature=0.0, schema=QuestionReview)
        return bool(r.get("ok", False)), str(r.get("problem", ""))
    except ValueError:
        return False, "review failed"


def _roundtrip_verify(cand: dict) -> tuple[bool, str, str]:
    """Yalnızca (soru + kanıt) göstererek cevap üret ve referans cevapla hibrit kıyasla."""
    prompt = render("roundtrip_answer", question=cand["text"], evidence=cand["evidence"])
    try:
        ans = chat_json(prompt, temperature=0.0, schema=RoundTripAnswer)
    except ValueError:
        return False, "", "roundtrip: answer call failed"

    pred = str(ans.get("answer", "")).strip()
    if not bool(ans.get("answerable", False)) or not pred:
        return False, pred, "roundtrip: unanswerable from evidence"

    core_ref = _strip_optional(str(cand.get("reference_answer", "")))
    ref_ct = set(_content_tokens(core_ref))
    pred_ct = set(_content_tokens(pred))

    # Stop-word hariç anlamlı kelime kapsama oranı ile hızlı geçiş
    if ref_ct:
        overlap = len(ref_ct & pred_ct) / len(ref_ct)
    else:
        ref_all = set(_tokens(core_ref))
        pred_all = set(_tokens(pred))
        overlap = len(ref_all & pred_all) / len(ref_all) if ref_all else 0.0

    if overlap >= config.PLANNER_ROUNDTRIP_MIN_OVERLAP:
        return True, pred, ""

    # Düşük kelime örtüşmesinde eşanlamlı/parafraze cevapları hakemle kontrol et
    match_prompt = render(
        "roundtrip_match",
        question=cand["text"],
        reference_answer=core_ref,
        predicted_answer=pred,
    )
    try:
        res = chat_json(match_prompt, temperature=0.0, schema=RoundTripMatch)
    except ValueError:
        return False, pred, "roundtrip: match call failed"

    if bool(res.get("matches", False)):
        return True, pred, ""
    reason = str(res.get("reason", "")).strip() or "answer mismatch"
    return False, pred, f"roundtrip: {reason}"


def _pick_with_roundtrip(
    pool: list[dict],
    need: int,
    chosen: list[dict],
    prefer_detail: bool,
    rt_cache: dict[int, bool],
) -> list[dict]:
    """Bölümlere yayarak, tekilleştirerek ve kota dolana kadar tembel round-trip ile seç."""
    remaining = list(pool)
    picked: list[dict] = []

    while remaining and len(picked) < need:
        all_selected = chosen + picked
        remaining = [
            c for c in remaining
            if not any(_is_duplicate_pair(c, x) for x in all_selected)
        ]
        if not remaining:
            break

        def used(c: dict) -> int:
            return sum(1 for x in all_selected if x["chapter"] == c["chapter"])

        remaining.sort(key=lambda c: (used(c), not (prefer_detail and c["is_detail"])))
        cand = remaining.pop(0)

        cid = id(cand)
        if cid not in rt_cache:
            rt_ok, rt_ans, rt_note = _roundtrip_verify(cand)
            cand["roundtrip_ok"] = rt_ok
            cand["roundtrip_answer"] = rt_ans
            rt_cache[cid] = rt_ok
            if not rt_ok:
                cand["review_ok"] = False
                cand["review_note"] = rt_note

        if not rt_cache[cid]:
            continue
        picked.append(cand)

    return picked


def _build_avoid_list(chosen: list[dict], chunk_id: int) -> str:
    """Retry promptu için tekrar edilmemesi gereken kısa soru listesi üret."""
    relevant = [c for c in chosen if c["chapter"] == chunk_id] + [
        c for c in chosen if c["chapter"] != chunk_id
    ]
    lines = [f"- {c['text']}" for c in relevant[:8]]
    return "\n".join(lines) if lines else "- (none yet)"


def _retry_missing_levels(
    profile: dict,
    chosen: list[dict],
    missing: dict[str, int],
    sampled_ids: set[int],
    rt_cache: dict[int, bool],
) -> int:
    """Kota dolmayan seviyeler için kontrollü hedefli retry uygula; sızıntı yapma."""
    summary = json.dumps(profile["global"], ensure_ascii=False)
    chapters = profile["chapters"]
    retried_chunks: set[int] = set()
    rounds_run = 0

    for round_idx in range(1, config.PLANNER_MAX_RETRY_ROUNDS + 1):
        active_missing = {lv: n for lv, n in missing.items() if n > 0}
        if not active_missing:
            break
        rounds_run = round_idx

        def chunk_priority(ch: dict) -> tuple[int, int, int]:
            cid = ch["id"]
            used_cnt = sum(1 for x in chosen if x["chapter"] == cid)
            return (
                1 if cid in retried_chunks else 0,
                1 if cid in sampled_ids else 0,   # örneklenmemiş parçalara öncelik
                used_cnt,
            )

        ordered_chunks = sorted(chapters, key=chunk_priority)
        max_chunks_this_round = min(len(ordered_chunks), max(1, min(3, sum(active_missing.values()))))
        retry_chunks = ordered_chunks[:max_chunks_this_round]

        new_candidates: list[dict] = []
        for chunk in retry_chunks:
            retried_chunks.add(chunk["id"])
            n_req = min(3, max(1, sum(active_missing.values())))
            if len(str(chunk.get("text", "")).split()) < config.PLANNER_SHORT_CHUNK_WORDS:
                n_req = min(n_req, config.PLANNER_SHORT_CHUNK_MAX_CANDIDATES)
            prompt = render(
                "planner_retry",
                n=n_req,
                target_levels=", ".join(active_missing.keys()),
                avoid_list=_build_avoid_list(chosen, chunk["id"]),
                profile=summary,
                chapter_text=chunk["text"],
            )
            try:
                data = chat_json(prompt, temperature=0.4, schema=PlannerOutput)
            except ValueError:
                continue
            passed, _ = _parse_and_prefilter(
                data.get("questions", []),
                chunk,
                allowed_levels=set(active_missing.keys()),
            )
            new_candidates.extend(passed)

        new_candidates = _dedup_prefiltered(new_candidates)
        chunk_text = {c["id"]: c["text"] for c in chapters}
        reviewed_ok: list[dict] = []
        for cand in new_candidates:
            if any(_is_duplicate_pair(cand, x) for x in chosen):
                continue
            cand["review_ok"], cand["review_note"] = _review(cand, chunk_text[cand["chapter"]])
            if cand["review_ok"]:
                reviewed_ok.append(cand)

        for level, need in list(active_missing.items()):
            if need <= 0:
                continue
            pool = [c for c in reviewed_ok if c["level"] == level]
            got = _pick_with_roundtrip(
                pool,
                need,
                chosen,
                prefer_detail=(level == "recall"),
                rt_cache=rt_cache,
            )
            chosen.extend(got)
            missing[level] -= len(got)

    return rounds_run


def plan_questions(profile: dict) -> list[dict]:
    chunk_text = {c["id"]: c["text"] for c in profile["chapters"]}
    prefiltered, sampled_ids, total_raw = _generate_candidates(profile)
    deduped = _dedup_prefiltered(prefiltered)

    # Sıkı denetçi yalnızca ön filtre ve ön tekilleştirmeden geçen adayları inceler
    for c in deduped:
        c["review_ok"], c["review_note"] = _review(c, chunk_text[c["chapter"]])

    approved = [c for c in deduped if c["evidence_verified"] and c["review_ok"]]
    print(
        f"\nCandidates: {total_raw} | prefiltered: {len(prefiltered)} | "
        f"deduped: {len(deduped)} | approved by reviewer: {len(approved)}"
    )

    chosen: list[dict] = []
    rt_cache: dict[int, bool] = {}
    missing: dict[str, int] = {}

    for level, need in QUOTA.items():
        pool = [c for c in approved if c["level"] == level]
        got = _pick_with_roundtrip(
            pool,
            need,
            chosen,
            prefer_detail=(level == "recall"),
            rt_cache=rt_cache,
        )
        chosen.extend(got)
        missing[level] = need - len(got)

    retry_rounds = 0
    if any(n > 0 for n in missing.values()):
        retry_rounds = _retry_missing_levels(profile, chosen, missing, sampled_ids, rt_cache)

    for level, rem in missing.items():
        if rem > 0:
            print(f"WARNING: could not find {rem} more verified '{level}' question(s).")

    rt_tested = len(rt_cache)
    rt_passed = sum(1 for ok in rt_cache.values() if ok)
    print(
        f"Round-trip: {rt_passed}/{rt_tested} passed | "
        f"retry rounds: {retry_rounds} | final selected: {len(chosen)}"
    )

    chosen.sort(key=lambda c: c["chapter"])   # kitap sırasına göre sor
    for i, c in enumerate(chosen, 1):
        c["id"] = i
        c["evidence_paragraph"] = extract_evidence_paragraph(
            c["evidence"], chunk_text.get(c["chapter"], "")
        )
    return chosen
