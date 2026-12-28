"""LLM çağrısı yapmadan profil ve soru seti kalitesini ölçen deterministik script."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Doğrudan `python eval/eval_pipeline.py` çağrılarında proje kökünü import yoluna ekle
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from agents.interviewer import YES_NO_STARTS
from agents.planner import (
    CROSS_LEAK_GENERIC_WORDS,
    QUOTA,
    _norm,
    _strip_optional,
    extract_character_tokens,
)

# Sabit eşikler ve yardımcı kümeler
SHORT_EVIDENCE_MIN_WORDS = 5
MAX_REF_ANSWER_WORDS = 15
DUPLICATE_EVIDENCE_JACCARD = 0.60
KEY_DETAIL_GROUNDED_THRESHOLD = 0.70

EXTENDED_YES_NO_STARTS = tuple(YES_NO_STARTS) + ("can", "could", "should", "may", "might")

CHAPTER_REQUIRED_KEYS = ("summary", "characters", "events", "setting", "emotions")
GLOBAL_REQUIRED_KEYS = ("overall_summary", "main_characters", "main_idea", "central_message", "key_details")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "had", "has", "have",
    "he", "her", "hers", "him", "his", "in", "into", "is", "it", "its", "of",
    "on", "or", "out", "she", "so", "some", "that", "the", "their", "them",
    "then", "there", "they", "this", "to", "up", "was", "were", "what", "when",
    "where", "which", "who", "will", "with", "would", "after", "about",
}


def _tokens(text: str) -> list[str]:
    """Normalize edilmiş metinden alfabetik/sayısal kelime listesi çıkar."""
    return re.findall(r"[a-z0-9']+", _norm(text))


def _content_tokens(text: str) -> list[str]:
    """Stop-word dışındaki anlamlı kelimeleri döndür."""
    return [t for t in _tokens(text) if t not in STOPWORDS and len(t) > 1]


def _verify_character_names(names: list[str], norm_book: str) -> dict:
    """Karakter adlarının kitap metninde birebir ve parça bazlı doğrulanma oranını hesapla."""
    exact_ok = 0
    part_ok = 0
    unverified = []
    for raw_name in names:
        name = _norm(str(raw_name))
        if not name:
            unverified.append(raw_name)
            continue
        is_exact = name in norm_book
        if is_exact:
            exact_ok += 1
            part_ok += 1
            continue
        # Virgül veya 'and' ile birleştirilmiş karakter adlarını parça bazında kontrol et
        parts = [p.strip() for p in re.split(r",|\band\b", name) if p.strip()]
        if parts and all(p in norm_book for p in parts):
            part_ok += 1
        else:
            unverified.append(raw_name)
    total = len(names)
    return {
        "total": total,
        "exact_verified": exact_ok,
        "exact_rate": round(exact_ok / total, 4) if total else 0.0,
        "part_verified": part_ok,
        "part_rate": round(part_ok / total, 4) if total else 0.0,
        "unverified": unverified,
    }


def _verify_key_details(key_details: list[str], norm_book: str, book_token_set: set[str]) -> dict:
    """key_details öğeleri için hem birebir alt dizgi hem stop-word hariç kelime kapsama metriği."""
    items = []
    exact_count = 0
    grounded_count = 0
    coverages = []

    for detail in key_details:
        d_str = str(detail)
        norm_d = _norm(d_str)
        is_exact = bool(norm_d) and (norm_d in norm_book)
        if is_exact:
            exact_count += 1

        c_tokens = _content_tokens(d_str)
        if c_tokens:
            ungrounded = [t for t in c_tokens if t not in book_token_set]
            coverage = (len(c_tokens) - len(ungrounded)) / len(c_tokens)
        else:
            ungrounded = []
            coverage = 0.0

        is_grounded = is_exact or (coverage >= KEY_DETAIL_GROUNDED_THRESHOLD)
        if is_grounded:
            grounded_count += 1
        coverages.append(coverage)
        items.append({
            "text": d_str,
            "exact_in_book": is_exact,
            "token_coverage": round(coverage, 4),
            "grounded": is_grounded,
            "ungrounded_tokens": ungrounded,
        })

    total = len(key_details)
    return {
        "total": total,
        "exact_in_book_count": exact_count,
        "exact_in_book_rate": round(exact_count / total, 4) if total else 0.0,
        "grounded_count": grounded_count,
        "grounded_rate": round(grounded_count / total, 4) if total else 0.0,
        "token_coverage_avg": round(sum(coverages) / total, 4) if total else 0.0,
        "grounded_threshold": KEY_DETAIL_GROUNDED_THRESHOLD,
        "details": items,
    }


def _check_missing_fields(profile: dict) -> dict:
    """Bölüm ve global analizlerdeki eksik veya boş alanları say."""
    chapter_issues = []
    empty_possible_lesson = 0

    for ch in profile.get("chapters", []):
        cid = ch.get("id", "?")
        analysis = ch.get("analysis") or {}
        if not isinstance(analysis, dict):
            chapter_issues.append(f"chapter {cid}: analysis is not a dict")
            continue
        for key in CHAPTER_REQUIRED_KEYS:
            val = analysis.get(key)
            if key not in analysis:
                chapter_issues.append(f"chapter {cid}: missing '{key}'")
            elif val is None or (isinstance(val, (str, list, dict)) and len(val) == 0):
                chapter_issues.append(f"chapter {cid}: empty '{key}'")
        if not str(analysis.get("possible_lesson", "")).strip():
            empty_possible_lesson += 1

    global_issues = []
    global_info = profile.get("global") or {}
    if not isinstance(global_info, dict):
        global_issues.append("global: not a dict")
    else:
        for key in GLOBAL_REQUIRED_KEYS:
            val = global_info.get(key)
            if key not in global_info:
                global_issues.append(f"global: missing '{key}'")
            elif val is None or (isinstance(val, (str, list, dict)) and len(val) == 0):
                global_issues.append(f"global: empty '{key}'")

    return {
        "chapter_missing_or_empty_count": len(chapter_issues),
        "chapter_issues": chapter_issues,
        "chapter_empty_possible_lesson_count": empty_possible_lesson,
        "global_missing_or_empty_count": len(global_issues),
        "global_issues": global_issues,
        "total_missing_or_empty_count": len(chapter_issues) + len(global_issues),
    }


def evaluate_profile(profile: dict) -> tuple[dict, str]:
    """Profil/özet metriklerini hesapla ve normalize edilmiş tam kitap metnini döndür."""
    chapters = profile.get("chapters", [])
    full_book_raw = "\n\n".join(str(c.get("text", "")) for c in chapters)
    norm_book = _norm(full_book_raw)
    book_token_set = set(_tokens(full_book_raw))

    word_counts = [len(str(c.get("text", "")).split()) for c in chapters]
    total_words = sum(word_counts)

    analyses_json = json.dumps([c.get("analysis", {}) for c in chapters], ensure_ascii=False)
    analyses_chars = len(analyses_json)
    analyses_est_tokens = round(analyses_chars / 4.0, 1)

    global_prompt_path = ROOT / "prompts" / "analyzer_global.txt"
    template_chars = len(global_prompt_path.read_text(encoding="utf-8")) if global_prompt_path.exists() else 0
    global_prompt_est_tokens = round((analyses_chars + template_chars) / 4.0, 1)

    global_info = profile.get("global") or {}
    main_char_names = [
        c.get("name", "") for c in global_info.get("main_characters", []) if isinstance(c, dict)
    ]
    chapter_char_names = [
        c.get("name", "")
        for ch in chapters
        for c in (ch.get("analysis") or {}).get("characters", [])
        if isinstance(c, dict)
    ]
    key_details = global_info.get("key_details", []) if isinstance(global_info, dict) else []

    chapter_nums = {c.get("chapter_num") for c in chapters if c.get("chapter_num") is not None}
    unique_chapter_count = len(chapter_nums) if chapter_nums else None
    grounding = profile.get("grounding") or {}
    merge_calls = grounding.get("merge_calls") if isinstance(grounding, dict) else None

    metrics = {
        "title": profile.get("title", ""),
        "chunk_count": len(chapters),
        "unique_chapter_count": unique_chapter_count,
        "grounding_summary": {
            "merge_calls": merge_calls,
        },
        "chunk_word_counts": {
            "per_chunk": word_counts,
            "total_words": total_words,
            "min_words": min(word_counts) if word_counts else 0,
            "max_words": max(word_counts) if word_counts else 0,
            "avg_words": round(total_words / len(word_counts), 1) if word_counts else 0.0,
        },
        "context_usage": {
            "chapter_analyses_chars": analyses_chars,
            "chapter_analyses_est_tokens": analyses_est_tokens,
            "global_prompt_est_tokens": global_prompt_est_tokens,
            "num_ctx": config.NUM_CTX,
            "ctx_ratio": round(analyses_est_tokens / config.NUM_CTX, 4),
            "global_prompt_ctx_ratio": round(global_prompt_est_tokens / config.NUM_CTX, 4),
        },
        "character_verification": {
            "global_main_characters": _verify_character_names(main_char_names, norm_book),
            "chapter_characters": _verify_character_names(chapter_char_names, norm_book),
        },
        "key_details_verification": _verify_key_details(key_details, norm_book, book_token_set),
        "missing_or_empty_fields": _check_missing_fields(profile),
    }
    return metrics, norm_book


def _jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / len(tokens_a | tokens_b)


def evaluate_questions(
    questions: list[dict],
    norm_book: str,
    *,
    ignore_tokens: set[str] | None = None,
) -> dict:
    """Soru seti kalite metriklerini deterministik olarak hesapla."""
    total = len(questions)
    level_counts = Counter(q.get("level", "unknown") for q in questions)
    quota_diff = {lv: level_counts.get(lv, 0) - target for lv, target in QUOTA.items()}

    flag_verified = 0
    reverified = 0
    short_evidence_ids = []
    yes_no_ids = []
    long_ref_ids = []
    long_ref_no_opt_ids = []
    review_failed_ids = []
    review_missing_ids = []
    roundtrip_failed_ids = []
    para_filled = 0
    para_word_counts = []
    para_over_limit_ids = []

    norm_evidences = []
    token_sets = []

    for q in questions:
        qid = q.get("id")
        if q.get("evidence_verified") is True:
            flag_verified += 1

        ev_raw = str(q.get("evidence", ""))
        ev_norm = _norm(ev_raw)
        if ev_norm and ev_norm in norm_book:
            reverified += 1

        if len(ev_raw.split()) < SHORT_EVIDENCE_MIN_WORDS:
            short_evidence_ids.append(qid)

        q_words = str(q.get("text", "")).strip().split()
        first_word = q_words[0].lower().strip("\"'¿¡(") if q_words else ""
        if first_word in EXTENDED_YES_NO_STARTS:
            yes_no_ids.append(qid)

        ref_raw = str(q.get("reference_answer", "")).strip()
        if len(ref_raw.split()) > MAX_REF_ANSWER_WORDS:
            long_ref_ids.append(qid)
        ref_no_opt = re.sub(r"\(\s*optional:.*?\)", "", ref_raw, flags=re.I).strip()
        if len(ref_no_opt.split()) > MAX_REF_ANSWER_WORDS:
            long_ref_no_opt_ids.append(qid)

        if "review_ok" not in q:
            review_missing_ids.append(qid)
        elif q.get("review_ok") is False:
            review_failed_ids.append(qid)

        if q.get("roundtrip_ok") is False:
            roundtrip_failed_ids.append(qid)

        para_raw = str(q.get("evidence_paragraph", "")).strip()
        if para_raw:
            para_filled += 1
            pw = len(para_raw.split())
            para_word_counts.append(pw)
            if pw > config.EVAL_PARAGRAPH_MAX_WORDS:
                para_over_limit_ids.append(qid)

        norm_evidences.append((qid, ev_norm))
        token_sets.append(set(_tokens(ev_raw)))

    # Aynı veya yüksek örtüşmeli kanıt, referans containment ve cross-leak çiftleri
    ignored = ignore_tokens or set()
    ref_token_sets = [
        set(_content_tokens(_strip_optional(str(q.get("reference_answer", ""))))) - ignored
        for q in questions
    ]
    q_token_sets = [
        set(_content_tokens(str(q.get("text", "")))) - ignored
        for q in questions
    ]

    duplicate_pairs = []
    ref_overlap_pairs = []
    cross_leak_pairs = []
    for i in range(total):
        id_a, ev_a = norm_evidences[i]
        for j in range(i + 1, total):
            id_b, ev_b = norm_evidences[j]
            if ev_a and ev_b:
                jac = _jaccard(token_sets[i], token_sets[j])
                reason = None
                if ev_a == ev_b:
                    reason = "exact"
                elif ev_a in ev_b or ev_b in ev_a:
                    reason = "substring"
                elif jac >= DUPLICATE_EVIDENCE_JACCARD:
                    reason = "jaccard"
                if reason:
                    duplicate_pairs.append({
                        "id1": id_a,
                        "id2": id_b,
                        "reason": reason,
                        "jaccard": round(jac, 4),
                    })

            ra, rb = ref_token_sets[i], ref_token_sets[j]
            if ra and rb:
                shared = ra & rb
                cont = len(shared) / min(len(ra), len(rb))
                if (
                    len(shared) >= config.PLANNER_DEDUP_REF_MIN_SHARED
                    and cont >= config.PLANNER_DEDUP_REF_CONTAINMENT
                ):
                    ref_overlap_pairs.append({
                        "id1": id_a,
                        "id2": id_b,
                        "containment": round(cont, 4),
                        "shared": sorted(shared),
                    })

        for j in range(total):
            if i == j:
                continue
            q_src = q_token_sets[i] - CROSS_LEAK_GENERIC_WORDS
            r_novel = (ref_token_sets[j] - q_token_sets[j]) - CROSS_LEAK_GENERIC_WORDS
            if q_src and len(r_novel) >= config.PLANNER_CROSS_LEAK_MIN_NOVEL:
                leaked = q_src & r_novel
                ratio = len(leaked) / len(r_novel)
                if ratio >= config.PLANNER_CROSS_LEAK_OVERLAP:
                    cross_leak_pairs.append({
                        "from_id": id_a,
                        "to_id": norm_evidences[j][0],
                        "overlap": round(ratio, 4),
                        "leaked": sorted(leaked),
                    })

    return {
        "total_questions": total,
        "level_distribution": dict(level_counts),
        "quota": dict(QUOTA),
        "quota_diff": quota_diff,
        "evidence_verified_flag_count": flag_verified,
        "evidence_verified_flag_rate": round(flag_verified / total, 4) if total else 0.0,
        "evidence_reverified_count": reverified,
        "evidence_reverified_rate": round(reverified / total, 4) if total else 0.0,
        "short_evidence_threshold": SHORT_EVIDENCE_MIN_WORDS,
        "short_evidence_count": len(short_evidence_ids),
        "short_evidence_ids": short_evidence_ids,
        "duplicate_evidence_jaccard_threshold": DUPLICATE_EVIDENCE_JACCARD,
        "duplicate_evidence_count": len(duplicate_pairs),
        "duplicate_evidence_pairs": duplicate_pairs,
        "ref_overlap_count": len(ref_overlap_pairs),
        "ref_overlap_pairs": ref_overlap_pairs,
        "cross_leak_count": len(cross_leak_pairs),
        "cross_leak_pairs": cross_leak_pairs,
        "yes_no_question_count": len(yes_no_ids),
        "yes_no_question_ids": yes_no_ids,
        "max_reference_answer_words": MAX_REF_ANSWER_WORDS,
        "long_reference_answer_count": len(long_ref_ids),
        "long_reference_answer_ids": long_ref_ids,
        "long_reference_answer_without_optional_count": len(long_ref_no_opt_ids),
        "long_reference_answer_without_optional_ids": long_ref_no_opt_ids,
        "review_failed_leaked_count": len(review_failed_ids),
        "review_failed_leaked_ids": review_failed_ids,
        "review_field_missing_count": len(review_missing_ids),
        "review_field_missing_ids": review_missing_ids,
        "roundtrip_failed_count": len(roundtrip_failed_ids),
        "roundtrip_failed_ids": roundtrip_failed_ids,
        "evidence_paragraph_filled_count": para_filled,
        "evidence_paragraph_filled_rate": round(para_filled / total, 4) if total else 0.0,
        "evidence_paragraph_max_words": max(para_word_counts) if para_word_counts else 0,
        "evidence_paragraph_over_limit_ids": para_over_limit_ids,
    }


def _print_summary(slug: str, report: dict) -> None:
    pm = report["profile_metrics"]
    qm = report["question_metrics"]
    cw = pm["chunk_word_counts"]
    ctx = pm["context_usage"]
    gch = pm["character_verification"]["global_main_characters"]
    cch = pm["character_verification"]["chapter_characters"]
    kd = pm["key_details_verification"]
    mf = pm["missing_or_empty_fields"]

    gs = pm.get("grounding_summary") or {}
    uniq_ch = pm.get("unique_chapter_count")
    chunk_words_desc = (
        f"min={cw['min_words']}, avg={cw['avg_words']}, max={cw['max_words']}"
        if len(cw["per_chunk"]) > 12
        else f"words: {cw['per_chunk']}, avg={cw['avg_words']}"
    )

    print(f"=== Pipeline Baseline Report: {slug} ({pm['title']}) ===")
    print("\n[Profile / Summary Metrics]")
    ch_extra = f" | unique_chapters={uniq_ch}" if uniq_ch is not None else ""
    merge_extra = f" | merge_calls={gs.get('merge_calls')}" if gs.get("merge_calls") is not None else ""
    print(f"  Chunks:                     {pm['chunk_count']} ({chunk_words_desc}, total={cw['total_words']}){ch_extra}{merge_extra}")
    print(f"  chapter_analyses est tok:   {ctx['chapter_analyses_est_tokens']} / {ctx['num_ctx']} ({ctx['ctx_ratio']*100:.1f}%) | with prompt: {ctx['global_prompt_est_tokens']} ({ctx['global_prompt_ctx_ratio']*100:.1f}%)")
    print(f"  Global chars verified:      exact={gch['exact_verified']}/{gch['total']} ({gch['exact_rate']*100:.1f}%) | part={gch['part_verified']}/{gch['total']} ({gch['part_rate']*100:.1f}%)")
    print(f"  Chapter chars verified:     exact={cch['exact_verified']}/{cch['total']} ({cch['exact_rate']*100:.1f}%) | part={cch['part_verified']}/{cch['total']} ({cch['part_rate']*100:.1f}%)")
    print(f"  key_details verified:       exact={kd['exact_in_book_count']}/{kd['total']} ({kd['exact_in_book_rate']*100:.1f}%) | grounded(>={kd['grounded_threshold']})={kd['grounded_count']}/{kd['total']} ({kd['grounded_rate']*100:.1f}%) | avg_cov={kd['token_coverage_avg']*100:.1f}%")
    print(f"  Missing/empty fields:       {mf['total_missing_or_empty_count']} (empty possible_lesson: {mf['chapter_empty_possible_lesson_count']})")

    print("\n[Question Set Metrics]")
    print(f"  Total questions:            {qm['total_questions']} | levels={qm['level_distribution']} | quota_diff={qm['quota_diff']}")
    print(f"  evidence_verified (flag):   {qm['evidence_verified_flag_count']}/{qm['total_questions']} ({qm['evidence_verified_flag_rate']*100:.1f}%) | reverified={qm['evidence_reverified_count']}/{qm['total_questions']} ({qm['evidence_reverified_rate']*100:.1f}%)")
    print(f"  evidence_paragraph filled:  {qm['evidence_paragraph_filled_count']}/{qm['total_questions']} ({qm['evidence_paragraph_filled_rate']*100:.1f}%) | max_words={qm['evidence_paragraph_max_words']} (over_limit={qm['evidence_paragraph_over_limit_ids']})")
    print(f"  Short evidence (<{qm['short_evidence_threshold']} words):  {qm['short_evidence_count']} {qm['short_evidence_ids']}")
    print(f"  Duplicate evidence pairs:   {qm['duplicate_evidence_count']} {[(p['id1'], p['id2'], p['reason']) for p in qm['duplicate_evidence_pairs']]}")
    print(f"  Ref containment pairs:      {qm['ref_overlap_count']} {[(p['id1'], p['id2'], p['containment']) for p in qm['ref_overlap_pairs']]}")
    print(f"  Cross-leak pairs:           {qm['cross_leak_count']} {[(p['from_id'], p['to_id'], p['overlap']) for p in qm['cross_leak_pairs']]}")
    print(f"  Yes/No questions:           {qm['yes_no_question_count']} {qm['yes_no_question_ids']}")
    print(f"  Ref answer >{qm['max_reference_answer_words']} words:       {qm['long_reference_answer_count']} {qm['long_reference_answer_ids']} | excl. optional: {qm['long_reference_answer_without_optional_count']} {qm['long_reference_answer_without_optional_ids']}")
    print(f"  review_ok=False leaked:     {qm['review_failed_leaked_count']} {qm['review_failed_leaked_ids']} | missing field: {qm['review_field_missing_count']} | roundtrip_ok=False: {qm['roundtrip_failed_count']} {qm['roundtrip_failed_ids']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministik profil ve soru seti ölçüm aracı")
    parser.add_argument("--slug", default="peter_rabbit", help="data/profiles ve data/questions altındaki kitap slug adı")
    parser.add_argument("--tag", default="baseline", help="Çıktı dosya etiketi (varsayılan: baseline)")
    parser.add_argument("--no-save", action="store_true", help="JSON dosyası yazmadan yalnızca terminale yazdır")
    parser.add_argument("--overwrite", action="store_true", help="Hedef sonuç dosyası zaten varsa üzerine yaz")
    args = parser.parse_args()

    profile_path = ROOT / "data" / "profiles" / f"{args.slug}.json"
    questions_path = ROOT / "data" / "questions" / f"{args.slug}.json"

    if not profile_path.exists():
        print(f"ERROR: Profile file not found: {profile_path}", file=sys.stderr)
        sys.exit(1)
    if not questions_path.exists():
        print(f"ERROR: Questions file not found: {questions_path}", file=sys.stderr)
        sys.exit(1)

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    profile_metrics, norm_book = evaluate_profile(profile)
    char_tokens = extract_character_tokens(profile)
    question_metrics = evaluate_questions(questions, norm_book, ignore_tokens=char_tokens)

    report = {
        "slug": args.slug,
        "tag": args.tag,
        "profile_metrics": profile_metrics,
        "question_metrics": question_metrics,
    }
    _print_summary(args.slug, report)

    if not args.no_save:
        out_dir = ROOT / "eval" / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"pipeline_{args.slug}_{args.tag}.json"
        if out_path.exists() and not args.overwrite:
            print(
                f"\nERROR: Target file already exists (use --overwrite or a different --tag): {out_path}",
                file=sys.stderr,
            )
            sys.exit(1)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved report to: {out_path}")


if __name__ == "__main__":
    main()
