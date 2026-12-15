import argparse
import json
import sys
from pathlib import Path

import config
from agents.planner import extract_evidence_paragraph, verify_evidence


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Soru setindeki kanıt alıntılarını ve paragraf bağlamlarını doğrula"
    )
    parser.add_argument("slug", help="data/profiles ve data/questions altındaki kitap slug adı")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Soru dosyasına yazmadan yalnızca doğrulama sonucunu raporla",
    )
    args = parser.parse_args()

    profile_path = Path(f"data/profiles/{args.slug}.json")
    qpath = Path(f"data/questions/{args.slug}.json")
    if not profile_path.exists():
        print(f"ERROR: Profile file not found: {profile_path}", file=sys.stderr)
        sys.exit(1)
    if not qpath.exists():
        print(f"ERROR: Questions file not found: {qpath}", file=sys.stderr)
        sys.exit(1)

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    chapters = profile.get("chapters", [])
    chapters_by_id = {c["id"]: c.get("text", "") for c in chapters}
    book_text_raw = "\n\n".join(c.get("text", "") for c in chapters)

    questions = json.loads(qpath.read_text(encoding="utf-8"))
    ok_count = 0
    para_ok_count = 0
    para_over_limit = 0

    for q in questions:
        ev_orig = str(q.get("evidence", ""))
        ch_text = chapters_by_id.get(q.get("chapter"), "")

        # Önce sorunun ait olduğu parçada, eşleşmezse tüm kitap metninde doğrula
        ok, snapped = verify_evidence(ev_orig, ch_text) if ch_text else (False, ev_orig.strip())
        if not ok:
            ok, snapped = verify_evidence(ev_orig, book_text_raw)

        ev_changed = False
        if ok:
            ok_count += 1
            ev_changed = snapped != ev_orig
            if not args.check_only:
                q["evidence"] = snapped
            status = "OK"
        elif len(snapped.split()) < config.PLANNER_MIN_EVIDENCE_WORDS:
            status = f"TOO SHORT (<{config.PLANNER_MIN_EVIDENCE_WORDS} words)"
        else:
            status = "NOT FOUND"

        if not args.check_only:
            q["evidence_verified"] = ok

        para = str(q.get("evidence_paragraph", "")).strip()
        if not args.check_only and ok and (ev_changed or not para):
            source = ch_text if ch_text else book_text_raw
            refreshed = extract_evidence_paragraph(snapped, source)
            if not refreshed and source is not book_text_raw:
                refreshed = extract_evidence_paragraph(snapped, book_text_raw)
            if refreshed:
                q["evidence_paragraph"] = refreshed
                para = refreshed

        para_words = len(para.split()) if para else 0
        if para:
            para_ok_count += 1
        if para_words > config.EVAL_PARAGRAPH_MAX_WORDS:
            para_over_limit += 1
            para_tag = f"para={para_words}w>MAX"
        elif para:
            para_tag = f"para={para_words}w"
        else:
            para_tag = "para=EMPTY"

        print(f"{q['id']} {status} [{para_tag}] - {q['text']}")

    mode_label = "check-only (not written)" if args.check_only else f"updated ({qpath})"
    if not args.check_only:
        qpath.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\nVerified: {ok_count}/{len(questions)} | "
        f"evidence_paragraph filled: {para_ok_count}/{len(questions)} "
        f"(over_limit={para_over_limit}) | mode: {mode_label}"
    )


if __name__ == "__main__":
    main()