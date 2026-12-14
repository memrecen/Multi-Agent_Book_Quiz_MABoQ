import json
import sys
from pathlib import Path

import config
from agents.planner import verify_evidence

slug = sys.argv[1]
profile = json.loads(Path(f"data/profiles/{slug}.json").read_text(encoding="utf-8"))
book_text_raw = "\n\n".join(c["text"] for c in profile["chapters"])

qpath = Path(f"data/questions/{slug}.json")
questions = json.loads(qpath.read_text(encoding="utf-8"))
for q in questions:
    ok, snapped = verify_evidence(q.get("evidence", ""), book_text_raw)
    if ok:
        q["evidence"] = snapped
        status = "OK"
    elif len(snapped.split()) < config.PLANNER_MIN_EVIDENCE_WORDS:
        status = f"TOO SHORT (<{config.PLANNER_MIN_EVIDENCE_WORDS} words)"
    else:
        status = "NOT FOUND"
    q["evidence_verified"] = ok
    print(q["id"], status, "-", q["text"])
qpath.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")