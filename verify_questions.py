import json
import sys
from pathlib import Path

from agents.planner import _norm

slug = sys.argv[1]
profile = json.loads(Path(f"data/profiles/{slug}.json").read_text(encoding="utf-8"))
book_text = _norm("\n\n".join(c["text"] for c in profile["chapters"]))

qpath = Path(f"data/questions/{slug}.json")
questions = json.loads(qpath.read_text(encoding="utf-8"))
for q in questions:
    ev = _norm(q["evidence"])
    q["evidence_verified"] = bool(ev) and ev in book_text
    print(q["id"], "OK" if q["evidence_verified"] else "NOT FOUND", "-", q["text"])
qpath.write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")