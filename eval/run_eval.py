import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

import config
from agents.evaluator import VALID_MODES, evaluate
from agents.planner import extract_evidence_paragraph


def enrich_questions_with_paragraphs(
    questions: dict[int, dict],
    profile_path: Path,
) -> dict[int, dict]:
    """Mevcut soru dosyasına dokunmadan bellek içinde evidence_paragraph bağlamı ekle."""
    if not profile_path.exists():
        return {qid: dict(q) for qid, q in questions.items()}

    profile = json.loads(profile_path.read_text(encoding="utf-8"))
    chapters = profile.get("chapters", [])
    chapters_by_id = {c["id"]: c.get("text", "") for c in chapters}
    full_text = "\n\n".join(c.get("text", "") for c in chapters if c.get("text"))

    enriched: dict[int, dict] = {}
    for qid, q in questions.items():
        copy_q = dict(q)
        if not str(copy_q.get("evidence_paragraph", "")).strip():
            ch_text = chapters_by_id.get(copy_q.get("chapter"), "")
            para = extract_evidence_paragraph(copy_q.get("evidence", ""), ch_text)
            if not para and full_text:
                # İlgili bölümde eşleşmezse tüm kitap metninde fallback ara
                para = extract_evidence_paragraph(copy_q.get("evidence", ""), full_text)
            copy_q["evidence_paragraph"] = para
        enriched[qid] = copy_q
    return enriched


DEFAULT_TEST_SET = "eval/test_set.csv"
DEFAULT_BASELINE = "eval/results/qwen3_8b_v1.csv"


def build_output_path(
    model: str,
    votes: int,
    mode: str,
    use_paragraph: bool,
    tag: str = "",
    test_set_stem: str = "",
) -> Path:
    """Baseline dosyasını ezmeden etiketli çıktı CSV yolu üret."""
    safe_model = model.replace(":", "_").replace("/", "_")
    if tag.strip():
        suffix = tag.strip()
    else:
        base = f"{mode}_{'para' if use_paragraph else 'sent'}"
        stem = test_set_stem.strip()
        suffix = f"{base}_{stem}" if (stem and stem != "test_set") else base
    return ROOT / "eval" / "results" / f"{safe_model}_v{votes}_{suffix}.csv"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluator A/B değerlendirme betiği (rubric/checklist × sent/para)."
    )
    parser.add_argument("--model", default=config.MODEL)
    parser.add_argument("--votes", type=int, default=1)
    parser.add_argument("--slug", default="peter_rabbit")
    parser.add_argument("--mode", choices=list(VALID_MODES), default=config.EVAL_MODE)
    parser.add_argument(
        "--use-paragraph",
        action=argparse.BooleanOptionalAction,
        default=config.EVAL_USE_PARAGRAPH,
        help="Kanıt cümlesi yerine paragraf/komşu pencere bağlamını kullan (--no-use-paragraph ile kapatılır).",
    )
    parser.add_argument(
        "--test-set",
        default=DEFAULT_TEST_SET,
        help="Değerlendirilecek test seti CSV yolu (varsayılan: eval/test_set.csv).",
    )
    parser.add_argument(
        "--tag",
        default="",
        help="Çıktı CSV için özel etiket (boşsa otomatik <mode>_<para|sent>[_<test_set>]).",
    )
    parser.add_argument(
        "--baseline",
        default=DEFAULT_BASELINE,
        help="Metrik farkı (delta) kıyaslaması için baseline CSV yolu.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    config.MODEL = args.model
    config.EVAL_VOTES = args.votes

    qpath = ROOT / "data" / "questions" / f"{args.slug}.json"
    questions = {q["id"]: q for q in json.loads(qpath.read_text(encoding="utf-8"))}

    if args.use_paragraph:
        profile_path = ROOT / "data" / "profiles" / f"{args.slug}.json"
        questions = enrich_questions_with_paragraphs(questions, profile_path)
        filled = sum(1 for q in questions.values() if q.get("evidence_paragraph"))
        print(f"Paragraph context enriched: {filled}/{len(questions)} questions ({profile_path.name})")

    test_set_path = Path(args.test_set)
    if not test_set_path.is_absolute():
        test_set_path = ROOT / test_set_path

    df = pd.read_csv(test_set_path)
    df["level"] = df["question_id"].map(lambda i: questions[int(i)]["level"])

    preds, reasons = [], []
    for _, r in df.iterrows():
        q = questions[int(r["question_id"])]
        ev = evaluate(q, str(r["child_answer"]), mode=args.mode, use_paragraph=args.use_paragraph)
        preds.append(ev["score"])
        reasons.append(ev["reasoning"])
    df["model_score"] = preds
    df["model_reasoning"] = reasons

    y, p = df["human_score"], df["model_score"]
    acc = accuracy_score(y, p)
    kappa = cohen_kappa_score(y, p)
    w_kappa = cohen_kappa_score(y, p, weights="quadratic")

    print(
        f"Model: {args.model}  votes={args.votes}  mode={args.mode}  "
        f"use_paragraph={args.use_paragraph}  n={len(df)}"
    )
    print(f"Accuracy:           {acc:.2f}")
    print(f"Cohen's kappa:      {kappa:.2f}")
    print(f"Weighted kappa:     {w_kappa:.2f}")

    is_default_test_set = test_set_path.resolve() == (ROOT / DEFAULT_TEST_SET).resolve()
    explicit_baseline = args.baseline != DEFAULT_BASELINE
    baseline_path = Path(args.baseline)
    if not baseline_path.is_absolute():
        baseline_path = ROOT / baseline_path
    if (is_default_test_set or explicit_baseline) and baseline_path.exists():
        bdf = pd.read_csv(baseline_path)
        by, bp = bdf["human_score"], bdf["model_score"]
        b_acc = accuracy_score(by, bp)
        b_kappa = cohen_kappa_score(by, bp)
        b_wkappa = cohen_kappa_score(by, bp, weights="quadratic")
        print(
            f"Delta vs baseline ({baseline_path.name}): "
            f"Acc {acc - b_acc:+.2f} | Kappa {kappa - b_kappa:+.2f} | "
            f"Weighted Kappa {w_kappa - b_wkappa:+.2f}"
        )
    elif not is_default_test_set:
        print(
            f"Delta vs baseline skipped (custom test set: {test_set_path.name}; "
            "pass --baseline explicitly to compare)."
        )

    print("Confusion matrix (rows=human, cols=model):")
    print(confusion_matrix(y, p, labels=[0, 1, 2]))
    print("\nAccuracy by answer_type:")
    print(df.assign(ok=(y == p)).groupby("answer_type")["ok"].mean().round(2))
    print("\nAccuracy by level:")
    print(df.assign(ok=(y == p)).groupby("level")["ok"].mean().round(2))

    wrong = df[y != p]
    print(f"\nDisagreements ({len(wrong)}):")
    for _, r in wrong.iterrows():
        print(
            f"Q{r['question_id']} [{r['answer_type']}] '{r['child_answer']}' "
            f"human={r['human_score']} model={r['model_score']} :: {r['model_reasoning']}"
        )

    out_path = build_output_path(
        args.model,
        args.votes,
        args.mode,
        args.use_paragraph,
        tag=args.tag,
        test_set_stem=test_set_path.stem,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved results to: {out_path}")


if __name__ == "__main__":
    main()