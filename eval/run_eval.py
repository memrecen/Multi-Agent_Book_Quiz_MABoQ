import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix

import config
from agents.evaluator import evaluate

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=config.MODEL)
parser.add_argument("--votes", type=int, default=1)
parser.add_argument("--slug", default="peter_rabbit")
args = parser.parse_args()
config.MODEL = args.model
config.EVAL_VOTES = args.votes

qpath = Path(f"data/questions/{args.slug}.json")
questions = {q["id"]: q for q in json.loads(qpath.read_text(encoding="utf-8"))}

df = pd.read_csv("eval/test_set.csv")
df["level"] = df["question_id"].map(lambda i: questions[int(i)]["level"])

preds, reasons = [], []
for _, r in df.iterrows():
    q = questions[int(r["question_id"])]
    ev = evaluate(q, str(r["child_answer"]))
    preds.append(ev["score"])
    reasons.append(ev["reasoning"])
df["model_score"] = preds
df["model_reasoning"] = reasons

y, p = df["human_score"], df["model_score"]
print(f"Model: {args.model}  votes={args.votes}  n={len(df)}")
print(f"Accuracy:           {accuracy_score(y, p):.2f}")
print(f"Cohen's kappa:      {cohen_kappa_score(y, p):.2f}")
print(f"Weighted kappa:     {cohen_kappa_score(y, p, weights='quadratic'):.2f}")
print("Confusion matrix (rows=human, cols=model):")
print(confusion_matrix(y, p, labels=[0, 1, 2]))
print("\nAccuracy by answer_type:")
print(df.assign(ok=(y == p)).groupby("answer_type")["ok"].mean().round(2))
print("\nAccuracy by level:")
print(df.assign(ok=(y == p)).groupby("level")["ok"].mean().round(2))

wrong = df[y != p]
print(f"\nDisagreements ({len(wrong)}):")
for _, r in wrong.iterrows():
    print(f"Q{r['question_id']} [{r['answer_type']}] '{r['child_answer']}' "
          f"human={r['human_score']} model={r['model_score']} :: {r['model_reasoning']}")

Path("eval/results").mkdir(exist_ok=True)
df.to_csv(f"eval/results/{args.model.replace(':', '_')}_v{args.votes}.csv", index=False)