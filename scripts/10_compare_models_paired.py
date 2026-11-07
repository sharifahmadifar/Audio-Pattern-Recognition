
"""Stage 10: compare SVM and Random Forest on the same 400 ESC-10 clips."""

from math import comb
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)
INPUT = RESULTS / "classification_predictions.csv"

if not INPUT.exists():
    raise FileNotFoundError(f"Prediction file not found: {INPUT}")

df = pd.read_csv(INPUT)
required = ["filename", "true_class", "SVM_RBF_prediction", "Random_Forest_prediction"]
missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}; available: {list(df.columns)}")
if df[required].isna().any().any():
    raise ValueError("Found missing labels, predictions, or filenames.")
if len(df) != 400 or df["filename"].duplicated().any():
    raise ValueError("Expected exactly 400 unique ESC-10 recordings.")

for col in required[1:]:
    df[col] = df[col].astype(str).str.strip()

true = df["true_class"]
svm = df["SVM_RBF_prediction"]
rf = df["Random_Forest_prediction"]
classes = sorted(true.unique())
if len(classes) != 10 or not (set(svm) | set(rf)).issubset(set(classes)):
    raise ValueError("Expected predictions from the same 10 ESC-10 classes.")

# Compare correctness for the same audio files
svm_ok = svm.eq(true)
rf_ok = rf.eq(true)
both_ok = int((svm_ok & rf_ok).sum())
svm_only = int((svm_ok & ~rf_ok).sum())
rf_only = int((~svm_ok & rf_ok).sum())
both_wrong = int((~svm_ok & ~rf_ok).sum())

# Exact two-sided McNemar test
n = svm_only + rf_only
p_value = (
    min(1.0, 2 * sum(comb(n, k) for k in range(min(svm_only, rf_only) + 1)) / (2 ** n))
    if n else 1.0
)

summary = []
for name, pred in [("SVM_RBF", svm), ("Random_Forest", rf)]:
    summary.append({
        "model": name,
        "accuracy": accuracy_score(true, pred),
        "macro_f1": f1_score(true, pred, labels=classes, average="macro"),
        "correct": int(pred.eq(true).sum()),
    })
summary = pd.DataFrame(summary)
summary.to_csv(RESULTS / "stage10_pooled_scores.csv", index=False)

# Per-class F1
class_rows = []
for label in classes:
    f1_svm = f1_score(true, svm, labels=[label], average=None, zero_division=0)[0]
    f1_rf = f1_score(true, rf, labels=[label], average=None, zero_division=0)[0]
    class_rows.append({
        "class": label, "support": int(true.eq(label).sum()),
        "f1_svm": f1_svm, "f1_rf": f1_rf,
        "f1_difference": f1_svm - f1_rf,
    })
class_df = pd.DataFrame(class_rows).sort_values("f1_difference", ascending=False)
class_df.to_csv(RESULTS / "stage10_class_comparison.csv", index=False)

# Save model disagreements
keep = ["filename", "true_class", "SVM_RBF_prediction", "Random_Forest_prediction"]
fold_col = "fold" if "fold" in df.columns else "test_fold"
if fold_col in df.columns:
    keep.insert(1, fold_col)
disagree = df.loc[svm.ne(rf), keep].copy()
disagree["svm_correct"] = svm_ok[svm.ne(rf)].to_numpy()
disagree["rf_correct"] = rf_ok[svm.ne(rf)].to_numpy()
disagree.to_csv(RESULTS / "stage10_disagreements.csv", index=False)

# Figure 1: class F1 comparison
chart = class_df.sort_values("class")
ax = chart.set_index("class")[["f1_svm", "f1_rf"]].plot.bar(figsize=(11, 6))
ax.set_title("ESC-10: F1 per audio class")
ax.set_ylabel("F1 score")
ax.set_xlabel("True class")
ax.set_ylim(0, 1.05)
ax.legend(["SVM RBF", "Random Forest"])
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig(FIGURES / "stage10_class_f1_comparison.png", dpi=180)
plt.close()

# Figure 2: paired outcomes
labels = ["Both correct", "Only SVM", "Only RF", "Both wrong"]
counts = [both_ok, svm_only, rf_only, both_wrong]
fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(labels, counts)
for i, count in enumerate(counts):
    ax.text(i, count + 2, str(count), ha="center")
ax.set_ylim(0, max(counts) * 1.18 + 5)
ax.set_ylabel("Number of audio clips")
ax.set_title("ESC-10: Paired model outcomes")
fig.tight_layout()
fig.savefig(FIGURES / "stage10_paired_outcomes.png", dpi=180)
plt.close(fig)

# Create Markdown report without tabulate
lines = [
    "# Stage 10: Paired model comparison", "",
    "## Pooled results across 400 out-of-fold recordings", "",
    "| Model | Accuracy | Macro-F1 | Correct |", "|---|---:|---:|---:|",
]
for row in summary.itertuples(index=False):
    lines.append(f"| {row.model} | {row.accuracy:.4f} | {row.macro_f1:.4f} | {row.correct} |")
lines += [
    "", "## Pairwise correctness", "",
    f"- Both correct: {both_ok}",
    f"- Only SVM correct: {svm_only}",
    f"- Only Random Forest correct: {rf_only}",
    f"- Both wrong: {both_wrong}",
    f"- Exact McNemar two-sided p-value: {p_value:.6f}",
    "- McNemar p-value is exploratory; independence of recordings may not hold.",
    "- A p-value alone does not establish generalization to new datasets.",
    "- Pooled Macro-F1 may differ from the average of the five fold F1 scores.",
    "", "## F1 by class", "",
    "| Class | Support | SVM F1 | RF F1 | SVM - RF |",
    "|---|---:|---:|---:|---:|",
]
for row in class_df.itertuples(index=False):
    lines.append(
        f"| {row[0]} | {row.support} | {row.f1_svm:.4f} "
        f"| {row.f1_rf:.4f} | {row.f1_difference:+.4f} |"
    )
(RESULTS / "stage10_paired_report.md").write_text(
    "\n".join(lines) + "\n", encoding="utf-8"
)

print("\n=== POOLED PERFORMANCE ===")
print(summary.to_string(index=False))
print("\n=== PAIRED OUTCOMES ===")
print(f"Both correct: {both_ok}")
print(f"Only SVM correct: {svm_only}")
print(f"Only Random Forest correct: {rf_only}")
print(f"Both wrong: {both_wrong}")
print(f"Exact McNemar p-value (exploratory): {p_value:.6f}")
print("\n=== CLASS-LEVEL F1 DIFFERENCES ===")
print(class_df.to_string(index=False))
print("\nSUCCESS: Stage 10 completed.")
