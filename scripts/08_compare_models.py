
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# 1. Paths
ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "outputs" / "results"
FIG_DIR = ROOT / "outputs" / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)


# 2. Load evaluation results
summary = pd.read_csv(
    RESULT_DIR / "classification_summary.csv"
)

folds = pd.read_csv(
    RESULT_DIR / "classification_fold_scores.csv"
)


# 3. Compare model performance
x = np.arange(len(summary))
width = 0.34

fig, ax = plt.subplots(figsize=(9, 6))

ax.bar(
    x - width / 2,
    summary["accuracy_mean"],
    width,
    yerr=summary["accuracy_std"],
    capsize=4,
    label="Accuracy"
)

ax.bar(
    x + width / 2,
    summary["macro_f1_mean"],
    width,
    yerr=summary["macro_f1_std"],
    capsize=4,
    label="Macro-F1"
)

ax.set_xticks(x, summary["model"])
ax.set_ylabel("Score")
ax.set_ylim(0, 1.05)
ax.set_title("ESC-10: 5-Fold Model Comparison")
ax.legend()
ax.grid(axis="y", alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG_DIR / "model_comparison.png",
    dpi=160
)
plt.close(fig)


# 4. Generate report summary
lines = [
    "# ESC-10 Audio Classification",
    "",
    "## Dataset and Method",
    "- 400 recordings, 10 classes.",
    "- 26 MFCC statistical features.",
    "- Official 5-fold evaluation.",
    "- 320 training / 80 testing per fold.",
    "- Models: SVM RBF and Random Forest.",
    "",
    "## Results",
    "| Model | Accuracy | Accuracy SD | Macro-F1 | F1 SD |",
    "|---|---:|---:|---:|---:|"
]

for row in summary.itertuples(index=False):
    lines.append(
        f"| {row.model} "
        f"| {row.accuracy_mean:.4f} "
        f"| {row.accuracy_std:.4f} "
        f"| {row.macro_f1_mean:.4f} "
        f"| {row.macro_f1_std:.4f} |"
    )

lines += [
    "",
    "## Discussion",
    "- Compare the mean Accuracy and Macro-F1.",
    "- Inspect the confusion matrices.",
    "- Identify frequently confused classes.",
    "- Discuss the limitations of MFCC features.",
    "- No hyperparameter tuning was performed.",
    "- Model comparison is exploratory.",
    "",
    "## Conclusion",
    "Interpret the numerical results before "
    "writing the final conclusions."
]

report_path = (
    RESULT_DIR / "evaluation_summary.md"
)

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("\nModel comparison:")
print(summary.round(4).to_string(index=False))

print("\nSUCCESS: Evaluation completed!")
