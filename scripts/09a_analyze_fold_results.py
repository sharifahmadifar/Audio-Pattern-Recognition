
"""Stage 09A: Analyze ESC-10 five-fold classification results."""

from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# 2. Load classification results
summary = pd.read_csv(
    RESULTS / "classification_summary.csv"
)

folds = pd.read_csv(
    RESULTS / "classification_fold_scores.csv"
)

# 3. Fix the column name
if "test_fold" in folds.columns and "fold" not in folds.columns:
    folds = folds.rename(columns={"test_fold": "fold"})

required = {"model", "fold", "accuracy", "macro_f1"}
missing = required - set(folds.columns)

if missing:
    raise ValueError(f"Missing columns: {sorted(missing)}")

folds["fold"] = folds["fold"].astype(int)

# 4. Plot Accuracy and Macro-F1 across folds
for metric, label in [
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1")
]:
    fig, ax = plt.subplots(figsize=(9, 5))

    for model, group in folds.groupby("model"):
        group = group.sort_values("fold")

        ax.plot(
            group["fold"],
            group[metric],
            marker="o",
            label=model
        )

    ax.set_title(f"ESC-10: {label} by Fold")
    ax.set_xlabel("Test Fold")
    ax.set_ylabel(label)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"stage09_{metric}_by_fold.png",
        dpi=160
    )

    plt.close(fig)

# 5. Compare model performance
ordered = summary.sort_values(
    "macro_f1_mean",
    ascending=False
)

fold_table = folds.pivot(
    index="fold",
    columns="model",
    values="macro_f1"
)

best = ordered.iloc[0]["model"]

# 6. Generate Markdown report
lines = [
    "# ESC-10: Stage 09A - Cross-fold Analysis",
    "",
    "## Model Summary",
    "",
    "| Model | Accuracy Mean | Accuracy SD | Macro-F1 Mean | Macro-F1 SD |",
    "|---|---:|---:|---:|---:|"
]

for row in ordered.itertuples(index=False):
    lines.append(
        f"| {row.model} "
        f"| {row.accuracy_mean:.4f} "
        f"| {row.accuracy_std:.4f} "
        f"| {row.macro_f1_mean:.4f} "
        f"| {row.macro_f1_std:.4f} |"
    )

lines += [
    "",
    "## Macro-F1 by Test Fold",
    ""
]

models = list(fold_table.columns)

lines.append(
    "| Fold | " + " | ".join(models) + " |"
)

lines.append(
    "|---|" + "---:|" * len(models)
)

for fold, row in fold_table.sort_index().iterrows():
    scores = " | ".join(
        f"{row[model]:.4f}" for model in models
    )

    lines.append(f"| {fold} | {scores} |")

lines += [
    "",
    "## Interpretation",
    "",
    f"- Best mean Macro-F1: {best}.",
    "- Lower SD indicates less variation across folds.",
    "- Five-fold results do not establish statistical significance.",
    "- Class-level errors require confusion matrices.",
]

report_path = RESULTS / "stage09_fold_analysis.md"

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

# 7. Display final results
print("\n=== MODEL COMPARISON (MEAN + SD) ===")
print(ordered.to_string(index=False))

print("\n=== MACRO-F1 PER FOLD ===")
print(fold_table.sort_index().round(4).to_string())

print(f"\nBest by mean Macro-F1: {best}")

print("SUCCESS: Stage 09A completed.")
