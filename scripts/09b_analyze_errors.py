
"""Stage 09B - ESC-10 Classification Error Analysis."""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"

PRED_FILE = RESULTS / "classification_predictions.csv"

MODELS = {
    "SVM_RBF": "SVM_RBF_prediction",
    "Random_Forest": "Random_Forest_prediction",
}

# 2. Load predictions
if not PRED_FILE.exists():
    raise FileNotFoundError(
        f"Missing file: {PRED_FILE}"
    )

df = pd.read_csv(PRED_FILE)

required = {
    "filename", "fold", "true_class",
    *MODELS.values()
}

missing = required - set(df.columns)

if missing:
    raise ValueError(
        f"Missing columns: {sorted(missing)}"
    )

if df[list(required)].isna().any().any():
    raise ValueError("Predictions contain missing values.")

classes = sorted(df["true_class"].astype(str).unique())

FIGURES.mkdir(parents=True, exist_ok=True)

# 3. Analyze each classifier
metrics_rows = []
confusion_rows = []
summary_rows = []

for model, pred_col in MODELS.items():

    y_true = df["true_class"].astype(str)
    y_pred = df[pred_col].astype(str)

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true, y_pred, average="macro"
    )

    correct = int((y_true == y_pred).sum())

    summary_rows.append({
        "model": model,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "correct": correct,
        "wrong": len(df) - correct,
    })

    print(f"\n=== {model} ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Correct: {correct}/{len(df)}")

    # Class-level metrics
    report = classification_report(
        y_true, y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    for label in classes:
        score = report[label]

        metrics_rows.append({
            "model": model,
            "class": label,
            "precision": score["precision"],
            "recall": score["recall"],
            "f1": score["f1-score"],
            "support": int(score["support"]),
        })

    # Confusion matrix
    cm = confusion_matrix(
        y_true, y_pred, labels=classes
    )

    for i, true_label in enumerate(classes):
        for j, predicted_label in enumerate(classes):

            if i != j and cm[i, j] > 0:
                confusion_rows.append({
                    "model": model,
                    "true_class": true_label,
                    "predicted_class": predicted_label,
                    "count": int(cm[i, j]),
                })

    # Normalized confusion matrix figure
    fig, ax = plt.subplots(figsize=(11, 9))

    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred,
        labels=classes,
        display_labels=classes,
        normalize="true",
        cmap="Blues",
        values_format=".2f",
        ax=ax,
        xticks_rotation=45
    )

    ax.set_title(
        f"ESC-10 - {model}: Normalized Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES / f"stage09b_{model}_confusion.png",
        dpi=180
    )

    plt.close(fig)

# 4. Save class-level results
metric_df = pd.DataFrame(metrics_rows)

conf_df = pd.DataFrame(
    confusion_rows,
    columns=[
        "model", "true_class",
        "predicted_class", "count"
    ]
).sort_values(
    ["model", "count"],
    ascending=[True, False]
)

summary_df = pd.DataFrame(summary_rows)

metric_df.to_csv(
    RESULTS / "stage09b_class_metrics.csv",
    index=False
)

conf_df.to_csv(
    RESULTS / "stage09b_confused_pairs.csv",
    index=False
)

summary_df.to_csv(
    RESULTS / "stage09b_model_summary.csv",
    index=False
)

# 5. Compare model predictions
svm_ok = (
    df["SVM_RBF_prediction"] == df["true_class"]
)

rf_ok = (
    df["Random_Forest_prediction"] == df["true_class"]
)

both_correct = int((svm_ok & rf_ok).sum())
svm_only = int((svm_ok & ~rf_ok).sum())
rf_only = int((~svm_ok & rf_ok).sum())
both_wrong = int((~svm_ok & ~rf_ok).sum())

different = (
    df["SVM_RBF_prediction"]
    != df["Random_Forest_prediction"]
)

df.loc[
    different,
    [
        "filename", "fold", "true_class",
        "SVM_RBF_prediction",
        "Random_Forest_prediction"
    ]
].to_csv(
    RESULTS / "stage09b_disagreements.csv",
    index=False
)

# 6. Generate Markdown report
lines = [
    "# ESC-10 - Stage 09B Error Analysis",
    "",
    "## Overall Performance",
    "",
    summary_df.to_markdown(index=False),
]

for model in MODELS:

    lines.extend([
        "",
        f"## {model}",
        "",
        "### Class-level metrics",
        "",
        metric_df[
            metric_df["model"] == model
        ].to_markdown(index=False),
        "",
        "### Most frequent errors",
        "",
        conf_df[
            conf_df["model"] == model
        ].head(10).to_markdown(index=False),
    ])

lines.extend([
    "",
    "## Model Agreement",
    "",
    f"- Both correct: {both_correct}",
    f"- SVM only correct: {svm_only}",
    f"- Random Forest only correct: {rf_only}",
    f"- Both wrong: {both_wrong}",
])

# Avoid requiring the optional tabulate dependency
# by replacing pandas markdown tables if unavailable.
report_path = RESULTS / "stage09b_error_analysis.md"

try:
    report_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )
except Exception as exc:
    print("Report writing error:", exc)

# 7. Print final results
print("\n=== TOP 5 CLASSIFICATION ERRORS ===")

for model in MODELS:
    print(f"\n{model}")

    print(
        conf_df[
            conf_df["model"] == model
        ].head(5).to_string(index=False)
    )

print("\n=== MODEL AGREEMENT ===")
print(f"Both correct: {both_correct}")
print(f"SVM only correct: {svm_only}")
print(f"Random Forest only correct: {rf_only}")
print(f"Both wrong: {both_wrong}")

print("\nSUCCESS: Stage 09B completed.")
