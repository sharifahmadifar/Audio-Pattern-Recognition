
"""Stage 11: Generate the ESC-10 scientific results report."""

from pathlib import Path
from math import comb
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"

REPORT = RESULTS / "ESC10_Final_Report.md"
PACKAGE = RESULTS / "ESC10_Report_Package.zip"


# 1. Markdown table utility (no tabulate required)
def table(headers, rows):

    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    output = [
        "| " + " | ".join(map(cell, headers)) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
    ]

    for row in rows:
        output.append(
            "| " + " | ".join(map(cell, row)) + " |"
        )

    return "\n".join(output)


# 2. Read a CSV and validate columns
def required_csv(name, columns):

    path = RESULTS / name

    if not path.exists():
        raise FileNotFoundError(
            f"Missing: {path}"
        )

    df = pd.read_csv(path)

    missing = set(columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"{name}: missing columns {sorted(missing)}"
        )

    return df


# 3. Load the official five-fold results
summary = required_csv(
    "classification_summary.csv",
    [
        "model",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
    ]
)

folds = required_csv(
    "classification_fold_scores.csv",
    ["model", "accuracy", "macro_f1"]
)

if "fold" not in folds.columns and "test_fold" in folds.columns:
    folds = folds.rename(columns={"test_fold": "fold"})

if "fold" not in folds.columns:
    raise ValueError("Missing fold or test_fold column")

if folds.duplicated(["model", "fold"]).any():
    raise ValueError("Duplicate model-fold rows")

if set(summary["model"]) != set(folds["model"]):
    raise ValueError("Model names do not match")

summary = summary.sort_values(
    "macro_f1_mean",
    ascending=False
)

best_model = summary.iloc[0]["model"]

print("Best model:", best_model)


# 4. Build the scientific report
lines = [
    "# ESC-10 Environmental Sound Classification",
    "",
    "## 1. Objective and Dataset",
    "",
    "This project evaluates environmental sound "
    "classification using 400 ESC-10 recordings "
    "from 10 audio classes.",
    "",
    "The evaluated representation contains "
    "26 MFCC-derived statistical features.",
    "",
    "Two models were compared: an RBF-kernel SVM "
    "and a Random Forest classifier.",
    "",
    "## 2. Experimental Protocol",
    "",
    "The five official ESC-10 folds were used.",
    "Each experiment used four folds for training "
    "(320 recordings) and one fold for testing "
    "(80 recordings).",
    "",
    "Evaluation metrics were Accuracy and Macro-F1.",
    "",
    "## 3. Cross-Validation Results",
    "",
]

rows = []

for row in summary.itertuples(index=False):

    rows.append([
        row.model,
        f"{row.accuracy_mean:.4f}",
        f"{row.accuracy_std:.4f}",
        f"{row.macro_f1_mean:.4f}",
        f"{row.macro_f1_std:.4f}",
    ])

lines.append(
    table(
        [
            "Model",
            "Accuracy Mean",
            "Accuracy SD",
            "Macro-F1 Mean",
            "Macro-F1 SD",
        ],
        rows
    )
)

lines += [
    "",
    f"Highest mean Macro-F1: **{best_model}**.",
    "",
    "### Per-Fold Results",
    "",
]

fold_rows = []

for row in folds.sort_values(
    ["model", "fold"]
).itertuples(index=False):

    fold_rows.append([
        row.model,
        row.fold,
        f"{row.accuracy:.4f}",
        f"{row.macro_f1:.4f}",
    ])

lines.append(
    table(
        ["Model", "Fold", "Accuracy", "Macro-F1"],
        fold_rows
    )
)

lines += [
    "",
    "The standard deviations describe variability "
    "across these five test folds.",
    "",
]


# 5. Optional prediction-level error analysis
prediction_file = (
    RESULTS / "classification_predictions.csv"
)

if prediction_file.exists():

    pred = pd.read_csv(prediction_file)

    required = [
        "filename",
        "true_class",
        "SVM_RBF_prediction",
        "Random_Forest_prediction",
    ]

    missing = set(required) - set(pred.columns)

    if missing:
        lines += [
            "## 4. Error Analysis",
            "",
            f"Prediction columns missing: {sorted(missing)}.",
            "",
        ]

    elif (
        pred[required].isna().any().any()
        or pred["filename"].duplicated().any()
    ):
        lines += [
            "## 4. Error Analysis",
            "",
            "Prediction data failed validation.",
            "",
        ]

    else:

        for col in required[1:]:
            pred[col] = (
                pred[col].astype(str).str.strip()
            )

        actual = pred["true_class"]
        svm = pred["SVM_RBF_prediction"]
        rf = pred["Random_Forest_prediction"]

        svm_ok = svm.eq(actual)
        rf_ok = rf.eq(actual)

        both_correct = int(
            (svm_ok & rf_ok).sum()
        )

        svm_only = int(
            (svm_ok & ~rf_ok).sum()
        )

        rf_only = int(
            (~svm_ok & rf_ok).sum()
        )

        both_wrong = int(
            (~svm_ok & ~rf_ok).sum()
        )

        # Exact two-sided McNemar test
        n = svm_only + rf_only

        if n > 0:
            smaller = min(svm_only, rf_only)

            probability = sum(
                comb(n, k)
                for k in range(smaller + 1)
            )

            p_value = min(
                1.0,
                2.0 * probability / (2 ** n)
            )
        else:
            p_value = 1.0

        lines += [
            "## 4. Paired Error Analysis",
            "",
            table(
                ["Outcome", "Number"],
                [
                    ["Both correct", both_correct],
                    ["SVM only correct", svm_only],
                    ["Random Forest only correct", rf_only],
                    ["Both wrong", both_wrong],
                ]
            ),
            "",
            f"Exact McNemar p-value: {p_value:.6f}",
            "",
            "This test is exploratory; dependence "
            "between recordings may limit its interpretation.",
            "",
            "### Most Frequently Confused Classes",
            "",
        ]

        for model, predicted in [
            ("SVM_RBF", svm),
            ("Random_Forest", rf),
        ]:

            errors = pd.DataFrame({
                "actual": actual,
                "predicted": predicted,
            })

            errors = errors[
                errors["actual"] != errors["predicted"]
            ]

            counts = (
                errors.groupby(
                    ["actual", "predicted"]
                )
                .size()
                .sort_values(ascending=False)
                .head(5)
            )

            lines += [
                f"### {model}",
                "",
            ]

            error_rows = [
                [a, p, int(count)]
                for (a, p), count in counts.items()
            ]

            if error_rows:
                lines.append(
                    table(
                        ["True Class", "Predicted Class", "Count"],
                        error_rows
                    )
                )
            else:
                lines.append("No classification errors.")

            lines.append("")

else:

    lines += [
        "## 4. Error Analysis",
        "",
        "Prediction file was not available; "
        "paired analysis was omitted.",
        "",
    ]


# 6. Include existing figures
lines += [
    "## 5. Figures",
    "",
]

figure_names = [
    "model_comparison.png",
    "stage09_accuracy_by_fold.png",
    "stage09_macro_f1_by_fold.png",
    "stage09b_SVM_RBF_confusion.png",
    "stage09b_Random_Forest_confusion.png",
    "stage10_class_f1_comparison.png",
    "stage10_paired_outcomes.png",
]

available_figures = []

for name in figure_names:

    path = FIGURES / name

    if path.exists():

        available_figures.append(path)

        lines += [
            f"### {name}",
            "",
            f"![{name}](../figures/{name})",
            "",
        ]

if not available_figures:
    lines += [
        "No figures were found.",
        "",
    ]


# 7. Discussion and limitations
lines += [
    "## 6. Discussion and Limitations",
    "",
    f"The strongest model by mean Macro-F1 was "
    f"**{best_model}**.",
    "",
    "The results describe performance within "
    "the official five-fold evaluation.",
    "",
    "Macro-F1 computed from all pooled predictions "
    "may differ from the mean of five fold F1 scores.",
    "",
    "The 26 MFCC-derived features summarize audio "
    "characteristics but may not represent every "
    "relevant temporal pattern.",
    "",
    "The dataset contains only 400 recordings, "
    "and no independent external test dataset "
    "was evaluated.",
    "",
    "Preprocessing, hyperparameters and leakage "
    "controls should be verified against "
    "the training scripts before submission.",
    "",
    "## 7. Conclusion",
    "",
    f"Based on the five-fold evaluation, "
    f"**{best_model}** obtained the highest "
    "mean Macro-F1.",
    "",
    "The experiment demonstrates an initial "
    "comparison of classical machine-learning "
    "models using fixed MFCC-derived features.",
    "",
    "Further research could examine additional "
    "audio representations and external datasets.",
    "",
    "## 8. Source Files",
    "",
    "- classification_summary.csv",
    "- classification_fold_scores.csv",
]

if prediction_file.exists():
    lines.append("- classification_predictions.csv")

lines += [
    "",
    "Before submitting, add the dataset citation "
    "and follow the course formatting requirements.",
    "",
]


# 8. Save the final Markdown report
REPORT.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# 9. Package available results and figures
with ZipFile(
    PACKAGE,
    "w",
    ZIP_DEFLATED
) as archive:

    archive.write(
        REPORT,
        "results/" + REPORT.name
    )

    for file in sorted(RESULTS.glob("*.csv")):

        archive.write(
            file,
            "results/" + file.name
        )

    for figure in available_figures:

        archive.write(
            figure,
            "figures/" + figure.name
        )


# 10. Final terminal output
print("\n=== STAGE 11 FINAL REPORT ===")
print("Best model:", best_model)
print("Report:", REPORT)
print("ZIP package:", PACKAGE)
print("Figures included:", len(available_figures))
print("SUCCESS: Stage 11 completed.")
