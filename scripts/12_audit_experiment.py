
r"""Stage 12: Audit the ESC-10 experiment results.

Run from project root:
    .venv\Scripts\python.exe scripts\12_audit_experiment.py

This script validates previous results without retraining models.
"""

from pathlib import Path
from hashlib import sha256
import json
import platform

import pandas as pd
import sklearn
from sklearn.metrics import accuracy_score, f1_score


# ----------------------------------------
# 1. Project paths
# ----------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "outputs" / "results"
FIGURES = ROOT / "outputs" / "figures"

RESULTS.mkdir(parents=True, exist_ok=True)

checks = []
notes = []


def check(name, status, detail):
    checks.append({
        "check": name,
        "status": status,
        "detail": str(detail),
    })

    print(f"[{status}] {name}: {detail}")


# ----------------------------------------
# 2. Read and validate CSV files
# ----------------------------------------
def read_csv(filename, required):

    path = RESULTS / filename

    if not path.is_file():
        check(filename, "FAIL", "Missing expected CSV")
        return None

    try:
        df = pd.read_csv(path)
    except Exception as error:
        check(filename, "FAIL", f"Cannot read: {error}")
        return None

    missing = set(required) - set(df.columns)

    if missing:
        check(
            filename,
            "FAIL",
            f"Missing columns: {sorted(missing)}"
        )
        return None

    if df.empty:
        check(filename, "FAIL", "CSV is empty")
        return None

    check(filename, "PASS", f"Loaded {len(df)} rows")
    return df


summary = read_csv(
    "classification_summary.csv",
    [
        "model",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
    ],
)

folds = read_csv(
    "classification_fold_scores.csv",
    ["model", "accuracy", "macro_f1"],
)

pred = read_csv(
    "classification_predictions.csv",
    [
        "filename",
        "true_class",
        "SVM_RBF_prediction",
        "Random_Forest_prediction",
    ],
)


# ----------------------------------------
# 3. Validate five-fold structure
# ----------------------------------------
if folds is not None:

    if "fold" not in folds.columns:
        if "test_fold" in folds.columns:
            folds = folds.rename(
                columns={"test_fold": "fold"}
            )

    if "fold" not in folds.columns:
        check(
            "Official folds",
            "FAIL",
            "Missing fold or test_fold column"
        )

    else:
        values = set(
            pd.to_numeric(
                folds["fold"],
                errors="coerce"
            ).dropna()
        )

        duplicates = folds.duplicated(
            ["model", "fold"]
        ).any()

        models = set(folds["model"].astype(str))

        good = (
            values == {1, 2, 3, 4, 5}
            and not duplicates
            and models == {"SVM_RBF", "Random_Forest"}
            and len(folds) == 10
        )

        check(
            "Five-fold structure",
            "PASS" if good else "FAIL",
            f"folds={sorted(values)}, "
            f"models={sorted(models)}, "
            f"rows={len(folds)}"
        )

        if {
            "train_samples",
            "test_samples"
        }.issubset(folds.columns):

            sizes_ok = (
                (folds["train_samples"] == 320)
                & (folds["test_samples"] == 80)
            ).all()

            check(
                "Train/test sizes",
                "PASS" if sizes_ok else "FAIL",
                "Expected 320 training and 80 test files"
            )


# ----------------------------------------
# 4. Verify summary statistics
# ----------------------------------------
if (
    summary is not None
    and folds is not None
    and "fold" in folds.columns
):

    summary_models = set(summary["model"])
    fold_models = set(folds["model"])

    check(
        "Model names",
        "PASS" if summary_models == fold_models else "FAIL",
        f"Summary={sorted(summary_models)}; "
        f"Folds={sorted(fold_models)}"
    )

    for model in sorted(summary_models & fold_models):

        sub = folds[folds["model"] == model]
        reported = summary[summary["model"] == model]

        if len(sub) != 5 or len(reported) != 1:

            check(
                f"Summary {model}",
                "FAIL",
                "Expected five folds and one summary row"
            )
            continue

        expected = {
            "accuracy_mean": sub["accuracy"].mean(),
            "accuracy_std": sub["accuracy"].std(ddof=1),
            "macro_f1_mean": sub["macro_f1"].mean(),
            "macro_f1_std": sub["macro_f1"].std(ddof=1),
        }

        differences = [
            abs(
                float(reported.iloc[0][column])
                - float(value)
            )
            for column, value in expected.items()
        ]

        maximum = max(differences)

        check(
            f"Summary {model}",
            "PASS" if maximum <= 0.002 else "FAIL",
            f"Maximum difference: {maximum:.6f}"
        )


# ----------------------------------------
# 5. Validate predictions
# ----------------------------------------
if pred is not None:

    required = [
        "filename",
        "true_class",
        "SVM_RBF_prediction",
        "Random_Forest_prediction",
    ]

    missing = pred[required].isna().any().any()

    unique = (
        pred["filename"].nunique() == len(pred)
    )

    complete = (
        len(pred) == 400
        and unique
        and not missing
    )

    check(
        "Prediction coverage",
        "PASS" if complete else "FAIL",
        f"Rows={len(pred)}, "
        f"unique filenames={pred['filename'].nunique()}"
    )

    if not missing:

        for col in required[1:]:
            pred[col] = (
                pred[col]
                .astype(str)
                .str.strip()
            )

        true = pred["true_class"]

        models = {
            "SVM_RBF": "SVM_RBF_prediction",
            "Random_Forest": "Random_Forest_prediction",
        }

        classes = set(true)

        valid_classes = (
            len(classes) == 10
            and all(
                set(pred[col]).issubset(classes)
                for col in models.values()
            )
        )

        check(
            "Class labels",
            "PASS" if valid_classes else "FAIL",
            f"Found {len(classes)} true classes"
        )

        for model, col in models.items():

            accuracy = accuracy_score(
                true,
                pred[col]
            )

            macro_f1 = f1_score(
                true,
                pred[col],
                average="macro"
            )

            correct = int(
                true.eq(pred[col]).sum()
            )

            print(
                f"\n{model}: "
                f"{correct}/{len(pred)} correct, "
                f"Accuracy={accuracy:.4f}, "
                f"Macro-F1={macro_f1:.4f}"
            )

            if (
                summary is not None
                and model in set(summary["model"])
            ):

                reported_accuracy = float(
                    summary.loc[
                        summary["model"] == model,
                        "accuracy_mean"
                    ].iloc[0]
                )

                difference = abs(
                    accuracy - reported_accuracy
                )

                check(
                    f"Accuracy match {model}",
                    "PASS" if difference <= 0.002 else "FAIL",
                    f"Difference={difference:.6f}"
                )

            notes.append(
                f"{model}: pooled Macro-F1={macro_f1:.4f}. "
                "This may differ from the average fold Macro-F1."
            )

        # Locate fold identifier
        fold_col = None

        if "fold" in pred.columns:
            fold_col = "fold"

        elif "test_fold" in pred.columns:
            fold_col = "test_fold"

        if fold_col is None:

            check(
                "Prediction fold labels",
                "WARN",
                "Cannot verify per-fold predictions"
            )

        else:

            counts = pred[fold_col].value_counts()

            valid = (
                set(counts.index) == {1, 2, 3, 4, 5}
                and (counts == 80).all()
            )

            check(
                "Fold prediction coverage",
                "PASS" if valid else "FAIL",
                f"Counts={counts.to_dict()}"
            )

            if (
                folds is not None
                and "fold" in folds.columns
            ):

                for model, col in models.items():

                    errors = []

                    for fold in range(1, 6):

                        test = pred[
                            pred[fold_col] == fold
                        ]

                        saved = folds[
                            (folds["model"] == model)
                            & (folds["fold"] == fold)
                        ]

                        if test.empty or len(saved) != 1:
                            errors.append(fold)
                            continue

                        a = accuracy_score(
                            test["true_class"],
                            test[col]
                        )

                        f = f1_score(
                            test["true_class"],
                            test[col],
                            average="macro"
                        )

                        if (
                            abs(
                                a - float(
                                    saved.iloc[0]["accuracy"]
                                )
                            ) > 0.002
                            or abs(
                                f - float(
                                    saved.iloc[0]["macro_f1"]
                                )
                            ) > 0.002
                        ):
                            errors.append(fold)

                    check(
                        f"Fold scores {model}",
                        "PASS" if not errors else "FAIL",
                        f"Disagreeing folds: {errors}"
                    )


# ----------------------------------------
# 6. Verify report and figures
# ----------------------------------------
report = RESULTS / "ESC10_Final_Report.md"

check(
    "Stage 11 report",
    "PASS" if report.is_file() else "WARN",
    "Found" if report.is_file()
    else "Run 11_generate_final_report.py"
)

expected_figures = [
    "model_comparison.png",
    "stage09_accuracy_by_fold.png",
    "stage09_macro_f1_by_fold.png",
    "stage09b_SVM_RBF_confusion.png",
    "stage09b_Random_Forest_confusion.png",
    "stage10_class_f1_comparison.png",
    "stage10_paired_outcomes.png",
]

found = [
    name for name in expected_figures
    if (FIGURES / name).is_file()
]

missing_figures = sorted(
    set(expected_figures) - set(found)
)

check(
    "Expected figures",
    "PASS" if not missing_figures else "WARN",
    f"Found {len(found)}/{len(expected_figures)}. "
    f"Missing: {missing_figures}"
)


# ----------------------------------------
# 7. Checks requiring manual inspection
# ----------------------------------------
check(
    "Preprocessing leakage",
    "MANUAL",
    "Confirm scaler fitted only on training folds"
)

check(
    "Protocol and citations",
    "MANUAL",
    "Check ESC folds, feature definition, "
    "hyperparameters and professor's requirements"
)


# ----------------------------------------
# 8. Create reproducibility manifest
# ----------------------------------------
manifest = {
    "python": platform.python_version(),
    "pandas": pd.__version__,
    "sklearn": sklearn.__version__,
    "source_sha256": {},
}

files = [
    "classification_summary.csv",
    "classification_fold_scores.csv",
    "classification_predictions.csv",
    "ESC10_Final_Report.md",
]

for name in files:

    path = RESULTS / name

    if path.is_file():
        manifest["source_sha256"][name] = (
            sha256(path.read_bytes()).hexdigest()
        )

manifest_path = RESULTS / "stage12_manifest.json"

manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)


# ----------------------------------------
# 9. Save audit results
# ----------------------------------------
checks_df = pd.DataFrame(checks)

checks_df.to_csv(
    RESULTS / "stage12_checks.csv",
    index=False
)

counts = checks_df["status"].value_counts()

lines = [
    "# Stage 12 - ESC-10 Experiment Audit",
    "",
    "## Audit Summary",
    "",
]

for status in ["PASS", "WARN", "FAIL", "MANUAL"]:
    lines.append(
        f"- {status}: {int(counts.get(status, 0))}"
    )

lines += [
    "",
    "## Detailed Checks",
    "",
    "| Check | Status | Detail |",
    "|---|---|---|",
]

for item in checks:

    detail = item["detail"].replace("|", "\\|")

    lines.append(
        f"| {item['check']} "
        f"| {item['status']} "
        f"| {detail} |"
    )

lines += [
    "",
    "## Interpretation Notes",
    "",
]

for note in notes:
    lines.append(f"- {note}")

lines += [
    "",
    "PASS indicates that a specific automated check passed.",
    "It does not prove that the entire scientific protocol is valid.",
    "",
    "Resolve FAIL and WARN items before submission.",
    "Complete MANUAL checks by reviewing training scripts.",
]

audit_path = RESULTS / "stage12_audit_report.md"

audit_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)


# ----------------------------------------
# 10. Final terminal output
# ----------------------------------------
print("\n=== STAGE 12 AUDIT SUMMARY ===")

for status in ["PASS", "WARN", "FAIL", "MANUAL"]:
    print(
        f"{status}: {int(counts.get(status, 0))}"
    )

print("\nGenerated files:")
print("Audit report:", audit_path)
print("Checks CSV:", RESULTS / "stage12_checks.csv")
print("Manifest:", manifest_path)

print("\nSUCCESS: Stage 12 audit completed.")
print("Review WARN, FAIL, and MANUAL items.")
