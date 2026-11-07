
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, f1_score

# Paths
ROOT = Path(__file__).resolve().parents[1]
FEATURE_PATH = ROOT / "outputs/features/esc10_mfcc_features.csv"
PRED_PATH = ROOT / "outputs/results/classification_predictions.csv"
RESULTS = ROOT / "outputs/results"
FIGURES = ROOT / "outputs/figures"
FIGURES.mkdir(parents=True, exist_ok=True)

REPEATS = 5

# Load data
features = pd.read_csv(FEATURE_PATH)
saved = pd.read_csv(PRED_PATH)

feature_cols = [
    col for col in features.columns
    if col.startswith("mfcc_")
]

assert len(features) == 400
assert len(feature_cols) == 26
assert features["filename"].is_unique
assert saved["filename"].is_unique

X = features[feature_cols].to_numpy(dtype=float)
y = features["category"].astype(str).to_numpy()
folds = features["fold"].to_numpy(dtype=int)

assert np.isfinite(X).all()
assert set(folds) == {1, 2, 3, 4, 5}

saved_by_name = saved.set_index("filename")

# Verify alignment
for row in features.itertuples(index=False):
    old = saved_by_name.loc[row.filename]
    assert int(row.fold) == int(old["fold"])
    assert str(row.category) == str(old["true_class"])

# Original classifier settings
models = {
    "SVM_RBF": make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale")
    ),
    "Random_Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
}

importance_rows = []
baseline_rows = []

for model_name, estimator in models.items():

    print(f"\n=== {model_name} ===", flush=True)

    for test_fold in range(1, 6):

        train_mask = folds != test_fold
        test_mask = folds == test_fold

        assert train_mask.sum() == 320
        assert test_mask.sum() == 80

        model = clone(estimator)

        model.fit(
            X[train_mask],
            y[train_mask]
        )

        predicted = model.predict(X[test_mask])

        names = features.loc[
            test_mask, "filename"
        ].tolist()

        expected = saved_by_name.loc[
            names,
            f"{model_name}_prediction"
        ].to_numpy(dtype=str)

        # Check reproducibility before explaining
        if not np.array_equal(
            predicted.astype(str),
            expected
        ):
            raise ValueError(
                f"Predictions differ for {model_name}, "
                f"fold {test_fold}. Check feature data "
                "and library versions."
            )

        accuracy = accuracy_score(
            y[test_mask], predicted
        )

        macro_f1 = f1_score(
            y[test_mask],
            predicted,
            average="macro"
        )

        # Shuffle one feature on test fold
        result = permutation_importance(
            model,
            X[test_mask],
            y[test_mask],
            scoring="f1_macro",
            n_repeats=REPEATS,
            random_state=42 + test_fold,
            n_jobs=1
        )

        baseline_rows.append({
            "model": model_name,
            "test_fold": test_fold,
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        for feature, mean, std in zip(
            feature_cols,
            result.importances_mean,
            result.importances_std
        ):
            importance_rows.append({
                "model": model_name,
                "test_fold": test_fold,
                "feature": feature,
                "importance_mean": float(mean),
                "importance_std_repeats": float(std),
                "baseline_macro_f1": macro_f1
            })

        print(
            f"Fold {test_fold}: "
            f"Macro-F1={macro_f1:.4f}",
            flush=True
        )

# Save fold-level results
importance_df = pd.DataFrame(importance_rows)

importance_df.to_csv(
    RESULTS / "stage15_fold_permutation_importance.csv",
    index=False
)

pd.DataFrame(baseline_rows).to_csv(
    RESULTS / "stage15_reproduced_fold_metrics.csv",
    index=False
)

# Average across folds
summary = (
    importance_df
    .groupby(["model", "feature"], as_index=False)
    .agg(
        mean_drop_in_macro_f1=("importance_mean", "mean"),
        sd_across_folds=("importance_mean", "std")
    )
    .sort_values(
        ["model", "mean_drop_in_macro_f1"],
        ascending=[True, False]
    )
)

summary.to_csv(
    RESULTS / "stage15_feature_importance.csv",
    index=False
)

# Figures and Markdown report
lines = [
    "# Stage 15 - Model Explainability",
    "",
    "## Method",
    "",
    "Permutation feature importance was evaluated "
    "on the held-out ESC-10 folds.",
    "",
    "Each MFCC feature was shuffled five times. "
    "The decrease in Macro-F1 was measured.",
    "",
    "Feature importance describes predictive "
    "reliance, not causality.",
    "",
]

for model_name in models:

    model_df = summary[
        summary["model"] == model_name
    ].head(12)

    # Plot
    plot_df = model_df.iloc[::-1]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.barh(
        plot_df["feature"],
        plot_df["mean_drop_in_macro_f1"],
        xerr=plot_df["sd_across_folds"],
        capsize=2
    )

    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Mean decrease in Macro-F1")
    ax.set_title(
        f"{model_name} - Permutation Importance"
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES /
        f"stage15_{model_name}_permutation_importance.png",
        dpi=170
    )

    plt.close(fig)

    # Report table
    lines += [
        f"## {model_name}",
        "",
        "| Feature | Mean F1 decrease | SD across folds |",
        "|---|---:|---:|"
    ]

    for row in model_df.itertuples(index=False):
        lines.append(
            f"| {row.feature} "
            f"| {row.mean_drop_in_macro_f1:+.4f} "
            f"| {row.sd_across_folds:.4f} |"
        )

    lines.append("")

lines += [
    "## Limitations",
    "",
    "- Correlated MFCC features can mask importance.",
    "- Negative importance values can occur.",
    "- Feature importance does not establish causality.",
    "- Importance was assessed on held-out folds.",
]

report_path = (
    RESULTS / "stage15_explainability_report.md"
)

report_path.write_text(
    "\n".join(lines) + "\n",
    encoding="utf-8"
)

print("\nSUCCESS: Stage 15 completed.")
print("Report:", report_path)
