
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# --------------------------------------
# 1. Define paths
# --------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "outputs" / "features"
    / "esc10_mfcc_features.csv"
)

RESULT_DIR = ROOT / "outputs" / "results"
FIG_DIR = ROOT / "outputs" / "figures"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------
# 2. Load dataset and features
# --------------------------------------

df = pd.read_csv(INPUT_FILE)

feature_columns = [
    c for c in df.columns
    if c.startswith("mfcc_")
]

assert len(df) == 400, "Expected 400 recordings"
assert len(feature_columns) == 26, "Expected 26 MFCC features"
assert df["filename"].is_unique, "Duplicate filenames found"

X = df[feature_columns].to_numpy(dtype=float)
y = df["category"].astype(str).to_numpy()
folds = df["fold"].to_numpy(dtype=int)

assert sorted(np.unique(folds).tolist()) == [1, 2, 3, 4, 5]
assert np.isfinite(X).all(), "Invalid numerical features"

classes = sorted(np.unique(y).tolist())
assert len(classes) == 10

print("Feature matrix:", X.shape)
print("Number of classes:", len(classes))


# --------------------------------------
# 3. Define machine learning models
# --------------------------------------

models = {
    "SVM_RBF": make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=10,
            gamma="scale"
        )
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------
# 4. Five-fold cross-validation
# --------------------------------------

records = []

predictions = df[
    ["filename", "fold", "category"]
].rename(
    columns={"category": "true_class"}
).copy()

for model_name, estimator in models.items():

    oof_predictions = np.empty(
        len(df),
        dtype=object
    )

    print(f"\n==== {model_name} ====")

    for test_fold in [1, 2, 3, 4, 5]:

        train_mask = folds != test_fold
        test_mask = folds == test_fold

        assert train_mask.sum() == 320
        assert test_mask.sum() == 80

        model = clone(estimator)

        # Train on four folds only
        model.fit(
            X[train_mask],
            y[train_mask]
        )

        # Predict the held-out fold
        y_pred = model.predict(X[test_mask])

        oof_predictions[test_mask] = y_pred

        accuracy = accuracy_score(
            y[test_mask],
            y_pred
        )

        macro_f1 = f1_score(
            y[test_mask],
            y_pred,
            average="macro",
            zero_division=0
        )

        records.append({
            "model": model_name,
            "test_fold": test_fold,
            "train_samples": int(train_mask.sum()),
            "test_samples": int(test_mask.sum()),
            "accuracy": accuracy,
            "macro_f1": macro_f1
        })

        print(
            f"Fold {test_fold}: "
            f"Accuracy={accuracy:.3f}, "
            f"Macro-F1={macro_f1:.3f}"
        )

    predictions[
        f"{model_name}_prediction"
    ] = oof_predictions


    # ----------------------------------
    # 5. Confusion Matrix
    # ----------------------------------

    cm = confusion_matrix(
        y,
        oof_predictions,
        labels=classes
    )

    pd.DataFrame(
        cm,
        index=classes,
        columns=classes
    ).to_csv(
        RESULT_DIR /
        f"{model_name}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes
    ).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=50,
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"{model_name} - 5-Fold Confusion Matrix"
    )

    fig.tight_layout()

    fig.savefig(
        FIG_DIR /
        f"{model_name}_confusion_matrix.png",
        dpi=160
    )

    plt.close(fig)


    # ----------------------------------
    # 6. Classification Report
    # ----------------------------------

    report = classification_report(
        y,
        oof_predictions,
        labels=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).T.to_csv(
        RESULT_DIR /
        f"{model_name}_classification_report.csv"
    )


# --------------------------------------
# 7. Save fold-level scores
# --------------------------------------

fold_results = pd.DataFrame(records)

fold_results.to_csv(
    RESULT_DIR / "classification_fold_scores.csv",
    index=False
)


# --------------------------------------
# 8. Calculate mean and std scores
# --------------------------------------

summary = fold_results.groupby(
    "model",
    as_index=False
).agg(
    accuracy_mean=("accuracy", "mean"),
    accuracy_std=("accuracy", "std"),
    macro_f1_mean=("macro_f1", "mean"),
    macro_f1_std=("macro_f1", "std")
)

summary.to_csv(
    RESULT_DIR / "classification_summary.csv",
    index=False
)

predictions.to_csv(
    RESULT_DIR / "classification_predictions.csv",
    index=False
)


# --------------------------------------
# 9. Print final results
# --------------------------------------

print("\n==== FINAL SUMMARY ====")

print(
    summary.round(4).to_string(index=False)
)

print("\nSUCCESS: Classification completed!")
