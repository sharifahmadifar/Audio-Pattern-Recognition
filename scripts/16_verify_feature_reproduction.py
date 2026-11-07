"""Independent ESC-10 feature / five-fold prediction verification.

Place in scripts/ and run from the project root:
    .venv\\Scripts\\python.exe scripts\\16_verify_feature_reproduction.py

Requires:
    outputs/features/esc10_mfcc_features.csv
    outputs/results/classification_predictions.csv
    outputs/results/classification_fold_scores.csv

Uses existing MFCC features, NOT raw audio extraction.
"""
from pathlib import Path
from hashlib import sha256
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "features" / "esc10_mfcc_features.csv"
RESULTS = ROOT / "outputs" / "results"

features = pd.read_csv(DATA)
predictions = pd.read_csv(RESULTS / "classification_predictions.csv")
fold_scores = pd.read_csv(RESULTS / "classification_fold_scores.csv")

feature_columns = [x for x in features if x.startswith("mfcc_")]
assert features.shape == (400, 30), features.shape
assert len(feature_columns) == 26
assert features.filename.is_unique
assert predictions.filename.is_unique
assert features["category"].nunique() == 10
assert features.fold.value_counts().sort_index().to_dict() == {k: 80 for k in range(1, 6)}
assert np.isfinite(features[feature_columns].to_numpy(dtype=float)).all()
assert not features.isna().any().any()
assert not features.duplicated(subset=feature_columns).any()
assert (pd.crosstab(features.category, features.fold) == 8).to_numpy().all()
assert features.groupby("category").target.nunique().eq(1).all()

aligned = features[["filename", "category", "fold"]].merge(
    predictions, on="filename", how="outer", validate="one_to_one", indicator=True,
    suffixes=("_features", "_predictions")
)
assert aligned["_merge"].eq("both").all()
assert aligned["category"].eq(aligned["true_class"]).all()
assert aligned["fold_features"].eq(aligned["fold_predictions"]).all()

X = features[feature_columns].to_numpy(dtype=float)
y = features.category.astype(str).to_numpy()
folds = features.fold.astype(int).to_numpy()
saved = predictions.set_index("filename")

models = {
    "SVM_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")),
    "Random_Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=4),
}

result_rows = []
for model_name, estimator in models.items():
    for fold in range(1, 6):
        train_mask = folds != fold
        test_mask = folds == fold
        assert int(train_mask.sum()) == 320
        assert int(test_mask.sum()) == 80
        model = clone(estimator)
        model.fit(X[train_mask], y[train_mask])
        actual = model.predict(X[test_mask]).astype(str)
        expected = saved.loc[
            features.loc[test_mask, "filename"],
            model_name + "_prediction",
        ].to_numpy(dtype=str)
        exact = bool(np.array_equal(actual, expected))
        row = fold_scores.loc[
            fold_scores.model.eq(model_name) & fold_scores.test_fold.eq(fold)
        ]
        assert len(row) == 1
        accuracy = accuracy_score(y[test_mask], actual)
        macro_f1 = f1_score(y[test_mask], actual, average="macro", zero_division=0)
        score_match = (
            np.isclose(accuracy, row.iloc[0].accuracy, atol=1e-12, rtol=0)
            and np.isclose(macro_f1, row.iloc[0].macro_f1, atol=1e-12, rtol=0)
        )
        result_rows.append({
            "model": model_name,
            "test_fold": fold,
            "matching_predictions": int(np.sum(actual == expected)),
            "n_test": int(len(actual)),
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "exact_predictions": exact,
            "exact_metrics": bool(score_match),
        })
        print(f"{model_name} fold {fold}: predictions {int(np.sum(actual == expected))}/80, "
              f"accuracy={accuracy:.4f}, macro-F1={macro_f1:.4f}")

verification = pd.DataFrame(result_rows)
RESULTS.mkdir(parents=True, exist_ok=True)
verification.to_csv(RESULTS / "stage16_independent_reproduction.csv", index=False)
assert verification.exact_predictions.all(), "Some predictions differ from saved outputs"
assert verification.exact_metrics.all(), "Some fold metrics differ from saved outputs"

feature_sha = sha256(DATA.read_bytes()).hexdigest()
report = [
    "# Stage 16: Feature-Level Reproduction Audit", "",
    "- Status: PASS on current Python environment.",
    f"- Python: {platform.python_version()}",
    f"- scikit-learn: {sklearn.__version__}",
    f"- pandas: {pd.__version__}",
    f"- Feature CSV SHA-256: `{feature_sha}`", "",
    "## Verification", "",
    "- 400 unique filenames; 10 balanced classes; 5 folds of 80; 8 per class/fold.",
    "- 26 finite MFCC features per clip; no missing or duplicate feature rows.",
    "- Filename, class, and fold match saved out-of-fold predictions.",
    f"- Retrained models reproduced {int(verification.matching_predictions.sum())}/800 saved predictions.",
    "- All 10 fold-level accuracy and Macro-F1 values reproduced exactly.", "",
    "## Scope and limitations", "",
    "- This verifies reproducibility **from the supplied feature CSV**.",
    "- Original waveform-to-MFCC feature extraction was NOT rerun; source audio is absent.",
    "- Feature attribution (permutation importance) was not rerun in this verification.",
    "- Fixed hyperparameters reproduce saved results but are not proven optimal.",
]
(RESULTS / "stage16_feature_reproduction.md").write_text("\n".join(report) + "\n", encoding="utf-8")
print("SUCCESS: all 800 out-of-fold predictions and 10 fold scores reproduced.")
