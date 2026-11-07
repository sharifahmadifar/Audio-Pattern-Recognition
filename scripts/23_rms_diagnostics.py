"""Post-hoc RMS ablation and descriptive class/silence diagnostics.

Uses archived feature and silence-fraction tables; no audio is required.
Fits full combined models as a reproduction check, then drops both RMS columns.
"""
from pathlib import Path
import hashlib
import json
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    fpath = ROOT / "outputs/stage17/features.csv"
    ppath = ROOT / "outputs/stage17/predictions.csv"
    spath = ROOT / "outputs/silence_analysis/clip_silence_fractions.csv"
    df, previous, silence = pd.read_csv(fpath), pd.read_csv(ppath), pd.read_csv(spath)
    assert len(df) == 400 and df.filename.is_unique
    assert pd.crosstab(df.category, df.fold).eq(8).all().all()
    combined = [c for c in df if c.startswith(("mfcc_", "time_", "spec_"))]
    removed = ["time_rms_mean", "time_rms_std"]
    no_rms = [c for c in combined if c not in removed]
    assert len(combined) == 38 and len(no_rms) == 36
    scores, predictions, checks = [], [], []
    with threadpool_limits(limits=1):
        for fs, cols in [("Combined", combined), ("Combined_no_RMS", no_rms)]:
            X, y, folds = df[cols].to_numpy(float), df.category.to_numpy(), df.fold.to_numpy()
            assert np.isfinite(X).all()
            for name in ["SVM_RBF", "Random_Forest"]:
                for fold in range(1, 6):
                    train, test = folds != fold, folds == fold
                    model = (make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", kernel="rbf"))
                             if name == "SVM_RBF" else
                             RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=2))
                    model.fit(X[train], y[train])
                    pred = model.predict(X[test])
                    scores.append(dict(feature_set=fs, model=name, fold=fold, n_features=len(cols),
                                       accuracy=accuracy_score(y[test], pred),
                                       macro_f1=f1_score(y[test], pred, average="macro", zero_division=0)))
                    predictions.extend(dict(feature_set=fs, model=name, fold=fold, filename=f,
                                            true_class=t, prediction=p)
                                       for f, t, p in zip(df.loc[test, "filename"], y[test], pred))
                    if fs == "Combined":
                        ref = previous[(previous.feature_set == fs) & (previous.model == name) &
                                       (previous.fold == fold)].set_index("filename")
                        assert len(ref) == 80 and ref.index.is_unique
                        ref = ref.loc[df.loc[test, "filename"]]
                        assert np.array_equal(y[test], ref.true_class.to_numpy())
                        mismatches = int(np.sum(pred != ref.prediction.to_numpy()))
                        if mismatches:
                            raise RuntimeError(f"Combined baseline reproduction failed: {name}, fold {fold}: {mismatches}")
                        checks.append(dict(model=name, fold=fold, n_predictions=80, mismatches=mismatches))
                print(fs, name, "complete", flush=True)

    out = ROOT / "outputs/rms_diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    s = pd.DataFrame(scores)
    summary = s.groupby(["feature_set", "model"], as_index=False).agg(
        n_features=("n_features", "first"), accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"), macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"))
    s.to_csv(out / "fold_scores.csv", index=False)
    pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "reproduction_checks.csv", index=False)

    # Exact covariance decomposition: total = between class means + within class.
    # This is descriptive conditioning on true labels, never a predictor input.
    covariance = []
    for threshold, part in silence.groupby("threshold_db", sort=True):
        assert len(part) == 400 and part.filename.is_unique
        part = part.merge(df[["filename", "category", "fold", "time_rms_std"]],
                          on="filename", suffixes=("", "_reference"), validate="one_to_one")
        assert part.category.equals(part.category_reference) and part.fold.equals(part.fold_reference)
        assert np.allclose(part.time_rms_std, part.time_rms_std_reference)
        x, y = part.silent_fraction.to_numpy(), part.time_rms_std.to_numpy()
        mx = part.groupby("category").silent_fraction.transform("mean").to_numpy()
        my = part.groupby("category").time_rms_std.transform("mean").to_numpy()
        total = float(np.mean((x-x.mean()) * (y-y.mean())))
        between = float(np.mean((mx-x.mean()) * (my-y.mean())))
        within = float(np.mean((x-mx) * (y-my)))
        assert np.isclose(total, between+within, atol=1e-14)
        covariance.append(dict(threshold_db=int(threshold), n=len(part),
                               total_covariance=total, between_class_covariance=between,
                               within_class_covariance=within, between_share_of_covariance=between/total,
                               pearson_pooled=float(pearsonr(x, y).statistic),
                               pearson_after_class_centering=float(pearsonr(x-mx, y-my).statistic)))
    covariance = pd.DataFrame(covariance)
    covariance.to_csv(out / "class_covariance.csv", index=False)
    primary = silence[silence.threshold_db.eq(-40)].copy()
    primary["has_zero_rms_frame"] = primary.zero_rms_fraction > 0
    zero = primary.groupby("category", as_index=False).agg(
        n=("filename", "count"), clips_with_zero_rms=("has_zero_rms_frame", "sum"),
        clip_fraction_with_zero_rms=("has_zero_rms_frame", "mean"),
        mean_zero_rms_frame_fraction=("zero_rms_fraction", "mean"),
        mean_low_energy_frame_fraction=("silent_fraction", "mean"))
    zero.to_csv(out / "exact_zero_by_class.csv", index=False)
    provenance = dict(
        parameters=dict(svm_C=10, svm_gamma="scale", svm_kernel="rbf", svm_scaling="training fold only",
                        forest_trees=300, forest_random_state=42, forest_scaling="none", folds=[1,2,3,4,5],
                        removed_columns=removed, column_order="original feature CSV order"),
        model_fits=len(scores), predictions=len(predictions), reproduced_combined_predictions=800,
        reproduction_mismatches=0, covariance_normalization="population, 1/n",
        features_sha256=sha(fpath), predictions_sha256=sha(ppath), silence_sha256=sha(spath),
        script_sha256=sha(__file__),
        environment=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                         scipy=scipy.__version__, sklearn=sklearn.__version__),
        interpretation="Post-hoc, fixed learning recipes; dimensionality changes gamma and Forest feature subsampling. Class covariance is descriptive, not causal. Removing RMS columns does not remove all energy information. Exact-zero RMS frames are more specific than low-energy frames, but cannot establish how silence was produced."
    )
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    print(covariance.to_string(index=False))
    print(zero.to_string(index=False))


if __name__ == "__main__":
    main()
