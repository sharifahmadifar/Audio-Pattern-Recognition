"""Populate the IEEE report from the audited DataSEC experiment outputs."""
from __future__ import annotations

from argparse import Namespace
import json
from pathlib import Path
import re
import sys

import pandas as pd
from sklearn.metrics import classification_report

from report_figures import plot_confusion, plot_projection, short_label

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
TEX_DIR = HERE / "latex"
FIG_DIR = TEX_DIR / "figures"
NAMES = {"SVM_RBF": "RBF SVM", "Random_Forest": "Random forest", "MLP": "MLP"}
TEMPLATES = re.compile(r"@@([A-Z0-9_]+)@@")


def read_json(path: str) -> dict:
    return json.loads((OUT / path).read_text(encoding="utf-8"))


def format_metric(mean: float, sd: float) -> str:
    return rf"${mean:.4f}\pm{sd:.4f}$"


def optional_results(best, summary: pd.DataFrame) -> dict:
    feature_sets = OUT / "stage17/summary.csv"
    groups = OUT / "stage18/group_permutation_importance_summary.csv"
    ablation = OUT / "stage19/summary.csv"
    silence = OUT / "silence_analysis/correlations.csv"
    values = {
        "FEATURE_COMPARISON": "The feature-family comparison has not been computed.",
        "IMPORTANCE": "Held-out feature-group importance has not been computed.",
        "RMS_ANALYSIS": "RMS ablation and low-energy frame diagnostics have not been computed.",
        "RMS_F1": "(unavailable)",
        "ABSTRACT_FINDINGS": "",
    }
    ref = summary.set_index("model").macro_f1_mean
    if feature_sets.is_file():
        scores = pd.read_csv(feature_sets).pivot(index="feature_set", columns="model", values="macro_f1_mean")
        if not scores.loc["Combined", ref.index].sub(ref).abs().lt(1e-12).all():
            raise ValueError("Feature comparison differs from the main run. Rerun stage 17.")
        rows = [
            " & ".join([name, *(f"{scores.loc[key, model]:.4f}" for model in NAMES)]) + r" \\"
            for key, name in [("MFCC", "MFCC (40)"), ("Chroma", "Chroma (24)"),
                              ("Temporal_Spectral", "Temporal + spectral (12)"), ("Combined", "Combined (76)")]
        ]
        values["FEATURE_COMPARISON"] = r"""\begin{table}[!t]
\centering
\caption{Mean macro-F1 by feature family on the same folds}
\label{tab:features}
\begin{tabular}{lccc}
\toprule Features (dimensions) & SVM & Forest & MLP \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
MFCCs lead the individual feature families for each model in Table~\ref{tab:features}. Combining all families gives a higher mean macro-F1 for each model under the fixed settings. The difference is descriptive because these comparisons share the same held-out folds."""
    if groups.is_file():
        importance = pd.read_csv(groups).query("model == @best.model").sort_values("importance_mean", ascending=False)
        details = ", ".join(
            f"{row.group} ({format_metric(row.importance_mean, row.importance_fold_std)})"
            for row in importance.itertuples(index=False)
        )
        values["IMPORTANCE"] = (
            "To explain the fitted classifier, we jointly shuffle the columns of one feature group across held-out clips "
            "and measure the drop in macro-F1. We average three permutations per fold. The mean decreases and fold SDs are "
            f"{details}. The larger shift for MFCCs indicates stronger dependence on that group under this perturbation. "
            "Group size and correlations affect the decreases. Shuffling breaks dependencies between feature groups, "
            "and the resulting drops cannot be summed or interpreted as causal effects."
        )
        values["ABSTRACT_FINDINGS"] = "Held-out permutation gives the largest macro-F1 decrease for MFCCs."
    if ablation.is_file():
        scores = pd.read_csv(ablation).pivot(index="feature_set", columns="model", values="macro_f1_mean")
        if not scores.loc["Combined", ref.index].sub(ref).abs().lt(1e-12).all():
            raise ValueError("RMS ablation differs from the main run. Rerun stage 19.")
        f1 = scores.loc["Combined_without_RMS", best.model]
        values["RMS_F1"] = f"{f1:.4f}"
        values["RMS_ANALYSIS"] = (
            "We retrain after removing the two RMS statistics while keeping the folds and model settings fixed. "
            f"The SVM's mean macro-F1 changes from {best.macro_f1_mean:.4f} to {f1:.4f}, "
            "so most of its measured performance persists with the remaining 74 features."
        )
        values["ABSTRACT_FINDINGS"] += f" Removing RMS energy features lowers SVM macro-F1 to {f1:.4f}."
    if silence.is_file():
        low = pd.read_csv(silence).query("scope == 'ALL' and threshold_db == -40").iloc[0]
        values["RMS_ANALYSIS"] += (
            " At $-40$~dB relative to each clip's peak frame RMS, "
            f"{low.mean_silent_fraction:.2%}".replace("%", r"\%")
            + " of frames are low-energy on average (equal clip weights, no window padding). "
            f"The correlation with the clip's RMS standard deviation is Pearson $r={low.pearson_r:.3f}$ "
            f"and Spearman $\\rho={low.spearman_rho:.3f}$. This statistic also includes naturally quiet audio."
        )
    return values


def main() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from datasec_utils import audit, diagnostic_baselines, load_manifest

    audit(Namespace())
    manifest = load_manifest()
    summary = pd.read_csv(OUT / "results/classification_summary.csv").sort_values("macro_f1_mean", ascending=False)
    best = summary.iloc[0]
    ds = read_json("metadata/dataset_summary.json")
    cluster = read_json("results/datasec_clustering_metrics.json")
    prediction = pd.read_csv(OUT / "results/classification_predictions.csv")
    best_predictions = prediction[prediction.model.eq(best.model)]
    labels = sorted(manifest.category.unique())
    classes = pd.DataFrame(classification_report(best_predictions.true_class, best_predictions.prediction,
                                                labels=labels, output_dict=True, zero_division=0)).T.loc[labels]
    baseline = diagnostic_baselines(manifest).groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    rows = [f"{NAMES[row.model]} & {format_metric(row.accuracy_mean, row.accuracy_std)} & "
            f"{format_metric(row.macro_f1_mean, row.macro_f1_std)} " + r"\\"
            for row in summary.itertuples(index=False)]
    for key, name in [("Majority class", "Majority class"), ("Duration-only RBF SVM", "Duration-only SVM")]:
        row = baseline.loc[key]
        rows.append(f"{name} & {format_metric(*row.accuracy)} & {format_metric(*row.macro_f1)} " + r"\\")

    errors = best_predictions.query("true_class != prediction").groupby(["true_class", "prediction"]).size()
    first_pairs = errors.sort_values(ascending=False).head(2)
    weakest = classes["f1-score"].nsmallest(2)
    details = " and ".join(f"{short_label(name)} (F1 {f1:.3f})" for name, f1 in weakest.items())
    transitions = " and ".join(f"{short_label(true)} $\\to$ {short_label(pred)} ({n} clips)"
                               for (true, pred), n in first_pairs.items())
    class_errors = f"The two lowest-F1 classes are {details}. The largest off-diagonal counts are {transitions}." if transitions else "All held-out clips were classified correctly."
    correct = prediction.assign(ok=prediction.true_class.eq(prediction.prediction)).pivot(index="clip_id", columns="model", values="ok")
    svm, forest = correct["SVM_RBF"], correct["Random_Forest"]
    split = ds["split"]
    values = {
        "CLIPS": f"{len(manifest):,}", "CLASSES": str(ds["n_classes"]), "SUBCLASSES": str(ds["n_subclasses"]),
        "SPLIT": split["method"], "HOURS": f"{manifest.duration_seconds.sum() / 3600:.2f}",
        "VOICES": f"{manifest.category.eq('Voices').sum():,}", "MUSIC": str(manifest.category.eq("Music").sum()),
        "VOICE_PCT": f"{100 * manifest.category.eq('Voices').mean():.1f}",
        "HASHES": f"{manifest.audio_sha256.nunique():,}", "DUPLICATES": str(split["duplicate_groups"]),
        "FOLD_MIN": str(manifest.fold.value_counts().min()), "FOLD_MAX": str(manifest.fold.value_counts().max()),
        "BEST_ACC": f"{best.accuracy_mean:.4f}", "BEST_F1": f"{best.macro_f1_mean:.4f}",
        "ARI": f"{cluster['adjusted_rand_index']:.3f}", "NMI": f"{cluster['normalized_mutual_information']:.3f}",
        "SILHOUETTE": f"{cluster['silhouette_sample']:.3f}", "PCA_VAR": f"{100 * sum(cluster['pca_explained_variance']):.1f}",
        "CORRECT": f"{int(correct[best.model].sum()):,}", "MODEL_ROWS": "\n".join(rows),
        "DURATION_F1": f"{baseline.loc['Duration-only RBF SVM', ('macro_f1', 'mean')]:.4f}",
        "CLASS_ERRORS": class_errors, "WITHOUT_F1": f"{classes.drop(['Voices', 'Music'])['f1-score'].mean():.4f}",
        "PAIR_RESULTS": f"Of the paired predictions, {int((svm & ~forest).sum())} are correct only for the SVM and {int((forest & ~svm).sum())} only for the forest.",
    }
    stability = pd.read_csv(OUT / "results/clustering_stability.csv", header=[0, 1], index_col=0)
    for space in ("Combined", "MFCC"):
        row = stability.loc[space]
        values[f"STABILITY_{space.upper()}"] = f"{format_metric(*row.ARI)} and {format_metric(*row.NMI)}"
    values.update(optional_results(best, summary))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_projection(pd.read_csv(OUT / "results/datasec_pca_kmeans.csv"), FIG_DIR / "projection.pdf")
    plot_confusion(best_predictions, FIG_DIR / "confusion.pdf")
    template = (HERE / "paper.tex").read_text(encoding="utf-8")
    (TEX_DIR / "main.tex").write_text(TEMPLATES.sub(lambda m: values[m[1]], template), encoding="utf-8")
    print(f"Wrote {TEX_DIR / 'main.tex'}")


if __name__ == "__main__":
    import sys
    reviewed = TEX_DIR / "main.tex"
    if reviewed.exists() and "Filename-block sensitivity analysis" in reviewed.read_text(encoding="utf-8") and "--overwrite-reviewed-report" not in sys.argv:
        raise SystemExit("Refusing to overwrite the reviewed report. Compile it with report/build_report.py. To intentionally regenerate the older primary-results template, pass --overwrite-reviewed-report.")
    main()
