#!/usr/bin/env python
"""Extended analyses on the stored 76-feature table (no audio needed).

Adds, on top of the primary pipeline (stages 01-23):
  A  nearest-neighbour index probe     - are clips with adjacent file numbers acoustically close?
  B  ordered-block 5-fold CV           - sensitivity to filename-ordered folds
  C  nested-CV tuning of the RBF SVM   - assesses tuning on the given outer folds
  D  extra classifiers                 - logistic regression, kNN, histogram gradient boosting
  E  one-vs-rest ROC / AUC for the SVM - per fold, averaged
  F  single-feature permutation        - top individual features of the SVM
Outputs go to outputs/stage24/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "stage24"
SEED = 42
PREFIXES = ("mfcc_", "chroma_", "spec_", "time_")


def log(*a):
    print(*a, flush=True)


def load():
    f = pd.read_csv(ROOT / "outputs/features/datasec_features.csv", keep_default_na=False)
    manifest = pd.read_csv(ROOT / "outputs/metadata/datasec_manifest.csv", keep_default_na=False)
    if f.clip_id.duplicated().any() or manifest.clip_id.duplicated().any() or set(f.clip_id) != set(manifest.clip_id):
        raise ValueError("Features and manifest must contain the same unique clip IDs")
    joined = f.set_index("clip_id").loc[manifest.clip_id]
    for field in ("fold", "category", "subclass", "audio_sha256", "relative_path"):
        if not np.array_equal(joined[field].to_numpy(), manifest[field].to_numpy()):
            raise ValueError(f"Features do not match manifest field {field}")
    cols = [c for c in f.columns if c.startswith(PREFIXES)]
    assert len(cols) == 76
    f["idx"] = f.relative_path.str.extract(r"-(\d+)\.wav$")[0].astype(int)
    return f, cols


def svm(C=10, gamma="scale"):
    return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced"))


def cv_scores(estimator, X, y, folds):
    # Numeric labels also support scikit-learn versions whose MLP internal
    # validation scorer assumes numeric predictions (1.8.0, for example).
    # Only pipelines are indexed: ensembles such as RandomForestClassifier also
    # define __getitem__, which fails on an unfitted model.
    last_step = estimator.steps[-1][1] if isinstance(estimator, Pipeline) else estimator
    if isinstance(last_step, MLPClassifier):
        y = LabelEncoder().fit_transform(y)
    rows, oof = [], np.empty(len(y), dtype=object)
    for k in sorted(np.unique(folds)):
        tr, te = folds != k, folds == k
        m = clone(estimator).fit(X[tr], y[tr])
        p = m.predict(X[te])
        oof[te] = p
        rows.append((accuracy_score(y[te], p), f1_score(y[te], p, average="macro", zero_division=0)))
    a = np.array(rows)
    return a, oof


def summarise(a):
    return dict(accuracy_mean=a[:, 0].mean(), accuracy_std=a[:, 0].std(ddof=1),
                macro_f1_mean=a[:, 1].mean(), macro_f1_std=a[:, 1].std(ddof=1))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    f, cols = load()
    X, y = f[cols].to_numpy(float), f.category.to_numpy(dtype=str)
    folds = f.fold.to_numpy(int)
    classes = sorted(np.unique(y))
    res = {}

    # ---- sanity: reproduce the primary SVM result -------------------------------------------
    a, _ = cv_scores(svm(), X, y, folds)
    res["primary_svm"] = summarise(a)
    log("primary SVM", res["primary_svm"])

    # ---- A: nearest-neighbour index probe ---------------------------------------------------
    Z = StandardScaler().fit_transform(X)
    probe = []
    rng = np.random.default_rng(SEED)
    for c in classes:
        sub = f[f.category == c]
        # numbering is only meaningful inside one subclass folder
        for s, g in sub.groupby("subclass"):
            if len(g) < 12:
                continue
            ii = g.index.to_numpy()
            nn = NearestNeighbors(n_neighbors=2).fit(Z[ii])
            nb = nn.kneighbors(Z[ii], return_distance=False)[:, 1]
            near = np.abs(g.idx.to_numpy() - g.idx.to_numpy()[nb]) <= 2
            # chance: random partner inside the same class/subclass
            chance = np.mean([np.mean(np.abs(g.idx.to_numpy() - rng.permutation(g.idx.to_numpy())) <= 2) for _ in range(200)])
            probe.append(dict(category=c, subclass=s, n=len(g), nn_adjacent=near.mean(), chance=chance))
    probe = pd.DataFrame(probe)
    probe.to_csv(OUT / "nn_index_probe.csv", index=False)
    w = probe.n / probe.n.sum()
    res["nn_probe"] = dict(weighted_nn_adjacent=float((probe.nn_adjacent * w).sum()),
                           weighted_chance=float((probe.chance * w).sum()),
                           n_groups=int(len(probe)), n_clips=int(probe.n.sum()),
                           groups_above_chance=int((probe.nn_adjacent > probe.chance).sum()))
    log("nn probe", res["nn_probe"])

    # ---- B: ordered-block CV ----------------------------------------------------------------
    block = np.zeros(len(f), dtype=int)
    for (c, s), g in f.groupby(["category", "subclass"]):
        order = g.sort_values("idx").index.to_numpy()
        for k, chunk in enumerate(np.array_split(np.arange(len(order)), 5)):
            block[order[chunk]] = k + 1
    # Filename boundaries may cut through an exact duplicate pair. Keep every
    # SHA-256 group in the block of its lowest numbered member.
    for _, g in f.groupby("audio_sha256"):
        if len(g) > 1:
            members = g.sort_values(["category", "subclass", "idx"]).index.to_numpy()
            block[members] = block[members[0]]
    if f.assign(block_fold=block).groupby("audio_sha256").block_fold.nunique().gt(1).any():
        raise ValueError("Exact audio duplicates cross filename-block folds")
    f["block_fold"] = block
    f[["clip_id", "audio_sha256", "block_fold"]].to_csv(OUT / "ordered_block_assignments.csv", index=False)
    mods = {
        "SVM_RBF": svm(),
        "Random_Forest": RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=2, class_weight="balanced_subsample"),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                                            early_stopping=True, max_iter=500, random_state=SEED)),
    }
    rows = []
    for name, m in mods.items():
        a, _ = cv_scores(m, X, y, block)
        rows.append(dict(model=name, split="ordered_block_duplicate_safe", **summarise(a)))
        log("block", name, rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "ordered_block_cv.csv", index=False)
    res["ordered_block"] = rows
    res["ordered_block_note"] = (
        "Exact SHA-256 duplicates kept in one fold; scikit-learn " + sklearn.__version__
        + ". Filename blocks are a sensitivity split, not verified recording sources."
    )

    # ---- C: nested tuning of SVM ------------------------------------------------------------
    grid = {"svc__C": [1, 3, 10, 30, 100], "svc__gamma": [0.3 / (76), 1 / 76, 3 / 76]}
    # gamma='scale' = 1/(n_features*X.var()); after standardisation X.var()=1 -> 1/76
    rows, chosen = [], []
    for k in range(1, 6):
        tr, te = folds != k, folds == k
        gs = GridSearchCV(svm(), grid, scoring="f1_macro", cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=2)
        gs.fit(X[tr], y[tr])
        p = gs.predict(X[te])
        rows.append((accuracy_score(y[te], p), f1_score(y[te], p, average="macro", zero_division=0)))
        chosen.append(dict(fold=k, **{kk: float(v) for kk, v in gs.best_params_.items()}))
        log("tuned fold", k, chosen[-1], rows[-1])
    a = np.array(rows)
    res["tuned_svm"] = dict(**summarise(a), chosen=chosen)
    pd.DataFrame(chosen).to_csv(OUT / "nested_tuning_choices.csv", index=False)

    # ---- D: extra classifiers ---------------------------------------------------------------
    extra = {
        "Logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
        "kNN_k5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5, weights="distance")),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED,
                                                               class_weight="balanced"),
    }
    rows = []
    for name, m in extra.items():
        t = time.time()
        a, _ = cv_scores(m, X, y, folds)
        rows.append(dict(model=name, **summarise(a)))
        log("extra", name, rows[-1], f"{time.time() - t:.0f}s")
    pd.DataFrame(rows).to_csv(OUT / "extra_classifiers.csv", index=False)
    res["extra"] = rows

    # ---- E: ROC / AUC -----------------------------------------------------------------------
    grid_fpr = np.linspace(0, 1, 201)
    tprs = {c: [] for c in classes}
    aucs = {c: [] for c in classes}
    for k in range(1, 6):
        tr, te = folds != k, folds == k
        m = svm().fit(X[tr], y[tr])
        s = m.decision_function(X[te])
        Y = label_binarize(y[te], classes=classes)
        for j, c in enumerate(classes):
            fpr, tpr, _ = roc_curve(Y[:, j], s[:, j])
            tprs[c].append(np.interp(grid_fpr, fpr, tpr))
            aucs[c].append(roc_auc_score(Y[:, j], s[:, j]))
    auc_df = pd.DataFrame({"class": classes, "auc_mean": [np.mean(aucs[c]) for c in classes],
                           "auc_std": [np.std(aucs[c], ddof=1) for c in classes]})
    auc_df.to_csv(OUT / "svm_ovr_auc.csv", index=False)
    macro_tpr = np.mean([np.mean(tprs[c], axis=0) for c in classes], axis=0)
    res["auc"] = dict(macro_auc=float(auc_df.auc_mean.mean()), min=auc_df.loc[auc_df.auc_mean.idxmin()].to_dict(),
                      max=auc_df.loc[auc_df.auc_mean.idxmax()].to_dict(),
                      n_above_0_95=int((auc_df.auc_mean > 0.95).sum()))
    log("auc", res["auc"])
    fig, ax = plt.subplots(figsize=(3.4, 3.1))
    show = list(auc_df.sort_values("auc_mean").head(3)["class"]) + ["Voices"]
    for c in classes:
        ax.plot(grid_fpr, np.mean(tprs[c], axis=0), color="0.85", lw=.6, zorder=1)
    sty = ["--", "-.", ":", "-"]
    for c, ls in zip(show, sty):
        a_ = auc_df.set_index("class").loc[c, "auc_mean"]
        short = c.split(" and ")[0].split(",")[0]
        ax.plot(grid_fpr, np.mean(tprs[c], axis=0), ls=ls, lw=1.3, label=f"{short[:18]} ({a_:.3f})")
    ax.plot(grid_fpr, macro_tpr, color="k", lw=2, label=f"macro-average ({res['auc']['macro_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="0.5", lw=.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate", fontsize=7); ax.set_ylabel("True positive rate", fontsize=7)
    ax.tick_params(labelsize=6); ax.legend(fontsize=5.2, loc="lower right", frameon=False)
    fig.tight_layout(pad=.3)
    fig.savefig(OUT / "roc_svm.pdf"); fig.savefig(OUT / "roc_svm.png", dpi=200)
    plt.close(fig)

    # ---- F: single-feature permutation ------------------------------------------------------
    rng = np.random.default_rng(SEED)
    imp = np.zeros((5, len(cols)))
    for k in range(1, 6):
        tr, te = folds != k, folds == k
        m = svm().fit(X[tr], y[tr])
        Xt, yt = X[te], y[te]
        base = f1_score(yt, m.predict(Xt), average="macro", zero_division=0)
        for j in range(len(cols)):
            d = []
            for _ in range(3):
                Xp = Xt.copy()
                Xp[:, j] = Xp[rng.permutation(len(Xp)), j]
                d.append(base - f1_score(yt, m.predict(Xp), average="macro", zero_division=0))
            imp[k - 1, j] = np.mean(d)
        log("perm fold", k)
    imp_df = pd.DataFrame({"feature": cols, "drop_mean": imp.mean(0), "drop_fold_std": imp.std(0, ddof=1)}).sort_values("drop_mean", ascending=False)
    imp_df.to_csv(OUT / "svm_single_feature_permutation.csv", index=False)
    res["top_features"] = imp_df.head(10).to_dict("records")
    log(imp_df.head(10))

    json.dump(res, open(OUT / "extended_summary.json", "w"), indent=2, default=float)
    log("done")


if __name__ == "__main__":
    main()
