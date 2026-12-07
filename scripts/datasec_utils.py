#!/usr/bin/env python
"""Common helpers and command-line dispatch for the DataSEC project.

Stage implementations are in their numbered Python files.

The official DataSEC archive has no metadata CSV.  Its folder hierarchy is the
annotation: ``DataSEC/<class>/<optional subclass>/<clip>.wav``.  This module
therefore builds a manifest from the extracted archive and creates a fixed,
stratified 5-fold split (seed 42).  All later stages consume that manifest.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import shutil
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path
from typing import Iterable

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
import soundfile as sf
from scipy.stats import binomtest, pearsonr, spearmanr
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    adjusted_rand_score,
    classification_report,
    confusion_matrix,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MANIFEST = OUT / "metadata" / "datasec_manifest.csv"
FEATURES = OUT / "features" / "datasec_features.csv"
TARGET_SR = 22_050
N_FFT = 2_048
HOP = 512
N_MELS = 64
N_MFCC = 20
SEED = 42


def count_subclasses(frame):
    return int(frame.loc[frame.subclass.ne(""), ["category", "subclass"]].drop_duplicates().shape[0])


def expected_feature_columns():
    return {f"{prefix}_{i:02d}_{stat}" for prefix,n in [("mfcc",20),("chroma",12),("spec",4),("time",2)] for i in range(1,n+1) for stat in ["mean","std"]}


def ensure_dirs(*dirs: Path) -> None:
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)


def clean_name(text: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in text).strip("_").lower()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_data_root(given: str | Path | None = None) -> Path:
    """Return the folder that directly contains DataSEC class directories."""
    candidates = [Path(given).expanduser()] if given is not None else [ROOT / "data"]
    for candidate in candidates:
        if not candidate.exists() or not candidate.is_dir():
            continue
        nested = [p for p in candidate.iterdir() if p.is_dir() and p.name.casefold() == "datasec"]
        if len(nested) > 1:
            raise ValueError(f"Multiple DataSEC directories inside {candidate}. Select one with --data-dir.")
        class_root = nested[0] if nested else candidate
        if any(p.suffix.casefold() == ".wav" for p in class_root.rglob("*")):
            return class_root
    raise FileNotFoundError(
        "DataSEC was not found. Extract the official DATASEC.zip so that class folders "
        "are under data/DataSEC/, or supply --data-dir with that folder."
    )


def discover_manifest(data_root: Path, group_regex: str | None = None) -> pd.DataFrame:
    wavs = sorted(path for path in data_root.rglob("*") if path.is_file() and path.suffix.casefold() == ".wav")
    if not wavs:
        raise FileNotFoundError(f"No WAV files found below {data_root}")
    rows: list[dict] = []
    for path in wavs:
        relative = path.relative_to(data_root)
        folders = relative.parts[:-1]
        if not folders:
            raise ValueError(f"Audio file has no class directory: {path}")
        info = sf.info(path)
        rows.append({
            "clip_id": relative.as_posix(),
            "relative_path": relative.as_posix(),
            "filename": path.name,
            "category": folders[0],
            "subclass": "/".join(folders[1:]) if len(folders) > 1 else "",
            "source_sample_rate": int(info.samplerate),
            "duration_seconds": round(float(info.duration), 6),
            "audio_sha256": sha256(path),
        })
    frame = pd.DataFrame(rows).sort_values(["category", "subclass", "relative_path"]).reset_index(drop=True)
    if not frame.clip_id.is_unique:
        raise ValueError("Manifest contains duplicate relative paths")
    if frame.category.nunique() < 2:
        raise ValueError("At least two top-level class folders are required")
    smallest = frame.category.value_counts().min()
    if smallest < 5:
        raise ValueError("A class has fewer than five clips; a 5-fold stratified split is impossible")
    return assign_duplicate_safe_folds(frame, group_regex)


def assign_duplicate_safe_folds(frame, group_regex=None):
    """Union exact-byte duplicates and optional documented source IDs, then split."""
    frame=frame.copy().reset_index(drop=True)
    duplicate=frame.audio_sha256.duplicated(keep=False)
    ensure_dirs(OUT/"metadata")
    report=frame.loc[duplicate, ["clip_id","category","subclass","audio_sha256"]].copy()
    report["label_conflict"]=report.groupby("audio_sha256").category.transform("nunique").gt(1)
    report.to_csv(OUT/"metadata/duplicate_audio_files.csv",index=False)
    if report.label_conflict.any():
        details=report[report.label_conflict][["clip_id","category"]].to_string(index=False)
        raise ValueError("Identical WAV bytes have conflicting top-level labels. No files changed. "
                         "See outputs/metadata/duplicate_audio_files.csv.\n"+details)
    parent=list(range(len(frame)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def join(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    def join_keys(keys):
        first={}
        for i,key in enumerate(keys):
            if key in first:join(first[key],i)
            else:first[key]=i
    join_keys(frame.audio_sha256)
    if group_regex:
        pattern=re.compile(group_regex);sources=[]
        for row in frame.itertuples():
            match=pattern.search(row.filename)
            key=(match.group(1) if match.groups() else match.group(0)) if match else None
            if not key:raise ValueError(f"Source regex does not match a nonempty ID: {row.filename}")
            sources.append(key)
        join_keys(sources)
    frame["group"]=["component_"+str(find(i)) for i in range(len(frame))]
    grouped=bool(duplicate.any() or group_regex)
    splitter=(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED) if grouped
              else StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED))
    iterator=splitter.split(frame,frame.category,groups=frame.group) if grouped else splitter.split(frame,frame.category)
    folds=np.zeros(len(frame),dtype=int)
    for fold,(_,test) in enumerate(iterator,1):folds[test]=fold
    frame["fold"]=folds
    frame.attrs["split_method"]="StratifiedGroupKFold" if grouped else "StratifiedKFold"
    validate_split(frame)
    frame.loc[duplicate, ["clip_id","category","subclass","audio_sha256","group","fold"]].to_csv(OUT/"metadata/duplicate_audio_files.csv",index=False)
    print(f"Duplicate SHA-256 groups: {frame.loc[duplicate,'audio_sha256'].nunique()}; "
          f"files in those groups: {int(duplicate.sum())}. All copies retained within the same fold.",flush=True)
    return frame


def validate_split(frame):
    if set(frame.fold.unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("Exactly five nonempty folds are required")
    if "audio_sha256" in frame:
        if frame.groupby("audio_sha256").fold.nunique().gt(1).any():
            raise ValueError("Byte-identical WAV files cross folds")
        if frame.groupby("audio_sha256").category.nunique().gt(1).any():
            raise ValueError("Byte-identical WAV files have conflicting class labels")
    classes = set(frame.category)
    for fold in range(1, 6):
        train, test = frame[frame.fold.ne(fold)], frame[frame.fold.eq(fold)]
        if set(train.category) != classes or set(test.category) != classes:
            raise ValueError(f"Fold {fold} lacks classes; recording groups must not be class labels")
        if "group" in frame and set(train.group) & set(test.group):
            raise ValueError(f"Recording groups overlap in fold {fold}")


def load_manifest(path: Path = MANIFEST) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest missing: {path}. Run scripts/01_inspect_dataset.py first.")
    frame = pd.read_csv(path, keep_default_na=False)
    required = {"clip_id", "relative_path", "category", "subclass", "fold", "group", "audio_sha256", "duration_seconds"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing columns: {sorted(missing)}")
    if frame.clip_id.duplicated().any() or not set(frame.fold.unique()) == {1, 2, 3, 4, 5}:
        raise ValueError("Manifest IDs or folds are invalid")
    if not frame.audio_sha256.str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("Invalid audio SHA-256 in manifest")
    if not np.isfinite(frame.duration_seconds).all() or frame.duration_seconds.le(0).any():
        raise ValueError("Invalid WAV durations in the manifest")
    validate_split(frame)
    return frame


def audio_path(row: pd.Series | object, data_root: Path) -> Path:
    relative = getattr(row, "relative_path", None)
    if relative is None:
        relative = row["relative_path"]
    path = data_root / str(relative)
    if not path.is_file():
        raise FileNotFoundError(f"Missing audio file: {path}")
    return path


def choose_example(manifest: pd.DataFrame, category: str | None) -> pd.Series:
    if category:
        match = manifest[manifest.category.str.casefold().eq(category.casefold())]
        if match.empty:
            available = ", ".join(sorted(manifest.category.unique()))
            raise ValueError(f"Category '{category}' was not found. Available: {available}")
        return match.sort_values("clip_id").iloc[0]
    preferred = manifest[manifest.category.str.casefold().eq("dog barkings and howlings")]
    return (preferred if not preferred.empty else manifest).sort_values("clip_id").iloc[0]


def load_audio(path: Path) -> tuple[np.ndarray, int]:
    signal, sr = librosa.load(path, sr=TARGET_SR, mono=True, res_type="soxr_hq")
    if signal.size == 0 or not np.isfinite(signal).all():
        raise ValueError(f"Invalid audio: {path}")
    return signal, sr


def descriptor_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    values = np.asarray(values)
    if values.ndim == 1:
        values = values[np.newaxis, :]
    return {
        **{f"{prefix}_{i + 1:02d}_mean": float(row.mean()) for i, row in enumerate(values)},
        **{f"{prefix}_{i + 1:02d}_std": float(row.std()) for i, row in enumerate(values)},
    }


def extract_feature_record(row: pd.Series, data_root: Path) -> dict:
    path = audio_path(row, data_root)
    if sha256(path) != row.audio_sha256:
        raise ValueError(f"Audio bytes differ from the manifest: {row.clip_id}. Rerun stage 01 for this dataset.")
    y, sr = load_audio(path)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    spectral = np.vstack((
        librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP),
        librosa.feature.spectral_bandwidth(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP),
        librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, roll_percent=0.85),
        librosa.feature.spectral_flatness(y=y, n_fft=N_FFT, hop_length=HOP),
    ))
    temporal = np.vstack((
        librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP),
        librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP),
    ))
    record = {
        "clip_id": row.clip_id, "relative_path": row.relative_path, "category": row.category,
        "subclass": row.subclass, "fold": int(row.fold), "duration_seconds": float(len(y) / sr),
        "audio_sha256": row.audio_sha256,
    }
    record.update(descriptor_stats(mfcc, "mfcc"))
    record.update(descriptor_stats(chroma, "chroma"))
    record.update(descriptor_stats(spectral, "spec"))
    record.update(descriptor_stats(temporal, "time"))
    return record


def feature_columns(frame: pd.DataFrame, groups: Iterable[str] | None = None) -> list[str]:
    prefixes = tuple(groups or ("mfcc_", "chroma_", "spec_", "time_"))
    columns = [column for column in frame.columns if column.startswith(prefixes)]
    if not columns:
        raise ValueError("No audio feature columns found")
    return columns


def load_features(path: Path = FEATURES) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Feature table missing: {path}. Run scripts/05_build_features.py first.")
    frame = pd.read_csv(path, keep_default_na=False)
    cols = feature_columns(frame)
    if frame.clip_id.duplicated().any() or not np.isfinite(frame[cols].to_numpy(float)).all():
        raise ValueError("Feature table has duplicate IDs, NaN, or infinite values")
    if path == FEATURES:
        validate_feature_manifest(frame, load_manifest())
    return frame


def validate_feature_manifest(features: pd.DataFrame, manifest: pd.DataFrame) -> None:
    if set(feature_columns(features)) != expected_feature_columns():
        raise ValueError("Expected the exact 76-feature schema")
    if set(features.clip_id) != set(manifest.clip_id):
        raise ValueError("Feature IDs differ from the manifest. Rerun stage 05.")
    ref = manifest.set_index("clip_id")
    cached = features.set_index("clip_id").loc[ref.index]
    for column in ("category", "fold", "subclass", "relative_path", "audio_sha256"):
        if column in ref and (column != "audio_sha256" or column in cached):
            if column not in cached or not np.array_equal(cached[column], ref[column]):
                raise ValueError(f"Feature {column} differs from the manifest. Rerun stage 05.")
    if "duration_seconds" in ref and not np.allclose(
        cached.duration_seconds, ref.duration_seconds, rtol=0, atol=1 / TARGET_SR + 1e-6
    ):
        raise ValueError("Feature durations differ from the manifest. Rerun stage 05.")


def models() -> dict[str, object]:
    return {
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced")),
        "Random_Forest": RandomForestClassifier(
            n_estimators=400, random_state=SEED, n_jobs=-1, class_weight="balanced_subsample"
        ),
        "MLP": make_pipeline(StandardScaler(), MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=1e-3, early_stopping=True, max_iter=500, random_state=SEED
        )),
    }


def evaluate(frame: pd.DataFrame, columns: list[str], destination: Path, label: str = "combined") -> tuple[pd.DataFrame, pd.DataFrame]:
    ensure_dirs(destination, OUT / "figures")
    X = frame[columns].to_numpy(float)
    y = frame.category.astype(str).to_numpy()
    folds = frame.fold.to_numpy(int)
    classes = sorted(np.unique(y).tolist())
    scores: list[dict] = []
    all_predictions: list[dict] = []
    for model_name, estimator in models().items():
        oof = np.empty(len(frame), dtype=object)
        for fold in range(1, 6):
            train, test = folds != fold, folds == fold
            model = clone(estimator)
            model.fit(X[train], y[train])
            prediction = model.predict(X[test])
            oof[test] = prediction
            scores.append({"feature_set": label, "model": model_name, "fold": fold,
                           "train_samples": int(train.sum()), "test_samples": int(test.sum()),
                           "accuracy": accuracy_score(y[test], prediction),
                           "macro_f1": f1_score(y[test], prediction, average="macro", zero_division=0)})
        for row, true, predicted in zip(frame.itertuples(index=False), y, oof):
            all_predictions.append({"feature_set": label, "model": model_name, "fold": int(row.fold),
                                    "clip_id": row.clip_id, "true_class": true, "prediction": predicted})
        cm = confusion_matrix(y, oof, labels=classes)
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(destination / f"{clean_name(label)}_{model_name}_confusion_matrix.csv")
        report = pd.DataFrame(classification_report(y, oof, labels=classes, output_dict=True, zero_division=0)).T
        report.to_csv(destination / f"{clean_name(label)}_{model_name}_classification_report.csv")
        fig, ax = plt.subplots(figsize=(max(10, len(classes) * .62), max(8, len(classes) * .55)))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", xticks_rotation=65, colorbar=False, values_format="d")
        ax.set_title(f"DataSEC {label}: {model_name} - stratified 5-fold OOF confusion matrix")
        ax.tick_params(axis="both", labelsize=6)
        fig.tight_layout()
        fig.savefig(OUT / "figures" / f"{destination.name}_{clean_name(label)}_{model_name}_confusion_matrix.png", dpi=180)
        plt.close(fig)
    score_frame = pd.DataFrame(scores)
    prediction_frame = pd.DataFrame(all_predictions)
    return score_frame, prediction_frame
























def diagnostic_baselines(manifest: pd.DataFrame) -> pd.DataFrame:
    """Measure label imbalance and the predictive value of clip duration."""
    durations = np.log(manifest[["duration_seconds"]].to_numpy(float))
    labels = manifest.category.to_numpy()
    folds = manifest.fold.to_numpy(int)
    estimators = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Duration-only RBF SVM": models()["SVM_RBF"],
    }
    rows = []
    for name, estimator in estimators.items():
        for fold in sorted(set(folds)):
            train, test = folds != fold, folds == fold
            prediction = clone(estimator).fit(durations[train], labels[train]).predict(durations[test])
            rows.append({
                "model": name,
                "fold": fold,
                "accuracy": accuracy_score(labels[test], prediction),
                "macro_f1": f1_score(labels[test], prediction, average="macro", zero_division=0),
            })
    return pd.DataFrame(rows)














def verify_audio_features(frame: pd.DataFrame, columns: list[str], data_root: Path) -> None:
    manifest = load_manifest()
    expected = frame.set_index("clip_id")
    mismatches = []
    for number, row in enumerate(manifest.itertuples(index=False), 1):
        actual = extract_feature_record(row, data_root)
        ref = expected.loc[row.clip_id, columns].to_numpy(float)
        values = np.asarray([actual[key] for key in columns])
        for index in np.flatnonzero(~np.isclose(ref, values, rtol=2e-5, atol=1e-6)):
            mismatches.append({"clip_id": row.clip_id, "feature": columns[index],
                               "archived": ref[index], "recomputed": values[index]})
        if number % 100 == 0 or number == len(manifest):
            print(f"Checked audio descriptors for {number}/{len(manifest)} clips", flush=True)
    differences = pd.DataFrame(mismatches, columns=["clip_id", "feature", "archived", "recomputed"])
    differences.to_csv(OUT / "results/audio_feature_differences.csv", index=False)
    if mismatches:
        raise RuntimeError(f"{len(mismatches)} descriptor values differ. See audio_feature_differences.csv.")
    print(f"Verified WAV hashes and {len(manifest) * len(columns):,} recomputed feature values.")


















STAGES = {'inspect': ('01_inspect_dataset', 'inspect_dataset'), 'waveform': ('02_waveform', 'waveform'), 'spectrogram': ('03_spectrogram', 'spectrogram'), 'mfcc': ('04_mfcc', 'mfcc'), 'features': ('05_build_features', 'build_features'), 'cluster': ('06_pca_kmeans', 'pca_kmeans'), 'classify': ('07_classify', 'classify'), 'compare': ('08_compare_models', 'compare_models'), 'folds': ('09a_analyze_fold_results', 'fold_analysis'), 'errors': ('09b_analyze_errors', 'error_analysis'), 'paired': ('10_compare_models_paired', 'paired_comparison'), 'report_data': ('11_generate_final_report', 'generate_report_data'), 'audit': ('12_audit_experiment', 'audit'), 'submission': ('13_prepare_submission', 'prepare_submission'), 'reproducibility': ('14_prepare_reproducibility', 'reproducibility'), 'importance': ('15_explainability', 'explainability'), 'verify': ('16_verify_feature_reproduction', 'verify_reproduction'), 'feature_sets': ('17_compare_feature_sets', 'feature_set_comparison'), 'group_importance': ('18_explain_combined', 'group_importance'), 'ablation': ('19_feature_ablation', 'rms_ablation'), 'audio_cases': ('20_prepare_audio_cases', 'audio_cases'), 'report_analysis': ('21_report_analysis', 'report_analysis'), 'silence': ('22_analyze_silence', 'silence_analysis'), 'rms': ('23_rms_diagnostics', 'rms_diagnostics')}


def __getattr__(name):
    """Compatibility for existing callers; stage implementations stay in stage files."""
    from importlib import import_module
    for module_name, function_name in STAGES.values():
        if name == function_name:
            return getattr(import_module(module_name), function_name)
    raise AttributeError(name)


def run(stage: str) -> None:
    parser = argparse.ArgumentParser(description=f"DataSEC stage: {stage}")
    parser.add_argument("--data-dir", default=None, help="DataSEC directory or its parent; only needed for WAV-reading stages")
    if stage == "verify":
        parser.add_argument("--from-audio", action="store_true", help="Also verify every descriptor against the official WAV files")
    parser.add_argument("--category", default=None, help="Top-level class name for example plots")
    parser.add_argument("--limit", type=int, default=None, help="Use only the first N manifest rows (feature smoke test)")
    parser.add_argument("--repeats", type=int, default=3, help="Permutation repetitions for importance stages")
    parser.add_argument("--group-regex", default=None, help="Stage 01 only: regex on the filename whose (first group) match identifies the source recording; enables StratifiedGroupKFold")
    parser.add_argument("--n-cases", type=int, default=6, help="Number of illustrative audio cases")
    args = parser.parse_args()
    for flag in ("limit", "repeats", "n_cases"):
        value = getattr(args, flag)
        if value is not None and value < 1:
            parser.error(f"--{flag.replace('_', '-')} must be positive")
    from importlib import import_module
    module_name, function_name = STAGES[stage]
    getattr(import_module(module_name), function_name)(args)


if __name__ == "__main__":
    run(sys.argv[1])
