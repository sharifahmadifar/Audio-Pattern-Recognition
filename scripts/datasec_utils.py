#!/usr/bin/env python
"""Shared implementation for the DataSEC environmental-sound project.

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


def inspect_dataset(args: argparse.Namespace) -> None:
    root = resolve_data_root(args.data_dir)
    manifest = discover_manifest(root, args.group_regex)
    expected_subclasses=manifest.loc[manifest.subclass.ne(""),["category","subclass"]].drop_duplicates().shape[0]
    if (len(manifest),manifest.category.nunique(),expected_subclasses)!=(4292,22,28):
        raise ValueError(f"Expected complete DataSEC v4 (4292 clips, 22 classes, 28 subclasses); found {len(manifest)}, {manifest.category.nunique()}, {expected_subclasses}. Check extraction and version.")
    ensure_dirs(MANIFEST.parent)
    manifest.to_csv(MANIFEST, index=False)
    class_summary = manifest.groupby("category", as_index=False).agg(
        clips=("clip_id", "count"), subclasses=("subclass", lambda x: int(x[x.ne("")].nunique())),
        duration_seconds=("duration_seconds", "sum"), min_duration_seconds=("duration_seconds", "min"),
        max_duration_seconds=("duration_seconds", "max"),
    )
    class_summary.to_csv(MANIFEST.parent / "class_summary.csv", index=False)
    summary = {"dataset": "DataSEC", "data_root": str(root), "n_clips": int(len(manifest)),
               "n_classes": int(manifest.category.nunique()), "n_subclasses": count_subclasses(manifest),
               "total_hours": float(manifest.duration_seconds.sum() / 3600), "sample_rates": sorted(manifest.source_sample_rate.unique().tolist()),
               "split": {"method": manifest.attrs["split_method"], "group_basis": "byte-identical SHA-256 components" + (" plus verified source-regex IDs" if args.group_regex else ""), "n_unique_audio_hashes": int(manifest.audio_sha256.nunique()), "duplicate_groups": int(manifest.loc[manifest.audio_sha256.duplicated(keep=False), "audio_sha256"].nunique()), "extra_duplicate_files": int(manifest.audio_sha256.duplicated().sum()), "group_regex": args.group_regex, "n_groups": int(manifest.group.nunique()), "n_splits": 5, "shuffle": True, "random_state": SEED}}
    (MANIFEST.parent / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)); print("\nClass counts:\n", manifest.category.value_counts().sort_index().to_string())
    print(f"\nSaved manifest: {MANIFEST}")


def waveform(args: argparse.Namespace) -> None:
    manifest = load_manifest(); root = resolve_data_root(args.data_dir); row = choose_example(manifest, args.category)
    y, sr = load_audio(audio_path(row, root)); out = OUT / "figures"; ensure_dirs(out)
    fig, ax = plt.subplots(figsize=(12, 4)); ax.plot(np.arange(len(y)) / sr, y, lw=.45, color="#245c7c")
    ax.set(title=f"DataSEC waveform: {row.category}", xlabel="Time (s)", ylabel="Amplitude"); ax.grid(alpha=.25); fig.tight_layout()
    target = out / f"{clean_name(row.category)}_waveform.png"; fig.savefig(target, dpi=180); plt.close(fig)
    print(f"{row.clip_id}\ncategory={row.category}\nduration={len(y)/sr:.2f}s\nSaved {target}")


def spectrogram(args: argparse.Namespace) -> None:
    manifest = load_manifest(); root = resolve_data_root(args.data_dir); row = choose_example(manifest, args.category)
    y, sr = load_audio(audio_path(row, root)); out = OUT / "figures"; ensure_dirs(out)
    stft_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)), ref=np.max)
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP, n_mels=128), ref=np.max)
    for matrix, suffix, axis, title in [(stft_db, "spectrogram", "log", "STFT spectrogram"), (mel_db, "logmel", "mel", "Log-Mel spectrogram")]:
        fig, ax = plt.subplots(figsize=(12, 5)); image = librosa.display.specshow(matrix, sr=sr, hop_length=HOP, x_axis="time", y_axis=axis, cmap="magma", ax=ax)
        fig.colorbar(image, ax=ax, format="%+2.0f dB"); ax.set_title(f"DataSEC {row.category}: {title}"); fig.tight_layout()
        fig.savefig(out / f"{clean_name(row.category)}_{suffix}.png", dpi=180); plt.close(fig)
    print(f"Saved STFT and Log-Mel plots for {row.clip_id}")


def mfcc(args: argparse.Namespace) -> None:
    manifest = load_manifest(); root = resolve_data_root(args.data_dir); row = choose_example(manifest, args.category)
    y, sr = load_audio(audio_path(row, root)); mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    out = OUT / "features"; figures = OUT / "figures"; ensure_dirs(out, figures)
    np.save(out / f"{clean_name(row.category)}_mfcc.npy", mfccs)
    fig, ax = plt.subplots(figsize=(12, 5)); image = librosa.display.specshow(mfccs, sr=sr, hop_length=HOP, x_axis="time", cmap="magma", ax=ax)
    fig.colorbar(image, ax=ax); ax.set(title=f"DataSEC MFCC: {row.category}", ylabel="MFCC coefficient"); fig.tight_layout()
    fig.savefig(figures / f"{clean_name(row.category)}_mfcc.png", dpi=180); plt.close(fig)
    print(f"MFCC shape: {mfccs.shape}; saved example for {row.clip_id}")


def build_features(args: argparse.Namespace) -> None:
    manifest = load_manifest(); root = resolve_data_root(args.data_dir)
    if args.limit:
        manifest = manifest.iloc[:args.limit].copy(); print(f"Smoke run limited to {len(manifest)} clips")
    records, failures = [], []
    for i, (_, row) in enumerate(manifest.iterrows(), start=1):
        try:
            records.append(extract_feature_record(row, root))
        except Exception as exc:  # collect all bad files before stopping
            failures.append({"clip_id": row.clip_id, "error": repr(exc)})
        if i % 25 == 0 or i == len(manifest): print(f"Processed {i}/{len(manifest)} clips", flush=True)
    ensure_dirs(FEATURES.parent)
    if failures:
        pd.DataFrame(failures).to_csv(FEATURES.parent / "feature_extraction_failures.csv", index=False)
        raise RuntimeError(f"Feature extraction failed for {len(failures)} clips; see feature_extraction_failures.csv")
    result = pd.DataFrame(records)
    if not args.limit:
        validate_feature_manifest(result, load_manifest())
    destination = FEATURES if not args.limit else FEATURES.with_name("datasec_features_smoke.csv")
    temporary = destination.with_suffix(".csv.tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(destination)
    print(f"Saved {len(result)} clips, {len(feature_columns(result))} features to {destination}")


def pca_kmeans(args: argparse.Namespace) -> None:
    frame = load_features(); columns = feature_columns(frame); X = StandardScaler().fit_transform(frame[columns])
    stability=[]
    for space, cols in [("MFCC", feature_columns(frame,("mfcc_",))), ("Combined", columns)]:
        scaled=StandardScaler().fit_transform(frame[cols])
        for seed in range(20):
            assigned=KMeans(n_clusters=frame.category.nunique(),n_init=10,random_state=seed).fit_predict(scaled)
            stability.append({"space":space,"seed":seed,"ARI":adjusted_rand_score(frame.category,assigned),"NMI":normalized_mutual_info_score(frame.category,assigned)})
    ensure_dirs(OUT/"results")
    stability=pd.DataFrame(stability); stability.to_csv(OUT/"results/clustering_seeds.csv",index=False)
    stability.groupby("space")[["ARI","NMI"]].agg(["mean","std"]).to_csv(OUT/"results/clustering_stability.csv")
    n_classes = frame.category.nunique(); pca = PCA(n_components=2, random_state=SEED); coords = pca.fit_transform(X)
    clusters = KMeans(n_clusters=n_classes, n_init=20, random_state=SEED).fit_predict(X)
    pd.crosstab(pd.Series(clusters,name="cluster"),frame.category).to_csv(OUT/"results/cluster_class_contingency.csv")
    sample = min(2_000, len(frame)); rng = np.random.default_rng(SEED); indices = rng.choice(len(frame), size=sample, replace=False)
    metrics = {"n_clips": len(frame), "n_features": len(columns), "n_classes": int(n_classes),
               "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
               "silhouette_sample": float(silhouette_score(X[indices], clusters[indices])),
               "adjusted_rand_index": float(adjusted_rand_score(frame.category, clusters)),
               "normalized_mutual_information": float(normalized_mutual_info_score(frame.category, clusters))}
    results = OUT / "results"; figures = OUT / "figures"; ensure_dirs(results, figures)
    pd.DataFrame({"clip_id": frame.clip_id, "category": frame.category, "fold": frame.fold, "pc1": coords[:, 0], "pc2": coords[:, 1], "cluster": clusters}).to_csv(results / "datasec_pca_kmeans.csv", index=False)
    (results / "datasec_clustering_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for hue, title, file in [(frame.category, "DataSEC true classes", "datasec_pca_true_classes.png"), (clusters, "DataSEC K-Means clusters", "datasec_pca_kmeans_clusters.png")]:
        fig, ax = plt.subplots(figsize=(12, 8)); unique = sorted(pd.unique(hue)); cmap = plt.get_cmap("tab20", len(unique))
        for index, value in enumerate(unique):
            mask = np.asarray(hue == value); ax.scatter(coords[mask, 0], coords[mask, 1], s=9, alpha=.68, color=cmap(index), label=str(value))
        ax.set(title=title, xlabel="PC 1", ylabel="PC 2"); ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=6, ncol=2); ax.grid(alpha=.2); fig.tight_layout()
        fig.savefig(figures / file, dpi=180); plt.close(fig)
    print(json.dumps(metrics, indent=2))


def classify(args: argparse.Namespace) -> None:
    frame = load_features(); scores, predictions = evaluate(frame, feature_columns(frame), OUT / "results")
    scores.to_csv(OUT / "results" / "classification_fold_scores.csv", index=False); predictions.to_csv(OUT / "results" / "classification_predictions.csv", index=False)
    summary = scores.groupby(["feature_set", "model"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        folds=("fold", "count"), test_samples=("test_samples", "sum"))
    summary.to_csv(OUT / "results" / "classification_summary.csv", index=False)
    files = {path.relative_to(ROOT).as_posix(): sha256(path) for path in (MANIFEST, FEATURES)}
    (OUT / "results/classification_inputs.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


def compare_models(args: argparse.Namespace) -> None:
    results = OUT / "results"; summary = pd.read_csv(results / "classification_summary.csv")
    fig, ax = plt.subplots(figsize=(8, 5)); x = np.arange(len(summary)); width = .36
    ax.bar(x-width/2, summary.accuracy_mean, width, yerr=summary.accuracy_std, capsize=3, label="Accuracy")
    ax.bar(x+width/2, summary.macro_f1_mean, width, yerr=summary.macro_f1_std, capsize=3, label="Macro-F1")
    ax.set(xticks=x, xticklabels=summary.model, ylim=(0, 1.05), ylabel="Score", title="DataSEC stratified 5-fold model comparison"); ax.legend(); ax.grid(axis="y", alpha=.2); fig.tight_layout()
    ensure_dirs(OUT / "figures"); fig.savefig(OUT / "figures" / "model_comparison.png", dpi=180); plt.close(fig)


def fold_analysis(args: argparse.Namespace) -> None:
    scores = pd.read_csv(OUT / "results" / "classification_fold_scores.csv")
    figures = OUT / "figures"; ensure_dirs(figures)
    for metric in ("accuracy", "macro_f1"):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, group in scores.groupby("model", sort=True): ax.plot(group.fold, group[metric], marker="o", label=name)
        ax.set(title=f"DataSEC {metric.replace('_', ' ')} by held-out fold", xlabel="Fold", ylabel=metric.replace("_", " "), xticks=range(1, 6), ylim=(0, 1.05)); ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
        fig.savefig(figures / f"fold_{metric}.png", dpi=180); plt.close(fig)
    scores.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std", "min", "max"]).to_csv(OUT / "results" / "fold_score_descriptives.csv")


def error_analysis(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(OUT / "results" / "classification_predictions.csv")
    output = OUT / "results"; ensure_dirs(output)
    summary = []
    for model, group in predictions.groupby("model", sort=True):
        errors = group[group.true_class != group.prediction].groupby(["true_class", "prediction"]).size().reset_index(name="count").sort_values("count", ascending=False)
        errors.to_csv(output / f"{model}_confused_pairs.csv", index=False)
        summary.append({"model": model, "errors": int(len(group) - (group.true_class == group.prediction).sum()), "total": int(len(group))})
    pd.DataFrame(summary).to_csv(output / "error_summary.csv", index=False)


def paired_comparison(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(OUT / "results" / "classification_predictions.csv")
    left = predictions[predictions.model.eq("SVM_RBF")].set_index("clip_id")
    right = predictions[predictions.model.eq("Random_Forest")].set_index("clip_id")
    joined = left.join(right, lsuffix="_svm", rsuffix="_forest", how="inner", validate="one_to_one")
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError("SVM and Random Forest prediction IDs differ")
    if not joined.true_class_svm.eq(joined.true_class_forest).all() or not joined.fold_svm.eq(joined.fold_forest).all():
        raise ValueError("True labels or folds differ between paired model predictions")
    svm_correct = joined.true_class_svm == joined.prediction_svm; forest_correct = joined.true_class_svm == joined.prediction_forest
    b, c = int((svm_correct & ~forest_correct).sum()), int((~svm_correct & forest_correct).sum())
    pvalue = float(binomtest(min(b, c), n=b+c, p=.5, alternative="two-sided").pvalue) if b+c else 1.0
    result = {"n_clips": int(len(joined)), "both_correct": int((svm_correct & forest_correct).sum()), "both_wrong": int((~svm_correct & ~forest_correct).sum()), "svm_only_correct": b, "forest_only_correct": c, "exact_mcnemar_pvalue": pvalue, "interpretation": "descriptive paired OOF comparison; overlapping CV training sets make the p-value nominal"}
    (OUT / "results" / "paired_model_comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    pd.DataFrame({"clip_id": joined.index, "true_class": joined.true_class_svm, "svm_prediction": joined.prediction_svm, "forest_prediction": joined.prediction_forest, "svm_correct": svm_correct, "forest_correct": forest_correct}).to_csv(OUT / "results" / "paired_model_predictions.csv", index=False)
    print(json.dumps(result, indent=2))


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


def generate_report_data(args: argparse.Namespace) -> None:
    manifest, features = load_manifest(), load_features(); results = OUT / "results"; summary = pd.read_csv(results / "classification_summary.csv")
    payload = {"dataset": "DataSEC", "n_clips": int(len(manifest)), "n_classes": int(manifest.category.nunique()), "n_subclasses": count_subclasses(manifest), "feature_count": len(feature_columns(features)), "split": json.loads((OUT / "metadata/dataset_summary.json").read_text())["split"], "models": summary.to_dict(orient="records")}
    ensure_dirs(OUT / "report_analysis"); (OUT / "report_analysis" / "report_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    diagnostic_baselines(manifest).to_csv(OUT / "report_analysis/baseline_fold_scores.csv", index=False)
    print("Report data and diagnostic baselines prepared. Run report/build_report.py to create the PDF.")


def audit(args: argparse.Namespace) -> None:
    manifest, features = load_manifest(), load_features()
    validate_split(manifest)
    predictions = pd.read_csv(OUT / "results/classification_predictions.csv")
    scores = pd.read_csv(OUT / "results/classification_fold_scores.csv")
    summary = pd.read_csv(OUT / "results/classification_summary.csv")
    errors = []
    expected_models = set(models())
    ids = set(manifest.clip_id)
    def check(ok, message):
        if not ok: errors.append(message)
    try:
        validate_feature_manifest(features, manifest)
    except ValueError as exc:
        errors.append(str(exc))
    input_receipt = OUT / "results/classification_inputs.json"
    if input_receipt.is_file():
        expected_inputs = json.loads(input_receipt.read_text(encoding="utf-8"))
        for path in (MANIFEST, FEATURES):
            check(expected_inputs.get(path.relative_to(ROOT).as_posix()) == sha256(path),
                  f"Classification inputs changed ({path.name}). Rerun stage 07.")
    check(set(predictions.model) == expected_models, "missing or unexpected prediction models")
    check(set(scores.model) == expected_models and set(summary.model) == expected_models, "missing score models")
    check(not predictions.duplicated(["model", "clip_id"]).any(), "duplicate predictions")
    check(not scores.duplicated(["model", "fold"]).any(), "duplicate fold scores")
    check(not summary.model.duplicated().any(), "duplicate summary models")
    check(len(scores) == 15 and len(summary) == 3, "wrong metric row counts")
    ref = manifest.set_index("clip_id")
    for name in sorted(expected_models):
        part = predictions[predictions.model.eq(name)]
        check(set(part.clip_id) == ids and len(part) == len(ids), f"{name}: incomplete or unknown prediction IDs")
        if set(part.clip_id) != ids or part.clip_id.duplicated().any(): continue
        aligned = part.set_index("clip_id").loc[ref.index]
        check(np.array_equal(aligned.true_class, ref.category), f"{name}: labels differ")
        check(np.array_equal(aligned.fold, ref.fold), f"{name}: folds differ")
        check(set(aligned.prediction) <= set(ref.category), f"{name}: unknown predicted classes")
        recomputed = []
        for fold in range(1, 6):
            q = aligned[ref.fold.eq(fold)]
            acc = accuracy_score(q.true_class, q.prediction)
            f1 = f1_score(q.true_class, q.prediction, labels=sorted(set(ref.category)), average="macro", zero_division=0)
            recomputed.append((acc, f1))
            stored = scores[scores.model.eq(name) & scores.fold.eq(fold)]
            check(len(stored) == 1, f"{name}: missing fold {fold}")
            if len(stored) == 1:
                row = stored.iloc[0]
                check(np.allclose([acc,f1],[row.accuracy,row.macro_f1],atol=1e-12,rtol=0), f"{name}: incorrect fold metrics")
                check(row.test_samples == len(q) and row.train_samples == len(ref)-len(q), f"{name}: incorrect sample counts")
        stored = summary[summary.model.eq(name)]
        if len(stored) == 1:
            values = np.array(recomputed); row = stored.iloc[0]
            check(np.allclose([*values.mean(axis=0),*values.std(axis=0,ddof=1)], [row.accuracy_mean,row.macro_f1_mean,row.accuracy_std,row.macro_f1_std],atol=1e-12,rtol=0), f"{name}: incorrect summary metrics")
        cm_path = OUT / "results" / f"combined_{name}_confusion_matrix.csv"
        if cm_path.exists():
            cm = pd.read_csv(cm_path,index_col=0); labels=sorted(set(ref.category))
            check(list(cm.index)==labels and list(cm.columns)==labels and np.array_equal(cm.to_numpy(),confusion_matrix(aligned.true_class,aligned.prediction,labels=labels)), f"{name}: incorrect confusion matrix")
        else: errors.append(f"{name}: missing confusion matrix")
    result={"status":"failed" if errors else "passed","errors":errors,"n_clips":len(ids),"models":sorted(expected_models),"files_sha256":{x.relative_to(ROOT).as_posix():sha256(x) for x in [MANIFEST, FEATURES, OUT/"results/classification_predictions.csv",OUT/"results/classification_fold_scores.csv",OUT/"results/classification_summary.csv"]}}
    ensure_dirs(OUT/"results"); (OUT/"results/audit.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    if errors: raise ValueError("Audit failed: " + "; ".join(errors))
    print("Audit passed: all models, IDs, folds and metrics checked")


def prepare_submission(args: argparse.Namespace) -> None:
    audit(args)
    target = ROOT.parent / "DataSEC_Sharif_Ahmadifar_Revised_Submission.zip"
    excluded = {"data", "__pycache__", ".venv"}
    allowed_dirs = {"scripts", "report", "tests", "outputs"}
    allowed_files = {"README.md", "START_HERE_FA.md", "requirements.txt", "run_primary_pipeline.bat"}
    allowed_suffixes = {".bat", ".csv", ".json", ".md", ".npy", ".pdf", ".png", ".py", ".tex", ".txt", ".wav"}
    files = []
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if not path.is_file() or excluded.intersection(rel.parts) or path.suffix not in allowed_suffixes:
            continue
        if (len(rel.parts) == 1 and path.name in allowed_files) or (len(rel.parts) > 1 and rel.parts[0] in allowed_dirs):
            files.append(path)
    inventory = ROOT / "FILE_MANIFEST.csv"
    pd.DataFrame({
        "relative_path": [path.relative_to(ROOT).as_posix() for path in files],
        "bytes": [path.stat().st_size for path in files],
        "sha256": [sha256(path) for path in files],
    }).to_csv(inventory, index=False)
    temporary = target.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in [*files, inventory]:
                archive.write(path, Path(ROOT.name) / path.relative_to(ROOT))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Created {target}")


def reproducibility(args: argparse.Namespace) -> None:
    payload = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, "librosa": librosa.__version__, "soundfile": sf.__version__, "soxr": version("soxr"), "matplotlib": matplotlib.__version__, "random_seed": SEED, "feature_parameters": {"target_sample_rate": TARGET_SR, "n_fft": N_FFT, "hop_length": HOP, "n_mels": N_MELS, "n_mfcc": N_MFCC, "resampler": "soxr_hq"}, "dataset": "DataSEC v4 (Zenodo record 23097290)"}
    ensure_dirs(OUT / "results"); (OUT / "results" / "environment_lock.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def explainability(args: argparse.Namespace) -> None:
    frame = load_features(); columns = feature_columns(frame); X, y, folds = frame[columns].to_numpy(float), frame.category.to_numpy(), frame.fold.to_numpy(int)
    rows = []
    for name, estimator in models().items():
        for fold in range(1, 6):
            train, test = folds != fold, folds == fold; model = clone(estimator).fit(X[train], y[train])
            importance = permutation_importance(model, X[test], y[test], scoring="f1_macro", n_repeats=args.repeats, random_state=SEED + fold, n_jobs=-1)
            rows.extend({"model": name, "fold": fold, "feature": column, "importance_mean": float(mean), "importance_std": float(std), "repeats": args.repeats} for column, mean, std in zip(columns, importance.importances_mean, importance.importances_std))
            print(f"Completed {name}, fold {fold}", flush=True)
    output = OUT / "stage15"; ensure_dirs(output); values = pd.DataFrame(rows); values.to_csv(output / "permutation_importance_by_fold.csv", index=False)
    summary = values.groupby(["model", "feature"], as_index=False).agg(importance_mean=("importance_mean", "mean"), importance_fold_std=("importance_mean", "std"), repeats=("repeats", "first")).sort_values(["model", "importance_mean"], ascending=[True, False]); summary.to_csv(output / "permutation_importance_summary.csv", index=False)


def verify_reproduction(args: argparse.Namespace) -> None:
    frame = load_features(); columns = feature_columns(frame); stored = pd.read_csv(OUT / "results" / "classification_predictions.csv"); X, y, folds = frame[columns].to_numpy(float), frame.category.to_numpy(), frame.fold.to_numpy(int); checks = []
    for name, estimator in models().items():
        reference = stored[stored.model.eq(name)].set_index("clip_id").loc[frame.clip_id]
        reproduced = np.empty(len(frame), dtype=object)
        for fold in range(1, 6):
            train, test = folds != fold, folds == fold; reproduced[test] = clone(estimator).fit(X[train], y[train]).predict(X[test])
        checks.append({"model": name, "n_predictions": len(frame), "mismatches": int((reproduced != reference.prediction.to_numpy()).sum())})
    output = OUT / "results" / "prediction_reproduction.csv"; pd.DataFrame(checks).to_csv(output, index=False); print(pd.DataFrame(checks).to_string(index=False))
    if any(c["mismatches"] for c in checks):
        raise RuntimeError("Prediction reproduction mismatch; check the experiment environment and input hashes")
    if args.from_audio:
        verify_audio_features(frame, columns, resolve_data_root(args.data_dir))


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


def feature_set_comparison(args: argparse.Namespace) -> None:
    frame = load_features(); sets = {"MFCC": feature_columns(frame, ("mfcc_",)), "Chroma": feature_columns(frame, ("chroma_",)), "Temporal_Spectral": feature_columns(frame, ("time_", "spec_")), "Combined": feature_columns(frame)}
    score_parts, prediction_parts = [], []
    for label, columns in sets.items():
        scores, predictions = evaluate(frame, columns, OUT / "stage17", label); score_parts.append(scores); prediction_parts.append(predictions); print(f"Completed {label}")
    scores, predictions = pd.concat(score_parts), pd.concat(prediction_parts)
    summary = scores.groupby(["feature_set", "model"], as_index=False).agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"))
    summary.insert(2, "n_features", [len(sets[row.feature_set]) for row in summary.itertuples(index=False)])
    scores.to_csv(OUT / "stage17" / "fold_scores.csv", index=False); predictions.to_csv(OUT / "stage17" / "predictions.csv", index=False); summary.to_csv(OUT / "stage17" / "summary.csv", index=False)


def group_importance(args: argparse.Namespace) -> None:
    frame = load_features(); groups = {"MFCC": feature_columns(frame, ("mfcc_",)), "Chroma": feature_columns(frame, ("chroma_",)), "Spectral": feature_columns(frame, ("spec_",)), "Temporal": feature_columns(frame, ("time_",))}; columns = feature_columns(frame); position = {col: i for i, col in enumerate(columns)}; X, y, folds = frame[columns].to_numpy(float), frame.category.to_numpy(), frame.fold.to_numpy(int); rng = np.random.default_rng(SEED); rows = []
    for name, estimator in models().items():
        for fold in range(1, 6):
            train, test = folds != fold, folds == fold; model = clone(estimator).fit(X[train], y[train]); baseline = f1_score(y[test], model.predict(X[test]), average="macro", zero_division=0)
            for group, cols in groups.items():
                values = []
                for _ in range(args.repeats):
                    shuffled = X[test].copy(); shuffled[:, [position[c] for c in cols]] = shuffled[rng.permutation(len(shuffled))][:, [position[c] for c in cols]]
                    values.append(baseline - f1_score(y[test], model.predict(shuffled), average="macro", zero_division=0))
                rows.append({"model": name, "fold": fold, "group": group, "n_features": len(cols), "importance_mean": float(np.mean(values)), "importance_std": float(np.std(values)), "repeats": args.repeats})
    output = OUT / "stage18"; ensure_dirs(output); values = pd.DataFrame(rows); values.to_csv(output / "group_permutation_importance_by_fold.csv", index=False); values.groupby(["model", "group", "n_features"], as_index=False).agg(importance_mean=("importance_mean", "mean"), importance_fold_std=("importance_mean", "std")).to_csv(output / "group_permutation_importance_summary.csv", index=False)


def rms_ablation(args: argparse.Namespace) -> None:
    frame = load_features(); full = feature_columns(frame); without_rms = [c for c in full if not c.startswith("time_02_")]
    score_parts, prediction_parts = [], []
    for label, columns in {"Combined": full, "Combined_without_RMS": without_rms}.items():
        scores, predictions = evaluate(frame, columns, OUT / "stage19", label); score_parts.append(scores); prediction_parts.append(predictions)
    scores, predictions = pd.concat(score_parts), pd.concat(prediction_parts); summary = scores.groupby(["feature_set", "model"], as_index=False).agg(accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"), macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std")); summary.insert(2, "n_features", [len(full) if row.feature_set == "Combined" else len(without_rms) for row in summary.itertuples(index=False)])
    output = OUT / "stage19"; scores.to_csv(output / "fold_scores.csv", index=False); predictions.to_csv(output / "predictions.csv", index=False); summary.to_csv(output / "summary.csv", index=False)


def audio_cases(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(OUT / "results" / "classification_predictions.csv"); manifest = load_manifest(); root = resolve_data_root(args.data_dir)
    svm = predictions[predictions.model.eq("SVM_RBF")]; errors = svm[svm.true_class != svm.prediction].sort_values(["true_class", "clip_id"]).drop_duplicates("true_class").head(args.n_cases)
    if errors.empty: errors = svm.sort_values("clip_id").head(args.n_cases)
    selection = errors.merge(manifest, on="clip_id", validate="one_to_one"); output = OUT / "stage20"; audio_out = output / "audio"; fig_out = output / "figures"; ensure_dirs(audio_out, fig_out)
    for row in selection.itertuples(index=False):
        source = audio_path(row, root); shutil.copy2(source, audio_out / (hashlib.sha256(row.clip_id.encode()).hexdigest()[:10]+"_"+Path(row.relative_path).name)); y, sr = load_audio(source)
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True); axes[0].plot(np.arange(len(y))/sr, y, lw=.4); axes[0].set_ylabel("Amplitude"); librosa.display.specshow(librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)), ref=np.max), sr=sr, hop_length=HOP, x_axis="time", y_axis="log", cmap="magma", ax=axes[1]); axes[1].set_ylabel("Hz"); axes[1].set_xlabel("Time (s)"); fig.suptitle(f"True: {row.true_class} | SVM prediction: {row.prediction}"); fig.tight_layout(); fig.savefig(fig_out / f"{hashlib.sha256(row.clip_id.encode()).hexdigest()[:10]}_{clean_name(row.filename)}.png", dpi=180); plt.close(fig)
    selection.to_csv(output / "audio_case_notes.csv", index=False)


def report_analysis(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(OUT / "results" / "classification_predictions.csv"); summary = pd.read_csv(OUT / "results" / "classification_summary.csv")
    best = summary.sort_values("macro_f1_mean", ascending=False).iloc[0]; group = predictions[predictions.model.eq(best.model)]
    metrics = pd.DataFrame(classification_report(group.true_class, group.prediction, output_dict=True, zero_division=0)).T.reset_index(names="class")
    output = OUT / "report_analysis"; ensure_dirs(output); metrics.to_csv(output / "per_class_metrics.csv", index=False)
    analysis = {"best_model_by_mean_fold_macro_f1": best.to_dict(), "n_oof_predictions": int(len(group)), "note": "The selected model is a descriptive reporting choice; do not interpret post-selection metrics as an independent test."}
    (output / "analysis_summary.json").write_text(json.dumps(analysis, indent=2), encoding="utf-8")


def silence_analysis(args: argparse.Namespace) -> None:
    frame = load_features(); root = resolve_data_root(args.data_dir); rows = []
    for i, row in enumerate(frame.itertuples(index=False), start=1):
        y, sr = load_audio(audio_path(row, root)); rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP, center=False)[0]; peak = float(rms.max())
        for threshold in (-30, -40, -50):
            cutoff = peak * 10 ** (threshold / 20); rows.append({"clip_id": row.clip_id, "category": row.category, "fold": row.fold, "threshold_db": threshold, "silent_fraction": float(np.mean(rms < cutoff)), "time_rms_std": getattr(row, "time_02_std")})
        if i % 50 == 0 or i == len(frame): print(f"Analysed {i}/{len(frame)} clips", flush=True)
    data = pd.DataFrame(rows); output = OUT / "silence_analysis"; ensure_dirs(output); data.to_csv(output / "clip_silence_fractions.csv", index=False); stats = []
    for threshold, part in data.groupby("threshold_db"):
        for scope, group in [("ALL", part), *part.groupby("category")]:
            valid = group.silent_fraction.nunique() > 1 and group.time_rms_std.nunique() > 1
            stats.append({"scope": scope, "threshold_db": threshold, "n": len(group), "mean_silent_fraction": group.silent_fraction.mean(), "pearson_r": pearsonr(group.silent_fraction, group.time_rms_std).statistic if valid else np.nan, "spearman_rho": spearmanr(group.silent_fraction, group.time_rms_std).statistic if valid else np.nan, "status": "ok" if valid else "undefined_constant_variable"})
    pd.DataFrame(stats).to_csv(output / "correlations.csv", index=False)


def rms_diagnostics(args: argparse.Namespace) -> None:
    frame = load_features(); full = feature_columns(frame); no_rms = [c for c in full if not c.startswith("time_02_")]; scores = []
    for label, columns in {"Combined": full, "Combined_without_RMS": no_rms}.items():
        fold_scores, _ = evaluate(frame, columns, OUT / "rms_diagnostics", label); scores.append(fold_scores)
    values = pd.concat(scores); output = OUT / "rms_diagnostics"; ensure_dirs(output); values.to_csv(output / "fold_scores.csv", index=False); values.groupby(["feature_set", "model"], as_index=False).agg(accuracy_mean=("accuracy", "mean"), macro_f1_mean=("macro_f1", "mean")).to_csv(output / "summary.csv", index=False)


STAGES = {
    "inspect": inspect_dataset, "waveform": waveform, "spectrogram": spectrogram, "mfcc": mfcc, "features": build_features,
    "cluster": pca_kmeans, "classify": classify, "compare": compare_models, "folds": fold_analysis, "errors": error_analysis,
    "paired": paired_comparison, "report_data": generate_report_data, "audit": audit, "submission": prepare_submission,
    "reproducibility": reproducibility, "importance": explainability, "verify": verify_reproduction, "feature_sets": feature_set_comparison,
    "group_importance": group_importance, "ablation": rms_ablation, "audio_cases": audio_cases, "report_analysis": report_analysis,
    "silence": silence_analysis, "rms": rms_diagnostics,
}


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
    STAGES[stage](args)


if __name__ == "__main__":
    run(sys.argv[1])
