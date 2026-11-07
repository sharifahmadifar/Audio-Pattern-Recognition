"""Measure low-energy frame fraction and its association with archived RMS SD.

python scripts/22_analyze_silence.py --audio-dir data/ESC-50-master/audio
Uses all 400 ESC-10 clips and checks their SHA-256 hashes before analysis.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform

import librosa
import numpy as np
import pandas as pd
import scipy
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SR, FRAME, HOP = 22050, 2048, 512
THRESHOLDS_DB = (-40, -30, -50)  # -40 dB primary; -30/-50 dB sensitivity


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def correlations(frame, scope, threshold):
    x, y = frame.silent_fraction.to_numpy(), frame.time_rms_std.to_numpy()
    valid = np.ptp(x) > 0 and np.ptp(y) > 0
    pearson = pearsonr(x, y) if valid else (np.nan, np.nan)
    spearman = spearmanr(x, y) if valid else (np.nan, np.nan)
    return dict(scope=scope, threshold_db=threshold, n=len(frame),
                n_zero_fraction=int((x == 0).sum()),
                mean_silent_fraction=float(x.mean()),
                pearson_r=float(pearson[0]), pearson_p_nominal=float(pearson[1]),
                spearman_rho=float(spearman[0]), spearman_p_nominal=float(spearman[1]),
                status="ok" if valid else "undefined_constant_variable")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audio-dir", type=Path, default=ROOT / "data/ESC-50-master/audio")
    args = ap.parse_args()
    features_path = ROOT / "outputs/stage17/features.csv"
    hashes_path = ROOT / "outputs/stage17/audio_hashes.csv"
    features = pd.read_csv(features_path)
    hashes = pd.read_csv(hashes_path).set_index("filename").sha256.to_dict()
    assert len(features) == 400 and features.filename.is_unique
    assert features.groupby("category").size().eq(40).all()
    missing = [name for name in features.filename if not (args.audio_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} WAV files in {args.audio_dir}; first: {missing[0]}")
    records, checks = [], []
    for i, row in enumerate(features.itertuples(), 1):
        path = args.audio_dir / row.filename
        if sha(path) != hashes[row.filename]:
            raise ValueError(f"Audio SHA-256 differs from original experiment: {row.filename}")
        y, sr = librosa.load(path, sr=SR, mono=True)
        assert sr == SR and len(y) == 5 * SR and np.isfinite(y).all()
        rms = librosa.feature.rms(y=y, frame_length=FRAME, hop_length=HOP, center=True)[0]
        reproduced = float(rms.std())
        if not np.isclose(reproduced, row.time_rms_std, rtol=1e-5, atol=1e-7):
            raise ValueError(f"RMS SD reproduction differs: {row.filename}")
        # Retain the original frame grid, excluding all windows that touch
        # artificial boundary padding introduced by center=True.
        centers = np.arange(len(rms)) * HOP
        valid = (centers - FRAME // 2 >= 0) & (centers + FRAME // 2 <= len(y))
        inner = rms[valid]
        peak = float(inner.max())
        if peak <= 0:
            raise ValueError(f"All-silent clip cannot define a relative threshold: {row.filename}")
        checks.append(dict(filename=row.filename, sha256=hashes[row.filename],
                           archived_rms_sd=row.time_rms_std, reproduced_rms_sd=reproduced,
                           absolute_difference=abs(reproduced-row.time_rms_std),
                           n_total_frames=len(rms), n_interior_frames=len(inner)))
        for threshold in THRESHOLDS_DB:
            cutoff = peak * 10.0 ** (threshold / 20.0)
            fraction = float(np.mean(inner < cutoff))
            records.append(dict(filename=row.filename, category=row.category, fold=row.fold,
                                threshold_db=threshold, n_frames=len(inner),
                                peak_frame_rms=peak, threshold_rms=cutoff,
                                silent_fraction=fraction, silent_percent=100*fraction,
                                zero_rms_fraction=float(np.mean(inner == 0)),
                                time_rms_std=row.time_rms_std))
        if i % 50 == 0:
            print(f"Analyzed and verified {i}/400 clips", flush=True)

    data = pd.DataFrame(records)
    summary = []
    for threshold in THRESHOLDS_DB:
        part = data[data.threshold_db.eq(threshold)]
        summary.append(correlations(part, "ALL", threshold))
        for name, group in part.groupby("category", sort=True):
            summary.append(correlations(group, name, threshold))
    summary = pd.DataFrame(summary)
    out = ROOT / "outputs/silence_analysis"
    out.mkdir(parents=True, exist_ok=True)
    data.to_csv(out / "clip_silence_fractions.csv", index=False)
    summary.to_csv(out / "correlations.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "audio_rms_verification.csv", index=False)
    primary = data[data.threshold_db.eq(-40)]
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.1), sharex=True)
    for ax, (name, part) in zip(axes.flat, primary.groupby("category", sort=True)):
        ax.scatter(part.silent_percent, part.time_rms_std, s=13, alpha=.75, color="#245c7c")
        result = summary[(summary.threshold_db == -40) & (summary.scope == name)].iloc[0]
        label = f"rho = {result.spearman_rho:.2f}" if result.status == "ok" else "rho undefined"
        ax.set_title(name.replace("_", " ") + "\n" + label, fontsize=10)
        ax.grid(alpha=.2); ax.set_xlim(-3, 103)
    for ax in axes[-1]: ax.set_xlabel("Low-energy frames (%)", fontsize=9)
    for ax in axes[:, 0]: ax.set_ylabel("RMS SD", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "silence_rms_by_class.png", dpi=200); plt.close(fig)
    provenance = dict(
        parameters=dict(sr=SR, frame_length=FRAME, hop_length=HOP, primary_db=-40,
                        sensitivity_db=[-30, -50], center=True,
                        threshold_reference="maximum RMS among fully contained frames, per clip",
                        threshold_operator="strictly less than", boundary_frames="excluded from silence fractions",
                        rms_sd_target="archived time_rms_std including original centered frames"),
        n_clips=400, n_classes=10, audio_hash_matches=400,
        rms_sd_matches=400, max_rms_sd_absolute_difference=max(c["absolute_difference"] for c in checks),
        feature_sha256=sha(features_path), audio_manifest_sha256=sha(hashes_path),
        script_sha256=sha(__file__),
        environment=dict(python=platform.python_version(), librosa=librosa.__version__,
                         numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        interpretation="Low-energy frames are an operational silence proxy, not identified padding. Associations do not establish a causal effect on importance. P-values are nominal/unadjusted and not used for confirmatory claims; NaN denotes a constant variable."
    )
    (out / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(summary[summary.threshold_db.eq(-40)].to_string(index=False))
    print("Saved:", out)


if __name__ == "__main__":
    main()
