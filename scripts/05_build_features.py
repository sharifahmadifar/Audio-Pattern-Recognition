
from pathlib import Path

import numpy as np
import pandas as pd
import librosa


# 1. Paths
ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "ESC-50-master"
CSV_PATH = DATASET / "meta" / "esc50.csv"
AUDIO_DIR = DATASET / "audio"

OUT_DIR = ROOT / "outputs" / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# 2. Parameters
SR = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 40


# 3. Load metadata
df = pd.read_csv(CSV_PATH)

esc10 = df[
    df["esc10"].astype(str).str.lower() == "true"
].copy()

esc10 = esc10.sort_values(
    ["fold", "filename"]
).reset_index(drop=True)

assert len(esc10) == 400, "Expected 400 ESC-10 files"

records = []


# 4. Process every audio file
for i, row in esc10.iterrows():

    audio_path = AUDIO_DIR / row["filename"]

    signal, sr = librosa.load(
        audio_path,
        sr=SR,
        mono=True
    )

    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS
    )

    # Compute statistics
    means = np.mean(mfcc, axis=1)
    stds = np.std(mfcc, axis=1)

    # Metadata for each recording
    record = {
        "filename": row["filename"],
        "category": row["category"],
        "target": int(row["target"]),
        "fold": int(row["fold"])
    }

    # Store 26 numerical features
    for j in range(N_MFCC):
        record[f"mfcc_{j+1:02d}_mean"] = means[j]
        record[f"mfcc_{j+1:02d}_std"] = stds[j]

    records.append(record)

    if (i + 1) % 50 == 0:
        print(f"Processed {i+1}/400 files")


# 5. Build feature table
features_df = pd.DataFrame(records)

output_path = OUT_DIR / "esc10_mfcc_features.csv"

features_df.to_csv(
    output_path,
    index=False
)


# 6. Validation
print("\nFeature table shape:", features_df.shape)

print("\nNumber of recordings per class:")
print(features_df["category"].value_counts())

print("\nNumber of recordings per fold:")
print(features_df["fold"].value_counts().sort_index())

print("\nMissing values:",
      features_df.isna().sum().sum())

print("\nSaved to:", output_path)

print("\nSUCCESS: All 400 audio files processed!")
