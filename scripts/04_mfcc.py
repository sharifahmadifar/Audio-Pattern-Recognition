
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt


# 1. Project directories
ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data" / "ESC-50-master"
CSV_PATH = DATASET / "meta" / "esc50.csv"
AUDIO_DIR = DATASET / "audio"

FIG_DIR = ROOT / "outputs" / "figures"
FEATURE_DIR = ROOT / "outputs" / "features"

FIG_DIR.mkdir(parents=True, exist_ok=True)
FEATURE_DIR.mkdir(parents=True, exist_ok=True)


# 2. Audio and MFCC parameters
TARGET_SR = 22050
N_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 40


# 3. Select one dog recording from ESC-10
df = pd.read_csv(CSV_PATH)

esc10 = df[
    df["esc10"].astype(str).str.lower() == "true"
]

dog_row = esc10[esc10["category"] == "dog"].iloc[0]
audio_path = AUDIO_DIR / dog_row["filename"]


# 4. Load the audio
signal, sr = librosa.load(
    audio_path,
    sr=TARGET_SR,
    mono=True
)

print("Audio file:", audio_path.name)
print("Sample rate:", sr)
print("Duration:", len(signal) / sr)


# 5. Extract MFCCs
mfcc = librosa.feature.mfcc(
    y=signal,
    sr=sr,
    n_mfcc=N_MFCC,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=N_MELS
)

print("MFCC shape:", mfcc.shape)


# 6. Visualize MFCCs
fig, ax = plt.subplots(figsize=(12, 5))

img = librosa.display.specshow(
    mfcc,
    sr=sr,
    hop_length=HOP_LENGTH,
    x_axis="time",
    ax=ax,
    cmap="magma"
)

ax.set_title("MFCC - Dog Sound")
ax.set_ylabel("MFCC Coefficient")
fig.colorbar(img, ax=ax)

fig.tight_layout()
fig.savefig(
    FIG_DIR / "dog_mfcc.png",
    dpi=150
)

plt.close(fig)


# 7. Save MFCC matrix
np.save(
    FEATURE_DIR / "dog_mfcc.npy",
    mfcc
)


# 8. Compute summary statistics
mfcc_mean = np.mean(mfcc, axis=1)
mfcc_std = np.std(mfcc, axis=1)

print("MFCC mean shape:", mfcc_mean.shape)
print("MFCC std shape:", mfcc_std.shape)

print("SUCCESS: MFCC extraction completed!")
