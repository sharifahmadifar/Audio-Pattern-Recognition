
from pathlib import Path

import numpy as np
import pandas as pd
import librosa
import librosa.display

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ESC-50-master"
AUDIO_DIR = DATA / "audio"
CSV_PATH = DATA / "meta" / "esc50.csv"

OUTPUT = ROOT / "outputs" / "figures"
OUTPUT.mkdir(parents=True, exist_ok=True)


# 2. Load metadata
df = pd.read_csv(CSV_PATH)

mask = df["esc10"].astype(str).str.lower() == "true"
esc10 = df.loc[mask].copy()

# Select a dog recording
dog = esc10[esc10["category"] == "dog"].iloc[0]

audio_path = AUDIO_DIR / dog["filename"]


# 3. Load audio
signal, sr = librosa.load(
    str(audio_path),
    sr=None,
    mono=True
)

print("File:", dog["filename"])
print("Sample rate:", sr)
print("Duration:", len(signal) / sr)


# 4. STFT parameters
N_FFT = 2048
HOP_LENGTH = 512


# 5. Compute STFT spectrogram
stft = librosa.stft(
    y=signal,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH
)

magnitude = np.abs(stft)

spectrogram_db = librosa.amplitude_to_db(
    magnitude,
    ref=np.max
)

print("STFT shape:", stft.shape)


# 6. Plot STFT spectrogram
plt.figure(figsize=(12, 5))

img = librosa.display.specshow(
    spectrogram_db,
    sr=sr,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="log",
    cmap="magma"
)

plt.colorbar(img, format="%+2.0f dB")
plt.title("Dog Bark - STFT Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz)")
plt.tight_layout()

plt.savefig(OUTPUT / "dog_spectrogram.png", dpi=150)
plt.close()


# 7. Compute Mel spectrogram
mel = librosa.feature.melspectrogram(
    y=signal,
    sr=sr,
    n_fft=N_FFT,
    hop_length=HOP_LENGTH,
    n_mels=128
)

mel_db = librosa.power_to_db(
    mel,
    ref=np.max
)

print("Mel spectrogram shape:", mel_db.shape)


# 8. Plot Log-Mel spectrogram
plt.figure(figsize=(12, 5))

img = librosa.display.specshow(
    mel_db,
    sr=sr,
    hop_length=HOP_LENGTH,
    x_axis="time",
    y_axis="mel",
    cmap="magma"
)

plt.colorbar(img, format="%+2.0f dB")
plt.title("Dog Bark - Log-Mel Spectrogram")
plt.xlabel("Time (seconds)")
plt.ylabel("Frequency (Hz, Mel scale)")
plt.tight_layout()

plt.savefig(
    OUTPUT / "dog_logmel_spectrogram.png",
    dpi=150
)
plt.close()

print("\nSUCCESS: Both spectrograms saved!")
