
from pathlib import Path
import pandas as pd
import soundfile as sf

# Project directory
ROOT = Path(__file__).resolve().parents[1]

# Dataset paths
DATA = ROOT / "data" / "ESC-50-master"
CSV = DATA / "meta" / "esc50.csv"
AUDIO = DATA / "audio"

# Read metadata
df = pd.read_csv(CSV)

print("Total recordings:", len(df))

# Select ESC-10 subset
mask = df["esc10"].astype(str).str.lower() == "true"
esc10 = df.loc[mask].copy()

print("ESC-10 recordings:", len(esc10))
print("Number of classes:", esc10["category"].nunique())

# Show sound categories
print("\nCategories:")
print(esc10["category"].value_counts().sort_index())

# Check official folds
print("\nFold distribution:")
print(esc10["fold"].value_counts().sort_index())

# Load one dog sound
dog = esc10[esc10["category"] == "dog"].iloc[0]
audio_file = AUDIO / dog["filename"]

signal, sr = sf.read(audio_file)

print("\nExample file:", dog["filename"])
print("Sampling rate:", sr)
print("Signal shape:", signal.shape)
print("Duration:", len(signal) / sr, "seconds")

print("\nSUCCESS: Dataset loaded!")
