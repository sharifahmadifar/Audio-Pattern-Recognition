
from pathlib import Path
import pandas as pd
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ESC-50-master"
AUDIO = DATA / "audio"

# Read dataset information
df = pd.read_csv(DATA / "meta" / "esc50.csv")

# Select ESC-10 samples
esc10 = df[df["esc10"] == True]

# Select one dog recording
dog = esc10[esc10["category"] == "dog"].iloc[0]

audio_path = AUDIO / dog["filename"]

# Load audio file
signal, sr = sf.read(audio_path)

# Calculate duration
duration = len(signal) / sr

print("File:", dog["filename"])
print("Category:", dog["category"])
print("Sample Rate:", sr)
print("Duration:", duration)
print("Signal Shape:", signal.shape)

# Generate time axis
time = np.arange(len(signal)) / sr

# Plot waveform
plt.figure(figsize=(12, 4))
plt.plot(time, signal, linewidth=0.5)

plt.title("Dog Bark - Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")
plt.grid(True)
plt.tight_layout()

# Save figure
output = ROOT / "outputs" / "figures"
output.mkdir(parents=True, exist_ok=True)

plt.savefig(output / "dog_waveform.png", dpi=150)
plt.show()
