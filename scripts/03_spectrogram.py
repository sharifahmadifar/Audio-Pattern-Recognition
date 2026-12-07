"""DataSEC stage: spectrogram. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def spectrogram(args: argparse.Namespace) -> None:
    manifest = shared.load_manifest()
    root = shared.resolve_data_root(args.data_dir)
    row = shared.choose_example(manifest, args.category)
    y, sr = shared.load_audio(shared.audio_path(row, root))
    out = shared.OUT / 'figures'
    shared.ensure_dirs(out)
    stft_db = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=shared.N_FFT, hop_length=shared.HOP)), ref=np.max)
    mel_db = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=shared.N_FFT, hop_length=shared.HOP, n_mels=128), ref=np.max)
    for matrix, suffix, axis, title in [(stft_db, 'spectrogram', 'log', 'STFT spectrogram'), (mel_db, 'logmel', 'mel', 'Log-Mel spectrogram')]:
        fig, ax = plt.subplots(figsize=(12, 5))
        image = librosa.display.specshow(matrix, sr=sr, hop_length=shared.HOP, x_axis='time', y_axis=axis, cmap='magma', ax=ax)
        fig.colorbar(image, ax=ax, format='%+2.0f dB')
        ax.set_title(f'DataSEC {row.category}: {title}')
        fig.tight_layout()
        fig.savefig(out / f'{shared.clean_name(row.category)}_{suffix}.png', dpi=180)
        plt.close(fig)
    print(f'Saved STFT and Log-Mel plots for {row.clip_id}')


if __name__ == "__main__":
    shared.run("spectrogram")
