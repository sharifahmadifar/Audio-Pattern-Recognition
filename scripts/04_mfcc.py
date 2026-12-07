"""DataSEC stage: mfcc. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np


def mfcc(args: argparse.Namespace) -> None:
    manifest = shared.load_manifest()
    root = shared.resolve_data_root(args.data_dir)
    row = shared.choose_example(manifest, args.category)
    y, sr = shared.load_audio(shared.audio_path(row, root))
    mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=shared.N_MFCC, n_fft=shared.N_FFT, hop_length=shared.HOP, n_mels=shared.N_MELS)
    out = shared.OUT / 'features'
    figures = shared.OUT / 'figures'
    shared.ensure_dirs(out, figures)
    np.save(out / f'{shared.clean_name(row.category)}_mfcc.npy', mfccs)
    fig, ax = plt.subplots(figsize=(12, 5))
    image = librosa.display.specshow(mfccs, sr=sr, hop_length=shared.HOP, x_axis='time', cmap='magma', ax=ax)
    fig.colorbar(image, ax=ax)
    ax.set(title=f'DataSEC MFCC: {row.category}', ylabel='MFCC coefficient')
    fig.tight_layout()
    fig.savefig(figures / f'{shared.clean_name(row.category)}_mfcc.png', dpi=180)
    plt.close(fig)
    print(f'MFCC shape: {mfccs.shape}; saved example for {row.clip_id}')


if __name__ == "__main__":
    shared.run("mfcc")
