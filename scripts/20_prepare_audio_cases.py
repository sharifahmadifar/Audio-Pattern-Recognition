"""DataSEC stage: audio_cases. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import hashlib
import shutil
from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def audio_cases(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(shared.OUT / 'results' / 'classification_predictions.csv')
    manifest = shared.load_manifest()
    root = shared.resolve_data_root(args.data_dir)
    svm = predictions[predictions.model.eq('SVM_RBF')]
    errors = svm[svm.true_class != svm.prediction].sort_values(['true_class', 'clip_id']).drop_duplicates('true_class').head(args.n_cases)
    if errors.empty:
        errors = svm.sort_values('clip_id').head(args.n_cases)
    selection = errors.merge(manifest, on='clip_id', validate='one_to_one')
    output = shared.OUT / 'stage20'
    audio_out = output / 'audio'
    fig_out = output / 'figures'
    shared.ensure_dirs(audio_out, fig_out)
    for row in selection.itertuples(index=False):
        source = shared.audio_path(row, root)
        shutil.copy2(source, audio_out / (hashlib.sha256(row.clip_id.encode()).hexdigest()[:10] + '_' + Path(row.relative_path).name))
        y, sr = shared.load_audio(source)
        fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True)
        axes[0].plot(np.arange(len(y)) / sr, y, lw=0.4)
        axes[0].set_ylabel('Amplitude')
        librosa.display.specshow(librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=shared.N_FFT, hop_length=shared.HOP)), ref=np.max), sr=sr, hop_length=shared.HOP, x_axis='time', y_axis='log', cmap='magma', ax=axes[1])
        axes[1].set_ylabel('Hz')
        axes[1].set_xlabel('Time (s)')
        fig.suptitle(f'True: {row.true_class} | SVM prediction: {row.prediction}')
        fig.tight_layout()
        fig.savefig(fig_out / f'{hashlib.sha256(row.clip_id.encode()).hexdigest()[:10]}_{shared.clean_name(row.filename)}.png', dpi=180)
        plt.close(fig)
    selection.to_csv(output / 'audio_case_notes.csv', index=False)


if __name__ == "__main__":
    shared.run("audio_cases")
