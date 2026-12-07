"""DataSEC stage: silence. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import librosa
import librosa.display
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def silence_analysis(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    root = shared.resolve_data_root(args.data_dir)
    rows = []
    for i, row in enumerate(frame.itertuples(index=False), start=1):
        y, sr = shared.load_audio(shared.audio_path(row, root))
        rms = librosa.feature.rms(y=y, frame_length=shared.N_FFT, hop_length=shared.HOP, center=False)[0]
        peak = float(rms.max())
        for threshold in (-30, -40, -50):
            cutoff = peak * 10 ** (threshold / 20)
            rows.append({'clip_id': row.clip_id, 'category': row.category, 'fold': row.fold, 'threshold_db': threshold, 'silent_fraction': float(np.mean(rms < cutoff)), 'time_rms_std': getattr(row, 'time_02_std')})
        if i % 50 == 0 or i == len(frame):
            print(f'Analysed {i}/{len(frame)} clips', flush=True)
    data = pd.DataFrame(rows)
    output = shared.OUT / 'silence_analysis'
    shared.ensure_dirs(output)
    data.to_csv(output / 'clip_silence_fractions.csv', index=False)
    stats = []
    for threshold, part in data.groupby('threshold_db'):
        for scope, group in [('ALL', part), *part.groupby('category')]:
            valid = group.silent_fraction.nunique() > 1 and group.time_rms_std.nunique() > 1
            stats.append({'scope': scope, 'threshold_db': threshold, 'n': len(group), 'mean_silent_fraction': group.silent_fraction.mean(), 'pearson_r': pearsonr(group.silent_fraction, group.time_rms_std).statistic if valid else np.nan, 'spearman_rho': spearmanr(group.silent_fraction, group.time_rms_std).statistic if valid else np.nan, 'status': 'ok' if valid else 'undefined_constant_variable'})
    pd.DataFrame(stats).to_csv(output / 'correlations.csv', index=False)


if __name__ == "__main__":
    shared.run("silence")
