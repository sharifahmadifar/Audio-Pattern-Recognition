"""DataSEC stage: rms. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import pandas as pd


def rms_diagnostics(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    full = shared.feature_columns(frame)
    no_rms = [c for c in full if not c.startswith('time_02_')]
    scores = []
    for label, columns in {'Combined': full, 'Combined_without_RMS': no_rms}.items():
        fold_scores, _ = shared.evaluate(frame, columns, shared.OUT / 'rms_diagnostics', label)
        scores.append(fold_scores)
    values = pd.concat(scores)
    output = shared.OUT / 'rms_diagnostics'
    shared.ensure_dirs(output)
    values.to_csv(output / 'fold_scores.csv', index=False)
    values.groupby(['feature_set', 'model'], as_index=False).agg(accuracy_mean=('accuracy', 'mean'), macro_f1_mean=('macro_f1', 'mean')).to_csv(output / 'summary.csv', index=False)


if __name__ == "__main__":
    shared.run("rms")
