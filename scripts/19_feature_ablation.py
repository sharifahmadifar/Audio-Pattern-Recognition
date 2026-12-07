"""DataSEC stage: ablation. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import pandas as pd


def rms_ablation(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    full = shared.feature_columns(frame)
    without_rms = [c for c in full if not c.startswith('time_02_')]
    score_parts, prediction_parts = ([], [])
    for label, columns in {'Combined': full, 'Combined_without_RMS': without_rms}.items():
        scores, predictions = shared.evaluate(frame, columns, shared.OUT / 'stage19', label)
        score_parts.append(scores)
        prediction_parts.append(predictions)
    scores, predictions = (pd.concat(score_parts), pd.concat(prediction_parts))
    summary = scores.groupby(['feature_set', 'model'], as_index=False).agg(accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'), macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'))
    summary.insert(2, 'n_features', [len(full) if row.feature_set == 'Combined' else len(without_rms) for row in summary.itertuples(index=False)])
    output = shared.OUT / 'stage19'
    scores.to_csv(output / 'fold_scores.csv', index=False)
    predictions.to_csv(output / 'predictions.csv', index=False)
    summary.to_csv(output / 'summary.csv', index=False)


if __name__ == "__main__":
    shared.run("ablation")
