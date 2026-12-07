"""DataSEC stage: feature_sets. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import pandas as pd


def feature_set_comparison(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    sets = {'MFCC': shared.feature_columns(frame, ('mfcc_',)), 'Chroma': shared.feature_columns(frame, ('chroma_',)), 'Temporal_Spectral': shared.feature_columns(frame, ('time_', 'spec_')), 'Combined': shared.feature_columns(frame)}
    score_parts, prediction_parts = ([], [])
    for label, columns in sets.items():
        scores, predictions = shared.evaluate(frame, columns, shared.OUT / 'stage17', label)
        score_parts.append(scores)
        prediction_parts.append(predictions)
        print(f'Completed {label}')
    scores, predictions = (pd.concat(score_parts), pd.concat(prediction_parts))
    summary = scores.groupby(['feature_set', 'model'], as_index=False).agg(accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'), macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'))
    summary.insert(2, 'n_features', [len(sets[row.feature_set]) for row in summary.itertuples(index=False)])
    scores.to_csv(shared.OUT / 'stage17' / 'fold_scores.csv', index=False)
    predictions.to_csv(shared.OUT / 'stage17' / 'predictions.csv', index=False)
    summary.to_csv(shared.OUT / 'stage17' / 'summary.csv', index=False)


if __name__ == "__main__":
    shared.run("feature_sets")
