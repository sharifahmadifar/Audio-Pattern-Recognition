"""DataSEC stage: errors. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import pandas as pd


def error_analysis(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(shared.OUT / 'results' / 'classification_predictions.csv')
    output = shared.OUT / 'results'
    shared.ensure_dirs(output)
    summary = []
    for model, group in predictions.groupby('model', sort=True):
        errors = group[group.true_class != group.prediction].groupby(['true_class', 'prediction']).size().reset_index(name='count').sort_values('count', ascending=False)
        errors.to_csv(output / f'{model}_confused_pairs.csv', index=False)
        summary.append({'model': model, 'errors': int(len(group) - (group.true_class == group.prediction).sum()), 'total': int(len(group))})
    pd.DataFrame(summary).to_csv(output / 'error_summary.csv', index=False)


if __name__ == "__main__":
    shared.run("errors")
