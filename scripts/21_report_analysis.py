"""DataSEC stage: report_analysis. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json
import pandas as pd
from sklearn.metrics import classification_report


def report_analysis(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(shared.OUT / 'results' / 'classification_predictions.csv')
    summary = pd.read_csv(shared.OUT / 'results' / 'classification_summary.csv')
    best = summary.sort_values('macro_f1_mean', ascending=False).iloc[0]
    group = predictions[predictions.model.eq(best.model)]
    metrics = pd.DataFrame(classification_report(group.true_class, group.prediction, output_dict=True, zero_division=0)).T.reset_index(names='class')
    output = shared.OUT / 'report_analysis'
    shared.ensure_dirs(output)
    metrics.to_csv(output / 'per_class_metrics.csv', index=False)
    analysis = {'best_model_by_mean_fold_macro_f1': best.to_dict(), 'n_oof_predictions': int(len(group)), 'note': 'The selected model is a descriptive reporting choice; do not interpret post-selection metrics as an independent test.'}
    (output / 'analysis_summary.json').write_text(json.dumps(analysis, indent=2), encoding='utf-8')


if __name__ == "__main__":
    shared.run("report_analysis")
