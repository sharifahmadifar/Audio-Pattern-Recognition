"""DataSEC stage: report_data. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json
import pandas as pd


def generate_report_data(args: argparse.Namespace) -> None:
    manifest, features = (shared.load_manifest(), shared.load_features())
    results = shared.OUT / 'results'
    summary = pd.read_csv(results / 'classification_summary.csv')
    payload = {'dataset': 'DataSEC', 'n_clips': int(len(manifest)), 'n_classes': int(manifest.category.nunique()), 'n_subclasses': shared.count_subclasses(manifest), 'feature_count': len(shared.feature_columns(features)), 'split': json.loads((shared.OUT / 'metadata/dataset_summary.json').read_text())['split'], 'models': summary.to_dict(orient='records')}
    shared.ensure_dirs(shared.OUT / 'report_analysis')
    (shared.OUT / 'report_analysis' / 'report_data.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    shared.diagnostic_baselines(manifest).to_csv(shared.OUT / 'report_analysis/baseline_fold_scores.csv', index=False)
    print('Report data and diagnostic baselines prepared. Run report/build_report.py to create the PDF.')


if __name__ == "__main__":
    shared.run("report_data")
