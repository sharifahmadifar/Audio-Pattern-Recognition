"""DataSEC stage: classify. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json


def classify(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    scores, predictions = shared.evaluate(frame, shared.feature_columns(frame), shared.OUT / 'results')
    scores.to_csv(shared.OUT / 'results' / 'classification_fold_scores.csv', index=False)
    predictions.to_csv(shared.OUT / 'results' / 'classification_predictions.csv', index=False)
    summary = scores.groupby(['feature_set', 'model'], as_index=False).agg(accuracy_mean=('accuracy', 'mean'), accuracy_std=('accuracy', 'std'), macro_f1_mean=('macro_f1', 'mean'), macro_f1_std=('macro_f1', 'std'), folds=('fold', 'count'), test_samples=('test_samples', 'sum'))
    summary.to_csv(shared.OUT / 'results' / 'classification_summary.csv', index=False)
    files = {path.relative_to(shared.ROOT).as_posix(): shared.sha256(path) for path in (shared.MANIFEST, shared.FEATURES)}
    (shared.OUT / 'results/classification_inputs.json').write_text(json.dumps(files, indent=2), encoding='utf-8')
    print(summary.to_string(index=False))


if __name__ == "__main__":
    shared.run("classify")
