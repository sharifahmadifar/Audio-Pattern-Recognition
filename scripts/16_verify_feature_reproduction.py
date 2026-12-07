"""DataSEC stage: verify. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import numpy as np
import pandas as pd
from sklearn.base import clone


def verify_reproduction(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    columns = shared.feature_columns(frame)
    stored = pd.read_csv(shared.OUT / 'results' / 'classification_predictions.csv')
    X, y, folds = (frame[columns].to_numpy(float), frame.category.to_numpy(), frame.fold.to_numpy(int))
    checks = []
    for name, estimator in shared.models().items():
        reference = stored[stored.model.eq(name)].set_index('clip_id').loc[frame.clip_id]
        reproduced = np.empty(len(frame), dtype=object)
        for fold in range(1, 6):
            train, test = (folds != fold, folds == fold)
            reproduced[test] = clone(estimator).fit(X[train], y[train]).predict(X[test])
        checks.append({'model': name, 'n_predictions': len(frame), 'mismatches': int((reproduced != reference.prediction.to_numpy()).sum())})
    output = shared.OUT / 'results' / 'prediction_reproduction.csv'
    pd.DataFrame(checks).to_csv(output, index=False)
    print(pd.DataFrame(checks).to_string(index=False))
    if any((c['mismatches'] for c in checks)):
        raise RuntimeError('Prediction reproduction mismatch; check the experiment environment and input hashes')
    if args.from_audio:
        shared.verify_audio_features(frame, columns, shared.resolve_data_root(args.data_dir))


if __name__ == "__main__":
    shared.run("verify")
