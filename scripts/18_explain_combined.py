"""DataSEC stage: group_importance. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score


def group_importance(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    groups = {'MFCC': shared.feature_columns(frame, ('mfcc_',)), 'Chroma': shared.feature_columns(frame, ('chroma_',)), 'Spectral': shared.feature_columns(frame, ('spec_',)), 'Temporal': shared.feature_columns(frame, ('time_',))}
    columns = shared.feature_columns(frame)
    position = {col: i for i, col in enumerate(columns)}
    X, y, folds = (frame[columns].to_numpy(float), frame.category.to_numpy(), frame.fold.to_numpy(int))
    rng = np.random.default_rng(shared.SEED)
    rows = []
    for name, estimator in shared.models().items():
        for fold in range(1, 6):
            train, test = (folds != fold, folds == fold)
            model = clone(estimator).fit(X[train], y[train])
            baseline = f1_score(y[test], model.predict(X[test]), average='macro', zero_division=0)
            for group, cols in groups.items():
                values = []
                for _ in range(args.repeats):
                    shuffled = X[test].copy()
                    shuffled[:, [position[c] for c in cols]] = shuffled[rng.permutation(len(shuffled))][:, [position[c] for c in cols]]
                    values.append(baseline - f1_score(y[test], model.predict(shuffled), average='macro', zero_division=0))
                rows.append({'model': name, 'fold': fold, 'group': group, 'n_features': len(cols), 'importance_mean': float(np.mean(values)), 'importance_std': float(np.std(values)), 'repeats': args.repeats})
    output = shared.OUT / 'stage18'
    shared.ensure_dirs(output)
    values = pd.DataFrame(rows)
    values.to_csv(output / 'group_permutation_importance_by_fold.csv', index=False)
    values.groupby(['model', 'group', 'n_features'], as_index=False).agg(importance_mean=('importance_mean', 'mean'), importance_fold_std=('importance_mean', 'std')).to_csv(output / 'group_permutation_importance_summary.csv', index=False)


if __name__ == "__main__":
    shared.run("group_importance")
