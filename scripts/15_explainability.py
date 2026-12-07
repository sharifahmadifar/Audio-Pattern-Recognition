"""DataSEC stage: importance. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance


def explainability(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    columns = shared.feature_columns(frame)
    X, y, folds = (frame[columns].to_numpy(float), frame.category.to_numpy(), frame.fold.to_numpy(int))
    rows = []
    for name, estimator in shared.models().items():
        for fold in range(1, 6):
            train, test = (folds != fold, folds == fold)
            model = clone(estimator).fit(X[train], y[train])
            importance = permutation_importance(model, X[test], y[test], scoring='f1_macro', n_repeats=args.repeats, random_state=shared.SEED + fold, n_jobs=-1)
            rows.extend(({'model': name, 'fold': fold, 'feature': column, 'importance_mean': float(mean), 'importance_std': float(std), 'repeats': args.repeats} for column, mean, std in zip(columns, importance.importances_mean, importance.importances_std)))
            print(f'Completed {name}, fold {fold}', flush=True)
    output = shared.OUT / 'stage15'
    shared.ensure_dirs(output)
    values = pd.DataFrame(rows)
    values.to_csv(output / 'permutation_importance_by_fold.csv', index=False)
    summary = values.groupby(['model', 'feature'], as_index=False).agg(importance_mean=('importance_mean', 'mean'), importance_fold_std=('importance_mean', 'std'), repeats=('repeats', 'first')).sort_values(['model', 'importance_mean'], ascending=[True, False])
    summary.to_csv(output / 'permutation_importance_summary.csv', index=False)


if __name__ == "__main__":
    shared.run("importance")
