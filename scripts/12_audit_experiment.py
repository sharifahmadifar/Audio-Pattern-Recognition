"""DataSEC stage: audit. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def audit(args: argparse.Namespace) -> None:
    manifest, features = (shared.load_manifest(), shared.load_features())
    shared.validate_split(manifest)
    predictions = pd.read_csv(shared.OUT / 'results/classification_predictions.csv')
    scores = pd.read_csv(shared.OUT / 'results/classification_fold_scores.csv')
    summary = pd.read_csv(shared.OUT / 'results/classification_summary.csv')
    errors = []
    expected_models = set(shared.models())
    ids = set(manifest.clip_id)

    def check(ok, message):
        if not ok:
            errors.append(message)
    try:
        shared.validate_feature_manifest(features, manifest)
    except ValueError as exc:
        errors.append(str(exc))
    input_receipt = shared.OUT / 'results/classification_inputs.json'
    if input_receipt.is_file():
        expected_inputs = json.loads(input_receipt.read_text(encoding='utf-8'))
        for path in (shared.MANIFEST, shared.FEATURES):
            check(expected_inputs.get(path.relative_to(shared.ROOT).as_posix()) == shared.sha256(path), f'Classification inputs changed ({path.name}). Rerun stage 07.')
    check(set(predictions.model) == expected_models, 'missing or unexpected prediction models')
    check(set(scores.model) == expected_models and set(summary.model) == expected_models, 'missing score models')
    check(not predictions.duplicated(['model', 'clip_id']).any(), 'duplicate predictions')
    check(not scores.duplicated(['model', 'fold']).any(), 'duplicate fold scores')
    check(not summary.model.duplicated().any(), 'duplicate summary models')
    check(len(scores) == 15 and len(summary) == 3, 'wrong metric row counts')
    ref = manifest.set_index('clip_id')
    for name in sorted(expected_models):
        part = predictions[predictions.model.eq(name)]
        check(set(part.clip_id) == ids and len(part) == len(ids), f'{name}: incomplete or unknown prediction IDs')
        if set(part.clip_id) != ids or part.clip_id.duplicated().any():
            continue
        aligned = part.set_index('clip_id').loc[ref.index]
        check(np.array_equal(aligned.true_class, ref.category), f'{name}: labels differ')
        check(np.array_equal(aligned.fold, ref.fold), f'{name}: folds differ')
        check(set(aligned.prediction) <= set(ref.category), f'{name}: unknown predicted classes')
        recomputed = []
        for fold in range(1, 6):
            q = aligned[ref.fold.eq(fold)]
            acc = accuracy_score(q.true_class, q.prediction)
            f1 = f1_score(q.true_class, q.prediction, labels=sorted(set(ref.category)), average='macro', zero_division=0)
            recomputed.append((acc, f1))
            stored = scores[scores.model.eq(name) & scores.fold.eq(fold)]
            check(len(stored) == 1, f'{name}: missing fold {fold}')
            if len(stored) == 1:
                row = stored.iloc[0]
                check(np.allclose([acc, f1], [row.accuracy, row.macro_f1], atol=1e-12, rtol=0), f'{name}: incorrect fold metrics')
                check(row.test_samples == len(q) and row.train_samples == len(ref) - len(q), f'{name}: incorrect sample counts')
        stored = summary[summary.model.eq(name)]
        if len(stored) == 1:
            values = np.array(recomputed)
            row = stored.iloc[0]
            check(np.allclose([*values.mean(axis=0), *values.std(axis=0, ddof=1)], [row.accuracy_mean, row.macro_f1_mean, row.accuracy_std, row.macro_f1_std], atol=1e-12, rtol=0), f'{name}: incorrect summary metrics')
        cm_path = shared.OUT / 'results' / f'combined_{name}_confusion_matrix.csv'
        if cm_path.exists():
            cm = pd.read_csv(cm_path, index_col=0)
            labels = sorted(set(ref.category))
            check(list(cm.index) == labels and list(cm.columns) == labels and np.array_equal(cm.to_numpy(), confusion_matrix(aligned.true_class, aligned.prediction, labels=labels)), f'{name}: incorrect confusion matrix')
        else:
            errors.append(f'{name}: missing confusion matrix')
    result = {'status': 'failed' if errors else 'passed', 'errors': errors, 'n_clips': len(ids), 'models': sorted(expected_models), 'files_sha256': {x.relative_to(shared.ROOT).as_posix(): shared.sha256(x) for x in [shared.MANIFEST, shared.FEATURES, shared.OUT / 'results/classification_predictions.csv', shared.OUT / 'results/classification_fold_scores.csv', shared.OUT / 'results/classification_summary.csv']}}
    shared.ensure_dirs(shared.OUT / 'results')
    (shared.OUT / 'results/audit.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if errors:
        raise ValueError('Audit failed: ' + '; '.join(errors))
    print('Audit passed: all models, IDs, folds and metrics checked')


if __name__ == "__main__":
    shared.run("audit")
