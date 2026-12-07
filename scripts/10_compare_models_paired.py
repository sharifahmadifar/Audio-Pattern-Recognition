"""DataSEC stage: paired. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json
import pandas as pd
from scipy.stats import binomtest


def paired_comparison(args: argparse.Namespace) -> None:
    predictions = pd.read_csv(shared.OUT / 'results' / 'classification_predictions.csv')
    left = predictions[predictions.model.eq('SVM_RBF')].set_index('clip_id')
    right = predictions[predictions.model.eq('Random_Forest')].set_index('clip_id')
    joined = left.join(right, lsuffix='_svm', rsuffix='_forest', how='inner', validate='one_to_one')
    if len(joined) != len(left) or len(joined) != len(right):
        raise ValueError('SVM and Random Forest prediction IDs differ')
    if not joined.true_class_svm.eq(joined.true_class_forest).all() or not joined.fold_svm.eq(joined.fold_forest).all():
        raise ValueError('True labels or folds differ between paired model predictions')
    svm_correct = joined.true_class_svm == joined.prediction_svm
    forest_correct = joined.true_class_svm == joined.prediction_forest
    b, c = (int((svm_correct & ~forest_correct).sum()), int((~svm_correct & forest_correct).sum()))
    pvalue = float(binomtest(min(b, c), n=b + c, p=0.5, alternative='two-sided').pvalue) if b + c else 1.0
    result = {'n_clips': int(len(joined)), 'both_correct': int((svm_correct & forest_correct).sum()), 'both_wrong': int((~svm_correct & ~forest_correct).sum()), 'svm_only_correct': b, 'forest_only_correct': c, 'exact_mcnemar_pvalue': pvalue, 'interpretation': 'descriptive paired OOF comparison; overlapping CV training sets make the p-value nominal'}
    (shared.OUT / 'results' / 'paired_model_comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    pd.DataFrame({'clip_id': joined.index, 'true_class': joined.true_class_svm, 'svm_prediction': joined.prediction_svm, 'forest_prediction': joined.prediction_forest, 'svm_correct': svm_correct, 'forest_correct': forest_correct}).to_csv(shared.OUT / 'results' / 'paired_model_predictions.csv', index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    shared.run("paired")
