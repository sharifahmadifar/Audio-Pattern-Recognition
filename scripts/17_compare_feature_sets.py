"""ESC-10 feature-family comparison. Run from the existing project; no tuning.
Only outputs/stage17 is written. Original results are preserved.
"""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import sys
import importlib.metadata

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay

PARAMS = dict(sr=22050, n_mfcc=13, n_fft=2048, hop_length=512, n_mels=40)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_metadata(meta):
    needed = {'filename', 'fold', 'target', 'category', 'esc10', 'src_file'}
    if not needed <= set(meta):
        raise ValueError('Metadata missing columns: ' + str(needed - set(meta)))
    df = meta[meta.esc10.astype(str).str.lower().eq('true')].copy()
    df = df.sort_values(['fold', 'filename']).reset_index(drop=True)
    if len(df) != 400 or df.filename.nunique() != 400:
        raise ValueError('Expected 400 unique ESC-10 files.')
    if df.category.nunique() != 10 or not df.groupby('category').size().eq(40).all():
        raise ValueError('Expected 10 classes of 40 clips.')
    if set(df.fold) != {1, 2, 3, 4, 5} or not pd.crosstab(df.category, df.fold).eq(8).all().all():
        raise ValueError('Expected 8 clips per class in each official fold.')
    if df.src_file.isna().any() or df.groupby('src_file').fold.nunique().max() != 1:
        raise ValueError('Missing source IDs or source recording spans multiple folds.')
    if not df.filename.str.split('-').str[0].astype(int).eq(df.fold).all():
        raise ValueError('Filename and metadata fold disagree.')
    return df


def extract(df, dataset):
    import librosa
    records, hashes = [], []
    for i, row in df.iterrows():
        path = dataset / 'audio' / row.filename
        y, sr = librosa.load(path, sr=PARAMS['sr'], mono=True)
        if not len(y) or not np.isfinite(y).all():
            raise ValueError('Empty or nonfinite audio: ' + row.filename)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512, n_mels=40)
        # Match stage 05 exactly: no new normalization or silence trimming.
        record = {c: row[c] for c in ['filename', 'category', 'target', 'fold']}
        for j in range(13):
            record[f'mfcc_{j+1:02d}_mean'] = float(mfcc[j].mean())
            record[f'mfcc_{j+1:02d}_std'] = float(mfcc[j].std())
        magnitude = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        descriptors = {
            'time_zcr': librosa.feature.zero_crossing_rate(y, frame_length=2048, hop_length=512),
            'time_rms': librosa.feature.rms(y=y, frame_length=2048, hop_length=512),
            'spec_centroid': librosa.feature.spectral_centroid(S=magnitude, sr=sr),
            'spec_bandwidth': librosa.feature.spectral_bandwidth(S=magnitude, sr=sr),
            'spec_rolloff85': librosa.feature.spectral_rolloff(S=magnitude, sr=sr, roll_percent=0.85),
            'spec_flatness': librosa.feature.spectral_flatness(S=magnitude),
        }
        for name, values in descriptors.items():
            record[name + '_mean'] = float(values.mean())
            record[name + '_std'] = float(values.std())
        records.append(record)
        hashes.append({'filename': row.filename, 'sha256': sha(path)})
        if (i + 1) % 25 == 0:
            print(f'Extracted {i+1}/400', flush=True)
    features = pd.DataFrame(records)
    if not np.isfinite(features.drop(columns=['filename', 'category', 'target', 'fold']).to_numpy()).all():
        raise ValueError('Nonfinite extracted features.')
    return features, pd.DataFrame(hashes)


def evaluate(df, out, trees=300):
    mfcc = [c for c in df if c.startswith('mfcc_')]
    extra = [c for c in df if c.startswith(('time_', 'spec_'))]
    sets = {'MFCC': mfcc, 'Temporal_Spectral': extra, 'Combined': mfcc + extra}
    if [len(v) for v in sets.values()] != [26, 12, 38]:
        raise ValueError('Expected feature dimensions 26/12/38.')
    models = {
        'SVM_RBF': make_pipeline(StandardScaler(), SVC(C=10, kernel='rbf', gamma='scale')),
        'Random_Forest': RandomForestClassifier(n_estimators=trees, random_state=42, n_jobs=2),
    }
    folds = df.fold.to_numpy()
    y = df.category.to_numpy()
    classes = sorted(df.category.unique())
    scores, predictions = [], []
    for name, columns in sets.items():
        X = df[columns].to_numpy(dtype=float)
        if not np.isfinite(X).all():
            raise ValueError('Nonfinite model inputs.')
        for model_name, estimator in models.items():
            oof = np.empty(len(y), dtype=object)
            for fold in range(1, 6):
                train, test = folds != fold, folds == fold
                if train.sum() != 320 or test.sum() != 80:
                    raise ValueError('Invalid fold sizes.')
                model = clone(estimator)
                model.fit(X[train], y[train])
                pred = model.predict(X[test])
                oof[test] = pred
                scores.append(dict(feature_set=name, model=model_name, fold=fold,
                    n_features=len(columns), accuracy=accuracy_score(y[test], pred),
                    macro_f1=f1_score(y[test], pred, average='macro', zero_division=0)))
            predictions.extend(dict(feature_set=name, model=model_name, filename=f, fold=int(k),
                true_class=t, prediction=p) for f,k,t,p in zip(df.filename, folds, y, oof))
            fig, ax = plt.subplots(figsize=(10, 8))
            ConfusionMatrixDisplay(confusion_matrix(y, oof, labels=classes), display_labels=classes).plot(
                ax=ax, xticks_rotation=60, colorbar=False, values_format='d')
            ax.set_title(name + ' / ' + model_name)
            fig.tight_layout()
            fig.savefig(out / f'{name}_{model_name}_confusion.png', dpi=150)
            plt.close(fig)
            print('Evaluated', name, model_name, flush=True)
    scores = pd.DataFrame(scores)
    predictions = pd.DataFrame(predictions)
    summary = scores.groupby(['feature_set', 'model'], as_index=False).agg(
        n_features=('n_features', 'first'), accuracy_mean=('accuracy','mean'),
        accuracy_std=('accuracy','std'), macro_f1_mean=('macro_f1','mean'), macro_f1_std=('macro_f1','std'))
    # Deltas are descriptive: folds overlap in their training data.
    baseline = scores[scores.feature_set.eq('MFCC')][['model','fold','accuracy','macro_f1']]
    deltas = scores.merge(baseline, on=['model','fold'], suffixes=('', '_baseline'))
    deltas['accuracy_delta'] = deltas.accuracy - deltas.accuracy_baseline
    deltas['macro_f1_delta'] = deltas.macro_f1 - deltas.macro_f1_baseline
    for filename, frame in [('fold_scores',scores), ('predictions',predictions), ('summary',summary), ('paired_fold_deltas',deltas)]:
        frame.to_csv(out / (filename + '.csv'), index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, metric in zip(axes, ['accuracy', 'macro_f1']):
        for j, model in enumerate(models):
            s = summary[summary.model.eq(model)].set_index('feature_set').loc[list(sets)]
            ax.bar(np.arange(3) + (j-.5)*.36, s[metric+'_mean'], width=.36,
                   yerr=s[metric+'_std'], capsize=3, label=model)
        ax.set_xticks(range(3), list(sets), rotation=15)
        ax.set_ylim(0, 1)
        ax.set_title(metric + ' (mean +/- fold SD)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'feature_comparison.png', dpi=180)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--dataset', type=Path, help='ESC-50 folder containing audio and meta')
    args = parser.parse_args()
    root = args.root.resolve()
    dataset = args.dataset.resolve() if args.dataset else root / 'data' / 'ESC-50-master'
    metadata = dataset / 'meta' / 'esc50.csv'
    if not metadata.exists():
        raise FileNotFoundError(f'Metadata not found: {metadata}. Use --dataset with your ESC-50 folder.')
    df = validate_metadata(pd.read_csv(metadata))
    missing = [f for f in df.filename if not (dataset / 'audio' / f).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} audio files missing; first: {missing[0]}')
    out = root / 'outputs' / 'stage17'
    out.mkdir(parents=True, exist_ok=True)
    # Remove stale success marker before rerunning; never silently reuse old features.
    report = out / 'stage17_report.md'
    report.unlink(missing_ok=True)
    protocol = {'parameters': PARAMS, 'feature_sets': {'MFCC':26, 'Temporal_Spectral':12, 'Combined':38},
        'evaluation':'Original five folds, no tuning; exploratory extension after baseline inspection',
        'svm':{'C':10, 'gamma':'scale', 'scaler':'training fold only'},
        'random_forest':{'n_estimators':300, 'random_state':42},
        'python':platform.python_version(), 'metadata_sha256':sha(metadata),
        'script_sha256':sha(__file__),
        'versions':{x:importlib.metadata.version(x) for x in ['numpy','pandas','librosa','scikit-learn','matplotlib']}}
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    features, hashes = extract(df, dataset)
    features.to_csv(out/'features.csv', index=False)
    hashes.to_csv(out/'audio_hashes.csv', index=False)
    old = root / 'outputs' / 'features' / 'esc10_mfcc_features.csv'
    reproduction = 'Original feature CSV not present; no historical feature comparison performed.'
    if old.exists():
        previous = pd.read_csv(old).set_index('filename')
        columns = [c for c in features if c.startswith('mfcc_')]
        if set(previous.index) != set(features.filename) or not previous.index.is_unique:
            raise ValueError('Historical feature filenames differ from current ESC-10 metadata.')
        current = features.set_index('filename')
        previous = previous.loc[current.index]
        for col in ['category','target','fold']:
            if not previous[col].eq(current[col]).all():
                raise ValueError('Historical metadata mismatch: ' + col)
        a, b = previous[columns].to_numpy(), current[columns].to_numpy()
        close = bool(np.allclose(a,b,rtol=1e-5,atol=1e-6))
        comparison = {'allclose':close,'rtol':1e-5,'atol':1e-6,'max_absolute_difference':float(np.max(np.abs(a-b)))}
        (out/'mfcc_reproduction.json').write_text(json.dumps(comparison,indent=2),encoding='utf-8')
        reproduction = 'Historical MFCC comparison: ' + json.dumps(comparison)
        if not close:
            print('WARNING: Historical MFCC values differ. All three sets will use freshly extracted audio features.')
    summary = evaluate(features, out)
    text = '# Stage 17: Feature-family comparison\n\n' + summary.to_string(index=False) + '\n\n' + reproduction
    text += '\n\nAll models use official held-out folds. Full audio extraction completed in this run. '
    text += 'This extension uses an already inspected benchmark: results are exploratory, not a new untouched test. '
    text += 'No superiority or statistical significance is claimed solely from mean differences. '
    text += 'MFCC has 26 features; Temporal_Spectral 12; Combined 38. Standard deviations describe fold variation, not confidence intervals.\n'
    report.write_text(text, encoding='utf-8')
    print('\n'+summary.to_string(index=False))
    print('\nSUCCESS: Stage 17 complete. Outputs:', out)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('\nSTAGE 17 FAILED:', exc, file=sys.stderr)
        raise
