"""DataSEC stage: inspect. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json


def inspect_dataset(args: argparse.Namespace) -> None:
    root = shared.resolve_data_root(args.data_dir)
    manifest = shared.discover_manifest(root, args.group_regex)
    expected_subclasses = manifest.loc[manifest.subclass.ne(''), ['category', 'subclass']].drop_duplicates().shape[0]
    if (len(manifest), manifest.category.nunique(), expected_subclasses) != (4292, 22, 28):
        raise ValueError(f'Expected complete DataSEC v4 (4292 clips, 22 classes, 28 subclasses); found {len(manifest)}, {manifest.category.nunique()}, {expected_subclasses}. Check extraction and version.')
    shared.ensure_dirs(shared.MANIFEST.parent)
    manifest.to_csv(shared.MANIFEST, index=False)
    class_summary = manifest.groupby('category', as_index=False).agg(clips=('clip_id', 'count'), subclasses=('subclass', lambda x: int(x[x.ne('')].nunique())), duration_seconds=('duration_seconds', 'sum'), min_duration_seconds=('duration_seconds', 'min'), max_duration_seconds=('duration_seconds', 'max'))
    class_summary.to_csv(shared.MANIFEST.parent / 'class_summary.csv', index=False)
    summary = {'dataset': 'DataSEC', 'data_root': str(root), 'n_clips': int(len(manifest)), 'n_classes': int(manifest.category.nunique()), 'n_subclasses': shared.count_subclasses(manifest), 'total_hours': float(manifest.duration_seconds.sum() / 3600), 'sample_rates': sorted(manifest.source_sample_rate.unique().tolist()), 'split': {'method': manifest.attrs['split_method'], 'group_basis': 'byte-identical SHA-256 components' + (' plus verified source-regex IDs' if args.group_regex else ''), 'n_unique_audio_hashes': int(manifest.audio_sha256.nunique()), 'duplicate_groups': int(manifest.loc[manifest.audio_sha256.duplicated(keep=False), 'audio_sha256'].nunique()), 'extra_duplicate_files': int(manifest.audio_sha256.duplicated().sum()), 'group_regex': args.group_regex, 'n_groups': int(manifest.group.nunique()), 'n_splits': 5, 'shuffle': True, 'random_state': shared.SEED}}
    (shared.MANIFEST.parent / 'dataset_summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print('\nClass counts:\n', manifest.category.value_counts().sort_index().to_string())
    print(f'\nSaved manifest: {shared.MANIFEST}')


if __name__ == "__main__":
    shared.run("inspect")
