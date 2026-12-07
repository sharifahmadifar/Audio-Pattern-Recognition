"""DataSEC stage: features. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import pandas as pd


def build_features(args: argparse.Namespace) -> None:
    manifest = shared.load_manifest()
    root = shared.resolve_data_root(args.data_dir)
    if args.limit:
        manifest = manifest.iloc[:args.limit].copy()
        print(f'Smoke run limited to {len(manifest)} clips')
    records, failures = ([], [])
    for i, (_, row) in enumerate(manifest.iterrows(), start=1):
        try:
            records.append(shared.extract_feature_record(row, root))
        except Exception as exc:
            failures.append({'clip_id': row.clip_id, 'error': repr(exc)})
        if i % 25 == 0 or i == len(manifest):
            print(f'Processed {i}/{len(manifest)} clips', flush=True)
    shared.ensure_dirs(shared.FEATURES.parent)
    if failures:
        pd.DataFrame(failures).to_csv(shared.FEATURES.parent / 'feature_extraction_failures.csv', index=False)
        raise RuntimeError(f'Feature extraction failed for {len(failures)} clips; see feature_extraction_failures.csv')
    result = pd.DataFrame(records)
    if not args.limit:
        shared.validate_feature_manifest(result, shared.load_manifest())
    destination = shared.FEATURES if not args.limit else shared.FEATURES.with_name('datasec_features_smoke.csv')
    temporary = destination.with_suffix('.csv.tmp')
    result.to_csv(temporary, index=False)
    temporary.replace(destination)
    print(f'Saved {len(result)} clips, {len(shared.feature_columns(result))} features to {destination}')


if __name__ == "__main__":
    shared.run("features")
