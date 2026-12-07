"""DataSEC stage: submission. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import zipfile
from pathlib import Path
import pandas as pd


def prepare_submission(args: argparse.Namespace) -> None:
    shared.audit(args)
    target = shared.ROOT.parent / 'DataSEC_Sharif_Ahmadifar_Revised_Submission.zip'
    excluded = {'data', '__pycache__', '.venv'}
    allowed_dirs = {'scripts', 'report', 'tests', 'outputs'}
    allowed_files = {'README.md', 'START_HERE_FA.md', 'requirements.txt', 'run_primary_pipeline.bat'}
    allowed_suffixes = {'.bat', '.csv', '.json', '.md', '.npy', '.pdf', '.png', '.py', '.tex', '.txt', '.wav'}
    files = []
    for path in sorted(shared.ROOT.rglob('*')):
        rel = path.relative_to(shared.ROOT)
        if not path.is_file() or excluded.intersection(rel.parts) or path.suffix not in allowed_suffixes:
            continue
        if len(rel.parts) == 1 and path.name in allowed_files or (len(rel.parts) > 1 and rel.parts[0] in allowed_dirs):
            files.append(path)
    inventory = shared.ROOT / 'FILE_MANIFEST.csv'
    pd.DataFrame({'relative_path': [path.relative_to(shared.ROOT).as_posix() for path in files], 'bytes': [path.stat().st_size for path in files], 'sha256': [shared.sha256(path) for path in files]}).to_csv(inventory, index=False)
    temporary = target.with_suffix('.zip.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED) as archive:
            for path in [*files, inventory]:
                archive.write(path, Path(shared.ROOT.name) / path.relative_to(shared.ROOT))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    print(f'Created {target}')


if __name__ == "__main__":
    shared.run("submission")
