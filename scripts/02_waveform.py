"""DataSEC stage: waveform. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import matplotlib.pyplot as plt
import numpy as np


def waveform(args: argparse.Namespace) -> None:
    manifest = shared.load_manifest()
    root = shared.resolve_data_root(args.data_dir)
    row = shared.choose_example(manifest, args.category)
    y, sr = shared.load_audio(shared.audio_path(row, root))
    out = shared.OUT / 'figures'
    shared.ensure_dirs(out)
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(np.arange(len(y)) / sr, y, lw=0.45, color='#245c7c')
    ax.set(title=f'DataSEC waveform: {row.category}', xlabel='Time (s)', ylabel='Amplitude')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    target = out / f'{shared.clean_name(row.category)}_waveform.png'
    fig.savefig(target, dpi=180)
    plt.close(fig)
    print(f'{row.clip_id}\ncategory={row.category}\nduration={len(y) / sr:.2f}s\nSaved {target}')


if __name__ == "__main__":
    shared.run("waveform")
