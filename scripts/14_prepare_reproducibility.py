"""DataSEC stage: reproducibility. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json
import platform
from importlib.metadata import version
import librosa
import librosa.display
import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn
import soundfile as sf


def reproducibility(args: argparse.Namespace) -> None:
    payload = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'scikit_learn': sklearn.__version__, 'librosa': librosa.__version__, 'soundfile': sf.__version__, 'soxr': version('soxr'), 'matplotlib': matplotlib.__version__, 'random_seed': shared.SEED, 'feature_parameters': {'target_sample_rate': shared.TARGET_SR, 'n_fft': shared.N_FFT, 'hop_length': shared.HOP, 'n_mels': shared.N_MELS, 'n_mfcc': shared.N_MFCC, 'resampler': 'soxr_hq'}, 'dataset': 'DataSEC v4 (Zenodo record 23097290)'}
    shared.ensure_dirs(shared.OUT / 'results')
    (shared.OUT / 'results' / 'environment_lock.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    shared.run("reproducibility")
