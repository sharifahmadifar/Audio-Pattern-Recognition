"""DataSEC stage: compare. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compare_models(args: argparse.Namespace) -> None:
    results = shared.OUT / 'results'
    summary = pd.read_csv(results / 'classification_summary.csv')
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(summary))
    width = 0.36
    ax.bar(x - width / 2, summary.accuracy_mean, width, yerr=summary.accuracy_std, capsize=3, label='Accuracy')
    ax.bar(x + width / 2, summary.macro_f1_mean, width, yerr=summary.macro_f1_std, capsize=3, label='Macro-F1')
    ax.set(xticks=x, xticklabels=summary.model, ylim=(0, 1.05), ylabel='Score', title='DataSEC stratified 5-fold model comparison')
    ax.legend()
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    shared.ensure_dirs(shared.OUT / 'figures')
    fig.savefig(shared.OUT / 'figures' / 'model_comparison.png', dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    shared.run("compare")
