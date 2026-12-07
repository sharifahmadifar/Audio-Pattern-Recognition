"""DataSEC stage: folds. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import matplotlib.pyplot as plt
import pandas as pd


def fold_analysis(args: argparse.Namespace) -> None:
    scores = pd.read_csv(shared.OUT / 'results' / 'classification_fold_scores.csv')
    figures = shared.OUT / 'figures'
    shared.ensure_dirs(figures)
    for metric in ('accuracy', 'macro_f1'):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for name, group in scores.groupby('model', sort=True):
            ax.plot(group.fold, group[metric], marker='o', label=name)
        ax.set(title=f"DataSEC {metric.replace('_', ' ')} by held-out fold", xlabel='Fold', ylabel=metric.replace('_', ' '), xticks=range(1, 6), ylim=(0, 1.05))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / f'fold_{metric}.png', dpi=180)
        plt.close(fig)
    scores.groupby('model')[['accuracy', 'macro_f1']].agg(['mean', 'std', 'min', 'max']).to_csv(shared.OUT / 'results' / 'fold_score_descriptives.csv')


if __name__ == "__main__":
    shared.run("folds")
