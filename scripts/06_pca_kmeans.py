"""DataSEC stage: cluster. Implementation lives in this file."""
from __future__ import annotations

import datasec_utils as shared
import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.preprocessing import StandardScaler


def pca_kmeans(args: argparse.Namespace) -> None:
    frame = shared.load_features()
    columns = shared.feature_columns(frame)
    X = StandardScaler().fit_transform(frame[columns])
    stability = []
    for space, cols in [('MFCC', shared.feature_columns(frame, ('mfcc_',))), ('Combined', columns)]:
        scaled = StandardScaler().fit_transform(frame[cols])
        for seed in range(20):
            assigned = KMeans(n_clusters=frame.category.nunique(), n_init=10, random_state=seed).fit_predict(scaled)
            stability.append({'space': space, 'seed': seed, 'ARI': adjusted_rand_score(frame.category, assigned), 'NMI': normalized_mutual_info_score(frame.category, assigned)})
    shared.ensure_dirs(shared.OUT / 'results')
    stability = pd.DataFrame(stability)
    stability.to_csv(shared.OUT / 'results/clustering_seeds.csv', index=False)
    stability.groupby('space')[['ARI', 'NMI']].agg(['mean', 'std']).to_csv(shared.OUT / 'results/clustering_stability.csv')
    n_classes = frame.category.nunique()
    pca = PCA(n_components=2, random_state=shared.SEED)
    coords = pca.fit_transform(X)
    clusters = KMeans(n_clusters=n_classes, n_init=20, random_state=shared.SEED).fit_predict(X)
    pd.crosstab(pd.Series(clusters, name='cluster'), frame.category).to_csv(shared.OUT / 'results/cluster_class_contingency.csv')
    sample = min(2000, len(frame))
    rng = np.random.default_rng(shared.SEED)
    indices = rng.choice(len(frame), size=sample, replace=False)
    metrics = {'n_clips': len(frame), 'n_features': len(columns), 'n_classes': int(n_classes), 'pca_explained_variance': pca.explained_variance_ratio_.tolist(), 'silhouette_sample': float(silhouette_score(X[indices], clusters[indices])), 'adjusted_rand_index': float(adjusted_rand_score(frame.category, clusters)), 'normalized_mutual_information': float(normalized_mutual_info_score(frame.category, clusters))}
    results = shared.OUT / 'results'
    figures = shared.OUT / 'figures'
    shared.ensure_dirs(results, figures)
    pd.DataFrame({'clip_id': frame.clip_id, 'category': frame.category, 'fold': frame.fold, 'pc1': coords[:, 0], 'pc2': coords[:, 1], 'cluster': clusters}).to_csv(results / 'datasec_pca_kmeans.csv', index=False)
    (results / 'datasec_clustering_metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    for hue, title, file in [(frame.category, 'DataSEC true classes', 'datasec_pca_true_classes.png'), (clusters, 'DataSEC K-Means clusters', 'datasec_pca_kmeans_clusters.png')]:
        fig, ax = plt.subplots(figsize=(12, 8))
        unique = sorted(pd.unique(hue))
        cmap = plt.get_cmap('tab20', len(unique))
        for index, value in enumerate(unique):
            mask = np.asarray(hue == value)
            ax.scatter(coords[mask, 0], coords[mask, 1], s=9, alpha=0.68, color=cmap(index), label=str(value))
        ax.set(title=title, xlabel='PC 1', ylabel='PC 2')
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=6, ncol=2)
        ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(figures / file, dpi=180)
        plt.close(fig)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    shared.run("cluster")
