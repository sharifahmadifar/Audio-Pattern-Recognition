
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)


# --------------------------------------
# 1. Define paths
# --------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "outputs" / "features"
    / "esc10_mfcc_features.csv"
)

FIG_DIR = ROOT / "outputs" / "figures"
RESULT_DIR = ROOT / "outputs" / "results"

FIG_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------
# 2. Load the feature dataset
# --------------------------------------

df = pd.read_csv(INPUT_FILE)

feature_columns = [
    col for col in df.columns
    if col.startswith("mfcc_")
]

assert len(df) == 400, "Expected 400 recordings"
assert len(feature_columns) == 26, "Expected 26 MFCC features"

X = df[feature_columns].to_numpy()

if not np.isfinite(X).all():
    raise ValueError("Features contain NaN or infinite values")

print("Dataset shape:", X.shape)


# --------------------------------------
# 3. Standardize features
# --------------------------------------

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

print("Scaled data shape:", X_scaled.shape)


# --------------------------------------
# 4. Apply PCA for visualization
# --------------------------------------

pca = PCA(n_components=2)

X_pca = pca.fit_transform(X_scaled)

print("PCA shape:", X_pca.shape)

print(
    "Explained variance ratio:",
    pca.explained_variance_ratio_
)

print(
    "Total explained variance:",
    pca.explained_variance_ratio_.sum()
)


# --------------------------------------
# 5. Apply K-Means
# --------------------------------------

kmeans = KMeans(
    n_clusters=10,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

print("Cluster sizes:")
print(pd.Series(clusters).value_counts().sort_index())


# --------------------------------------
# 6. Evaluate clustering
# --------------------------------------

encoder = LabelEncoder()

true_labels = encoder.fit_transform(
    df["category"]
)

silhouette = silhouette_score(
    X_scaled,
    clusters
)

ari = adjusted_rand_score(
    true_labels,
    clusters
)

nmi = normalized_mutual_info_score(
    true_labels,
    clusters
)

print("\nEvaluation metrics:")
print("Silhouette Score:", round(silhouette, 4))
print("Adjusted Rand Index:", round(ari, 4))
print("Normalized Mutual Information:", round(nmi, 4))


# --------------------------------------
# 7. Visualize true classes
# --------------------------------------

plt.figure(figsize=(11, 7))

categories = sorted(df["category"].unique())

colors = plt.get_cmap("tab10")

for i, category in enumerate(categories):

    mask = df["category"] == category

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        color=colors(i),
        label=category,
        alpha=0.75,
        s=35
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - True ESC-10 Classes")
plt.legend(
    bbox_to_anchor=(1.04, 1),
    loc="upper left"
)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIG_DIR / "esc10_pca_true_classes.png",
    dpi=150
)

plt.close()


# --------------------------------------
# 8. Visualize K-Means clusters
# --------------------------------------

plt.figure(figsize=(11, 7))

for cluster_id in range(10):

    mask = clusters == cluster_id

    plt.scatter(
        X_pca[mask, 0],
        X_pca[mask, 1],
        color=colors(cluster_id),
        label=f"Cluster {cluster_id}",
        alpha=0.75,
        s=35
    )

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA - K-Means Clusters")
plt.legend(
    bbox_to_anchor=(1.04, 1),
    loc="upper left"
)
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    FIG_DIR / "esc10_pca_kmeans_clusters.png",
    dpi=150
)

plt.close()


# --------------------------------------
# 9. Save results
# --------------------------------------

results = df[
    ["filename", "category", "target", "fold"]
].copy()

results["pca_1"] = X_pca[:, 0]
results["pca_2"] = X_pca[:, 1]
results["cluster"] = clusters

results.to_csv(
    RESULT_DIR / "esc10_pca_kmeans.csv",
    index=False
)


# 10. Show class/cluster distribution

cluster_table = pd.crosstab(
    df["category"],
    clusters
)

print("\nClass vs Cluster table:")
print(cluster_table)

cluster_table.to_csv(
    RESULT_DIR / "esc10_cluster_distribution.csv"
)

print("\nSUCCESS: PCA and K-Means completed!")
