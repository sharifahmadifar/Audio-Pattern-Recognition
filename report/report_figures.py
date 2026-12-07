"""Draw readable paper figures from the recorded cluster and model predictions."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

LABELS = {
    "Cat fights and moans": "Cat fights",
    "Cicadas and crickets": "Cicadas / crickets",
    "Crows seagulls and magpies": "Crows / gulls / magpies",
    "Dog barkings and howlings": "Dog sounds",
    "Lawn mower brush cutter and olive shaker": "Garden machinery",
    "Thunder fireworks and gunshot": "Thunder / fireworks / shots",
    "Vacuum cleaner fan and hairdryer": "Vacuum / fan / dryer",
}


def short_label(label: str) -> str:
    return LABELS.get(label, label)


def plot_confusion(predictions: pd.DataFrame, destination: Path) -> None:
    classes = sorted(predictions.true_class.unique())
    matrix = confusion_matrix(predictions.true_class, predictions.prediction, labels=classes)
    recall = matrix / matrix.sum(axis=1, keepdims=True)
    names = [short_label(label) for label in classes]
    fig, axis = plt.subplots(figsize=(7.1, 5.55), layout="constrained")
    im = axis.imshow(recall, cmap="Blues", vmin=0, vmax=1, aspect="equal")
    axis.set_xticks(np.arange(len(names)), labels=names, rotation=63, ha="right", fontsize=7)
    axis.set_yticks(np.arange(len(names)), labels=names, fontsize=7)
    axis.set(xlabel="Predicted class", ylabel="True class")
    axis.tick_params(length=0, pad=2)
    for i, j in np.argwhere(recall >= 0.12):
        axis.text(j, i, f"{recall[i, j] * 100:.0f}", va="center", ha="center", fontsize=6,
                  color="white" if recall[i, j] >= .58 else "#172b42")
    bar = fig.colorbar(im, ax=axis, fraction=.038, pad=.025)
    bar.set_ticks([0, .25, .5, .75, 1], labels=["0%", "25%", "50%", "75%", "100%"])
    bar.ax.tick_params(labelsize=8)
    fig.savefig(destination)
    plt.close(fig)


def plot_projection(frame: pd.DataFrame, destination: Path) -> None:
    palette = [*plt.get_cmap("tab20").colors, "#171b20", "#497323"]
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.1, 4.65))
    fig.subplots_adjust(left=.085, right=.905, top=.92, bottom=.31, wspace=.17)
    for i, (name, group) in enumerate(frame.groupby("category", sort=True)):
        axes[0].scatter(group.pc1, group.pc2, s=5, alpha=.68, color=palette[i],
                        edgecolors="none", label=short_label(name), rasterized=True)
    img = axes[1].scatter(frame.pc1, frame.pc2, c=frame.cluster, s=5, alpha=.68,
                          cmap=ListedColormap(palette), vmin=-.5, vmax=len(palette)-.5,
                          edgecolors="none", rasterized=True)
    for axis, title in zip(axes, ("(a) DataSEC labels", "(b) K-means assignments")):
        axis.set(xlabel="PC 1", title=title)
        axis.title.set_fontsize(9)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=.21, linewidth=.45)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("PC 2")
    color_axis = fig.add_axes([.92, .31, .013, .61])
    bar = fig.colorbar(img, cax=color_axis, ticks=[0, 5, 10, 15, 21])
    bar.ax.tick_params(labelsize=7)
    bar.set_label("Cluster ID", fontsize=8)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, ncols=4, loc="lower center", bbox_to_anchor=(.5, .025),
               fontsize=7.6, frameon=False, handletextpad=.2, columnspacing=.7, markerscale=2.1)
    fig.savefig(destination, dpi=220)
    plt.close(fig)
