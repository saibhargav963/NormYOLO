"""
NormYOLO confusion matrix utilities.

Three-class detection:
    RBC, WBC, PL

Six-category final reporting:
    RBC, WBC, PL, ARBC, AWBC, APL

The six-category matrix must be used only when verified ground-truth
labels for all six categories are available.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import confusion_matrix


BASE_CLASSES = [
    "RBC",
    "WBC",
    "PL",
]

FINAL_CLASSES = [
    "RBC",
    "WBC",
    "PL",
    "ARBC",
    "AWBC",
    "APL",
]


def create_confusion_matrix(
    y_true,
    y_pred,
    class_names=None,
    normalize=False,
):

    if class_names is None:
        class_names = BASE_CLASSES

    labels = list(range(len(class_names)))

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)

        cm = np.divide(
            cm.astype(float),
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        )

    return cm


def plot_confusion_matrix(
    cm,
    class_names,
    save_path,
    title="Confusion Matrix",
    normalize=False,
    dpi=600,
):

    os.makedirs(
        os.path.dirname(save_path) or ".",
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        figsize=(8, 7),
    )

    image = ax.imshow(
        cm,
        interpolation="nearest",
        cmap="Blues",
    )

    fig.colorbar(
        image,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )

    plt.setp(
        ax.get_xticklabels(),
        rotation=35,
        ha="right",
    )

    maximum = np.max(cm) if cm.size else 0

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):

            value = cm[i, j]

            if normalize:
                text_value = f"{value:.2f}"
            else:
                text_value = f"{int(value)}"

            text_color = (
                "white"
                if value > maximum / 2
                else "black"
            )

            ax.text(
                j,
                i,
                text_value,
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
            )

    fig.tight_layout()

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(fig)

    return save_path
