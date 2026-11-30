"""
Generate publication-quality NormYOLO figures.

Input:
    results/ directory containing actual measured CSV/JSON files.

Output:
    outputs/figures/

Figures:
    1. Detection performance comparison
    2. Class-wise detection performance
    3. Anomaly deviation-score distribution
    4. ROC curve
    5. Confusion matrix
    6. Ablation comparison

No experimental result is fabricated by this script.
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_curve,
    auc,
)

from src.evaluation.confusion_matrix import (
    create_confusion_matrix,
    plot_confusion_matrix,
)

from src.evaluation.ablation import (
    plot_ablation,
)


OUTPUT_DIR = "outputs/figures"

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True,
)

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "axes.linewidth": 1.0,
})


def save_figure(fig, filename):

    path = os.path.join(
        OUTPUT_DIR,
        filename,
    )

    fig.savefig(
        path,
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print("Saved:", path)


def detection_comparison():

    path = "results/detection_comparison.csv"

    if not os.path.isfile(path):
        print("Skipping detection comparison: input CSV not found.")
        return

    data = pd.read_csv(path)

    required = {
        "model",
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
    }

    if not required.issubset(data.columns):
        raise ValueError(
            f"Detection comparison CSV must contain {required}."
        )

    metrics = [
        "precision",
        "recall",
        "mAP50",
        "mAP50_95",
    ]

    labels = [
        "Precision",
        "Recall",
        "mAP@0.5",
        "mAP@0.5:0.95",
    ]

    x = np.arange(len(metrics))
    width = 0.18

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    for index, row in data.iterrows():

        values = [
            float(row[metric])
            for metric in metrics
        ]

        offset = (
            index - (len(data) - 1) / 2
        ) * width

        ax.bar(
            x + offset,
            values,
            width,
            label=row["model"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ax.set_ylabel("Performance")
    ax.set_ylim(0, 1.05)

    ax.set_title(
        "Detection Performance Comparison"
    )

    ax.legend(
        frameon=False,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "detection_performance_comparison.png",
    )


def classwise_detection():

    path = "results/test/detection_metrics.json"

    if not os.path.isfile(path):
        print("Skipping class-wise detection figure.")
        return

    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    class_results = data.get(
        "per_class",
        {},
    )

    classes = list(class_results.keys())

    metrics = [
        "precision",
        "recall",
        "ap",
    ]

    values = {
        metric: [
            class_results[name][metric]
            for name in classes
        ]
        for metric in metrics
    }

    x = np.arange(len(classes))
    width = 0.24

    fig, ax = plt.subplots(
        figsize=(8, 5),
    )

    for index, metric in enumerate(metrics):

        ax.bar(
            x + (index - 1) * width,
            values[metric],
            width,
            label=metric.upper(),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(classes)

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Performance")

    ax.set_title(
        "Class-wise Detection Performance"
    )

    ax.legend(
        frameon=False,
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "classwise_detection_performance.png",
    )


def anomaly_score_distribution():

    path = "results/external_evaluation/anomaly_scores.csv"

    if not os.path.isfile(path):
        print("Skipping anomaly score distribution.")
        return

    data = pd.read_csv(path)

    required = {
        "class_name",
        "deviation_score",
        "ground_truth",
    }

    if not required.issubset(data.columns):
        raise ValueError(
            f"Anomaly score CSV must contain {required}."
        )

    classes = ["RBC", "WBC", "PL"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(13, 4.5),
    )

    for ax, class_name in zip(
        axes,
        classes,
    ):

        subset = data[
            data["class_name"] == class_name
        ]

        normal = subset[
            subset["ground_truth"] == 0
        ]["deviation_score"]

        abnormal = subset[
            subset["ground_truth"] == 1
        ]["deviation_score"]

        if len(normal) == 0 or len(abnormal) == 0:
            ax.set_title(
                f"{class_name}: insufficient labels"
            )
            continue

        ax.hist(
            normal,
            bins=25,
            alpha=0.65,
            label="Normal",
            density=True,
        )

        ax.hist(
            abnormal,
            bins=25,
            alpha=0.65,
            label="Abnormal",
            density=True,
        )

        ax.set_title(class_name)
        ax.set_xlabel("Mahalanobis deviation")
        ax.set_ylabel("Density")

        ax.legend(
            frameon=False,
        )

    fig.suptitle(
        "Class-Conditional Deviation Score Distribution"
    )

    fig.tight_layout()

    save_figure(
        fig,
        "anomaly_score_distribution.png",
    )


def anomaly_roc():

    path = "results/external_evaluation/anomaly_scores.csv"

    if not os.path.isfile(path):
        print("Skipping anomaly ROC curve.")
        return

    data = pd.read_csv(path)

    y_true = data[
        "ground_truth"
    ].to_numpy(dtype=int)

    scores = data[
        "deviation_score"
    ].to_numpy(dtype=float)

    if len(np.unique(y_true)) != 2:
        print(
            "Skipping ROC: both normal and abnormal samples are required."
        )
        return

    fpr, tpr, _ = roc_curve(
        y_true,
        scores,
    )

    roc_auc = auc(
        fpr,
        tpr,
    )

    fig, ax = plt.subplots(
        figsize=(6.5, 6),
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"AUROC = {roc_auc:.3f}",
    )

    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1,
        label="Random reference",
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        "Open-Set Abnormality ROC Curve"
    )

    ax.legend(
        frameon=False,
    )

    ax.grid(
        linestyle="--",
        alpha=0.3,
    )

    fig.tight_layout()

    save_figure(
        fig,
        "open_set_roc_curve.png",
    )


def ablation_figure():

    path = "results/ablation.csv"

    if not os.path.isfile(path):
        print("Skipping ablation figure.")
        return

    data = pd.read_csv(path)

    records = data.to_dict(
        orient="records"
    )

    plot_ablation(
        records=records,
        metric="mAP@0.5",
        output_path=os.path.join(
            OUTPUT_DIR,
            "ablation_map50.png",
        ),
        title="NormYOLO Ablation Analysis",
    )


def main():

    detection_comparison()
    classwise_detection()
    anomaly_score_distribution()
    anomaly_roc()
    ablation_figure()

    print("\nFigure generation completed.")


if __name__ == "__main__":
    main()
