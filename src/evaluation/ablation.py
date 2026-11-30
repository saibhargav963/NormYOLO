"""
NormYOLO ablation study utilities.

This module records and compares measured experimental results.
It does not generate or estimate missing ablation results.

Example component configurations:
    Detector only
    Detector + FPN
    Detector + FPN + PANet
    Detector + normality modelling
    Complete NormYOLO

Use the exact configurations that were actually evaluated.
"""

import csv
import os

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_METRICS = [
    "precision",
    "recall",
    "mAP@0.5",
    "mAP@0.5:0.95",
    "F1",
    "AUROC",
]


def validate_ablation_records(records):

    if not records:
        raise ValueError("No ablation records supplied.")

    required = {"configuration"}

    for record in records:
        if not required.issubset(record.keys()):
            raise ValueError(
                "Every record must include 'configuration'."
            )

    return True


def save_ablation_csv(
    records,
    output_path,
):

    validate_ablation_records(records)

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True,
    )

    fieldnames = list(
        dict.fromkeys(
            key
            for record in records
            for key in record.keys()
        )
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(records)

    return output_path


def plot_ablation(
    records,
    metric,
    output_path,
    title=None,
    dpi=600,
):

    validate_ablation_records(records)

    configurations = []
    values = []

    for record in records:

        if metric not in record:
            raise KeyError(
                f"Metric '{metric}' is missing from a record."
            )

        value = record[metric]

        if value is None:
            raise ValueError(
                f"Missing measured value for {metric}."
            )

        configurations.append(
            record["configuration"]
        )

        values.append(
            float(value)
        )

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True,
    )

    fig, ax = plt.subplots(
        figsize=(10, 6),
    )

    positions = np.arange(
        len(configurations)
    )

    ax.bar(
        positions,
        values,
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        configurations,
        rotation=25,
        ha="right",
    )

    ax.set_ylabel(metric)
    ax.set_title(
        title or f"Ablation Analysis: {metric}"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.35,
    )

    fig.tight_layout()

    fig.savefig(
        output_path,
        dpi=dpi,
        bbox_inches="tight",
    )

    plt.close(fig)

    return output_path
