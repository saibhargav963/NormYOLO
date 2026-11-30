"""
NormYOLO open-set abnormality metrics.

Binary target:
    0 = Normal
    1 = Abnormal

The module calculates:
    Precision
    Recall
    F1-score
    AUROC

ASH Image Bank labels must be supplied from verified annotations.
The software does not generate ground-truth labels automatically.
"""

from typing import Dict

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def calculate_anomaly_metrics(
    y_true,
    anomaly_scores,
    threshold: float = None,
) -> Dict:

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    anomaly_scores = np.asarray(
        anomaly_scores,
        dtype=np.float64,
    )

    if y_true.ndim != 1 or anomaly_scores.ndim != 1:
        raise ValueError(
            "Labels and anomaly scores must be one-dimensional."
        )

    if len(y_true) != len(anomaly_scores):
        raise ValueError(
            "Labels and anomaly scores must have equal lengths."
        )

    if len(y_true) == 0:
        raise ValueError("No anomaly samples were supplied.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "Ground-truth labels must be 0 (normal) or 1 (abnormal)."
        )

    if not np.isfinite(anomaly_scores).all():
        raise ValueError(
            "Anomaly scores contain non-finite values."
        )

    if threshold is None:
        raise ValueError(
            "Provide an explicit threshold. "
            "Do not select a threshold using external test labels."
        )

    y_pred = (
        anomaly_scores > float(threshold)
    ).astype(np.int64)

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0,
    )

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    if len(np.unique(y_true)) == 2:
        auroc = roc_auc_score(
            y_true,
            anomaly_scores,
        )
    else:
        auroc = float("nan")

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    )

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auroc": float(auroc),
        "confusion_matrix": cm,
        "threshold": float(threshold),
    }


def calculate_classwise_anomaly_metrics(
    samples_by_class: Dict,
):

    """
    Expected structure:

    {
        0: {
            "y_true": [...],
            "scores": [...],
            "threshold": 0.60
        },
        1: {
            "y_true": [...],
            "scores": [...],
            "threshold": 0.65
        },
        2: {
            "y_true": [...],
            "scores": [...],
            "threshold": 0.55
        }
    }
    """

    results = {}

    names = {
        0: "RBC",
        1: "WBC",
        2: "PL",
    }

    for class_id, data in samples_by_class.items():

        if class_id not in names:
            raise ValueError(
                f"Unsupported base class ID: {class_id}"
            )

        results[names[class_id]] = (
            calculate_anomaly_metrics(
                y_true=data["y_true"],
                anomaly_scores=data["scores"],
                threshold=data["threshold"],
            )
        )

    return results
