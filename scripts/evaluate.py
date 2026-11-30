
"""
NormYOLO evaluation entry point.

Detection:
    TXL-PBC held-out test partition.

Open-set abnormality:
    ASH Image Bank external evaluation.

ASH data must not be used for:
    Detector training
    Normal reference construction
    Threshold calibration
"""

import argparse
import csv
import json
import os

import numpy as np

from src.evaluation.anomaly_metrics import (
    calculate_anomaly_metrics,
    calculate_classwise_anomaly_metrics,
)


def load_anomaly_csv(path):

    """
    Expected CSV columns:

        class_id
        y_true
        deviation_score

    y_true:
        0 = normal
        1 = abnormal

    Ground-truth labels must be independently verified.
    """

    import pandas as pd

    data = pd.read_csv(path)

    required = {
        "class_id",
        "y_true",
        "deviation_score",
    }

    if not required.issubset(data.columns):
        raise ValueError(
            f"Input CSV must contain {required}."
        )

    return data


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ash-labels",
        default=None,
        help="CSV containing verified ASH ground-truth labels and scores.",
    )

    parser.add_argument(
        "--output",
        default="results/external_evaluation",
    )

    args = parser.parse_args()

    os.makedirs(
        args.output,
        exist_ok=True,
    )

    if args.ash_labels is None:
        raise ValueError(
            "Provide the independently annotated ASH evaluation CSV "
            "using --ash-labels."
        )

    data = load_anomaly_csv(
        args.ash_labels
    )

    thresholds = {
        0: 0.60,
        1: 0.65,
        2: 0.55,
    }

    names = {
        0: "RBC",
        1: "WBC",
        2: "PL",
    }

    classwise_results = {}

    for class_id in range(3):

        subset = data[
            data["class_id"] == class_id
        ]

        if subset.empty:
            raise ValueError(
                f"No ASH samples for class {names[class_id]}."
            )

        result = calculate_anomaly_metrics(
            y_true=subset["y_true"].to_numpy(),
            anomaly_scores=subset[
                "deviation_score"
            ].to_numpy(),
            threshold=thresholds[class_id],
        )

        classwise_results[names[class_id]] = result

    # --------------------------------------------------
    # Overall binary anomaly evaluation
    # --------------------------------------------------

    all_results = calculate_anomaly_metrics(
        y_true=data["y_true"].to_numpy(),
        anomaly_scores=data[
            "deviation_score"
        ].to_numpy(),
        threshold=None,
    ) if False else None

    # Overall evaluation requires a single decision threshold.
    # Since the model uses class-specific thresholds, calculate
    # predictions using the threshold associated with each class.

    predicted = []

    for _, row in data.iterrows():

        class_id = int(row["class_id"])

        predicted.append(
            int(
                float(row["deviation_score"])
                > thresholds[class_id]
            )
        )

    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        roc_auc_score,
        confusion_matrix,
    )

    y_true = data["y_true"].to_numpy(dtype=int)
    y_pred = np.asarray(predicted, dtype=int)

    scores = data["deviation_score"].to_numpy(
        dtype=float
    )

    overall = {
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "auroc": (
            float(roc_auc_score(y_true, scores))
            if len(np.unique(y_true)) == 2
            else None
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=[0, 1],
        ).tolist(),
    }

    output = {
        "evaluation_dataset": "ASH Image Bank",
        "evaluation_role": "external_open_set_evaluation",
        "thresholds": {
            names[key]: value
            for key, value in thresholds.items()
        },
        "overall": overall,
        "classwise": classwise_results,
    }

    output_path = os.path.join(
        args.output,
        "anomaly_metrics.json",
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            output,
            file,
            indent=4,
            default=lambda x: (
                x.tolist()
                if hasattr(x, "tolist")
                else float(x)
            ),
        )

    print(
        "External evaluation saved:",
        output_path,
    )


if __name__ == "__main__":
    main()
