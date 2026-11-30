"""
NormYOLO: Class-Specific Threshold Calibration

Reported manuscript thresholds:
RBC = 0.60
WBC = 0.65
PL  = 0.55

Abnormality mapping:
RBC -> ARBC
WBC -> AWBC
PL  -> APL
"""

import numpy as np


# Detector class mapping.

CLASS_NAMES = {
    0: "RBC",
    1: "WBC",
    2: "PL"
}


ABNORMAL_CLASS_NAMES = {
    0: "ARBC",
    1: "AWBC",
    2: "APL"
}


# Threshold values reported in the manuscript.

DEFAULT_THRESHOLDS = {
    0: 0.60,   # RBC
    1: 0.65,   # WBC
    2: 0.55    # PL
}


def calibrate_thresholds(
    normal_scores_by_class,
    alpha_by_class
):
    """
    Percentile-based calibration:

    tau_k = Q_(1-alpha_k)(normal validation scores)

    The manuscript does not report alpha_k values.
    Therefore, alpha_by_class must be explicitly supplied.
    """

    thresholds = {}

    for class_id, scores in normal_scores_by_class.items():

        if class_id not in alpha_by_class:

            raise KeyError(
                f"Missing alpha value for class {class_id}."
            )

        alpha = float(
            alpha_by_class[class_id]
        )

        if not 0 < alpha < 1:

            raise ValueError(
                "Alpha must be between 0 and 1."
            )

        scores = np.asarray(
            scores,
            dtype=np.float64
        ).reshape(-1)

        if len(scores) == 0:

            raise ValueError(
                f"No validation scores for class {class_id}."
            )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Validation scores contain non-finite values."
            )

        threshold = np.quantile(
            scores,
            1.0 - alpha
        )

        thresholds[int(class_id)] = float(
            threshold
        )

    return thresholds


def classify_deviation(
    class_id,
    deviation_score,
    thresholds=None
):
    """
    Classify a detected cell using its corresponding threshold.

    Returns:
        is_abnormal: Boolean
        final_label: RBC/WBC/PL or ARBC/AWBC/APL
    """

    if thresholds is None:

        thresholds = DEFAULT_THRESHOLDS

    if class_id not in CLASS_NAMES:

        raise ValueError(
            f"Unknown detector class: {class_id}"
        )

    if class_id not in thresholds:

        raise KeyError(
            f"No threshold defined for class {class_id}"
        )

    threshold = float(
        thresholds[class_id]
    )

    deviation_score = float(
        deviation_score
    )

    is_abnormal = (
        deviation_score > threshold
    )

    if is_abnormal:

        final_label = ABNORMAL_CLASS_NAMES[
            class_id
        ]

    else:

        final_label = CLASS_NAMES[
            class_id
        ]

    return is_abnormal, final_label


def classify_batch(
    class_ids,
    deviation_scores,
    thresholds=None
):

    if len(class_ids) != len(deviation_scores):

        raise ValueError(
            "Class IDs and deviation scores must have equal lengths."
        )

    results = []

    for class_id, score in zip(
        class_ids,
        deviation_scores
    ):

        abnormal, label = classify_deviation(
            int(class_id),
            float(score),
            thresholds
        )

        results.append({

            "class_id": int(class_id),

            "base_class": CLASS_NAMES[int(class_id)],

            "deviation_score": float(score),

            "threshold": float(
                (thresholds or DEFAULT_THRESHOLDS)[int(class_id)]
            ),

            "is_abnormal": abnormal,

            "final_label": label

        })

    return results