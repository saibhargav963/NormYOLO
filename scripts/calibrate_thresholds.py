"""
NormYOLO threshold configuration and calibration.

Default manuscript-reported thresholds:
    RBC = 0.60
    WBC = 0.65
    PL  = 0.55

Run to save the manuscript-reported values:
    python scripts/calibrate_thresholds.py

Optional recalibration:
    python scripts/calibrate_thresholds.py \
        --scores results/validation/normal_scores.csv \
        --rbc-percentile 95 \
        --wbc-percentile 95 \
        --pl-percentile 95

IMPORTANT:
The percentile values above are examples of command-line usage,
not values specified by the manuscript. Choose them only if justified
by the actual experimental protocol.
"""

import argparse
import csv
import json
import os

import numpy as np


DEFAULT_THRESHOLDS = {
    0: 0.60,
    1: 0.65,
    2: 0.55,
}

CLASS_NAMES = {
    0: "RBC",
    1: "WBC",
    2: "PL",
}


def read_normal_scores(csv_path):

    scores = {
        0: [],
        1: [],
        2: [],
    }

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8",
    ) as file:

        reader = csv.DictReader(file)

        required = {
            "class_id",
            "deviation_score",
            "is_normal",
        }

        if not required.issubset(reader.fieldnames or []):
            raise ValueError(
                "CSV must contain class_id, deviation_score, "
                "and is_normal columns."
            )

        for row in reader:

            if str(row["is_normal"]).lower() not in {
                "1",
                "true",
                "yes",
            }:
                continue

            class_id = int(row["class_id"])
            score = float(row["deviation_score"])

            if class_id not in scores:
                raise ValueError(
                    f"Invalid class ID: {class_id}"
                )

            if not np.isfinite(score):
                raise ValueError(
                    "Non-finite deviation score found."
                )

            scores[class_id].append(score)

    return scores


def calculate_percentile_thresholds(
    scores,
    percentiles,
):

    thresholds = {}

    for class_id in range(3):

        if class_id not in scores or not scores[class_id]:
            raise ValueError(
                f"No normal validation scores for class {class_id}."
            )

        if class_id not in percentiles:
            raise ValueError(
                f"No percentile supplied for class {class_id}."
            )

        percentile = float(
            percentiles[class_id]
        )

        if not 0.0 < percentile < 100.0:
            raise ValueError(
                "Percentiles must be between 0 and 100."
            )

        thresholds[class_id] = float(
            np.percentile(
                scores[class_id],
                percentile,
            )
        )

    return thresholds


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scores",
        default=None,
    )

    parser.add_argument(
        "--rbc-percentile",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--wbc-percentile",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--pl-percentile",
        type=float,
        default=None,
    )

    parser.add_argument(
        "--output",
        default="weights/thresholds.json",
    )

    args = parser.parse_args()

    thresholds = DEFAULT_THRESHOLDS.copy()

    calibration_method = "manuscript_reported_thresholds"

    if args.scores is not None:

        percentiles = {
            0: args.rbc_percentile,
            1: args.wbc_percentile,
            2: args.pl_percentile,
        }

        if any(
            value is None
            for value in percentiles.values()
        ):
            raise ValueError(
                "Supply all three class-specific percentiles "
                "when recalibrating."
            )

        scores = read_normal_scores(
            args.scores
        )

        thresholds = calculate_percentile_thresholds(
            scores,
            percentiles,
        )

        calibration_method = (
            "validation_normal_score_percentile"
        )

    os.makedirs(
        os.path.dirname(args.output) or ".",
        exist_ok=True,
    )

    result = {
        "method": calibration_method,
        "thresholds": {
            CLASS_NAMES[class_id]: value
            for class_id, value in thresholds.items()
        },
    }

    with open(
        args.output,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            result,
            file,
            indent=4,
        )

    print("Thresholds saved:")
    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()
