
"""
NormYOLO cell counting.

Counts the final six reporting categories:
    RBC, WBC, PL, ARBC, AWBC, APL

These are reporting categories, not six detector classes.
"""

from collections import Counter

FINAL_CATEGORIES = [
    "RBC",
    "WBC",
    "PL",
    "ARBC",
    "AWBC",
    "APL",
]


def count_cells(prediction_results):

    counts = Counter({
        category: 0
        for category in FINAL_CATEGORIES
    })

    for image_result in prediction_results:

        for label in image_result["final_labels"]:

            if label not in counts:
                raise ValueError(
                    f"Unexpected final category: {label}"
                )

            counts[label] += 1

    return dict(counts)


def count_cells_per_image(image_result):

    counts = {
        category: 0
        for category in FINAL_CATEGORIES
    }

    for label in image_result["final_labels"]:

        if label not in counts:
            raise ValueError(
                f"Unexpected final category: {label}"
            )

        counts[label] += 1

    return counts


def total_detected_cells(counts):

    return int(
        sum(counts.values())
    )


def abnormal_cell_count(counts):

    abnormal_categories = [
        "ARBC",
        "AWBC",
        "APL",
    ]

    return int(
        sum(
            counts.get(category, 0)
            for category in abnormal_categories
        )
    )
