"""
NormYOLO derived abnormality mapping.

Base detector classes:
    0 = RBC
    1 = WBC
    2 = PL

Derived abnormal categories:
    ARBC, AWBC, APL

The derived categories are not independent detector classes.
They are produced by combining the base-cell identity with the
class-conditional abnormality decision.
"""

BASE_CLASS_NAMES = {
    0: "RBC",
    1: "WBC",
    2: "PL",
}

ABNORMAL_CLASS_NAMES = {
    0: "ARBC",
    1: "AWBC",
    2: "APL",
}


def map_abnormality(
    base_class_id: int,
    is_abnormal: bool,
) -> str:

    if base_class_id not in BASE_CLASS_NAMES:
        raise ValueError(
            f"Invalid base class ID: {base_class_id}"
        )

    if is_abnormal:
        return ABNORMAL_CLASS_NAMES[base_class_id]

    return BASE_CLASS_NAMES[base_class_id]


def map_abnormality_batch(
    base_class_ids,
    abnormality_flags,
):

    if len(base_class_ids) != len(abnormality_flags):
        raise ValueError(
            "Base class IDs and abnormality flags must have equal lengths."
        )

    return [
        map_abnormality(
            int(class_id),
            bool(flag),
        )
        for class_id, flag in zip(
            base_class_ids,
            abnormality_flags,
        )
    ]
