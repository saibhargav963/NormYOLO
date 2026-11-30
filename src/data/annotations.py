"""
NormYOLO: YOLO Annotation Processing

Class mapping:
0 = RBC
1 = WBC
2 = PL
"""

from pathlib import Path

import numpy as np


NUM_CLASSES = 3


CLASS_NAMES = {
    0: "RBC",
    1: "WBC",
    2: "PL"
}


def read_yolo_label(
    label_path,
    num_classes=NUM_CLASSES
):

    label_path = Path(label_path)

    if not label_path.exists():

        raise FileNotFoundError(
            f"Label file not found: {label_path}"
        )

    content = label_path.read_text(
        encoding="utf-8"
    ).strip()

    if not content:

        return np.empty(
            (0, 5),
            dtype=np.float32
        )

    annotations = []

    for line_number, line in enumerate(
        content.splitlines(),
        start=1
    ):

        values = list(
            map(float, line.split())
        )

        if len(values) != 5:

            raise ValueError(
                f"{label_path}, line {line_number}: "
                "Expected five annotation values."
            )

        class_id = int(values[0])

        if values[0] != class_id:

            raise ValueError(
                "Class ID must be an integer."
            )

        if not 0 <= class_id < num_classes:

            raise ValueError(
                f"Invalid class ID: {class_id}"
            )

        box = values[1:]

        if any(v < 0 or v > 1 for v in box):

            raise ValueError(
                "Bounding-box coordinates must be normalized."
            )

        if box[2] <= 0 or box[3] <= 0:

            raise ValueError(
                "Bounding-box width and height must be positive."
            )

        annotations.append(
            [class_id] + box
        )

    return np.asarray(
        annotations,
        dtype=np.float32
    ).reshape(-1, 5)


def validate_yolo_boxes(
    boxes,
    num_classes=NUM_CLASSES
):

    boxes = np.asarray(
        boxes,
        dtype=np.float32
    )

    if boxes.ndim != 2 or boxes.shape[1] != 5:

        raise ValueError(
            "Expected bounding boxes with shape (N,5)."
        )

    if boxes.size == 0:

        return True

    class_ids = boxes[:, 0]

    if np.any(class_ids != np.floor(class_ids)):

        raise ValueError(
            "Class IDs must be integers."
        )

    if np.any(class_ids < 0) or np.any(class_ids >= num_classes):

        raise ValueError(
            "Invalid class IDs."
        )

    if np.any(boxes[:, 1:] < 0) or np.any(boxes[:, 1:] > 1):

        raise ValueError(
            "Coordinates must be between 0 and 1."
        )

    if np.any(boxes[:, 3:5] <= 0):

        raise ValueError(
            "Bounding-box width and height must be positive."
        )

    return True