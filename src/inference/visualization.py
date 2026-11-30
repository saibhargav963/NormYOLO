
"""
NormYOLO prediction visualization.

Displays:
    Bounding box
    Final reporting category
    Detector confidence
    Mahalanobis deviation score

Input image:
    RGB NumPy array, shape [H, W, 3]

Prediction boxes:
    xyxy pixel coordinates
"""

import os

import cv2
import numpy as np


CATEGORY_COLORS = {
    "RBC": (40, 160, 40),
    "WBC": (220, 120, 30),
    "PL": (40, 130, 220),
    "ARBC": (40, 40, 220),
    "AWBC": (180, 40, 180),
    "APL": (30, 170, 180),
}


def draw_predictions(
    image,
    prediction,
    show_confidence=True,
    show_deviation=True,
):

    if not isinstance(image, np.ndarray):
        raise TypeError(
            "Image must be a NumPy array."
        )

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            "Image must have shape [H, W, 3]."
        )

    output = image.copy()

    boxes = prediction["boxes"]
    scores = prediction["scores"]
    labels = prediction["final_labels"]
    deviations = prediction["deviation_scores"]

    if hasattr(boxes, "detach"):
        boxes = boxes.detach().cpu().numpy()

    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()

    for index, (box, label) in enumerate(
        zip(boxes, labels)
    ):

        x1, y1, x2, y2 = [
            int(round(value))
            for value in box
        ]

        color = CATEGORY_COLORS.get(
            label,
            (255, 255, 255),
        )

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            color,
            thickness=2,
        )

        text_parts = [label]

        if show_confidence:
            text_parts.append(
                f"Conf:{float(scores[index]):.2f}"
            )

        if show_deviation:
            text_parts.append(
                f"D:{float(deviations[index]):.3f}"
            )

        text = " | ".join(text_parts)

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.48
        thickness = 1

        (text_width, text_height), baseline = (
            cv2.getTextSize(
                text,
                font,
                font_scale,
                thickness,
            )
        )

        text_y = max(
            y1 - 7,
            text_height + 5,
        )

        cv2.rectangle(
            output,
            (x1, text_y - text_height - 5),
            (x1 + text_width + 5, text_y + baseline),
            color,
            thickness=-1,
        )

        cv2.putText(
            output,
            text,
            (x1 + 2, text_y - 2),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    return output


def save_prediction_image(
    image,
    prediction,
    output_path,
):

    output = draw_predictions(
        image,
        prediction,
    )

    os.makedirs(
        os.path.dirname(output_path) or ".",
        exist_ok=True,
    )

    # OpenCV writes BGR images.
    output_bgr = cv2.cvtColor(
        output,
        cv2.COLOR_RGB2BGR,
    )

    success = cv2.imwrite(
        output_path,
        output_bgr,
    )

    if not success:
        raise IOError(
            f"Could not save prediction image: {output_path}"
        )

    return output_path
