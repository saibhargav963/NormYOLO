"""
NormYOLO object-detection metrics.

Classes:
    0 = RBC
    1 = WBC
    2 = PL

Metrics:
    Precision
    Recall
    AP@0.5
    mAP@0.5
    mAP@0.5:0.95

Input boxes must use xyxy pixel coordinates.
"""

from typing import Dict, List

import numpy as np
import torch


CLASS_NAMES = {
    0: "RBC",
    1: "WBC",
    2: "PL",
}


def box_iou(box1: torch.Tensor, box2: torch.Tensor):
    if box1.numel() == 0 or box2.numel() == 0:
        return torch.zeros(
            (box1.shape[0], box2.shape[0]),
            dtype=torch.float32,
        )

    x1 = torch.maximum(
        box1[:, None, 0],
        box2[None, :, 0],
    )

    y1 = torch.maximum(
        box1[:, None, 1],
        box2[None, :, 1],
    )

    x2 = torch.minimum(
        box1[:, None, 2],
        box2[None, :, 2],
    )

    y2 = torch.minimum(
        box1[:, None, 3],
        box2[None, :, 3],
    )

    intersection = (
        (x2 - x1).clamp(min=0)
        * (y2 - y1).clamp(min=0)
    )

    area1 = (
        (box1[:, 2] - box1[:, 0]).clamp(min=0)
        * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    )

    area2 = (
        (box2[:, 2] - box2[:, 0]).clamp(min=0)
        * (box2[:, 3] - box2[:, 1]).clamp(min=0)
    )

    union = (
        area1[:, None]
        + area2[None, :]
        - intersection
    )

    return intersection / union.clamp(min=1e-9)


def _average_precision(recall, precision):
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0]))

    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(
            precision[i],
            precision[i + 1],
        )

    indices = np.where(
        recall[1:] != recall[:-1]
    )[0]

    return float(
        np.sum(
            (recall[indices + 1] - recall[indices])
            * precision[indices + 1]
        )
    )


def evaluate_class(
    predictions,
    targets,
    class_id: int,
    iou_threshold: float,
):

    records = []
    total_ground_truth = 0

    matched = {}

    for image_index, (pred, target) in enumerate(
        zip(predictions, targets)
    ):

        pred_mask = pred["labels"] == class_id
        target_mask = target["labels"] == class_id

        pred_boxes = pred["boxes"][pred_mask]
        pred_scores = pred["scores"][pred_mask]

        target_boxes = target["boxes"][target_mask]

        total_ground_truth += len(target_boxes)

        matched[image_index] = torch.zeros(
            len(target_boxes),
            dtype=torch.bool,
        )

        for j in range(len(pred_boxes)):
            records.append({
                "image_index": image_index,
                "box": pred_boxes[j],
                "score": float(pred_scores[j]),
            })

    records.sort(
        key=lambda x: x["score"],
        reverse=True,
    )

    true_positives = []
    false_positives = []

    for record in records:

        image_index = record["image_index"]

        target_boxes = targets[image_index]["boxes"]
        target_labels = targets[image_index]["labels"]

        target_boxes = target_boxes[
            target_labels == class_id
        ]

        if len(target_boxes) == 0:
            true_positives.append(0)
            false_positives.append(1)
            continue

        ious = box_iou(
            record["box"].reshape(1, 4),
            target_boxes,
        )[0]

        best_index = int(torch.argmax(ious))
        best_iou = float(ious[best_index])

        if (
            best_iou >= iou_threshold
            and not matched[image_index][best_index]
        ):
            true_positives.append(1)
            false_positives.append(0)

            matched[image_index][best_index] = True
        else:
            true_positives.append(0)
            false_positives.append(1)

    if total_ground_truth == 0:
        return {
            "precision": float("nan"),
            "recall": float("nan"),
            "ap": float("nan"),
            "ground_truth": 0,
            "predictions": len(records),
        }

    if len(records) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap": 0.0,
            "ground_truth": total_ground_truth,
            "predictions": 0,
        }

    tp = np.cumsum(true_positives)
    fp = np.cumsum(false_positives)

    recall = tp / max(total_ground_truth, 1)
    precision = tp / np.maximum(tp + fp, 1)

    ap = _average_precision(
        recall,
        precision,
    )

    return {
        "precision": float(precision[-1]),
        "recall": float(recall[-1]),
        "ap": ap,
        "ground_truth": total_ground_truth,
        "predictions": len(records),
    }


def calculate_detection_metrics(
    predictions: List[Dict],
    targets: List[Dict],
    iou_threshold: float = 0.50,
) -> Dict:

    if len(predictions) != len(targets):
        raise ValueError(
            "Predictions and targets must have equal lengths."
        )

    class_results = {}

    for class_id, class_name in CLASS_NAMES.items():

        class_results[class_name] = evaluate_class(
            predictions,
            targets,
            class_id,
            iou_threshold,
        )

    valid_ap = [
        value["ap"]
        for value in class_results.values()
        if np.isfinite(value["ap"])
    ]

    valid_precision = [
        value["precision"]
        for value in class_results.values()
        if np.isfinite(value["precision"])
    ]

    valid_recall = [
        value["recall"]
        for value in class_results.values()
        if np.isfinite(value["recall"])
    ]

    return {
        "precision": float(np.mean(valid_precision))
        if valid_precision else float("nan"),

        "recall": float(np.mean(valid_recall))
        if valid_recall else float("nan"),

        "mAP@0.5": float(np.mean(valid_ap))
        if valid_ap else float("nan"),

        "per_class": class_results,
    }


def calculate_map_50_95(
    predictions,
    targets,
):
    """
    Calculate mAP over IoU thresholds 0.50 to 0.95.
    """

    thresholds = np.arange(
        0.50,
        0.96,
        0.05,
    )

    results = {}

    for threshold in thresholds:

        results[f"{threshold:.2f}"] = (
            calculate_detection_metrics(
                predictions,
                targets,
                iou_threshold=float(threshold),
            )
        )

    map_values = [
        result["mAP@0.5"]
        for result in results.values()
        if np.isfinite(result["mAP@0.5"])
    ]

    return {
        "mAP@0.5:0.95": float(np.mean(map_values))
        if map_values else float("nan"),
        "threshold_results": results,
    }
