"""
NormYOLO validation utilities.

Decoded prediction format:
    [
        {
            "boxes": Tensor [N, 4],   # xyxy pixel coordinates
            "scores": Tensor [N],
            "labels": Tensor [N],     # 0=RBC, 1=WBC, 2=PL
        },
        ...
    ]

Ground-truth format:
    [
        {
            "boxes": Tensor [M, 4],   # xyxy pixel coordinates
            "labels": Tensor [M],
        },
        ...
    ]
"""

from typing import Dict, List

import torch

from src.evaluation.detection_metrics import (
    calculate_detection_metrics,
)


@torch.no_grad()
def validate_detector(
    model,
    data_loader,
    device,
    decode_fn=None,
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> Dict:

    model.eval()

    all_predictions = []
    all_targets = []

    for batch in data_loader:

        images = batch["image"].to(device)

        raw_outputs = model(images)

        if decode_fn is None:
            raise RuntimeError(
                "A detector-specific decode_fn is required. "
                "The current provisional detection head returns raw "
                "feature maps, not final bounding-box detections."
            )

        predictions = decode_fn(
            raw_outputs,
            confidence_threshold=confidence_threshold,
        )

        if len(predictions) != len(batch["targets"]):
            raise ValueError(
                "Prediction and target batch sizes do not match."
            )

        for prediction, target in zip(
            predictions,
            batch["targets"],
        ):

            all_predictions.append({
                "boxes": prediction["boxes"].detach().cpu(),
                "scores": prediction["scores"].detach().cpu(),
                "labels": prediction["labels"].detach().cpu(),
            })

            all_targets.append({
                "boxes": target["boxes"].detach().cpu(),
                "labels": target["labels"].detach().cpu(),
            })

    metrics = calculate_detection_metrics(
        all_predictions,
        all_targets,
        iou_threshold=iou_threshold,
    )

    return metrics
