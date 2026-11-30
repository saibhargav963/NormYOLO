
"""
NormYOLO end-to-end inference pipeline.

Pipeline:
    Input image
        -> preprocessing
        -> NormYOLO detector
        -> decoded cell detections
        -> ROI-aligned feature extraction
        -> class-conditional normal reference
        -> Mahalanobis deviation
        -> threshold decision
        -> final reporting category

The detector decoder must be supplied separately because the exact
YOLO decoding and NMS implementation is not specified in the manuscript.
"""

from typing import Dict, List, Optional

import torch

from src.inference.abnormality_mapping import map_abnormality
from src.normality.mahalanobis import mahalanobis_distance
from src.normality.feature_extraction import extract_feature_vectors
from src.normality.roi_extraction import extract_rois


DEFAULT_THRESHOLDS = {
    0: 0.60,  # RBC
    1: 0.65,  # WBC
    2: 0.55,  # PL
}


class NormYOLOPredictor:

    def __init__(
        self,
        model,
        normal_reference,
        decoder,
        device="cpu",
        thresholds: Optional[Dict[int, float]] = None,
        confidence_threshold: float = 0.25,
        roi_level: str = "medium",
        roi_spatial_scale: float = 1.0,
    ):

        self.model = model
        self.normal_reference = normal_reference
        self.decoder = decoder

        self.device = torch.device(device)

        self.thresholds = (
            thresholds.copy()
            if thresholds is not None
            else DEFAULT_THRESHOLDS.copy()
        )

        self.confidence_threshold = float(
            confidence_threshold
        )

        self.roi_level = roi_level
        self.roi_spatial_scale = float(
            roi_spatial_scale
        )

        for class_id in range(3):
            if class_id not in self.thresholds:
                raise ValueError(
                    f"Missing threshold for class {class_id}."
                )

        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image_tensor: torch.Tensor) -> List[Dict]:

        if image_tensor.ndim == 3:
            image_tensor = image_tensor.unsqueeze(0)

        if image_tensor.ndim != 4:
            raise ValueError(
                "Input image must have shape [B, C, H, W]."
            )

        image_tensor = image_tensor.to(self.device)

        self.model.eval()

        outputs = self.model(
            image_tensor,
            return_features=True,
        )

        raw_predictions = outputs["predictions"]
        fused_features = outputs["features"]

        detections = self.decoder(
            raw_predictions,
            confidence_threshold=self.confidence_threshold,
        )

        if len(detections) != image_tensor.shape[0]:
            raise ValueError(
                "Decoder must return one detection dictionary per image."
            )

        feature_map = fused_features.get(
            self.roi_level
        )

        if feature_map is None:
            raise KeyError(
                f"Feature level '{self.roi_level}' not found."
            )

        results = []

        for batch_index, detection in enumerate(detections):

            boxes = detection["boxes"].to(self.device)
            scores = detection["scores"].to(self.device)
            labels = detection["labels"].to(self.device)

            if boxes.numel() == 0:

                results.append({
                    "boxes": boxes,
                    "scores": scores,
                    "base_labels": labels,
                    "deviation_scores": [],
                    "abnormality_flags": [],
                    "final_labels": [],
                })

                continue

            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError(
                    "Decoded boxes must have shape [N, 4] in xyxy format."
                )

            if not torch.isin(
                labels,
                torch.tensor(
                    [0, 1, 2],
                    device=labels.device,
                ),
            ).all():
                raise ValueError(
                    "Detector labels must be 0, 1, or 2."
                )

            batch_indices = torch.full(
                (len(boxes),),
                batch_index,
                dtype=torch.long,
                device=self.device,
            )

            roi_features = extract_rois(
                feature_map,
                boxes,
                batch_indices,
                spatial_scale=self.roi_spatial_scale,
            )

            feature_vectors = extract_feature_vectors(
                roi_features
            )

            deviation_scores = []
            abnormality_flags = []
            final_labels = []

            for feature, class_id in zip(
                feature_vectors,
                labels,
            ):

                class_id = int(class_id.item())

                reference = self.normal_reference[class_id]

                distance = mahalanobis_distance(
                    feature,
                    reference.mean.to(self.device),
                    reference.covariance.to(self.device),
                )

                distance_value = float(
                    distance.item()
                )

                threshold = self.thresholds[class_id]

                is_abnormal = (
                    distance_value > threshold
                )

                final_label = map_abnormality(
                    class_id,
                    is_abnormal,
                )

                deviation_scores.append(
                    distance_value
                )

                abnormality_flags.append(
                    bool(is_abnormal)
                )

                final_labels.append(
                    final_label
                )

            results.append({
                "boxes": boxes,
                "scores": scores,
                "base_labels": labels,
                "deviation_scores": deviation_scores,
                "abnormality_flags": abnormality_flags,
                "final_labels": final_labels,
            })

        return results
