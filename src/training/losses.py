"""
NormYOLO training losses.

The manuscript describes a three-class detector (RBC, WBC, PL), but does
not fully specify the exact YOLO loss, target assignment, or decoding
formulation. This module therefore provides reusable loss components.

IMPORTANT:
- These components are not claimed to reproduce an undocumented
  manuscript-specific YOLO loss.
- The trainer accepts a custom detection loss function.
- Do not use these components as a complete YOLO objective until the
  detector output and target assignment are explicitly defined.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DetectionLossComponents(nn.Module):
    """
    Reusable detection loss components.

    Expected inputs:
        box_prediction: predicted boxes, shape [N, 4]
        box_target: target boxes, shape [N, 4]
        objectness_logits: objectness logits, shape [N]
        objectness_target: binary targets, shape [N]
        class_logits: class logits, shape [N, 3]
        class_target: integer class labels, shape [N]

    These inputs must already be matched to their corresponding targets.
    This class does not perform YOLO assignment or matching.
    """

    def __init__(
        self,
        box_weight: float = 1.0,
        objectness_weight: float = 1.0,
        classification_weight: float = 1.0,
    ):
        super().__init__()

        self.box_weight = float(box_weight)
        self.objectness_weight = float(objectness_weight)
        self.classification_weight = float(classification_weight)

    @staticmethod
    def box_regression_loss(
        prediction: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if prediction.shape != target.shape:
            raise ValueError(
                "Box prediction and target shapes must match."
            )

        if prediction.numel() == 0:
            return prediction.sum() * 0.0

        return F.smooth_l1_loss(
            prediction,
            target,
            reduction="mean",
        )

    @staticmethod
    def objectness_loss(
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError(
                "Objectness logits and targets must have identical shapes."
            )

        if logits.numel() == 0:
            return logits.sum() * 0.0

        return F.binary_cross_entropy_with_logits(
            logits,
            target.float(),
        )

    @staticmethod
    def classification_loss(
        logits: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        if logits.ndim != 2 or logits.shape[1] != 3:
            raise ValueError(
                "Classification logits must have shape [N, 3] "
                "for RBC, WBC, and PL."
            )

        if target.ndim != 1:
            raise ValueError("Class targets must have shape [N].")

        if logits.shape[0] != target.shape[0]:
            raise ValueError(
                "Classification logits and targets have different sizes."
            )

        if target.numel() == 0:
            return logits.sum() * 0.0

        return F.cross_entropy(
            logits,
            target.long(),
        )

    def forward(
        self,
        box_prediction: torch.Tensor,
        box_target: torch.Tensor,
        objectness_logits: torch.Tensor,
        objectness_target: torch.Tensor,
        class_logits: torch.Tensor,
        class_target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:

        box_loss = self.box_regression_loss(
            box_prediction,
            box_target,
        )

        objectness_loss = self.objectness_loss(
            objectness_logits,
            objectness_target,
        )

        classification_loss = self.classification_loss(
            class_logits,
            class_target,
        )

        total_loss = (
            self.box_weight * box_loss
            + self.objectness_weight * objectness_loss
            + self.classification_weight * classification_loss
        )

        return {
            "total_loss": total_loss,
            "box_loss": box_loss,
            "objectness_loss": objectness_loss,
            "classification_loss": classification_loss,
        }


def validate_loss_dictionary(losses: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Validate a custom detector loss dictionary and return total loss.

    A custom loss function can return either:
        {"total_loss": tensor, ...}

    or:
        {"loss": tensor, ...}
    """

    if not isinstance(losses, dict):
        raise TypeError("Detection loss must return a dictionary.")

    if "total_loss" in losses:
        total = losses["total_loss"]
    elif "loss" in losses:
        total = losses["loss"]
    else:
        raise KeyError(
            "Loss dictionary must contain 'total_loss' or 'loss'."
        )

    if not torch.is_tensor(total):
        raise TypeError("The total loss must be a torch.Tensor.")

    if total.ndim != 0:
        raise ValueError("The total loss must be a scalar tensor.")

    if not torch.isfinite(total):
        raise FloatingPointError("Non-finite training loss detected.")

    return total
