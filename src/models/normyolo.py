"""
NormYOLO: Complete Detection Architecture Assembly

Five-stage backbone
        |
        v
Elastic FPN
        |
        v
PANet
        |
        v
Three Detection Heads
        |
        v
RBC / WBC / PL Predictions
"""

import torch
import torch.nn as nn

from .backbone import ElasticBackbone
from .elastic_fpn import ElasticFPN
from .panet import PANet
from .detection_head import MultiScaleDetectionHeads


class NormYOLO(nn.Module):

    def __init__(
        self,
        num_classes=3,
        neck_channels=128
    ):

        super().__init__()

        if num_classes != 3:

            raise ValueError(
                "NormYOLO uses three detector classes: "
                "RBC, WBC and PL."
            )

        self.backbone = ElasticBackbone()

        self.fpn = ElasticFPN(
            in_channels=(160, 320, 640),
            out_channels=neck_channels
        )

        self.panet = PANet(
            channels=neck_channels
        )

        self.detection_heads = MultiScaleDetectionHeads(
            in_channels=neck_channels,
            num_classes=num_classes
        )

    def forward(
        self,
        images,
        return_features=False
    ):

        backbone_features = self.backbone(images)

        pyramid_features = self.fpn(
            backbone_features
        )

        fused_features = self.panet(
            pyramid_features
        )

        predictions = self.detection_heads(
            fused_features
        )

        if return_features:

            return {
                "predictions": predictions,
                "features": fused_features
            }

        return predictions