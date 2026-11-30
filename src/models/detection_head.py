"""
NormYOLO: Three-Scale Detection Heads

Base detector classes:
0 = RBC
1 = WBC
2 = PL

Output channels:
4 bounding-box values + 1 objectness value + 3 class scores.
"""

import torch
import torch.nn as nn


class DetectionHead(nn.Module):

    def __init__(
        self,
        in_channels=128,
        num_classes=3,
        hidden_channels=128
    ):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                in_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(hidden_channels),

            nn.SiLU(inplace=True)

        )

        self.prediction = nn.Conv2d(
            hidden_channels,
            5 + num_classes,
            kernel_size=1
        )

    def forward(self, x):

        x = self.features(x)

        x = self.prediction(x)

        return x


class MultiScaleDetectionHeads(nn.Module):

    def __init__(
        self,
        in_channels=128,
        num_classes=3
    ):

        super().__init__()

        self.small_head = DetectionHead(
            in_channels,
            num_classes
        )

        self.medium_head = DetectionHead(
            in_channels,
            num_classes
        )

        self.large_head = DetectionHead(
            in_channels,
            num_classes
        )

    def forward(self, features):

        p3, p4, p5 = features

        small = self.small_head(p3)

        medium = self.medium_head(p4)

        large = self.large_head(p5)

        return {
            "small": small,
            "medium": medium,
            "large": large
        }