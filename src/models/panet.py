"""
NormYOLO: Path Aggregation Network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elastic_conv import ConvBNAct


class PANet(nn.Module):

    def __init__(self, channels=128):

        super().__init__()

        self.down3 = ConvBNAct(
            channels,
            channels,
            kernel_size=3,
            stride=2
        )

        self.down4 = ConvBNAct(
            channels,
            channels,
            kernel_size=3,
            stride=2
        )

        self.refine4 = ConvBNAct(
            channels,
            channels
        )

        self.refine5 = ConvBNAct(
            channels,
            channels
        )

    def forward(self, features):

        p3, p4, p5 = features

        n4 = self.down3(p3)

        if n4.shape[-2:] != p4.shape[-2:]:

            n4 = F.interpolate(
                n4,
                size=p4.shape[-2:],
                mode="nearest"
            )

        n4 = self.refine4(p4 + n4)

        n5 = self.down4(n4)

        if n5.shape[-2:] != p5.shape[-2:]:

            n5 = F.interpolate(
                n5,
                size=p5.shape[-2:],
                mode="nearest"
            )

        n5 = self.refine5(p5 + n5)

        return p3, n4, n5