"""
NormYOLO: Elastic Feature Pyramid Network
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .elastic_conv import ConvBNAct


class ElasticFPN(nn.Module):

    def __init__(
        self,
        in_channels=(160, 320, 640),
        out_channels=128
    ):

        super().__init__()

        c3, c4, c5 = in_channels

        self.lat3 = nn.Conv2d(
            c3, out_channels, kernel_size=1
        )

        self.lat4 = nn.Conv2d(
            c4, out_channels, kernel_size=1
        )

        self.lat5 = nn.Conv2d(
            c5, out_channels, kernel_size=1
        )

        self.refine3 = ConvBNAct(
            out_channels, out_channels
        )

        self.refine4 = ConvBNAct(
            out_channels, out_channels
        )

        self.refine5 = ConvBNAct(
            out_channels, out_channels
        )

    def forward(self, features):

        c3, c4, c5 = features

        p5 = self.lat5(c5)

        p4 = self.lat4(c4)

        p4 = p4 + F.interpolate(
            p5,
            size=c4.shape[-2:],
            mode="nearest"
        )

        p3 = self.lat3(c3)

        p3 = p3 + F.interpolate(
            p4,
            size=c3.shape[-2:],
            mode="nearest"
        )

        p3 = self.refine3(p3)

        p4 = self.refine4(p4)

        p5 = self.refine5(p5)

        return p3, p4, p5