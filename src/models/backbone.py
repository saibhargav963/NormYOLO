"""
NormYOLO: Five-Stage Elastic Convolution Backbone
"""

import torch
import torch.nn as nn

from .elastic_conv import ElasticConvBlock


class ElasticBackbone(nn.Module):

    def __init__(self, in_channels=3):

        super().__init__()

        self.block1 = ElasticConvBlock(
            in_channels=3,
            out_channels=48,
            stride=2
        )

        self.block2 = ElasticConvBlock(
            in_channels=48,
            out_channels=96,
            stride=2
        )

        self.block3 = ElasticConvBlock(
            in_channels=96,
            out_channels=160,
            stride=2
        )

        self.block4 = ElasticConvBlock(
            in_channels=160,
            out_channels=320,
            stride=2
        )

        self.block5 = ElasticConvBlock(
            in_channels=320,
            out_channels=640,
            stride=2
        )

    def forward(self, x):

        x = self.block1(x)

        x = self.block2(x)

        c3 = self.block3(x)

        c4 = self.block4(c3)

        c5 = self.block5(c4)

        return c3, c4, c5