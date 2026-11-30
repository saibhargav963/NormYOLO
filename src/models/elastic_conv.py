"""
NormYOLO: Elastic Convolution Block

The manuscript specifies five elastic convolution blocks but does not
fully define their internal convolution operations.

This implementation provides the required input/output dimensions.
The internal operator must be verified against the original Elastic YOLO
implementation before claiming exact architectural reproduction.
"""

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1
    ):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            bias=False
        )

        self.bn = nn.BatchNorm2d(out_channels)

        self.activation = nn.SiLU(inplace=True)

    def forward(self, x):

        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)

        return x


class ElasticConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=2
    ):
        super().__init__()

        self.block = nn.Sequential(

            ConvBNAct(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=stride
            ),

            ConvBNAct(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1
            )

        )

    def forward(self, x):

        return self.block(x)