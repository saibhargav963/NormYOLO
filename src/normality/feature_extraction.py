"""
NormYOLO: Cell-Wise Feature Embedding
"""

import torch
import torch.nn as nn


class ROIEmbedding(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(
            output_size=(1, 1)
        )

    def forward(self, roi_features):

        if roi_features.ndim != 4:

            raise ValueError(
                "Expected ROI features with shape (N,C,H,W)."
            )

        pooled = self.pool(
            roi_features
        )

        embeddings = pooled.flatten(
            start_dim=1
        )

        return embeddings