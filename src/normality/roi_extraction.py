"""
NormYOLO: ROI-Aligned Feature Extraction
"""

import torch

from torchvision.ops import roi_align


def extract_roi_features(
    feature_map,
    boxes_xyxy,
    batch_indices,
    output_size=(1, 1),
    spatial_scale=1.0,
    sampling_ratio=-1,
    aligned=True
):

    if feature_map.ndim != 4:

        raise ValueError(
            "Feature map must have shape (B,C,H,W)."
        )

    boxes = torch.as_tensor(
        boxes_xyxy,
        dtype=feature_map.dtype,
        device=feature_map.device
    ).reshape(-1, 4)

    batch_indices = torch.as_tensor(
        batch_indices,
        dtype=torch.int64,
        device=feature_map.device
    ).reshape(-1)

    if len(boxes) != len(batch_indices):

        raise ValueError(
            "Each bounding box requires one batch index."
        )

    if len(boxes) == 0:

        return feature_map.new_empty(
            (
                0,
                feature_map.shape[1],
                output_size[0],
                output_size[1]
            )
        )

    rois = torch.cat(
        [
            batch_indices[:, None].to(boxes.dtype),
            boxes
        ],
        dim=1
    )

    roi_features = roi_align(
        input=feature_map,
        boxes=rois,
        output_size=output_size,
        spatial_scale=spatial_scale,
        sampling_ratio=sampling_ratio,
        aligned=aligned
    )

    return roi_features