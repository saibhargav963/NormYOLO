"""
Build class-conditional normal references for NormYOLO.

Run:
    python scripts/build_normality.py

Input:
    TXL-PBC training images and labels.
    Trained NormYOLO checkpoint.

Output:
    weights/normal_reference.pth

The three references correspond to:
    0 = RBC
    1 = WBC
    2 = PL

Only normal training cells should be used.
Do not use ASH Image Bank images here.
"""

import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath("."))

from src.models.normyolo import NormYOLO
from src.data.dataset import (
    BloodCellDataset,
    detection_collate_fn,
)
from src.normality.roi_extraction import extract_rois
from src.normality.feature_extraction import extract_feature_vectors
from src.normality.normal_reference import (
    NormalReference,
    save_normal_reference,
)
from src.utils.checkpoint import load_checkpoint
from src.utils.logger import create_logger


def main():

    with open(
        "configs/default.yaml",
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    logger = create_logger(
        name="NormYOLO_Normality",
        log_dir="outputs/logs",
        filename="normality.log",
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = NormYOLO().to(device)

    load_checkpoint(
        "weights/best_checkpoint.pth",
        model,
        device=device,
    )

    model.eval()

    dataset_root = config.get(
        "dataset_root",
        "datasets/TXL-PBC",
    )

    dataset = BloodCellDataset(
        image_dir=os.path.join(
            dataset_root,
            "images",
            "train",
        ),
        label_dir=os.path.join(
            dataset_root,
            "labels",
            "train",
        ),
        image_size=config.get("image_size", 256),
        augment=False,
    )

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=config.get("workers", 4),
        collate_fn=detection_collate_fn,
    )

    feature_storage = {
        0: [],
        1: [],
        2: [],
    }

    # The feature level and spatial scale must be verified
    # against the selected fused feature map.
    feature_level = config.get(
        "normality_feature_level",
        "medium",
    )

    spatial_scale = config.get(
        "normality_spatial_scale",
        None,
    )

    if spatial_scale is None:
        raise ValueError(
            "Set normality_spatial_scale according to the chosen "
            "feature map and image-coordinate system."
        )

    with torch.no_grad():

        for batch in loader:

            images = batch["image"].to(device)

            outputs = model(
                images,
                return_features=True,
            )

            feature_map = outputs["features"].get(
                feature_level
            )

            if feature_map is None:
                raise KeyError(
                    f"Feature level {feature_level} is unavailable."
                )

            for batch_index, target in enumerate(
                batch["targets"]
            ):

                boxes = target["boxes"].to(device)
                labels = target["labels"].to(device)

                if boxes.numel() == 0:
                    continue

                # Dataset boxes are normalized xywh.
                # Convert to xyxy pixel coordinates.
                height = images.shape[-2]
                width = images.shape[-1]

                x_center = boxes[:, 0] * width
                y_center = boxes[:, 1] * height
                box_width = boxes[:, 2] * width
                box_height = boxes[:, 3] * height

                x1 = x_center - box_width / 2
                y1 = y_center - box_height / 2
                x2 = x_center + box_width / 2
                y2 = y_center + box_height / 2

                boxes_xyxy = torch.stack(
                    [x1, y1, x2, y2],
                    dim=1,
                )

                batch_indices = torch.full(
                    (len(boxes_xyxy),),
                    batch_index,
                    dtype=torch.long,
                    device=device,
                )

                roi_features = extract_rois(
                    feature_map,
                    boxes_xyxy,
                    batch_indices,
                    spatial_scale=float(spatial_scale),
                )

                vectors = extract_feature_vectors(
                    roi_features
                )

                for vector, class_id in zip(
                    vectors,
                    labels,
                ):

                    class_id = int(class_id.item())

                    if class_id not in feature_storage:
                        raise ValueError(
                            "Unexpected cell class in training labels."
                        )

                    feature_storage[class_id].append(
                        vector.detach().cpu()
                    )

    references = {}

    for class_id in range(3):

        if len(feature_storage[class_id]) < 2:
            raise RuntimeError(
                f"Insufficient normal samples for class {class_id}."
            )

        features = torch.stack(
            feature_storage[class_id],
            dim=0,
        )

        mean = features.mean(dim=0)

        covariance = torch.cov(
            features.T,
        )

        references[class_id] = NormalReference(
            mean=mean,
            covariance=covariance,
        )

        logger.info(
            "Class %d reference constructed using %d feature vectors.",
            class_id,
            len(features),
        )

    os.makedirs(
        "weights",
        exist_ok=True,
    )

    output_path = os.path.join(
        "weights",
        "normal_reference.pth",
    )

    save_normal_reference(
        references,
        output_path,
    )

    logger.info(
        "Normal references saved to %s",
        output_path,
    )


if __name__ == "__main__":
    main()
