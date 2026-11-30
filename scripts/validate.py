"""
NormYOLO detection validation.

Run:
    python scripts/validate.py --split val

For final held-out detection evaluation:
    python scripts/validate.py --split test

The decoder must return:
    boxes:  [N, 4] xyxy pixel coordinates
    scores: [N]
    labels: [N] with values 0, 1, 2
"""

import argparse
import importlib
import json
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
from src.training.validator import validate_detector
from src.utils.checkpoint import load_checkpoint
from src.utils.logger import create_logger


def load_callable(path):

    if not path or ":" not in path:
        raise ValueError(
            "Provide decoder using module:function notation."
        )

    module_name, function_name = path.split(":", 1)

    module = importlib.import_module(module_name)

    return getattr(
        module,
        function_name,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        default="weights/best_checkpoint.pth",
    )

    parser.add_argument(
        "--split",
        choices=["val", "test"],
        default="val",
    )

    parser.add_argument(
        "--decoder",
        default=None,
    )

    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    logger = create_logger(
        name="NormYOLO_Validation",
        log_dir="outputs/logs",
        filename="validation.log",
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = NormYOLO().to(device)

    load_checkpoint(
        args.checkpoint,
        model,
        device=device,
    )

    decoder_path = (
        args.decoder
        or config.get("decoder_factory")
    )

    decoder = load_callable(
        decoder_path
    )

    dataset_root = config.get(
        "dataset_root",
        "datasets/TXL-PBC",
    )

    dataset = BloodCellDataset(
        image_dir=os.path.join(
            dataset_root,
            "images",
            args.split,
        ),
        label_dir=os.path.join(
            dataset_root,
            "labels",
            args.split,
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

    metrics = validate_detector(
        model=model,
        data_loader=loader,
        device=device,
        decode_fn=decoder,
        confidence_threshold=config.get(
            "confidence_threshold",
            0.25,
        ),
        iou_threshold=0.50,
    )

    output_dir = os.path.join(
        "results",
        args.split,
    )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    output_path = os.path.join(
        output_dir,
        "detection_metrics.json",
    )

    with open(
        output_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
            default=float,
        )

    logger.info(
        "Validation results saved to %s",
        output_path,
    )

    for key, value in metrics.items():

        if key != "per_class":
            logger.info(
                "%s: %s",
                key,
                value,
            )


if __name__ == "__main__":
    main()
