"""
NormYOLO detector training entry point.

Run from the project root:

    python scripts/train.py

A detector-specific loss function must be supplied through the
configuration or command-line argument.

The detector predicts only:
    0 = RBC
    1 = WBC
    2 = PL

Abnormal labels are not detector training classes.
"""

import argparse
import importlib
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(
    0,
    os.path.abspath("."),
)

from src.models.normyolo import NormYOLO
from src.data.dataset import (
    BloodCellDataset,
    detection_collate_fn,
)
from src.training.trainer import Trainer
from src.utils.seed import set_seed
from src.utils.logger import create_logger


def load_config(path):

    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_callable(path):

    """
    Load a Python function using module:function notation.

    Example:
        project_losses.yolo_loss:create_loss
    """

    if not path or ":" not in path:
        raise ValueError(
            "A valid loss function is required in module:function format."
        )

    module_name, function_name = path.split(":", 1)

    module = importlib.import_module(module_name)

    function = getattr(
        module,
        function_name,
    )

    if not callable(function):
        raise TypeError(
            "The specified loss function is not callable."
        )

    return function


def main():

    parser = argparse.ArgumentParser(
        description="Train NormYOLO."
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    parser.add_argument(
        "--loss-factory",
        default=None,
        help="Detector loss factory in module:function format.",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    config = load_config(args.config)

    seed = config.get("seed", 42)
    set_seed(seed)

    logger = create_logger(
        name="NormYOLO_Training",
        log_dir="outputs/logs",
        filename="training.log",
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    logger.info("Starting NormYOLO training.")
    logger.info("Device: %s", device)

    # --------------------------------------------------
    # Dataset configuration
    # --------------------------------------------------

    dataset_root = config.get(
        "dataset_root",
        "datasets/TXL-PBC",
    )

    image_size = config.get(
        "image_size",
        256,
    )

    train_dataset = BloodCellDataset(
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
        image_size=image_size,
        augment=True,
    )

    validation_dataset = BloodCellDataset(
        image_dir=os.path.join(
            dataset_root,
            "images",
            "val",
        ),
        label_dir=os.path.join(
            dataset_root,
            "labels",
            "val",
        ),
        image_size=image_size,
        augment=False,
    )

    batch_size = config.get(
        "batch_size",
        None,
    )

    if batch_size is None:
        raise ValueError(
            "Batch size is not specified. Add the experimentally "
            "selected value to the configuration."
        )

    workers = config.get(
        "workers",
        4,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=detection_collate_fn,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=detection_collate_fn,
    )

    # --------------------------------------------------
    # Model
    # --------------------------------------------------

    model = NormYOLO().to(device)

    # --------------------------------------------------
    # Loss function
    # --------------------------------------------------

    loss_factory_path = (
        args.loss_factory
        or config.get("loss_factory")
    )

    loss_factory = load_callable(
        loss_factory_path
    )

    loss_fn = loss_factory(config)

    # --------------------------------------------------
    # Optimizer
    # --------------------------------------------------

    learning_rate = config.get(
        "learning_rate",
        None,
    )

    weight_decay = config.get(
        "weight_decay",
        None,
    )

    if learning_rate is None or weight_decay is None:
        raise ValueError(
            "Set the experimentally selected learning_rate and "
            "weight_decay in the configuration before training."
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------

    epochs = args.epochs or config.get(
        "epochs",
        100,
    )

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        loss_fn=loss_fn,
        device=device,
        output_dir="weights",
    )

    history = trainer.fit(
        train_loader=train_loader,
        validation_loader=validation_loader,
        epochs=epochs,
    )

    logger.info(
        "Training completed. Epochs: %d",
        epochs,
    )

    logger.info(
        "Training history records: %d",
        len(history),
    )


if __name__ == "__main__":
    main()
