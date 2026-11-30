
"""
NormYOLO model checkpoint utilities.
"""

import os

import torch


def save_checkpoint(
    path,
    model,
    optimizer=None,
    epoch=None,
    metrics=None,
    scheduler=None,
):

    os.makedirs(
        os.path.dirname(path) or ".",
        exist_ok=True,
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "metrics": metrics or {},
    }

    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = (
            optimizer.state_dict()
        )

    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = (
            scheduler.state_dict()
        )

    torch.save(
        checkpoint,
        path,
    )

    return path


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    device="cpu",
    strict=True,
):

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain model_state_dict."
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=strict,
    )

    if (
        optimizer is not None
        and "optimizer_state_dict" in checkpoint
    ):

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if (
        scheduler is not None
        and "scheduler_state_dict" in checkpoint
    ):

        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    return {
        "epoch": checkpoint.get("epoch"),
        "metrics": checkpoint.get("metrics", {}),
        "checkpoint": checkpoint,
    }
