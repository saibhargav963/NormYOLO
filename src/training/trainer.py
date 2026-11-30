"""
NormYOLO training engine.

The trainer is independent of the exact YOLO loss implementation.
A detector-specific loss function must be supplied by the user.

Expected dataset batch:
    {
        "image": Tensor [B, 3, H, W],
        "targets": list of dictionaries
    }

Each target dictionary is expected to contain:
    boxes: Tensor [N, 4], normalized xywh
    labels: Tensor [N], values 0, 1, or 2

The existing provisional NormYOLO head returns raw multi-scale maps.
A compatible custom loss function must interpret these outputs and
perform the required target assignment.
"""

import os
from typing import Callable, Dict, Optional

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.utils.checkpoint import save_checkpoint


class Trainer:

    def __init__(
        self,
        model,
        optimizer,
        loss_fn: Callable,
        device: torch.device,
        scheduler=None,
        output_dir: str = "outputs/checkpoints",
        gradient_clip: Optional[float] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.scheduler = scheduler
        self.output_dir = output_dir
        self.gradient_clip = gradient_clip

        os.makedirs(self.output_dir, exist_ok=True)

        self.best_validation_loss = float("inf")

    def _move_targets(self, targets):
        moved = []

        for target in targets:
            moved.append({
                key: value.to(self.device)
                if torch.is_tensor(value)
                else value
                for key, value in target.items()
            })

        return moved

    def train_one_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
    ) -> Dict[str, float]:

        self.model.train()

        total_loss = 0.0
        batches = 0

        progress = tqdm(
            train_loader,
            desc=f"Training epoch {epoch}",
        )

        for batch in progress:

            images = batch["image"].to(
                self.device,
                non_blocking=True,
            )

            targets = self._move_targets(batch["targets"])

            self.optimizer.zero_grad(set_to_none=True)

            predictions = self.model(images)

            loss_output = self.loss_fn(
                predictions,
                targets,
            )

            if torch.is_tensor(loss_output):
                loss = loss_output
                loss_items = {"total_loss": loss}
            elif isinstance(loss_output, dict):
                if "total_loss" in loss_output:
                    loss = loss_output["total_loss"]
                elif "loss" in loss_output:
                    loss = loss_output["loss"]
                else:
                    raise KeyError(
                        "Custom loss must return 'total_loss' or 'loss'."
                    )
                loss_items = loss_output
            else:
                raise TypeError(
                    "loss_fn must return a tensor or a dictionary."
                )

            if loss.ndim != 0:
                raise ValueError("Training loss must be scalar.")

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss detected at epoch {epoch}."
                )

            loss.backward()

            if self.gradient_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.gradient_clip,
                )

            self.optimizer.step()

            total_loss += float(loss.detach().item())
            batches += 1

            progress.set_postfix(
                loss=f"{loss.item():.5f}"
            )

        if batches == 0:
            raise RuntimeError("Training loader is empty.")

        return {
            "train_loss": total_loss / batches
        }

    @torch.no_grad()
    def validate_loss(
        self,
        validation_loader: DataLoader,
    ) -> Dict[str, float]:

        self.model.eval()

        total_loss = 0.0
        batches = 0

        for batch in tqdm(
            validation_loader,
            desc="Validation",
        ):

            images = batch["image"].to(
                self.device,
                non_blocking=True,
            )

            targets = self._move_targets(batch["targets"])

            predictions = self.model(images)

            loss_output = self.loss_fn(
                predictions,
                targets,
            )

            if torch.is_tensor(loss_output):
                loss = loss_output
            else:
                loss = loss_output.get(
                    "total_loss",
                    loss_output.get("loss"),
                )

            if loss is None:
                raise KeyError(
                    "Validation loss must contain total_loss or loss."
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite validation loss detected."
                )

            total_loss += float(loss.item())
            batches += 1

        if batches == 0:
            raise RuntimeError("Validation loader is empty.")

        return {
            "validation_loss": total_loss / batches
        }

    def fit(
        self,
        train_loader: DataLoader,
        validation_loader: DataLoader,
        epochs: int = 100,
    ):

        history = []

        for epoch in range(1, epochs + 1):

            train_metrics = self.train_one_epoch(
                train_loader,
                epoch,
            )

            validation_metrics = self.validate_loss(
                validation_loader,
            )

            if self.scheduler is not None:
                if isinstance(
                    self.scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau,
                ):
                    self.scheduler.step(
                        validation_metrics["validation_loss"]
                    )
                else:
                    self.scheduler.step()

            record = {
                "epoch": epoch,
                **train_metrics,
                **validation_metrics,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            }

            history.append(record)

            print(
                f"Epoch {epoch:03d}/{epochs} | "
                f"Train Loss: {record['train_loss']:.5f} | "
                f"Validation Loss: "
                f"{record['validation_loss']:.5f}"
            )

            save_checkpoint(
                path=os.path.join(
                    self.output_dir,
                    "last_checkpoint.pth",
                ),
                model=self.model,
                optimizer=self.optimizer,
                epoch=epoch,
                metrics=record,
            )

            if (
                validation_metrics["validation_loss"]
                < self.best_validation_loss
            ):

                self.best_validation_loss = (
                    validation_metrics["validation_loss"]
                )

                save_checkpoint(
                    path=os.path.join(
                        self.output_dir,
                        "best_checkpoint.pth",
                    ),
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=record,
                )

        return history
