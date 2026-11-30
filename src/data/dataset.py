"""
NormYOLO: TXL-PBC Dataset Loader
"""

from pathlib import Path

import torch

from torch.utils.data import Dataset

from .annotations import read_yolo_label

from .preprocessing import (
    load_rgb_image,
    resize_image,
    image_to_tensor
)


class TXLPBCDataset(Dataset):

    def __init__(
        self,
        root,
        split="train",
        image_size=(256, 256),
        augment=None,
        mean=None,
        std=None
    ):

        if split not in ["train", "val", "test"]:

            raise ValueError(
                "Split must be train, val, or test."
            )

        self.root = Path(root)

        self.split = split

        self.image_dir = (
            self.root / "images" / split
        )

        self.label_dir = (
            self.root / "labels" / split
        )

        if not self.image_dir.is_dir():

            raise FileNotFoundError(
                self.image_dir
            )

        if not self.label_dir.is_dir():

            raise FileNotFoundError(
                self.label_dir
            )

        self.image_size = image_size

        self.augment = (
            augment if split == "train" else None
        )

        self.mean = mean

        self.std = std

        valid_extensions = {
            ".jpg",
            ".jpeg",
            ".png",
            ".bmp",
            ".tif",
            ".tiff"
        }

        self.images = sorted(
            [
                path
                for path in self.image_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in valid_extensions
            ]
        )

        if len(self.images) == 0:

            raise RuntimeError(
                f"No images found in {self.image_dir}"
            )

    def __len__(self):

        return len(self.images)

    def __getitem__(self, index):

        image_path = self.images[index]

        label_path = (
            self.label_dir /
            (image_path.stem + ".txt")
        )

        image = load_rgb_image(
            image_path
        )

        original_size = image.size

        boxes = read_yolo_label(
            label_path
        )

        image = resize_image(
            image,
            self.image_size
        )

        if self.augment is not None:

            image, boxes = self.augment(
                image,
                boxes
            )

        image_tensor = image_to_tensor(
            image,
            self.mean,
            self.std
        )

        boxes_tensor = torch.as_tensor(
            boxes,
            dtype=torch.float32
        )

        return {
            "image": image_tensor,
            "boxes": boxes_tensor,
            "image_id": image_path.stem,
            "image_path": str(image_path),
            "original_size": original_size
        }


def detection_collate_fn(batch):

    images = torch.stack(
        [
            item["image"]
            for item in batch
        ],
        dim=0
    )

    targets = [
        item["boxes"]
        for item in batch
    ]

    return {
        "images": images,
        "targets": targets,
        "image_ids": [
            item["image_id"]
            for item in batch
        ],
        "image_paths": [
            item["image_path"]
            for item in batch
        ],
        "original_sizes": [
            item["original_size"]
            for item in batch
        ]
    }