"""
NormYOLO: Image Preprocessing

Input:
RGB microscopic blood-smear images.

Output:
Float tensor of shape (3, 256, 256).
"""

from pathlib import Path

import numpy as np
import torch

from PIL import Image


IMAGE_SIZE = (256, 256)


def load_rgb_image(image_path):

    image_path = Path(image_path)

    if not image_path.exists():

        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    with Image.open(image_path) as image:

        image = image.convert("RGB")

    return image


def resize_image(
    image,
    size=IMAGE_SIZE
):

    height, width = size

    image = image.resize(
        (width, height),
        resample=Image.Resampling.BILINEAR
    )

    return image


def image_to_tensor(
    image,
    mean=None,
    std=None
):

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = image_array / 255.0

    tensor = torch.from_numpy(
        image_array
    )

    tensor = tensor.permute(
        2, 0, 1
    ).contiguous()

    if mean is not None or std is not None:

        if mean is None or std is None:

            raise ValueError(
                "Both mean and std must be supplied."
            )

        if len(mean) != 3 or len(std) != 3:

            raise ValueError(
                "Mean and std must contain three RGB values."
            )

        mean_tensor = torch.tensor(
            mean,
            dtype=tensor.dtype
        ).view(3, 1, 1)

        std_tensor = torch.tensor(
            std,
            dtype=tensor.dtype
        ).view(3, 1, 1)

        if torch.any(std_tensor <= 0):

            raise ValueError(
                "Standard deviation must be positive."
            )

        tensor = (
            tensor - mean_tensor
        ) / std_tensor

    return tensor