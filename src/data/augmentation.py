"""
NormYOLO: Geometric Data Augmentation

Paper-specified transformations:
1. Scaling: 0.9 to 1.1
2. Translation: +/- 0.1 of image dimensions
3. Rotation: +/- 15 degrees

Bounding boxes are transformed together with the images.
"""

import random

import numpy as np

from PIL import Image


class GeometricAugment:

    def __init__(
        self,
        rotation_degrees=15,
        scale_range=(0.9, 1.1),
        translation_fraction=0.1,
        probability=1.0
    ):

        self.rotation_degrees = rotation_degrees

        self.scale_range = scale_range

        self.translation_fraction = translation_fraction

        self.probability = probability

    def __call__(
        self,
        image,
        boxes
    ):

        boxes = np.asarray(
            boxes,
            dtype=np.float32
        ).reshape(-1, 5)

        if random.random() > self.probability:

            return image, boxes

        width, height = image.size

        angle = random.uniform(
            -self.rotation_degrees,
            self.rotation_degrees
        )

        scale = random.uniform(
            self.scale_range[0],
            self.scale_range[1]
        )

        tx = random.uniform(
            -self.translation_fraction,
            self.translation_fraction
        ) * width

        ty = random.uniform(
            -self.translation_fraction,
            self.translation_fraction
        ) * height

        center_x = width / 2.0

        center_y = height / 2.0

        theta = np.deg2rad(angle)

        cos_a = np.cos(theta)

        sin_a = np.sin(theta)

        # Forward transformation for bounding-box coordinates.

        matrix = scale * np.array(
            [
                [cos_a, -sin_a],
                [sin_a, cos_a]
            ],
            dtype=np.float32
        )

        # PIL requires inverse mapping from output to input.
        inverse_theta = -theta

        a = np.cos(inverse_theta) / scale

        b = -np.sin(inverse_theta) / scale

        d = np.sin(inverse_theta) / scale

        e = np.cos(inverse_theta) / scale

        c = (
            center_x
            - a * (center_x + tx)
            - b * (center_y + ty)
        )

        f = (
            center_y
            - d * (center_x + tx)
            - e * (center_y + ty)
        )

        transformed_image = image.transform(
            (width, height),
            Image.Transform.AFFINE,
            (a, b, c, d, e, f),
            resample=Image.Resampling.BILINEAR,
            fillcolor=(0, 0, 0)
        )

        if len(boxes) == 0:

            return transformed_image, boxes

        cls = boxes[:, 0]

        xc = boxes[:, 1] * width

        yc = boxes[:, 2] * height

        bw = boxes[:, 3] * width

        bh = boxes[:, 4] * height

        x1 = xc - bw / 2

        x2 = xc + bw / 2

        y1 = yc - bh / 2

        y2 = yc + bh / 2

        corners = np.stack(
            [
                np.stack([x1, y1], axis=1),
                np.stack([x2, y1], axis=1),
                np.stack([x1, y2], axis=1),
                np.stack([x2, y2], axis=1)
            ],
            axis=1
        )

        transformed_corners = (
            corners - np.array(
                [center_x, center_y],
                dtype=np.float32
            )
        ) @ matrix.T

        transformed_corners += np.array(
            [center_x + tx, center_y + ty],
            dtype=np.float32
        )

        new_x1 = np.clip(
            transformed_corners[:, :, 0].min(axis=1),
            0,
            width
        )

        new_y1 = np.clip(
            transformed_corners[:, :, 1].min(axis=1),
            0,
            height
        )

        new_x2 = np.clip(
            transformed_corners[:, :, 0].max(axis=1),
            0,
            width
        )

        new_y2 = np.clip(
            transformed_corners[:, :, 1].max(axis=1),
            0,
            height
        )

        valid = (
            (new_x2 > new_x1)
            & (new_y2 > new_y1)
        )

        new_x1 = new_x1[valid]

        new_y1 = new_y1[valid]

        new_x2 = new_x2[valid]

        new_y2 = new_y2[valid]

        cls = cls[valid]

        new_xc = (
            (new_x1 + new_x2) / 2
        ) / width

        new_yc = (
            (new_y1 + new_y2) / 2
        ) / height

        new_bw = (
            new_x2 - new_x1
        ) / width

        new_bh = (
            new_y2 - new_y1
        ) / height

        new_boxes = np.stack(
            [
                cls,
                new_xc,
                new_yc,
                new_bw,
                new_bh
            ],
            axis=1
        ).astype(np.float32)

        return transformed_image, new_boxes