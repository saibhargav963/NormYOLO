"""
NormYOLO inference entry point.

Run:
    python scripts/infer.py --image path/to/smear.png

Required:
    weights/best_checkpoint.pth
    weights/normal_reference.pth
    weights/thresholds.json
    A compatible detector decoder

Output:
    outputs/predictions/

Final reporting categories:
    RBC, WBC, PL, ARBC, AWBC, APL
"""

import argparse
import importlib
import json
import os
import sys

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.abspath("."))

from src.models.normyolo import NormYOLO
from src.inference.predictor import NormYOLOPredictor
from src.inference.visualization import save_prediction_image
from src.inference.cell_counter import (
    count_cells_per_image,
)
from src.normality.normal_reference import (
    load_normal_reference,
)
from src.utils.checkpoint import load_checkpoint
from src.data.preprocessing import preprocess_image


def load_callable(path):

    if not path or ":" not in path:
        raise ValueError(
            "Decoder must be provided as module:function."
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
        "--image",
        required=True,
    )

    parser.add_argument(
        "--config",
        default="configs/default.yaml",
    )

    parser.add_argument(
        "--checkpoint",
        default="weights/best_checkpoint.pth",
    )

    parser.add_argument(
        "--reference",
        default="weights/normal_reference.pth",
    )

    parser.add_argument(
        "--thresholds",
        default="weights/thresholds.json",
    )

    parser.add_argument(
        "--decoder",
        default=None,
    )

    args = parser.parse_args()

    with open(
        args.config,
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # --------------------------------------------------
    # Load model
    # --------------------------------------------------

    model = NormYOLO().to(device)

    load_checkpoint(
        args.checkpoint,
        model,
        device=device,
    )

    # --------------------------------------------------
    # Load normal references
    # --------------------------------------------------

    references = load_normal_reference(
        args.reference,
        map_location=device,
    )

    # --------------------------------------------------
    # Load thresholds
    # --------------------------------------------------

    with open(
        args.thresholds,
        "r",
        encoding="utf-8",
    ) as file:

        threshold_data = json.load(file)

    threshold_names = threshold_data["thresholds"]

    thresholds = {
        0: float(threshold_names["RBC"]),
        1: float(threshold_names["WBC"]),
        2: float(threshold_names["PL"]),
    }

    # --------------------------------------------------
    # Load detector decoder
    # --------------------------------------------------

    decoder_path = (
        args.decoder
        or config.get("decoder_factory")
    )

    decoder = load_callable(
        decoder_path
    )

    # --------------------------------------------------
    # Initialize predictor
    # --------------------------------------------------

    predictor = NormYOLOPredictor(
        model=model,
        normal_reference=references,
        decoder=decoder,
        device=device,
        thresholds=thresholds,
        confidence_threshold=config.get(
            "confidence_threshold",
            0.25,
        ),
        roi_level=config.get(
            "normality_feature_level",
            "medium",
        ),
        roi_spatial_scale=config.get(
            "normality_spatial_scale",
            1.0,
        ),
    )

    # --------------------------------------------------
    # Read and preprocess image
    # --------------------------------------------------

    if not os.path.isfile(args.image):
        raise FileNotFoundError(args.image)

    image_bgr = cv2.imread(args.image)

    if image_bgr is None:
        raise ValueError(
            "Could not read input image."
        )

    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

    image_size = config.get(
        "image_size",
        256,
    )

    input_tensor = preprocess_image(
        image_rgb,
        image_size=image_size,
    )

    if not torch.is_tensor(input_tensor):
        raise TypeError(
            "preprocess_image must return a PyTorch tensor."
        )

    if input_tensor.ndim == 3:
        input_tensor = input_tensor.unsqueeze(0)

    # --------------------------------------------------
    # Run prediction
    # --------------------------------------------------

    predictions = predictor.predict(
        input_tensor.to(device)
    )

    prediction = predictions[0]

    # --------------------------------------------------
    # Save annotated output
    # --------------------------------------------------

    os.makedirs(
        "outputs/predictions",
        exist_ok=True,
    )

    filename = os.path.splitext(
        os.path.basename(args.image)
    )[0]

    output_path = os.path.join(
        "outputs/predictions",
        filename + "_normyolo.png",
    )

    save_prediction_image(
        image_rgb,
        prediction,
        output_path,
    )

    # --------------------------------------------------
    # Cell counts
    # --------------------------------------------------

    counts = count_cells_per_image(
        prediction
    )

    count_path = os.path.join(
        "outputs/predictions",
        filename + "_counts.json",
    )

    with open(
        count_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            counts,
            file,
            indent=4,
        )

    print("\nNormYOLO prediction completed.")
    print("Image:", output_path)
    print("\nCell counts:")

    for category, count in counts.items():
        print(f"{category}: {count}")


if __name__ == "__main__":
    main()
