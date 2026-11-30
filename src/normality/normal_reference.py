"""
NormYOLO: Class-Conditional Normality References

Class mapping:
0 = RBC
1 = WBC
2 = PL

For each class:
Mean vector = average normal feature vector
Covariance = unbiased sample covariance matrix
"""

from dataclasses import dataclass

import torch


@dataclass
class NormalReference:

    mean: torch.Tensor

    covariance: torch.Tensor

    count: int


def fit_normal_references(
    features_by_class
):

    references = {}

    for class_id, features in features_by_class.items():

        features = torch.as_tensor(
            features,
            dtype=torch.float64
        )

        if features.ndim != 2:

            raise ValueError(
                "Features must have shape (N,D)."
            )

        num_samples = features.shape[0]

        if num_samples < 2:

            raise ValueError(
                f"Class {class_id}: "
                "At least two normal samples are required."
            )

        if not torch.isfinite(features).all():

            raise ValueError(
                "Feature matrix contains non-finite values."
            )

        # Class-specific mean vector.

        mean = torch.mean(
            features,
            dim=0
        )

        centered = (
            features - mean
        )

        # Unbiased covariance using N-1.

        covariance = (
            centered.T @ centered
        ) / (num_samples - 1)

        references[int(class_id)] = NormalReference(
            mean=mean,
            covariance=covariance,
            count=num_samples
        )

    return references


def save_normal_references(
    references,
    save_path
):

    checkpoint = {}

    for class_id, reference in references.items():

        checkpoint[class_id] = {
            "mean": reference.mean.cpu(),
            "covariance": reference.covariance.cpu(),
            "count": reference.count
        }

    torch.save(
        checkpoint,
        save_path
    )


def load_normal_references(
    load_path,
    map_location="cpu"
):

    checkpoint = torch.load(
        load_path,
        map_location=map_location,
        weights_only=False
    )

    references = {}

    for class_id, values in checkpoint.items():

        references[int(class_id)] = NormalReference(
            mean=values["mean"],
            covariance=values["covariance"],
            count=int(values["count"])
        )

    return references