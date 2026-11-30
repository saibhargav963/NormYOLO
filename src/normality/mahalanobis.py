"""
NormYOLO: Mahalanobis Distance

Measures the deviation of a detected cell from the normal
feature distribution of its predicted cell type.
"""

import torch


def mahalanobis_distance(
    features,
    mean,
    covariance,
    regularization=0.0
):

    features = torch.as_tensor(
        features
    )

    if features.ndim == 1:

        features = features.unsqueeze(0)

    mean = torch.as_tensor(
        mean,
        dtype=features.dtype,
        device=features.device
    )

    covariance = torch.as_tensor(
        covariance,
        dtype=features.dtype,
        device=features.device
    )

    if features.ndim != 2:

        raise ValueError(
            "Features must have shape (N,D)."
        )

    if mean.ndim != 1:

        raise ValueError(
            "Mean must have shape (D,)."
        )

    if covariance.shape != (
        mean.numel(),
        mean.numel()
    ):

        raise ValueError(
            "Covariance dimension mismatch."
        )

    if features.shape[1] != mean.numel():

        raise ValueError(
            "Feature dimension does not match reference."
        )

    if regularization < 0:

        raise ValueError(
            "Regularization cannot be negative."
        )

    # No covariance regularization is applied by default.
    # The manuscript does not report a regularization value.

    if regularization > 0:

        identity = torch.eye(
            covariance.shape[0],
            dtype=covariance.dtype,
            device=covariance.device
        )

        covariance = (
            covariance
            + regularization * identity
        )

    difference = (
        features - mean
    )

    try:

        solved = torch.linalg.solve(
            covariance,
            difference.T
        ).T

    except RuntimeError as error:

        raise RuntimeError(
            "Covariance matrix is singular. "
            "A justified regularization strategy must be selected "
            "and documented before proceeding."
        ) from error

    squared_distance = torch.sum(
        difference * solved,
        dim=1
    )

    squared_distance = torch.clamp(
        squared_distance,
        min=0.0
    )

    distance = torch.sqrt(
        squared_distance
    )

    return distance