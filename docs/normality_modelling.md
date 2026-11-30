# Class-Conditional Normality Modelling

## 1. Purpose

NormYOLO uses class-conditional normality modelling to identify morphological deviations in detected blood cells.

Instead of training a separate detector for every abnormal category, the framework first identifies the base-cell type and then measures its deviation from the corresponding normal feature distribution.

## 2. Normal Reference Construction

Three independent normal references are constructed:

- RBC reference.
- WBC reference.
- PL reference.

For each cell type k, the reference contains:

    R_k = (μ_k, Σ_k)

where:

- μ_k represents the mean feature vector.
- Σ_k represents the covariance matrix.

The mean is estimated from the normal feature vectors:

    μ_k = (1/N_k) Σ f_kj

The covariance is estimated as:

    Σ_k = 1/(N_k - 1) Σ (f_kj - μ_k)(f_kj - μ_k)^T

Here, N_k is the number of feature vectors used for the corresponding cell type.

## 3. Mahalanobis Distance

For a detected cell, the predicted base class determines the normal reference.

The deviation score is:

    D_i = sqrt((f_i - μ_k)^T Σ_k^-1 (f_i - μ_k))

A smaller score indicates greater consistency with the corresponding normal feature distribution.

A larger score indicates greater deviation.

## 4. Decision Thresholds

The manuscript reports the following thresholds:

| Cell type | Threshold |
|---|---:|
| RBC | 0.60 |
| WBC | 0.65 |
| PL | 0.55 |

The decision rule is:

    Normal:   D_i ≤ τ_k
    Abnormal: D_i > τ_k

Each threshold is applied only to its corresponding base-cell category.

## 5. Threshold Calibration

The manuscript describes percentile-based threshold calibration using normal validation deviation scores.

The general formulation is:

    τ_k = Q_(1-α_k)(D_k^val)

where:

- Q represents the empirical quantile.
- α_k represents the selected upper-tail probability.
- D_k^val represents normal validation deviation scores.

The exact percentile or α value must be recorded from the actual experimental configuration. It should not be assumed from the reported threshold values.

## 6. Abnormality Mapping

The final mapping is:

| Predicted base class | Decision | Output |
|---|---|---|
| RBC | Normal | RBC |
| RBC | Abnormal | ARBC |
| WBC | Normal | WBC |
| WBC | Abnormal | AWBC |
| PL | Normal | PL |
| PL | Abnormal | APL |

## 7. Reference and Inference Consistency

The same feature extraction procedure must be used for:

1. Extracting normal training-cell features.
2. Estimating the mean and covariance.
3. Extracting features from incoming detected cells.
4. Calculating Mahalanobis deviation scores.

Changes in the feature extractor require the normal references to be reconstructed.

## 8. External Data Separation

ASH Image Bank samples must not be used to construct normal references or calibrate thresholds.

They are reserved for external evaluation.

## 9. Important Limitations

The abnormality decision represents deviation from a learned normal feature distribution.

It does not independently establish a disease diagnosis.

Covariance estimation, numerical stability, feature dimensionality, and the number of reference samples should be documented in the implementation.