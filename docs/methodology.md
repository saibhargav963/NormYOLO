# NormYOLO Methodology

## 1. Overview

NormYOLO is a class-conditional normality learning framework for open-set morphological abnormality assessment in peripheral blood smear (PBS) images.

The framework separates blood-cell detection from abnormality assessment:

1. Detect the base cell type.
2. Extract a feature representation for each detected cell.
3. Compare the feature representation with the normal reference for that cell type.
4. Calculate the Mahalanobis deviation score.
5. Apply the corresponding cell-type-specific threshold.
6. Assign the final normal or derived abnormal category.

## 2. Base Cell Detection

The detection network identifies three base cell categories:

- RBC: Red blood cell
- WBC: White blood cell
- PL: Platelet

The detector predicts a bounding box, a base-cell class, and a detection confidence score for each retained detection.

Abnormal categories are not trained as independent detector classes.

## 3. Cell-Level Feature Extraction

For each detected cell, the predicted bounding box identifies its corresponding region in the feature representation.

An ROI-aligned feature representation is extracted for each cell:

    f_i ∈ R^d

where `f_i` is the feature vector and `d` is its dimensionality.

The same feature extraction procedure must be used when constructing normal references and during inference.

## 4. Normality Modelling

A separate normal reference is maintained for each base cell type:

- RBC normal reference
- WBC normal reference
- PL normal reference

Each reference contains a mean feature vector and a covariance matrix.

The references are used to measure how far a detected cell deviates from the learned normal feature distribution of its predicted cell type.

## 5. Mahalanobis Deviation

For a detected cell belonging to class `k`, the deviation score is:

    D_i = sqrt((f_i - μ_k)^T Σ_k^-1 (f_i - μ_k))

where:

- `f_i` is the detected cell feature vector.
- `μ_k` is the normal mean vector for cell type `k`.
- `Σ_k` is the corresponding covariance matrix.

A larger deviation indicates a greater departure from the corresponding normal feature distribution.

## 6. Cell-Type-Specific Thresholding

The reported thresholds are:

| Cell type | Derived abnormal category | Threshold |
|---|---|---:|
| RBC | ARBC | 0.60 |
| WBC | AWBC | 0.65 |
| PL | APL | 0.55 |

A cell is considered to deviate from normality when its deviation score exceeds the threshold associated with its predicted base class.

## 7. Final Category Mapping

| Base detector prediction | Normality decision | Final category |
|---|---|---|
| RBC | Normal | RBC |
| RBC | Abnormal | ARBC |
| WBC | Normal | WBC |
| WBC | Abnormal | AWBC |
| PL | Normal | PL |
| PL | Abnormal | APL |

Therefore, NormYOLO remains a three-class detector. The six categories represent final reporting outcomes after normality assessment.

## 8. Important Scope

The derived abnormal categories represent morphological deviations from learned normal references. They should not be interpreted as confirmed disease diagnoses.

The framework evaluates morphological abnormality rather than establishing clinical diagnostic validity.