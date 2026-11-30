# NormYOLO Architecture Details

## 1. Architecture Overview

NormYOLO combines an elastic convolution-based detection architecture with a separate class-conditional normality analysis pathway.

The architecture contains the following major components:

1. Elastic convolution backbone.
2. Elastic Feature Pyramid Network (FPN).
3. Path Aggregation Network (PANet).
4. Multi-scale detection heads.
5. Cell-level feature extraction.
6. Class-conditional normality assessment.

## 2. Input

The network receives an RGB peripheral blood smear image:

    I ∈ R^(256 × 256 × 3)

## 3. Elastic Convolution Backbone

The backbone contains five elastic convolution blocks.

The reported feature-map progression is:

| Stage | Spatial dimensions | Channels |
|---|---:|---:|
| Input | 256 × 256 | 3 |
| Block 1 | 128 × 128 | 48 |
| Block 2 | 64 × 64 | 96 |
| Block 3 | 32 × 32 | 160 |
| Block 4 | 16 × 16 | 320 |
| Block 5 | 8 × 8 | 640 |

The spatial resolution decreases progressively while the feature-channel dimension increases.

## 4. Multi-Scale Feature Fusion

The backbone features are processed by:

- Elastic Feature Pyramid Network (FPN).
- Path Aggregation Network (PANet).

These components combine feature information from multiple spatial resolutions.

The resulting multi-scale representations are passed to the detection heads.

## 5. Detection Heads

The architecture uses three detection heads:

- Small-object detection head.
- Medium-object detection head.
- Large-object detection head.

The detector predicts the following information for each retained cell:

- Bounding-box coordinates.
- Base-cell category.
- Detection confidence.

The detector classes are:

    {RBC, WBC, PL}

## 6. Cell-Level Feature Extraction

After detection, each predicted bounding box is used to identify the corresponding cell region in the feature representation.

ROI-aligned feature extraction produces a fixed-dimensional cell feature vector:

    f_i ∈ R^d

The exact feature dimensionality must be specified in the final implementation configuration.

The feature extraction procedure must remain consistent between reference construction and inference.

## 7. Normality Analysis

The extracted feature vector is compared with the normal reference associated with the predicted base-cell category.

The Mahalanobis distance measures the deviation from the corresponding normal feature distribution.

The resulting score is passed to the cell-specific thresholding stage.

## 8. Final Output

The final reporting categories are:

    {RBC, WBC, PL, ARBC, AWBC, APL}

ARBC, AWBC, and APL are derived after detection. They are not independent detection-head classes.

## 9. Implementation Notes

Some implementation details are not fully specified in the manuscript and must be documented when finalized:

- Exact elastic convolution operator.
- FPN and PANet channel dimensions.
- Detection-head implementation.
- Detection loss and assignment strategy.
- Bounding-box decoding and NMS configuration.
- ROI feature-map selection and spatial scaling.
- Feature embedding dimensionality.
- Covariance regularization, if used.

Do not describe provisional implementation choices as exact reproductions of the reported architecture.