# Dataset Description

## 1. TXL-PBC Dataset

NormYOLO uses the TXL-PBC dataset for detector development and normality modelling.

The dataset contains:

| Description | Count |
|---|---:|
| Microscopic images | 1,260 |
| Bounding-box annotations | 18,143 |
| RBC annotations | 16,302 |
| WBC annotations | 1,298 |
| PL annotations | 543 |

TXL-PBC combines four image sources:

| Dataset source | Images |
|---|---:|
| BCCD | 160 |
| BCDD | 100 |
| PBC | 500 |
| Raabin-WBC | 500 |
| **Total** | **1,260** |

## 2. Annotation Categories

The dataset provides bounding-box annotations for three base-cell categories:

- RBC
- WBC
- PL

These annotations support cell localization and base-cell identification.

The original annotations do not provide confirmed pathology classifications or verified normality labels. Therefore, the presence of a base-cell annotation must not automatically be interpreted as a confirmed normal-cell diagnosis.

## 3. Dataset Preparation

The manuscript specifies an input image size of:

    256 × 256 × 3

The images are processed as RGB inputs.

The reported data augmentation settings are:

| Augmentation | Setting |
|---|---|
| Scaling | [0.9, 1.1] |
| Translation | ±0.1R |
| Rotation | ±15° |

The implementation should preserve the corresponding bounding-box coordinates when geometric transformations are applied.

## 4. Dataset Splitting

The training-parameter table reports the following split:

| Partition | Percentage |
|---|---:|
| Training | 70% |
| Validation | 20% |
| Testing | 10% |

The dataset description and training configuration should be checked against the actual split files before reproducing the experiments.

**Important:** Do not assume that an image-level split guarantees patient-level independence. Patient-level metadata and patient-level separation have not been established in the manuscript.

## 5. Normality Reference Construction

Normality references are constructed separately for RBC, WBC, and PL.

The feature representations from the corresponding training cells are used to estimate the mean and covariance matrix for each base-cell category.

The normality reference construction must use the same feature extraction procedure as inference.

## 6. External Evaluation Dataset

The ASH Image Bank is used for external evaluation of abnormality recognition.

It is not used for:

- Detector training.
- Normal reference construction.
- Covariance estimation.
- Threshold calibration.

The external evaluation should use independently established cell-level reference labels.

## 7. Dataset Limitations

The following limitations should be considered:

- The original TXL-PBC annotations do not establish pathology diagnoses.
- Patient-level metadata is unavailable.
- Image-level splitting does not establish patient-level independence.
- Staining, image acquisition, overlapping cells, and morphological variation may influence feature representations.
- External abnormality evaluation depends on the quality and availability of reference annotations.