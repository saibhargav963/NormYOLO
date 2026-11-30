# NormYOLO
## Class-Conditional Normality Modeling for Open-Set Abnormality Detection in Peripheral Blood Smears

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24686608.svg)](https://doi.org/10.5281/zenodo.24686608)

**Zenodo DOI:** https://doi.org/10.5281/zenodo.24686608

NormYOLO is a detector-conditioned framework for peripheral blood smear (PBS) analysis. It combines elastic convolution-based blood-cell detection with cell-type-specific normality modeling to identify previously unseen morphological abnormalities.

The framework separates blood-cell detection from abnormality recognition. It first detects three normal base-cell categories:

- RBC: Red Blood Cells
- WBC: White Blood Cells
- PL: Platelets

It subsequently extracts cell-wise feature representations and compares them with the corresponding normal feature distributions using Mahalanobis distance.

Cells whose deviation scores exceed their cell-type-specific decision thresholds are assigned derived abnormal categories:

- ARBC: Abnormal Red Blood Cells
- AWBC: Abnormal White Blood Cells
- APL: Abnormal Platelets

ARBC, AWBC, and APL are not independently trained detector classes.

---

## 1. Project Structure

```text
NormYOLO/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── configs/
│   ├── default.yaml
│   ├── model.yaml
│   └── dataset.yaml
│
├── datasets/
│   ├── TXL-PBC/
│   └── ASH/
│
├── src/
│   ├── models/
│   ├── data/
│   ├── normality/
│   ├── training/
│   ├── evaluation/
│   ├── inference/
│   └── utils/
│
├── scripts/
│
├── weights/
│
├── outputs/
│
├── results/
│
├── manuscript/
│
└── docs/
```

---

## 2. Dataset

### 2.1 TXL-PBC Dataset

The TXL-PBC dataset is used for detector development and normality reference construction.

Dataset composition reported in the manuscript:

| Property | Value |
|---|---:|
| Total images | 1,260 |
| Total annotations | 18,143 |
| RBC annotations | 16,302 |
| WBC annotations | 1,298 |
| PL annotations | 543 |
| BCCD images | 160 |
| BCDD images | 100 |
| PBC images | 500 |
| Raabin-WBC images | 500 |

The manuscript's dataset section reports the following partition:

| Partition | Images | Percentage |
|---|---:|---:|
| Training | 882 | 70% |
| Validation | 252 | 20% |
| Testing | 126 | 10% |
| Total | 1,260 | 100% |

**Important:** The manuscript's training configuration table also reports a 70/15/15 split. This discrepancy must be resolved against the actual experimental partition before claiming exact reproduction.

The detector uses only three base classes: RBC, WBC, and PL.

The original TXL-PBC annotations do not provide separate pathological diagnoses or normal/abnormal labels.

### 2.2 ASH Image Bank

The ASH Image Bank is reserved for external open-set evaluation.

It is not used for:

- Detector training.
- Normality reference estimation.
- Covariance estimation.
- Threshold calibration.

It is used to evaluate the ability of the completed framework to identify previously unseen abnormal morphologies.

---

## 3. NormYOLO Architecture

The proposed architecture consists of the following components:

1. Elastic convolution backbone.
2. Elastic Feature Pyramid Network (FPN).
3. Path Aggregation Network (PANet).
4. Three multi-scale detection heads.
5. ROI-aligned cell-wise feature extraction.
6. Cell-type-specific normality reference modeling.
7. Mahalanobis deviation estimation.
8. Cell-type-specific threshold calibration.
9. Derived abnormality classification.

### 3.1 Backbone Feature Progression

The manuscript specifies five elastic convolution blocks.

| Stage | Output Feature Dimensions |
|---|---|
| Input | 256 × 256 × 3 |
| Block 1 | 128 × 128 × 48 |
| Block 2 | 64 × 64 × 96 |
| Block 3 | 32 × 32 × 160 |
| Block 4 | 16 × 16 × 320 |
| Block 5 | 8 × 8 × 640 |

### 3.2 Normality Modeling

For each cell type, the framework estimates a normal feature mean and covariance matrix:

- RBC normal reference.
- WBC normal reference.
- PL normal reference.

The Mahalanobis distance measures the deviation of a detected cell from its corresponding normal feature distribution.

### 3.3 Reported Decision Thresholds

| Cell type | Threshold |
|---|---:|
| RBC | 0.60 |
| WBC | 0.65 |
| PL | 0.55 |

The manuscript describes percentile-based threshold calibration using normal validation samples. The percentile probabilities are not specified in the manuscript and must be established from the experimental configuration.

---

## 4. Experimental Configuration

| Parameter | Setting |
|---|---|
| Input image | 256 × 256 × 3 |
| Training epochs | 100 |
| Detector classes | 3 |
| Elastic convolution | Enabled |
| FPN | Enabled |
| PANet | Enabled |
| Detection heads | Small, Medium, Large |
| Normality modeling | Class-conditional |
| Deviation measure | Mahalanobis distance |
| External evaluation | ASH Image Bank |

Reported model complexity:

- Parameters: 12.7 million.
- Computational complexity: 30.8 GFLOPs.

These are manuscript-reported targets, not guaranteed values of an untrained implementation.

---

## 5. Installation

Create a Python virtual environment.

```bash
python -m venv normyolo_env
```

Activate the environment.

Windows:

```bash
normyolo_env\Scripts\activate
```

Linux:

```bash
source normyolo_env/bin/activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

---

## 6. Dataset Preparation

Download the TXL-PBC dataset from its official distribution source and arrange the images and YOLO-format annotations according to:

```text
datasets/
└── TXL-PBC/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    │
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

Each image must have a corresponding YOLO-format annotation file.

Annotation class identifiers:

```text
0 = RBC
1 = WBC
2 = PL
```

The original image-level partitions must be preserved.

Do not divide cells from the same image across different partitions.

ASH samples must remain separate from TXL-PBC training and validation data.

---

## 7. Reproducibility

The implementation will maintain separate stages for:

1. Detector training.
2. Normality reference construction.
3. Threshold calibration.
4. Detection evaluation.
5. External open-set evaluation.

The normality reference parameters must be estimated from training samples only.

Threshold calibration must use normal validation samples.

The final external evaluation must not influence training or calibration.

---

## 8. Evaluation Metrics

### Detection

- Precision.
- Recall.
- mAP@0.5.
- mAP@0.5:0.95.

### Open-Set Abnormality Recognition

- Precision.
- Recall.
- F1-score.
- AUROC.

### Model Complexity

- Number of parameters.
- GFLOPs.
- Inference speed.

---

## 9. Intended Execution Workflow

The following commands describe the planned repository workflow. Their corresponding scripts will be implemented in subsequent development stages.

```bash
python scripts/train.py
python scripts/validate.py
python scripts/build_normality.py
python scripts/calibrate_thresholds.py
python scripts/evaluate.py
python scripts/infer.py
python scripts/generate_figures.py
```

---

## 10. Research Scope

NormYOLO identifies morphological deviations from learned normal blood-cell representations.

The derived abnormality categories do not independently establish specific hematological diseases or clinical diagnoses.

The framework is intended as a screening-support and morphological assessment system.

Final clinical interpretation requires qualified hematological assessment.

---

## 11. Citation

NormYOLO:
Class-Conditional Normality Modeling for Open-Set Abnormality Detection in Peripheral Blood Smears.

Authors:
Sai Bhargav Kasetty, Rajakumar K, and Issac Neha Margret.

The implementation is intended to reproduce the methodology described in the associated research manuscript.
