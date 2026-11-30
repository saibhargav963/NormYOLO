# NormYOLO Training Protocol

## 1. Training Objective

The detector is trained to identify three base-cell categories:

- RBC
- WBC
- PL

The detector is not trained using ARBC, AWBC, or APL as independent classes.

The normality analysis is performed separately using cell-level feature representations.

## 2. Training Configuration

The manuscript reports the following settings:

| Parameter | Setting |
|---|---|
| Input size | 256 × 256 × 3 |
| Training split | 70% |
| Validation split | 20% |
| Testing split | 10% |
| Training classes | RBC, WBC, PL |
| Abnormal training labels | None |
| Training epochs | 100 |
| Depth scaling | 0.75, 1.00, 1.25 |
| Width scaling | 0.50, 1.00, 1.50 |
| Scaling augmentation | [0.9, 1.1] |
| Translation | ±0.1R |
| Rotation | ±15° |
| Elastic convolution | Enabled |
| FPN + PANet | Enabled |
| Detection heads | Small, Medium, Large |

## 3. Training Procedure

The recommended execution sequence is:

1. Prepare the TXL-PBC image and annotation directories.
2. Verify the three base-cell class mappings.
3. Create and verify the training, validation, and test partitions.
4. Apply the configured image preprocessing.
5. Apply the reported training augmentations.
6. Initialize the NormYOLO detection architecture.
7. Train the detector for the configured number of epochs.
8. Monitor validation performance.
9. Save the selected model checkpoint.
10. Use the trained model to construct the normality references.

## 4. Validation

Validation data should be used to monitor detection performance and support the normality threshold calibration procedure.

The final test partition must remain separate from model training and threshold selection.

## 5. Reproducibility

The following information should be recorded for each training run:

- Random seed.
- Dataset partition files.
- Model configuration.
- Optimizer and learning rate.
- Batch size.
- Weight decay.
- Learning-rate scheduler.
- Training and validation losses.
- Detection metrics.
- Software and hardware environment.
- Model checkpoint identifier.

## 6. Unspecified Training Parameters

The manuscript does not provide every low-level training parameter.

The following values must be explicitly verified from the actual experimental implementation before claiming exact reproduction:

- Optimizer.
- Initial learning rate.
- Batch size.
- Weight decay.
- Learning-rate scheduler.
- Detection loss configuration.
- Checkpoint-selection criterion.
- Exact random-seed procedure.

These settings should not be invented or presented as manuscript-reported values.