# 3D Liver Tumor Segmentation Using Deep Learning

A deep learning project for **3D segmentation of the liver and liver tumors from CT scans** using a **3D U-Net implemented in PyTorch**.

## Overview

This project performs volumetric semantic segmentation of abdominal CT scans into three classes:

* **0 — Background**
* **1 — Liver**
* **2 — Liver Tumor**

The implementation is based on the **Medical Segmentation Decathlon — Task 03: Liver** dataset. The project processes medical images as 3D NIfTI volumes and uses patch-based training to reduce GPU memory requirements.

## Project Pipeline

```text
3D CT Scan
    ↓
NIfTI Loading
    ↓
TorchIO Preprocessing
    ↓
Rescaling / Cropping
    ↓
3D Patch Sampling
    ↓
3D U-Net
    ↓
Background / Liver / Tumor
    ↓
Patch Aggregation
    ↓
3D Segmentation Result
    ↓
Visualization
```

## Model

The project uses a custom **3D U-Net** architecture.

The network replaces the conventional 2D operations with 3D operations:

* `Conv2d` → `Conv3d`
* `MaxPool2d` → `MaxPool3d`
* Trilinear 3D upsampling
* Skip connections between encoder and decoder

The output layer produces three channels corresponding to background, liver and tumor.

### Architecture

```text
Input: 1-channel 3D CT volume

Encoder
├── DoubleConv: 1 → 32
├── DoubleConv: 32 → 64
├── DoubleConv: 64 → 128
└── DoubleConv: 128 → 256

Decoder
├── 256 + 128 → 128
├── 128 + 64 → 64
└── 64 + 32 → 32

Output
└── 32 → 3 classes
```

The implementation uses `Conv3d`, `MaxPool3d`, trilinear upsampling and concatenation-based skip connections.

## Dataset

The notebooks use the **Medical Segmentation Decathlon Task03 — Liver** dataset.

The project expects the following structure:

```text
Task03_Liver_rs/
├── imagesTr/
└── labelsTr/
```

CT volumes and corresponding label maps are loaded using **NiBabel**.

## Preprocessing

The project uses **TorchIO** for volumetric preprocessing.

Current preprocessing includes:

* Crop/pad to `256 × 256 × 200`
* Intensity rescaling to `[-1, 1]`
* Random affine augmentation during training

## Patch-Based Training

Because complete 3D CT volumes can be too large for GPU memory, training uses smaller patches.

Current configuration:

```text
Patch size: 96 × 96 × 96
Training subjects: 105
Validation subjects: 13
Batch size: 2
```

A label-aware sampler increases the probability of sampling tumor voxels:

```text
Background: 0.2
Liver:      0.3
Tumor:      0.5
```

## Training

The training pipeline uses:

* **PyTorch**
* **PyTorch Lightning**
* **TorchIO**
* **Adam optimizer**
* **Cross-Entropy Loss**
* TensorBoard logging
* Model checkpoints

The configured learning rate is:

```text
1e-4
```

and the original notebook is configured for 100 epochs.

## Inference

Inference is performed using **patch aggregation**.

The volume is divided into overlapping `96 × 96 × 96` patches, each patch is passed through the 3D U-Net, and the individual predictions are reconstructed into a full-volume segmentation.

The implementation uses:

* `GridSampler`
* `GridAggregator`
* PyTorch `DataLoader`

## Project Structure

```text
3d-liver-tumor-segmentation/
│
├── notebooks/
│   ├── 01-Data.ipynb
│   ├── 02-Model.ipynb
│   └── 03-Train.ipynb
│
├── src/
│   └── model.py
│
├── results/
│   ├── figures/
│   └── predictions/
│
├── weights/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Current Status

The current implementation includes:

* 3D CT data loading
* NIfTI handling
* TorchIO preprocessing
* 3D U-Net construction
* Patch-based training
* Model checkpointing
* Patch-based inference
* Segmentation visualization

The current notebooks do **not yet implement a complete Dice/IoU evaluation pipeline**. These metrics will be added as part of the project's improvement and evaluation stage.

## Important Note

The training notebook describes a weighted cross-entropy approach, but the current implementation actually instantiates:

```python
torch.nn.CrossEntropyLoss()
```

without explicit class weights.

This README therefore describes the **current implementation**, rather than claiming functionality that has not yet been implemented.

## Technologies

```text
Python
PyTorch
PyTorch Lightning
TorchIO
NiBabel
NumPy
Matplotlib
Celluloid
TensorBoard
```

## Dataset

The dataset used by this project is from the **Medical Segmentation Decathlon — Task03 Liver**.

Please obtain and use the dataset according to its associated license and terms. The original notebook identifies the dataset and references its **CC BY-SA 4.0** license.

## Purpose

This project is intended for **learning, research, and experimentation in 3D medical image segmentation**. It is not a clinical diagnostic system and should not be used for medical decision-making without appropriate clinical validation and regulatory approval.

## Author

**Yaqoob Omar**

---

### Future Improvements

Planned improvements include:

* Dice Similarity Coefficient
* IoU evaluation
* Tumor-specific evaluation
* Training/validation curves
* Better class-imbalance handling
* 3D prediction visualization
* Reproducible environment configuration
* Model documentation
* Improved inference pipeline
* Deployment/demo interface
