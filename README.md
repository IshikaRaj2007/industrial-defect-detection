# Industrial Defect Detection Using PatchCore

An industrial visual anomaly detection system built using **PatchCore and deep learning** to identify defective products and localize anomalies through pixel-level heatmaps.

The project uses the MVTec AD dataset to evaluate anomaly detection across multiple industrial object categories.

## Overview

Quality inspection is an important part of industrial manufacturing. Manual inspection can be time-consuming and may fail to identify subtle defects.

This project explores an automated visual inspection approach using PatchCore, a memory-bank-based anomaly detection method. It identifies deviations from normal product patterns and generates anomaly maps to highlight potentially defective regions.

## Key Features

- PatchCore-based anomaly detection.
- Pretrained Wide ResNet-50-2 feature extraction.
- Memory bank generation using normal training images.
- Image-level anomaly scoring.
- Pixel-level anomaly localization.
- Anomaly heatmap generation.
- Ground-truth mask comparison.
- Dataset-wide precision, recall and F1-score evaluation.
- Image-level and pixel-level AUROC evaluation.
- Comparison visualizations for multiple product categories.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| PyTorch | Deep learning framework |
| Torchvision | Pretrained feature extraction |
| NumPy | Numerical operations |
| OpenCV | Image processing |
| Pillow | Image loading and manipulation |
| Matplotlib | Heatmap and comparison visualization |
| Scikit-learn | Evaluation metrics |
| tqdm | Progress monitoring |

## Dataset

**MVTec Anomaly Detection (MVTec AD)**

The project currently evaluates three categories:

- Bottle
- Metal Nut
- Tile

The dataset contains normal training images, normal test images, defective test images and pixel-level ground-truth masks.

Dataset source: [MVTec AD Dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)

## Methodology

1. **Dataset Preparation:** Organize normal training images, test images and ground-truth masks.
2. **Feature Extraction:** Extract intermediate features using pretrained Wide ResNet-50-2.
3. **Memory Bank Creation:** Store representative normal feature embeddings for comparison.
4. **Anomaly Detection:** Compare test image patch features against the normal memory bank.
5. **Anomaly Localization:** Generate anomaly maps to identify potentially defective regions.
6. **Evaluation:** Calculate image-level and pixel-level AUROC, precision, recall and F1-score.
7. **Visualization:** Compare predicted anomaly regions with ground-truth defect masks.

## Evaluation Results

### Image-Level and Pixel-Level AUROC

| Category | Image AUROC | Pixel AUROC |
|---|---:|---:|
| Bottle | 0.9976 | 0.9846 |
| Metal Nut | 0.9809 | 0.9590 |
| Tile | 0.9827 | 0.9381 |

### Dataset-Wide Localization Metrics

The following results use a threshold of 0.50 for the dataset-wide pixel-level predictions.

| Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Bottle | 0.2741 | 0.9710 | 0.4275 |
| Metal Nut | 0.3623 | 0.8968 | 0.5161 |
| Tile | 0.3735 | 0.6773 | 0.4815 |

*Note: AUROC measures ranking performance, while precision, recall and F1-score depend on the selected localization threshold. The localization results above use the project's per-image normalized anomaly maps and a threshold of 0.50.*

## Dataset Comparison Visualizations

The following visualizations compare predicted anomaly regions with the ground-truth masks across the test datasets.

### Bottle
![Bottle Dataset Comparison](data/processed/bottle_dataset_comparison.png)

### Metal Nut
![Metal Nut Dataset Comparison](data/processed/metal_nut_dataset_comparison.png)

### Tile
![Tile Dataset Comparison](data/processed/tile_dataset_comparison.png)

**Color Legend**

- Green: Correctly detected defect
- Red: Incorrectly predicted defect
- Blue: Missed defect
- Black: Correctly predicted normal region

## Project Structure

```text
industrial-defect-detection/
│
├── data/
│   ├── MVTecAD/
│   └── processed/
│
├── experiments/
│   ├── bottle_predictions.csv
│   ├── metal_nut_predictions.csv
│   └── tile_predictions.csv
│
├── src/
│   ├── data/
│   │   ├── imageprocessing.py
│   │   └── inspect_images.py
│   │
│   ├── evaluation/
│   │   └── evaluate.py
│   │
│   └── models/
│       ├── patchcore.py
│       ├── feature_extractor.py
│       ├── anomaly_detector.py
│       └── heatmap_visualizer.py
│
├── requirements.txt
├── README.md
└── test_environment.py
```

## Current Project Status

- [x] Python environment setup
- [x] Virtual environment configuration
- [x] PyTorch installation and verification
- [x] Dataset preparation
- [x] Feature extraction
- [x] PatchCore implementation
- [x] Memory bank creation
- [x] Anomaly detection
- [x] Anomaly heatmap generation
- [x] Image-level and pixel-level evaluation
- [x] Dataset-wide localization metrics
- [x] Comparison visualizations
- [ ] Interactive web application

## Future Improvements

- Develop an interactive web-based inspection dashboard.
- Allow users to upload product images for defect detection.
- Improve localization precision and reduce false positives.
- Explore additional industrial defect categories.
- Optimize inference performance.

## Hardware and Execution Environment

- Operating System: Windows
- Programming Language: Python 3.11
- Deep Learning Framework: PyTorch
- Execution Device: CPU

## Author

**Ishika Raj**


GitHub: [IshikaRaj2007](https://github.com/IshikaRaj2007)

---

*This project is being developed as an exploration of deep learning-based anomaly detection for automated industrial quality inspection.*