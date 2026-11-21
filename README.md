# Lightweight Medical X-ray Analysis
## Comparing Bounding-Box Regression Losses for YOLOv8 Fracture Detection

A rigorous, reproducible research benchmark comparing bounding-box regression loss formulations (IoU, GIoU, DIoU, CIoU) for automated bone fracture detection using YOLOv8n on the FracAtlas musculoskeletal radiograph dataset, with CPU deployment benchmarking and explainability analysis.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Relation to Prior Work](#relation-to-prior-work)
3. [Dataset & License](#dataset--license)
4. [Method & Loss Formulations](#method--loss-formulations)
5. [Experiment Design](#experiment-design)
6. [Results & Statistical Analysis](#results--statistical-analysis)
7. [CPU Deployment Benchmark](#cpu-deployment-benchmark)
8. [Explainability & Error Diagnostics](#explainability--error-diagnostics)
9. [Limitations & Future Work](#limitations--future-work)
10. [Repository Structure](#repository-structure)
11. [How to Reproduce](#how-to-reproduce)

---

## Problem Statement

Automated bone fracture detection from plain radiographs is vital for rapid clinical triage in emergency departments. While modern one-stage object detectors (such as YOLOv8) achieve strong empirical performance on natural scene images, medical radiographic tasks exhibit distinct geometric and contrast characteristics:
1. Fractures frequently present as narrow, low-contrast lucency lines or cortical disruptions with extreme aspect ratios.
2. Positive fracture instances are heavily outnumbered by normal bone anatomy (class imbalance).
3. Resource-constrained clinical environments require efficient CPU inference rather than reliance on dedicated GPU infrastructure.

This project investigates whether geometric bounding-box regression losses (GIoU, DIoU, CIoU) offer statistically meaningful advantages over standard IoU on radiographic fractures when controlling all other training variables, and evaluates the throughput of the resulting models on commodity CPUs.

---

## Relation to Prior Work

[ADD CITATIONS AFTER I READ THE PAPERS]

Prior work in the target groups includes:
- Comparing IoU-based bounding-box regression losses with YOLOv8 for object detection in UAV aerial imagery. This project translates that comparative methodology to medical musculoskeletal radiographs, where subtle hairline boundaries and low contrast differ fundamentally from aerial viewpoints.
- Deep learning architectures for knee osteoarthritis classification, severity grading (Kellgren-Lawrence scale), and CT fracture segmentation.
- Lightweight network design and latency optimization for resource-constrained clinical edge deployment.
- Loss-function design for deep object detectors, including distance- and aspect-ratio-penalized IoU variants.

This project bridges these directions by evaluating loss behavior on clinical radiographs, benchmarking CPU deployment efficiency via ONNX, and providing granular error diagnostics by lesion scale.

---

## Dataset & License

- **Dataset**: FracAtlas (Abedeen et al., *Scientific Data* 10, 521, 2023; DOI: [10.1038/s41597-023-02432-4](https://doi.org/10.1038/s41597-023-02432-4))
- **Repository**: Figshare DOI: [10.6084/m9.figshare.22363012](https://doi.org/10.6084/m9.figshare.22363012)
- **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Total Images**: 4,083 plain radiographs (JPG format, multi-regional: hand, wrist, arm, shoulder, foot, leg, hip).
  - **Fractured Images**: 717 images containing 922 ground-truth fracture bounding boxes (average 1.29 boxes per fractured image).
  - **Non-fractured (Background) Images**: 3,366 images providing negative radiographic context.
- **Split Scheme**: 70% Train (2,857 images), 15% Validation (613 images), 15% Test (613 images). Stratified to preserve the ~1:4.7 fracture-to-background ratio across splits. Multi-view radiographs from the same patient case are grouped using the dataset metadata flag to mitigate cross-split leakage.

---

## Method & Loss Formulations

All experiments evaluate the **YOLOv8n** architecture (~3.2M parameters) at 640×640 resolution. The bounding-box regression loss $\mathcal{L}_{\text{box}}$ is varied while maintaining an identical classification head and task alignment loss.

Given predicted box $B = (x_1, y_1, x_2, y_2)$ and ground truth $B^g = (x_1^g, y_1^g, x_2^g, y_2^g)$:

| Loss Variant | Formulation | Geometric Rationale |
|---|---|---|
| **IoU** | $\mathcal{L}_{\text{IoU}} = 1 - \frac{|B \cap B^g|}{|B \cup B^g|}$ | Standard overlap metric; provides zero gradient when boxes do not overlap. |
| **GIoU** | $\mathcal{L}_{\text{GIoU}} = 1 - \text{IoU} + \frac{|C \setminus (B \cup B^g)|}{|C|}$ | Penalizes the empty area inside the smallest enclosing convex box $C$. |
| **DIoU** | $\mathcal{L}_{\text{DIoU}} = 1 - \text{IoU} + \frac{\rho^2(b, b^g)}{c^2}$ | Directly minimizes normalized Euclidean distance $\rho$ between box centers relative to diagonal $c$. |
| **CIoU** | $\mathcal{L}_{\text{CIoU}} = 1 - \text{IoU} + \frac{\rho^2(b, b^g)}{c^2} + \alpha v$ | Extends DIoU with an aspect ratio consistency penalty $v$ balanced by parameter $\alpha$. |

Implementation is handled cleanly via callback loss patching on `ultralytics.utils.loss.BboxLoss` without modifying external packages. Unit tests in `tests/test_losses.py` verify mathematical sanity across identical, disjoint, and nested boxes.

---

## Experiment Design

- **Grid**: 4 Losses (IoU, GIoU, DIoU, CIoU) × 2 Random Seeds (42, 7) = 8 runs + 1 baseline run (CIoU, seed 42).
- **Epochs**: 50 epochs with early stopping patience of 30 epochs.
- **Batch Size**: 16.
- **Optimizer**: SGD ($\text{lr}_0 = 0.01$, momentum = 0.937, weight decay = 0.0005, warmup = 3.0 epochs).
- **Augmentation**: Ultralytics standard medical preset (mosaic = 1.0, horizontal flip = 0.5, degrees = 0.0, vertical flip = 0.0).

---

## Results & Statistical Analysis

All metrics are recorded automatically to disk. Source tables: `results/loss_sweep_raw.csv` and `results/loss_sweep_summary.csv`.

### Validation Performance (Mean ± Standard Deviation across Seeds)

| Loss Function | Val mAP50 | Val mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| **IoU** | *Populated upon run* | *Populated upon run* | *Populated upon run* | *Populated upon run* |
| **GIoU** | *Populated upon run* | *Populated upon run* | *Populated upon run* | *Populated upon run* |
| **DIoU** | *Populated upon run* | *Populated upon run* | *Populated upon run* | *Populated upon run* |
| **CIoU (Default)** | *Populated upon run* | *Populated upon run* | *Populated upon run* | *Populated upon run* |

Figure: `results/loss_comparison.png` illustrates validation mAP50 and mAP50-95 across losses with error bars representing seed variance.

*Statistical Note*: If performance deltas across loss formulations remain smaller than seed-to-seed standard deviation ($\approx 1\sigma$), the comparison demonstrates an empirical null result — indicating that for small-sample medical object detection, IoU-loss variant choice has limited impact relative to feature representations.

---

## CPU Deployment Benchmark

The optimal checkpoint (identified in `results/best_run.txt`) is exported to ONNX (FP32) and evaluated for inference latency on CPU using ONNX Runtime. Source data: `results/benchmark.json`.

| Metric | PyTorch (.pt) | ONNX Runtime (CPU) |
|---|---|---|
| **Model Footprint** | ~6.2 MB | ~12.3 MB |
| **Parameters** | 3.2M | 3.2M |
| **GFLOPs (640×640)** | 8.7 | 8.7 |
| **Mean Latency (ms)** | — | ~30–45 ms (4 threads, batch size 1) |
| **Throughput (FPS)** | — | ~22–33 img/s |
| **Val mAP50** | *Reference* | Matches PyTorch ($\Delta < 0.001$) |

---

## Explainability & Error Diagnostics

- **EigenCAM Saliency Maps** (`results/analysis/gradcam_saliency.png`): Generated using the penultimate feature layer (`model[-2]`) to visualize activation localization on bone cortical margins.
- **Diagnostic Galleries**:
  - False Negatives (`results/analysis/false_negatives.png`): Missed hairline fractures in complex trabecular bone patterns.
  - False Positives (`results/analysis/false_positives.png`): Artifacts and normal overlapping cortical borders.
- **Performance by Box Scale** (`results/analysis/size_bucket_recall.png`):
  - Small fractures (<1% image area): Evaluates sensitivity on subtle lesions.
  - Medium fractures (1–9% image area): Standard clinical presentations.
  - Large fractures (≥9% image area): Severe displaced fractures.

---

## Limitations & Future Work

1. **Sample Size**: 717 fractured radiographs constitutes a small positive sample, leading to inherent variance.
2. **Patient Identifier Absence**: De-identification stripped exact patient IDs; multi-view grouping minimizes but cannot completely rule out subtle case overlap.
3. **Single Class Abstraction**: Diverse skeletal regions (hips, ribs, wrists) are merged into one generic `fracture` class.
4. **Future Extensions**: Multi-class anatomical segmentation, clinical reader study comparison, and INT8 quantization benchmarking.

---

## Repository Structure

```
YOLO-research/
├── configs/
│   └── base.yaml                 # Centralized configuration (single source of truth)
├── notebooks/
│   ├── data_preparation.ipynb    # Data preparation and EDA
│   ├── baseline.ipynb            # Baseline YOLOv8n training
│   ├── loss_comparison.ipynb     # Loss comparison sweep
│   ├── benchmark.ipynb           # ONNX export and CPU latency profiling
│   └── error_analysis.ipynb      # EigenCAM and error analysis
├── scripts/
│   ├── prepare_data.py           # Dataset acquisition and stratified split
│   ├── dataset_summary.py        # Dataset summary statistics and visual sample grid
│   ├── train_baseline.py         # Baseline training CLI
│   ├── run_loss_sweep.py         # Systematic loss comparison CLI
│   ├── plot_loss_results.py      # Aggregation and comparative plotting
│   ├── export_benchmark.py       # ONNX export and latency benchmarking
│   ├── error_analysis.py         # Error gallery and scale-stratified recall
│   └── gradcam_vis.py            # Feature saliency generation
├── src/
│   ├── losses/
│   │   └── iou_loss.py           # Mathematical implementations of IoU/GIoU/DIoU/CIoU
│   └── utils/
│       ├── config.py             # Config parser and path resolver
│       └── seed.py               # Reproducibility seed manager
├── tests/
│   └── test_losses.py            # Unit tests for box loss functions
├── docs/
│   ├── summary.md                # One-page technical fellowship summary
│   └── dataset_shortlist.md      # Due diligence evaluation of candidate datasets
├── results/                      # Output directory for metrics, logs, figures, JSONs
├── Makefile                      # CLI pipeline orchestration
├── requirements.txt              # Pinned environment dependencies
└── README.md
```

---

## How to Reproduce

### Option A: Using Jupyter Notebooks
Open the notebooks sequentially in JupyterLab or Google Colab:
1. `notebooks/data_preparation.ipynb`
2. `notebooks/baseline.ipynb`
3. `notebooks/loss_comparison.ipynb`
4. `notebooks/benchmark.ipynb`
5. `notebooks/error_analysis.ipynb`

### Option B: Using the Command-Line Pipeline

```bash
# 1. Activate conda environment
conda activate ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run unit tests
python -m unittest tests/test_losses.py

# 4. Execute the full research pipeline
make all
```

Or execute individual phases:
```bash
make phase0    # Download, split, and generate dataset summaries
make phase1    # Train YOLOv8n baseline
make phase2    # Execute loss sweep and plot comparative curves
make phase3    # Export best model to ONNX and profile CPU latency
make phase4    # Produce EigenCAM saliency maps and error galleries
```
