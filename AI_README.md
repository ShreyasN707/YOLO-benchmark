# Project Overview & Technical Guide for AI Agents

## 1. Project Identity & Objective

- **Title**: Lightweight Medical X-ray Analysis: Comparing Bounding-Box Regression Losses for YOLOv8 Fracture Detection with CPU Deployment Benchmarking
- **Clinical Task**: Automated detection and localization of bone fractures from musculoskeletal plain radiographs (X-rays).
- **Core Research Hypothesis**: Advanced geometric bounding-box regression loss functions (GIoU, DIoU, CIoU) were originally developed on natural scene benchmarks (such as COCO). This study investigates whether these geometric penalties provide measurable detection improvements over classic IoU when localizing subtle, low-contrast bone fractures on plain radiographs under strictly controlled experimental conditions, or if performance differences fall within seed-to-seed stochastic variation (a statistically valid null result).
- **Secondary Objective**: Real-world CPU deployment profiling via ONNX Runtime to determine if a compact detector (YOLOv8n) can deliver acceptable accuracy at interactive speeds on low-cost clinical desktop hardware without GPUs.

---

## 2. Dataset Profile

- **Source**: FracAtlas (Abedeen et al., Scientific Data 10, 521, 2023; DOI: 10.1038/s41597-023-02432-4).
- **License**: Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Total Images**: 4,083 plain radiographs (JPG format, multi-regional: hand, wrist, arm, shoulder, foot, leg, hip).
  - Fractured (Positive) Images: 717 images containing 922 bounding boxes (average 1.29 boxes per fractured image).
  - Non-fractured (Background) Images: 3,366 images providing negative radiographic context.
  - Class Imbalance Ratio: ~1:4.7 (positives to background negatives).
- **Split Scheme**: 70% Train (2,858 images), 15% Validation (613 images), 15% Test (613 images).
  - Stratified by class to preserve the positive-to-background ratio across splits.
  - Multi-view radiographs from the same patient case are grouped to prevent cross-split patient leakage.
  - Split manifest saved to: `results/splits/split_manifest.csv`.
  - Ultralytics dataset configuration: `data/dataset/data.yaml`.

---

## 3. Technology Stack & Frameworks

- **Base Environment**: Linux x86-64, Python 3.10 (Conda environment `ML`).
- **Detection Model**: Ultralytics YOLOv8n (nano variant: ~3.2M parameters, ~8.7 GFLOPs at 640x640).
- **Core Math & Loss Verification**: TensorFlow 2.21 / Keras 3 (vectorized implementations of IoU, GIoU, DIoU, CIoU in `src/losses/iou_loss.py`).
- **Loss Patching Mechanism**: Custom callback in `scripts/run_loss_sweep.py` dynamically monkey-patches `ultralytics.utils.loss.BboxLoss` to override the bounding-box loss during training without editing external package source code.
- **Explainability**: PyTorch Grad-CAM / EigenCAM (`pytorch_grad_cam`) applied to the penultimate feature layer (`model.model.model[-2]`).
- **Deployment & Latency**: ONNX (FP32 export) and ONNX Runtime CPUExecutionProvider (threaded inference profiling).
- **Testing**: Python `unittest` suite in `tests/test_losses.py` (executable via `make test`).

---

## 4. Pipeline Structure (Phases 0 Through 4)

### Phase 0: Data Preparation & Verification
- **Code**: `scripts/prepare_data.py`, `scripts/dataset_summary.py`, `notebooks/data_preparation.ipynb`.
- **Process**:
  1. Checks for local raw archive or downloads `FracAtlas.zip` (~338 MB) directly from Figshare (`https://ndownloader.figshare.com/files/65518038`).
  2. Validates label files (normalized coordinates in [0, 1], class index 0).
  3. Stratifies data into train, val, test partitions.
  4. Copies images into standard YOLO directory layout: `data/dataset/{train,val,test}/{images,labels}/`.
  5. Computes statistics and visual diagnostics.
- **Generated Outputs**:
  - `results/dataset_summary/class_dist.png`: Bar chart of fractured vs background images per split.
  - `results/dataset_summary/box_size_dist.png`: Relative box area histogram (small: <1% area, medium: 1-9%, large: >=9%).
  - `results/dataset_summary/resolution_dist.png`: Scatter plot of image dimensions.
  - `results/dataset_summary/samples_train.png`: 8 sample radiographs with ground-truth boxes.
  - `results/dataset_summary/summary.json`: Tabulated counts and resolution metrics.

### Phase 1: Baseline Establishment
- **Code**: `scripts/train_baseline.py`, `notebooks/baseline.ipynb`.
- **Process**: Trains standard YOLOv8n using Ultralytics default CIoU loss for 50 epochs (patience 30) at 640x640 resolution with SGD optimizer, seed 42.
- **Generated Outputs**:
  - `results/baseline_seed42/weights/best.pt`: Best model weights.
  - `results/baseline_seed42/metrics.json`: Validation and test mAP50, mAP50-95, precision, and recall.
  - `results/baseline_seed42/training_curves.png`: Training/validation box loss and mAP curves across epochs.

### Phase 2: Bounding-Box Regression Loss Comparison
- **Code**: `scripts/run_loss_sweep.py`, `scripts/plot_loss_results.py`, `notebooks/loss_comparison.ipynb`.
- **Process**: Runs an 8-experiment sweep testing 4 loss formulations across 2 fixed random seeds:
  - Losses: `iou`, `giou`, `diou`, `ciou`.
  - Seeds: `42`, `7`.
  - Controls: All other hyperparameters held strictly constant (epochs: 50, batch: 16, resolution: 640, lr0: 0.01, momentum: 0.937, weight_decay: 0.0005, mosaic: 1.0, fliplr: 0.5).
- **Generated Outputs**:
  - `results/loss_sweep_raw.csv`: Metric records for every individual run.
  - `results/loss_sweep_summary.csv`: Aggregated mean and standard deviation per loss variant.
  - `results/loss_comparison.png`: Comparative bar chart of mAP50 and mAP50-95 with error bars.
  - `results/best_run.txt`: Text file recording the run name of the top-performing configuration.

### Phase 3: CPU Deployment Benchmark
- **Code**: `scripts/export_benchmark.py`, `notebooks/benchmark.ipynb`.
- **Process**: Takes the best checkpoint identified in `results/best_run.txt`, exports to ONNX FP32 format, validates numeric consistency, and profiles inference latency over 100 timed iterations (10 warmup) at batch size 1 using 4 CPU threads.
- **Generated Outputs**:
  - `results/benchmark.json`: Contains model file size (MB), parameter count (M), intra-op threads, mean latency (ms), standard deviation (ms), 50th/95th percentile latency (ms), throughput (FPS), and ONNX validation mAP.

### Phase 4: Explainability & Error Diagnostics
- **Code**: `scripts/error_analysis.py`, `scripts/gradcam_vis.py`, `notebooks/error_analysis.ipynb`.
- **Process**:
  1. EigenCAM Feature Saliency: Extracts activations from layer `model.model.model[-2]` and generates visual heatmaps overlaying input radiographs.
  2. Error Classification: Evaluates test predictions against ground truth (IoU threshold 0.5) to partition detections into True Positives, False Positives (spurious alarms), and False Negatives (misses).
  3. Scale-Stratified Evaluation: Groups fractures into relative area buckets (small: <1%, medium: 1-9%, large: >=9%) and measures recall per bucket.
- **Generated Outputs**:
  - `results/analysis/gradcam_saliency.png`: Multi-sample visual comparison of input radiograph vs feature activation map.
  - `results/analysis/false_negatives.png`: Visual gallery of missed fractures with ground truth indicated.
  - `results/analysis/false_positives.png`: Visual gallery of false alarm predictions with confidence scores.
  - `results/analysis/size_bucket_recall.png`: Bar chart of fracture recall across scale buckets.
  - `results/analysis/analysis_summary.json`: Counts and recall rates by bucket.

---

## 5. File Map

```
YOLO-research/
├── configs/
│   └── base.yaml                 # Central hyperparameter configuration file
├── notebooks/
│   ├── data_preparation.ipynb    # Interactive Phase 0 notebook
│   ├── baseline.ipynb            # Interactive Phase 1 baseline training
│   ├── loss_comparison.ipynb     # Interactive Phase 2 loss comparison sweep
│   ├── benchmark.ipynb           # Interactive Phase 3 CPU latency benchmarking
│   └── error_analysis.ipynb      # Interactive Phase 4 saliency and error galleries
├── scripts/
│   ├── prepare_data.py           # Ingestion, validation, and split generation
│   ├── dataset_summary.py        # Dataset statistics and exploratory figures
│   ├── train_baseline.py         # Baseline training CLI
│   ├── run_loss_sweep.py         # 4-loss x 2-seed sweep runner
│   ├── plot_loss_results.py      # Results aggregation, summary CSV, and error bar plots
│   ├── export_benchmark.py       # ONNX export and CPU latency measurement
│   ├── error_analysis.py         # FP/FN galleries and scale-stratified evaluation
│   └── gradcam_vis.py            # EigenCAM saliency map generator
├── src/
│   ├── losses/
│   │   └── iou_loss.py           # Tensor implementations of IoU, GIoU, DIoU, CIoU
│   └── utils/
│       ├── config.py             # Configuration parser and path resolution
│       └── seed.py               # Deterministic seed configuration
├── tests/
│   └── test_losses.py            # Unit tests for identical, disjoint, and nested boxes
├── docs/
│   └── summary.md                # One-page fellowship summary document
├── Makefile                      # CLI reproduction targets (make all, make phase0-4, make test)
├── requirements.txt              # Pinned package dependencies
└── README.md                     # Main GitHub project presentation
```

---

## 6. Execution Instructions

### Running the Test Suite
```bash
make test
```
Verifies loss functions on identical boxes (loss = 0), disjoint boxes (loss >= 1), and nested boxes.

### Running via Make (End-to-End or Phase-by-Phase)
```bash
# Full automated pipeline
make all

# Or run individual stages:
make phase0    # Ingest data, verify labels, create splits, generate summary figures
make phase1    # Train YOLOv8n baseline model
make phase2    # Execute multi-loss sweep and plot error bar charts
make phase3    # Export best model to ONNX and benchmark CPU latency
make phase4    # Produce saliency heatmaps, error galleries, and size recall plots
```

### Running in Cloud Environments (Google Colab / Kaggle)
Colab uses system Python directly rather than Conda. Override the Python interpreter:
```bash
!pip install -q -r requirements.txt
!make PYTHON=python3 all
```

---

## 7. Results Interpretation Guidelines

1. **Loss Differences vs Variance**:
   - The comparison summary is stored in `results/loss_sweep_summary.csv`.
   - If performance differences across IoU, GIoU, DIoU, and CIoU are smaller than the standard deviation across random seeds (`val_mAP50_std`), the project concludes a valid scientific **null result**: on small-sample medical radiograph datasets, loss variant choice does not meaningfully impact localization relative to feature representations.
2. **CPU Latency Feasibility**:
   - Target deployment latency recorded in `results/benchmark.json` is typically 30-45 ms per frame on standard quad-core x86-64 CPUs, corresponding to ~22-33 FPS. This demonstrates real-time viability on hospital hardware without GPU acceleration.
3. **Scale Sensitivity**:
   - Results in `results/analysis/analysis_summary.json` typically show lower recall on small fractures (<1% image area) compared to medium/large fractures, highlighting that local trabecular contrast is the primary failure mode rather than gross anatomical confusion.
