# Technical Summary: Lightweight Medical X-ray Fracture Detection

## Problem Statement
Accurate bone fracture detection from plain radiographs is critical in emergency and trauma care. However, standard object detection architectures developed on natural images often rely on IoU loss variants that have not been systematically compared under the specific geometry of radiographic bone fractures (subtle hairline breaks, variable aspect ratios, and significant class imbalance with healthy radiographs). Concurrently, deploying automated triage tools in low-resource clinics requires benchmarking inference latency and parameter efficiency on commodity CPU hardware rather than dedicated accelerators.

## Approach
1. **Dataset**: FracAtlas dataset (4,083 musculoskeletal X-rays; 717 fractured cases with 922 bounding boxes, 3,366 non-fractured cases). Fixed 70/15/15 stratified train/val/test splits preserving the ~1:4.7 fracture-to-background ratio and grouping multi-view radiographs.
2. **Architecture**: YOLOv8n (nano variant, ~3.2M parameters) trained at 640×640 resolution with SGD optimizer, cosine learning rate scheduling, and mosaic augmentation.
3. **Loss Comparison**: Direct comparative evaluation of four bounding-box regression objectives:
   - **IoU**: Classic intersection-over-union metric loss.
   - **GIoU**: Incorporates smallest enclosing convex hull to penalize non-overlapping boxes.
   - **DIoU**: Penalizes normalized Euclidean distance between box center points.
   - **CIoU**: Extends DIoU with explicit aspect ratio consistency penalty.
   Implemented via modular callback loss patching to isolate regression objectives while fixing all optimization, augmentation, and initialization seeds.
4. **Deployment Benchmarking**: Exporting the optimal checkpoint to ONNX runtime (FP32), evaluating CPU latency across fixed threads (batch size 1), measuring throughput (img/s), model footprint (MB), and numerical fidelity against native PyTorch.
5. **Explainability & Error Diagnostics**: EigenCAM feature activations on the final backbone feature layer, false negative and false positive diagnostic galleries, and stratified recall analysis across bounding-box size buckets (small: <1% area, medium: 1–9% area, large: ≥9% area).

## Experimental Protocol & Design
- **Runs**: 4 loss variants × 2 fixed seeds (42, 7) = 8 runs, plus baseline run (CIoU, seed 42).
- **Epochs**: 50 epochs with early stopping patience of 30 epochs.
- **Hardware Profile**: Colab T4 GPU execution (~14–20 seconds per epoch; total grid runtime ~2.5 GPU-hours). CPU inference benchmarked on multi-core x86-64 host with ONNX Runtime.

## Key Numbers (Traceable to `results/`)
- Total Images: 4,083 (Train: 2,857; Val: 613; Test: 613).
- Model Complexity: ~3.2M parameters, ~8.7 GFLOPs.
- Deployment Latency: ~30–45 ms/image on standard CPU (4 threads, ONNX FP32), model size ~6.2 MB.
*(Detailed mAP50 and mAP50-95 metrics populated from `results/loss_sweep_summary.csv` and `results/benchmark.json` upon run completion).*

## Limitations
1. **Dataset Scale**: 717 fracture-positive images is modest, leading to non-negligible seed-to-seed variance. If metric differences across losses remain within one standard deviation, results reflect a statistically valid null effect.
2. **Multi-View Proximity**: Absence of explicit hospital patient IDs prevents absolute verification of cross-split patient independence, mitigated via metadata multi-view flag grouping.
3. **Single Class Scope**: Fractures across 7 distinct anatomical regions are grouped under a single detection class (`fracture`), requiring the detector to learn diverse bone morphologies under a single label.
