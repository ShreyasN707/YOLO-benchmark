"""
scripts/dataset_summary.py

Phase 0, Step 4 — Dataset statistics and sample visualisation.

Outputs (all saved to results/dataset_summary/):
  - summary.json        : image counts, class dist, box-size stats, resolution stats
  - class_dist.png      : bar chart of fractured vs non-fractured per split
  - box_size_dist.png   : histogram of box area (% of image) across train set
  - resolution_dist.png : histogram of image heights and widths
  - samples_train.png   : 8 random training images with bounding boxes drawn
  - samples_val.png     : 4 random val images with boxes

Usage:
    conda run -n ML python scripts/dataset_summary.py --config configs/base.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config
from src.utils.seed import set_seed

# FracAtlas anatomy region colours for sample image captions (cosmetic only)
ANATOMY_COLOURS = {
    "hand": "#4CAF50", "shoulder": "#2196F3", "hip": "#FF5722",
    "leg": "#9C27B0", "foot": "#FF9800", "arm": "#00BCD4",
    "unknown": "#9E9E9E",
}


# ---------------------------------------------------------------------------
# YOLO label reading
# ---------------------------------------------------------------------------

def read_yolo_boxes(label_path: Path) -> np.ndarray:
    """
    Read a YOLO label file and return an Nx5 array of [cls, cx, cy, w, h].
    Returns empty array for background images (empty label file).
    """
    with open(label_path, "r") as f:
        lines = [l.strip() for l in f if l.strip()]
    if not lines:
        return np.zeros((0, 5), dtype=float)
    boxes = []
    for line in lines:
        parts = line.split()
        boxes.append([float(x) for x in parts])
    return np.array(boxes, dtype=float)


def yolo_to_pixel(box: np.ndarray, W: int, H: int) -> tuple[int, int, int, int]:
    """
    Convert normalised YOLO box [cx, cy, w, h] to pixel [x1, y1, x2, y2].
    """
    cx, cy, bw, bh = box[1], box[2], box[3], box[4]
    x1 = int((cx - bw / 2) * W)
    y1 = int((cy - bh / 2) * H)
    x2 = int((cx + bw / 2) * W)
    y2 = int((cy + bh / 2) * H)
    return max(0, x1), max(0, y1), min(W, x2), min(H, y2)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_split_stats(split_dir: Path) -> dict:
    """
    Compute image count, fractured count, box count, resolution stats,
    and box-size (relative area) stats for one split.
    """
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"

    image_files = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.jpeg")) + \
                  sorted(img_dir.glob("*.png"))

    n_total      = 0
    n_fractured  = 0
    n_boxes_all  = 0
    widths:  list[int]   = []
    heights: list[int]   = []
    box_areas: list[float] = []  # relative area (w*h) in [0,1]

    for img_path in image_files:
        n_total += 1
        lbl_path = lbl_dir / (img_path.stem + ".txt")
        boxes = read_yolo_boxes(lbl_path) if lbl_path.exists() else np.zeros((0, 5))

        if len(boxes) > 0:
            n_fractured += 1
            n_boxes_all += len(boxes)
            # box relative areas: w * h (both normalised 0-1)
            for box in boxes:
                box_areas.append(float(box[3] * box[4]))

        # Image resolution
        try:
            with Image.open(img_path) as im:
                w, h = im.size
            widths.append(w)
            heights.append(h)
        except Exception:
            pass

    return {
        "n_total":     n_total,
        "n_fractured": n_fractured,
        "n_background": n_total - n_fractured,
        "n_boxes":     n_boxes_all,
        "avg_boxes_per_fractured": (n_boxes_all / n_fractured) if n_fractured > 0 else 0,
        "resolution": {
            "width_mean":  float(np.mean(widths))  if widths  else 0,
            "height_mean": float(np.mean(heights)) if heights else 0,
            "width_min":   int(np.min(widths))     if widths  else 0,
            "width_max":   int(np.max(widths))     if widths  else 0,
            "height_min":  int(np.min(heights))    if heights else 0,
            "height_max":  int(np.max(heights))    if heights else 0,
        },
        "box_areas": box_areas,  # kept for plots; removed before JSON save
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_class_distribution(stats: dict[str, dict], out_path: Path) -> None:
    """Bar chart: fractured vs background per split."""
    splits = ["train", "val", "test"]
    frac_counts = [stats[s]["n_fractured"]  for s in splits]
    bg_counts   = [stats[s]["n_background"] for s in splits]

    x = np.arange(len(splits))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4))
    b1 = ax.bar(x - width/2, frac_counts, width, label="Fractured",   color="#E53935")
    b2 = ax.bar(x + width/2, bg_counts,   width, label="Background",  color="#1E88E5")
    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.set_ylabel("Image count")
    ax.set_title("FracAtlas — Class distribution per split")
    ax.legend()
    ax.bar_label(b1, padding=2)
    ax.bar_label(b2, padding=2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Saved {out_path.name}")


def plot_box_size_distribution(all_areas: list[float], out_path: Path) -> None:
    """
    Histogram of bounding box relative area (w*h in [0,1]).
    Annotated with small/medium/large thresholds from COCO convention
    (adapted for relative area: small < 0.01, medium 0.01-0.09, large > 0.09).
    """
    arr = np.array(all_areas)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(arr, bins=40, color="#43A047", edgecolor="white")
    ax.axvline(0.01,  color="orange", linestyle="--", label="small/medium boundary (1%)")
    ax.axvline(0.09,  color="red",    linestyle="--", label="medium/large boundary (9%)")
    ax.set_xlabel("Relative box area (w × h, normalised)")
    ax.set_ylabel("Count")
    ax.set_title("FracAtlas — Bounding box size distribution (training set)")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()

    n_small  = (arr <  0.01).sum()
    n_medium = ((arr >= 0.01) & (arr < 0.09)).sum()
    n_large  = (arr >= 0.09).sum()
    print(f"  Box size buckets — small: {n_small}, medium: {n_medium}, large: {n_large}")
    print(f"  Saved {out_path.name}")


def plot_resolution_distribution(train_dir: Path, out_path: Path) -> None:
    """Scatter plot of image widths vs heights for the training set."""
    img_files = list((train_dir / "images").glob("*.jpg")) + \
                list((train_dir / "images").glob("*.png"))
    ws, hs = [], []
    for f in img_files:
        try:
            with Image.open(f) as im:
                w, h = im.size
            ws.append(w); hs.append(h)
        except Exception:
            pass

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(ws, hs, alpha=0.3, s=5, color="#7B1FA2")
    ax.set_xlabel("Width (px)")
    ax.set_ylabel("Height (px)")
    ax.set_title("FracAtlas — Image resolution distribution (train set)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"  Saved {out_path.name}")


def draw_samples(
    split_dir: Path,
    out_path: Path,
    n: int = 8,
    seed: int = 42,
    title: str = "Sample images with bounding boxes",
) -> None:
    """
    Draw n random images (preferring fractured ones) with their boxes.
    Saves a grid figure.
    """
    img_dir = split_dir / "images"
    lbl_dir = split_dir / "labels"

    # Prefer fractured images for the sample grid
    all_imgs = list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png"))
    rng = np.random.default_rng(seed)

    # Sort by whether they have boxes
    with_boxes    = [f for f in all_imgs if
                     (lbl_dir / (f.stem + ".txt")).exists() and
                     (lbl_dir / (f.stem + ".txt")).stat().st_size > 0]
    without_boxes = [f for f in all_imgs if f not in set(with_boxes)]

    # Fill up to n: take as many fractured as possible, then fill with background
    n_frac = min(n, len(with_boxes))
    n_bg   = min(n - n_frac, len(without_boxes))
    chosen = (list(rng.choice(with_boxes, n_frac, replace=False)) +
              list(rng.choice(without_boxes, n_bg, replace=False)) if without_boxes else [])
    chosen = chosen[:n]

    cols = 4
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.5))
    axes = np.array(axes).flatten()

    for i, img_path in enumerate(chosen):
        ax = axes[i]
        with Image.open(img_path) as im:
            arr = np.array(im.convert("RGB"))
        W, H = im.size

        ax.imshow(arr, cmap="gray" if arr.shape[2] == 1 else None)
        ax.axis("off")

        lbl_path = lbl_dir / (img_path.stem + ".txt")
        boxes = read_yolo_boxes(lbl_path) if lbl_path.exists() else np.zeros((0, 5))
        for box in boxes:
            x1, y1, x2, y2 = yolo_to_pixel(box, W, H)
            rect = mpatches.Rectangle(
                (x1, y1), x2 - x1, y2 - y1,
                linewidth=2, edgecolor="#FF1744", facecolor="none"
            )
            ax.add_patch(rect)

        caption = img_path.stem[:15]
        label   = "Fractured" if len(boxes) > 0 else "Background"
        ax.set_title(f"{caption}\n{label}", fontsize=8,
                     color="red" if len(boxes) > 0 else "gray")

    # Hide unused axes
    for j in range(len(chosen), len(axes)):
        axes[j].axis("off")

    fig.suptitle(title, fontsize=11, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved {out_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(config_path: str) -> None:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    dataset_dir = Path(cfg["paths"]["dataset_dir"])
    out_dir     = Path(cfg["paths"]["results_root"]) / "dataset_summary"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n[1/4] Computing per-split statistics...")
    stats: dict[str, dict] = {}
    all_train_areas: list[float] = []

    for split in ["train", "val", "test"]:
        split_dir = dataset_dir / split
        if not split_dir.exists():
            print(f"    {split_dir} not found — run prepare_data.py first.")
            continue
        s = compute_split_stats(split_dir)
        if split == "train":
            all_train_areas = s.pop("box_areas")
        else:
            s.pop("box_areas", None)
        stats[split] = s
        print(f"  {split:5s}: total={s['n_total']}, fractured={s['n_fractured']}, "
              f"boxes={s['n_boxes']}, "
              f"W_mean={s['resolution']['width_mean']:.0f}, "
              f"H_mean={s['resolution']['height_mean']:.0f}")

    # Save JSON (strip box_areas; it's in plots)
    summary_path = out_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  Saved summary.json")

    print("\n[2/4] Generating class distribution chart...")
    plot_class_distribution(stats, out_dir / "class_dist.png")

    print("\n[3/4] Generating box-size distribution chart...")
    if all_train_areas:
        plot_box_size_distribution(all_train_areas, out_dir / "box_size_dist.png")
    else:
        print("  No boxes found in training set — skipping box-size plot.")

    print("\n[3b/4] Generating resolution distribution chart...")
    plot_resolution_distribution(dataset_dir / "train", out_dir / "resolution_dist.png")

    print("\n[4/4] Drawing sample images...")
    draw_samples(dataset_dir / "train", out_dir / "samples_train.png",
                 n=8, seed=cfg["seed"], title="Training samples with fracture boxes")
    draw_samples(dataset_dir / "val",   out_dir / "samples_val.png",
                 n=4, seed=cfg["seed"], title="Validation samples with fracture boxes")

    print(f"\n  Dataset summary saved to {out_dir}/")
    print(f"   Open results/dataset_summary/ to review plots and summary.json.")
    print(f"\n   NEXT: Confirm splits look correct, then run  make phase1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FracAtlas dataset summary")
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
