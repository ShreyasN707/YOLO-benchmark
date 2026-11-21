import argparse
import json
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def read_boxes(lbl_file: Path):
    if not lbl_file.exists():
        return []
    boxes = []
    with open(lbl_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 5:
                boxes.append([float(x) for x in parts[1:]])
    return boxes


def compute_box_iou(box1, box2):
    cx1, cy1, w1, h1 = box1
    cx2, cy2, w2, h2 = box2
    x1_a, y1_a, x2_a, y2_a = cx1 - w1/2, cy1 - h1/2, cx1 + w1/2, cy1 + h1/2
    x1_b, y1_b, x2_b, y2_b = cx2 - w2/2, cy2 - h2/2, cx2 + w2/2, cy2 + h2/2
    inter_w = max(0.0, min(x2_a, x2_b) - max(x1_a, x1_b))
    inter_h = max(0.0, min(y2_a, y2_b) - max(y1_a, y1_b))
    inter_area = inter_w * inter_h
    union_area = (w1 * h1) + (w2 * h2) - inter_area
    return inter_area / union_area if union_area > 0 else 0.0


def draw_gallery(cases, title, out_path, is_fn=True, max_items=6):
    if not cases:
        return
    selected = cases[:max_items]
    cols = min(3, len(selected))
    rows = (len(selected) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    if len(selected) == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, case in enumerate(selected):
        ax = axes[idx]
        im = Image.open(case["img"]).convert("RGB")
        w, h = im.size
        ax.imshow(im, cmap="gray")
        ax.axis("off")

        if is_fn:
            cx, cy, bw, bh = case["gt"]
            x1, y1 = (cx - bw/2) * w, (cy - bh/2) * h
            rect = mpatches.Rectangle((x1, y1), bw*w, bh*h, linewidth=2, edgecolor="#00E676", facecolor="none")
            ax.add_patch(rect)
            ax.set_title(f"FN: {case['img'].name}\nRel Area: {bw*bh:.3f}", fontsize=9)
        else:
            cx, cy, bw, bh = case["pred"]
            x1, y1 = (cx - bw/2) * w, (cy - bh/2) * h
            rect = mpatches.Rectangle((x1, y1), bw*w, bh*h, linewidth=2, edgecolor="#FF1744", facecolor="none")
            ax.add_patch(rect)
            ax.set_title(f"FP: {case['img'].name}\nConf: {case['conf']:.2f}", fontsize=9)

    for j in range(len(selected), len(axes)):
        axes[j].axis("off")

    plt.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def main(config_path: str):
    cfg = load_config(config_path)
    results_dir = Path(cfg["paths"]["results_root"])
    analysis_dir = results_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    best_run_file = results_dir / "best_run.txt"
    if best_run_file.exists():
        best_run_name = best_run_file.read_text().strip()
    else:
        best_run_name = "baseline_seed42"

    best_pt = results_dir / best_run_name / "weights" / "best.pt"
    assert best_pt.exists(), f"Weights not found at {best_pt}"

    dataset_dir = Path(cfg["paths"]["dataset_dir"])
    test_img_dir = dataset_dir / "test" / "images"
    test_lbl_dir = dataset_dir / "test" / "labels"

    model = YOLO(str(best_pt))
    test_images = sorted(list(test_img_dir.glob("*.jpg")) + list(test_img_dir.glob("*.png")))

    false_negatives = []
    false_positives = []
    all_gt_boxes = []

    preds = model.predict(test_images, conf=0.25, imgsz=cfg["dataset"]["image_size"], verbose=False)

    for img_file, pred in zip(test_images, preds):
        lbl_file = test_lbl_dir / (img_file.stem + ".txt")
        gt_boxes = read_boxes(lbl_file)

        pred_boxes = []
        if pred.boxes is not None and len(pred.boxes) > 0:
            xywhn = pred.boxes.xywhn.cpu().numpy()
            confs = pred.boxes.conf.cpu().numpy()
            for box, conf in zip(xywhn, confs):
                pred_boxes.append((box.tolist(), float(conf)))

        matched_gt = set()
        matched_pred = set()

        for g_idx, g_box in enumerate(gt_boxes):
            best_iou = 0.0
            best_p_idx = -1
            for p_idx, (p_box, p_conf) in enumerate(pred_boxes):
                iou = compute_box_iou(g_box, p_box)
                if iou > best_iou:
                    best_iou = iou
                    best_p_idx = p_idx

            is_tp = (best_iou >= 0.5)
            if is_tp:
                matched_gt.add(g_idx)
                matched_pred.add(best_p_idx)
            all_gt_boxes.append({"area": g_box[2] * g_box[3], "detected": is_tp})

        for g_idx, g_box in enumerate(gt_boxes):
            if g_idx not in matched_gt:
                false_negatives.append({"img": img_file, "gt": g_box})

        for p_idx, (p_box, p_conf) in enumerate(pred_boxes):
            if p_idx not in matched_pred:
                false_positives.append({"img": img_file, "pred": p_box, "conf": p_conf})

    # Save galleries
    draw_gallery(false_negatives, "False Negatives (Missed Fractures)", analysis_dir / "false_negatives.png", is_fn=True)
    draw_gallery(false_positives, "False Positives (Spurious Detections)", analysis_dir / "false_positives.png", is_fn=False)

    # Buckets
    buckets = {"Small (<1%)": [], "Medium (1-9%)": [], "Large (>=9%)": []}
    for item in all_gt_boxes:
        a = item["area"]
        if a < 0.01:
            buckets["Small (<1%)"].append(item["detected"])
        elif a < 0.09:
            buckets["Medium (1-9%)"].append(item["detected"])
        else:
            buckets["Large (>=9%)"].append(item["detected"])

    bucket_stats = {}
    for b_name, recs in buckets.items():
        total = len(recs)
        tp = sum(recs)
        recall = (tp / total) if total > 0 else 0.0
        bucket_stats[b_name] = {"total": total, "detected": tp, "recall": round(recall, 4)}

    # Plot size bucket recall
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(list(bucket_stats.keys()), [v["recall"] for v in bucket_stats.values()], color="#1976D2", width=0.5)
    ax.set_ylabel("Recall")
    ax.set_ylim(0, 1.05)
    ax.set_title("Fracture Recall by Bounding Box Size Bucket")
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.2%}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(analysis_dir / "size_bucket_recall.png", dpi=150)
    plt.close()

    summary_data = {
        "false_negatives_count": len(false_negatives),
        "false_positives_count": len(false_positives),
        "total_ground_truth_boxes": len(all_gt_boxes),
        "size_buckets": bucket_stats,
    }

    with open(analysis_dir / "analysis_summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"Error analysis saved in {analysis_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
