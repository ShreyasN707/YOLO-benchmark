import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def main(config_path: str):
    cfg = load_config(config_path)
    results_dir = Path(cfg["paths"]["results_root"])

    rows = []
    for metric_file in results_dir.glob("*/metrics.json"):
        with open(metric_file) as f:
            data = json.load(f)
        rows.append({
            "run": data.get("run", metric_file.parent.name),
            "loss": data.get("loss"),
            "seed": data.get("seed"),
            "val_mAP50": data["val"]["mAP50"],
            "val_mAP50_95": data["val"]["mAP50-95"],
            "val_precision": data["val"]["precision"],
            "val_recall": data["val"]["recall"],
            "test_mAP50": data["test"]["mAP50"],
            "test_mAP50_95": data["test"]["mAP50-95"],
            "test_precision": data["test"]["precision"],
            "test_recall": data["test"]["recall"],
        })

    if not rows:
        print("No metrics.json files found under results/.")
        return

    df = pd.DataFrame(rows)
    raw_csv = results_dir / "loss_sweep_raw.csv"
    df.to_csv(raw_csv, index=False)
    print(f"Saved raw results to {raw_csv}")

    # Group by loss
    grouped = df.groupby("loss").agg({
        "val_mAP50": ["mean", "std"],
        "val_mAP50_95": ["mean", "std"],
        "val_precision": ["mean", "std"],
        "val_recall": ["mean", "std"],
        "test_mAP50": ["mean", "std"],
        "test_mAP50_95": ["mean", "std"],
    })
    grouped.columns = ["_".join(col).strip() for col in grouped.columns.values]
    grouped = grouped.reset_index()

    summary_csv = results_dir / "loss_sweep_summary.csv"
    grouped.to_csv(summary_csv, index=False)
    print(f"Saved summary to {summary_csv}")
    print(grouped)

    # Find best run
    best_row = df.loc[df["val_mAP50"].idxmax()]
    best_run = str(best_row["run"])
    with open(results_dir / "best_run.txt", "w") as f:
        f.write(best_run + "\n")
    print(f"Best run based on Val mAP50: {best_run}")

    # Bar chart with error bars
    losses = grouped["loss"].tolist()
    x = np.arange(len(losses))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(
        x - width/2, grouped["val_mAP50_mean"], width,
        yerr=grouped["val_mAP50_std"].fillna(0), capsize=5, label="Val mAP50", color="#1976D2"
    )
    ax.bar(
        x + width/2, grouped["val_mAP50_95_mean"], width,
        yerr=grouped["val_mAP50_95_std"].fillna(0), capsize=5, label="Val mAP50-95", color="#388E3C"
    )

    ax.set_ylabel("Score")
    ax.set_title("Bounding-Box Regression Loss Comparison on FracAtlas (YOLOv8n)")
    ax.set_xticks(x)
    ax.set_xticklabels([l.upper() for l in losses])
    ax.set_ylim(0, max(1.0, (grouped["val_mAP50_mean"].max() + 0.1)))
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.5)

    plt.tight_layout()
    chart_path = results_dir / "loss_comparison.png"
    plt.savefig(chart_path, dpi=150)
    plt.close()
    print(f"Saved comparison chart to {chart_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
