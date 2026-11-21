import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config
from src.utils.seed import set_seed


def main(config_path: str):
    cfg = load_config(config_path)
    set_seed(cfg["seed"])

    results_dir = Path(cfg["paths"]["results_root"])
    run_name = "baseline_seed42"
    run_dir = results_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    data_yaml_file = results_dir / "data_yaml_path.txt"
    if data_yaml_file.exists():
        data_yaml = Path(data_yaml_file.read_text().strip())
    else:
        data_yaml = Path(cfg["paths"]["dataset_dir"]) / "data.yaml"

    assert data_yaml.exists(), f"data.yaml not found at {data_yaml}"

    train_cfg = cfg["training"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Starting baseline training on {device}")

    model = YOLO(train_cfg["model"])

    resume_ckpt = run_dir / "weights" / "last.pt"
    if resume_ckpt.exists():
        print(f"Resuming training from {resume_ckpt}")
        results = model.train(resume=str(resume_ckpt))
    else:
        results = model.train(
            data=str(data_yaml),
            epochs=train_cfg["epochs"],
            batch=train_cfg["batch_size"],
            imgsz=train_cfg["image_size"],
            device=device,
            seed=cfg["seed"],
            patience=train_cfg["patience"],
            project=str(results_dir),
            name=run_name,
            exist_ok=True,
            optimizer=train_cfg["optimizer"],
            lr0=train_cfg["lr0"],
            lrf=train_cfg["lrf"],
            momentum=train_cfg["momentum"],
            weight_decay=train_cfg["weight_decay"],
            warmup_epochs=train_cfg["warmup_epochs"],
            mosaic=train_cfg["mosaic"],
            mixup=train_cfg["mixup"],
            degrees=train_cfg["degrees"],
            flipud=train_cfg["flipud"],
            fliplr=train_cfg["fliplr"],
            box=7.5,
            cls=0.5,
            dfl=1.5,
            verbose=True,
        )

    best_pt = run_dir / "weights" / "best.pt"
    print(f"Evaluating best checkpoint: {best_pt}")
    eval_model = YOLO(str(best_pt))

    val_metrics = eval_model.val(data=str(data_yaml), split="val", imgsz=train_cfg["image_size"], device=device)
    test_metrics = eval_model.val(data=str(data_yaml), split="test", imgsz=train_cfg["image_size"], device=device)

    summary_metrics = {
        "run": run_name,
        "loss": "ciou",
        "seed": cfg["seed"],
        "val": {
            "mAP50": float(val_metrics.box.map50),
            "mAP50-95": float(val_metrics.box.map),
            "precision": float(val_metrics.box.mp),
            "recall": float(val_metrics.box.mr),
        },
        "test": {
            "mAP50": float(test_metrics.box.map50),
            "mAP50-95": float(test_metrics.box.map),
            "precision": float(test_metrics.box.mp),
            "recall": float(test_metrics.box.mr),
        },
    }

    metrics_file = run_dir / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(summary_metrics, f, indent=2)

    with open(results_dir / "best_model_path.txt", "w") as f:
        f.write(str(best_pt.resolve()) + "\n")

    # Plot training curves if results.csv is available
    csv_file = run_dir / "results.csv"
    if csv_file.exists():
        df = pd.read_csv(csv_file)
        df.columns = [c.strip() for c in df.columns]

        fig, axes = plt.subplots(2, 2, figsize=(10, 8))
        if "train/box_loss" in df:
            axes[0, 0].plot(df["epoch"], df["train/box_loss"], label="Train Box Loss")
            if "val/box_loss" in df:
                axes[0, 0].plot(df["epoch"], df["val/box_loss"], label="Val Box Loss")
            axes[0, 0].set_title("Box Loss")
            axes[0, 0].legend()

        if "metrics/mAP50(B)" in df:
            axes[0, 1].plot(df["epoch"], df["metrics/mAP50(B)"], label="mAP50", color="orange")
            axes[0, 1].set_title("mAP50")
            axes[0, 1].legend()

        if "metrics/mAP50-95(B)" in df:
            axes[1, 0].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="mAP50-95", color="green")
            axes[1, 0].set_title("mAP50-95")
            axes[1, 0].legend()

        if "metrics/precision(B)" in df and "metrics/recall(B)" in df:
            axes[1, 1].plot(df["epoch"], df["metrics/precision(B)"], label="Precision")
            axes[1, 1].plot(df["epoch"], df["metrics/recall(B)"], label="Recall")
            axes[1, 1].set_title("Precision & Recall")
            axes[1, 1].legend()

        plt.tight_layout()
        plt.savefig(run_dir / "training_curves.png", dpi=150)
        plt.close()

    print(f"Baseline complete. Results saved in {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
