import argparse
import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.loss import BboxLoss

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config
from src.utils.seed import set_seed

_IOU_FLAGS = {
    "iou":  {"GIoU": False, "DIoU": False, "CIoU": False},
    "giou": {"GIoU": True,  "DIoU": False, "CIoU": False},
    "diou": {"GIoU": False, "DIoU": True,  "CIoU": False},
    "ciou": {"GIoU": False, "DIoU": False, "CIoU": True},
}


def _make_bbox_loss_cls(iou_type: str):
    flags = _IOU_FLAGS[iou_type]

    class PatchedBboxLoss(BboxLoss):
        def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                    target_scores, target_scores_sum, fg_mask):
            import ultralytics.utils.loss as _loss_mod
            original = _loss_mod.bbox_iou

            def _patched_iou(box1, box2, xywh=True, eps=1e-7, **_ignored):
                return original(box1, box2, xywh=xywh, eps=eps, **flags)

            _loss_mod.bbox_iou = _patched_iou
            try:
                result = super().forward(
                    pred_dist, pred_bboxes, anchor_points,
                    target_bboxes, target_scores, target_scores_sum, fg_mask
                )
            finally:
                _loss_mod.bbox_iou = original

            return result

    PatchedBboxLoss.__name__ = f"BboxLoss_{iou_type.upper()}"
    return PatchedBboxLoss


def make_patched_model(model_path: str, iou_type: str) -> YOLO:
    if iou_type not in _IOU_FLAGS:
        raise ValueError(f"Unknown iou_type: {iou_type!r}. Supported: {list(_IOU_FLAGS)}")

    model = YOLO(model_path)
    patched_cls = _make_bbox_loss_cls(iou_type)

    def on_train_start(trainer):
        if hasattr(trainer, "criterion") and hasattr(trainer.criterion, "box"):
            old = trainer.criterion.box
            trainer.criterion.box = patched_cls(old.reg_max).to(old.proj.device)

    model.add_callback("on_train_start", on_train_start)
    return model


def main(config_path: str):
    cfg = load_config(config_path)
    results_dir = Path(cfg["paths"]["results_root"])

    data_yaml_file = results_dir / "data_yaml_path.txt"
    if data_yaml_file.exists():
        data_yaml = Path(data_yaml_file.read_text().strip())
    else:
        data_yaml = Path(cfg["paths"]["dataset_dir"]) / "data.yaml"

    assert data_yaml.exists(), f"data.yaml not found at {data_yaml}"

    train_cfg = cfg["training"]
    losses = cfg["loss_sweep"]["losses"]
    seeds = train_cfg["seeds"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Beginning loss sweep across losses={losses}, seeds={seeds} on device={device}")

    for loss_name in losses:
        for seed_val in seeds:
            set_seed(seed_val)
            run_name = f"loss_{loss_name}_seed{seed_val}"
            run_dir = results_dir / run_name
            best_pt = run_dir / "weights" / "best.pt"

            if best_pt.exists():
                print(f"Found existing run {run_name}, skipping.")
                continue

            print(f"\n--- Training {run_name} ---")
            model = make_patched_model(train_cfg["model"], loss_name)

            resume_ckpt = run_dir / "weights" / "last.pt"
            if resume_ckpt.exists():
                print(f"Resuming from {resume_ckpt}")
                model.train(resume=str(resume_ckpt))
            else:
                model.train(
                    data=str(data_yaml),
                    epochs=train_cfg["epochs"],
                    batch=train_cfg["batch_size"],
                    imgsz=train_cfg["image_size"],
                    device=device,
                    seed=seed_val,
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
                    verbose=False,
                )

            # Evaluate
            eval_model = YOLO(str(best_pt))
            val_res = eval_model.val(data=str(data_yaml), split="val", imgsz=train_cfg["image_size"], device=device)
            test_res = eval_model.val(data=str(data_yaml), split="test", imgsz=train_cfg["image_size"], device=device)

            metrics = {
                "run": run_name,
                "loss": loss_name,
                "seed": seed_val,
                "val": {
                    "mAP50": float(val_res.box.map50),
                    "mAP50-95": float(val_res.box.map),
                    "precision": float(val_res.box.mp),
                    "recall": float(val_res.box.mr),
                },
                "test": {
                    "mAP50": float(test_res.box.map50),
                    "mAP50-95": float(test_res.box.map),
                    "precision": float(test_res.box.mp),
                    "recall": float(test_res.box.mr),
                },
            }

            with open(run_dir / "metrics.json", "w") as f:
                json.dump(metrics, f, indent=2)

    print("\nLoss sweep complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
