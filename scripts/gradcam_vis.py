import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def compute_eigencam(torch_model, target_layer, img_path: Path, imgsz=640):
    img_pil = Image.open(img_path).convert("RGB").resize((imgsz, imgsz))
    img_np = np.array(img_pil, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)
    if torch.cuda.is_available():
        tensor = tensor.cuda()

    cam = EigenCAM(model=torch_model, target_layers=[target_layer])
    grayscale_cam = cam(input_tensor=tensor)[0]
    cam_image = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    return img_np, cam_image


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
    torch_model = model.model.eval()
    if torch.cuda.is_available():
        torch_model = torch_model.cuda()

    target_layer = torch_model.model[-2]

    # Select fractured images with labels
    fracture_files = []
    for f in sorted(test_img_dir.glob("*.jpg")) + sorted(test_img_dir.glob("*.png")):
        lbl = test_lbl_dir / (f.stem + ".txt")
        if lbl.exists() and lbl.stat().st_size > 0:
            fracture_files.append(f)

    samples = fracture_files[:4] if len(fracture_files) >= 4 else list(test_img_dir.glob("*.jpg"))[:4]
    if not samples:
        print("No test images found for saliency visualization.")
        return

    fig, axes = plt.subplots(len(samples), 2, figsize=(8, 3.5 * len(samples)))
    if len(samples) == 1:
        axes = np.expand_dims(axes, 0)

    for idx, f in enumerate(samples):
        orig, cam_overlay = compute_eigencam(torch_model, target_layer, f, imgsz=cfg["dataset"]["image_size"])
        axes[idx, 0].imshow(orig)
        axes[idx, 0].set_title(f"{f.name} (Original)", fontsize=10)
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(cam_overlay)
        axes[idx, 1].set_title(f"{f.name} (EigenCAM Saliency)", fontsize=10)
        axes[idx, 1].axis("off")

    plt.tight_layout()
    out_file = analysis_dir / "gradcam_saliency.png"
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saliency maps saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
