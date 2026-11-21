import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config


def main(config_path: str):
    cfg = load_config(config_path)
    results_dir = Path(cfg["paths"]["results_root"])

    best_run_file = results_dir / "best_run.txt"
    if best_run_file.exists():
        best_run_name = best_run_file.read_text().strip()
    else:
        best_run_name = "baseline_seed42"

    best_pt = results_dir / best_run_name / "weights" / "best.pt"
    assert best_pt.exists(), f"Checkpoint not found at {best_pt}"

    benchmark_cfg = cfg["benchmark"]
    threads = benchmark_cfg["num_threads"]
    num_warmup = benchmark_cfg["num_warmup_runs"]
    num_timed = benchmark_cfg["num_timed_runs"]
    imgsz = cfg["dataset"]["image_size"]

    print(f"Exporting {best_pt} to ONNX...")
    model = YOLO(str(best_pt))
    onnx_file = model.export(format="onnx", imgsz=imgsz, simplify=True)
    onnx_path = Path(onnx_file)

    pt_size_mb = os.path.getsize(best_pt) / (1024 * 1024)
    onnx_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    params_count = sum(p.numel() for p in model.model.parameters()) / 1e6

    print(f"PyTorch size: {pt_size_mb:.2f} MB")
    print(f"ONNX size   : {onnx_size_mb:.2f} MB")
    print(f"Params      : {params_count:.2f} M")

    # Benchmarking on CPU
    session_opts = ort.SessionOptions()
    session_opts.intra_op_num_threads = threads
    session = ort.InferenceSession(str(onnx_path), sess_options=session_opts, providers=["CPUExecutionProvider"])

    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)

    print(f"Running {num_warmup} warmups...")
    for _ in range(num_warmup):
        session.run(None, {input_name: dummy_input})

    print(f"Running {num_timed} timed iterations on CPU ({threads} threads)...")
    latencies = []
    for _ in range(num_timed):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        latencies.append((time.perf_counter() - t0) * 1000.0)

    latencies = np.array(latencies)
    mean_lat = float(np.mean(latencies))
    std_lat = float(np.std(latencies))
    p50 = float(np.percentile(latencies, 50))
    p95 = float(np.percentile(latencies, 95))
    throughput = 1000.0 / mean_lat

    print(f"CPU Latency : {mean_lat:.2f} ± {std_lat:.2f} ms")
    print(f"p50 / p95   : {p50:.2f} / {p95:.2f} ms")
    print(f"Throughput  : {throughput:.1f} fps")

    # Validate ONNX accuracy
    data_yaml_file = results_dir / "data_yaml_path.txt"
    if data_yaml_file.exists():
        data_yaml = str(Path(data_yaml_file.read_text().strip()))
    else:
        data_yaml = str(Path(cfg["paths"]["dataset_dir"]) / "data.yaml")

    print("Validating ONNX export accuracy...")
    onnx_model = YOLO(str(onnx_path))
    val_res = onnx_model.val(data=data_yaml, split="val", imgsz=imgsz, device="cpu")

    bench_results = {
        "model": best_run_name,
        "pt_size_mb": round(pt_size_mb, 2),
        "onnx_size_mb": round(onnx_size_mb, 2),
        "params_m": round(params_count, 2),
        "threads": threads,
        "latency_mean_ms": round(mean_lat, 2),
        "latency_std_ms": round(std_lat, 2),
        "latency_p50_ms": round(p50, 2),
        "latency_p95_ms": round(p95, 2),
        "throughput_fps": round(throughput, 1),
        "cpu_processor": platform.processor(),
        "cpu_count": psutil.cpu_count(logical=False),
        "onnx_val_mAP50": float(val_res.box.map50),
        "onnx_val_mAP50_95": float(val_res.box.map),
    }

    out_file = results_dir / "benchmark.json"
    with open(out_file, "w") as f:
        json.dump(bench_results, f, indent=2)

    print(f"Deployment benchmark results saved to {out_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.config)
