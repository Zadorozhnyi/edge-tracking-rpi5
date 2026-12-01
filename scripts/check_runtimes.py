"""Чи працюють усі варіанти моделі на цьому пристрої: завантаження, один інференс, кількість боксів і відхилення
сирого виходу від PyTorch FP32 на тому самому кадрі.

    .venv/bin/python scripts/check_runtimes.py --threads 4
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import pipeline, visdrone  # noqa: E402
from edgetrack.env import device_name  # noqa: E402

W = "weights/yolo26n_visdrone"
VARIANTS = (("pytorch", f"{W}.pt"), ("onnxruntime", f"{W}.onnx"), ("onnxruntime", f"{W}.int8_ort_full.onnx"),
            ("openvino", f"{W}.onnx"), ("openvino", f"{W}.int8_ov.xml"), ("ncnn", f"{W}_ncnn_model"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    frame = cv2.imread(str(visdrone.frame_paths("uav0000268_05773_v")[100]))
    x = pipeline.Letterbox(frame.shape[1], frame.shape[0])(frame)
    print(device_name(), f"{a.threads} пот.")
    ref = None
    for kind, path in VARIANTS:
        t = time.perf_counter()
        be = pipeline.make_backend(kind, ROOT / path, a.threads)
        load = time.perf_counter() - t
        be(x)
        t = time.perf_counter()
        y = be(x)
        ms = (time.perf_counter() - t) * 1000
        ref = y if ref is None else ref
        print(f"  {kind:12s} {Path(path).name:35s} завантаження {load:5.1f} с, інференс {ms:7.1f} мс, "
              f"боксів {len(pipeline.decode(y))}, max |y - y_pytorch| {float(np.abs(y - ref).max()):.3f}", flush=True)


if __name__ == "__main__":
    main()
