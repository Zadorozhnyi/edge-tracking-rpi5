"""TensorRT на GPU NVIDIA з того самого ONNX (Colab T4): engine, швидкість, точність і звірка з PyTorch FP32.

    python scripts/trt_colab.py          # у Colab з T4, ноутбук colab/trt_t4.ipynb

У Raspberry Pi 5 немає GPU NVIDIA, тож шлях ONNX -> TensorRT з умови треку перевіряю на T4 у Colab. T4 - не борт і
не Jetson: мета - показати, що той самий ONNX без змін іде в TensorRT і дає ті самі бокси, а не порівнювати плати.
Точність задає сам ONNX, як у занятті 17 (TensorRT 11 строго типізований):
  trt_fp32       weights/yolo26n_visdrone.onnx                  FP32
  trt_fp16       FP16-ONNX 640 x 640, експорт Ultralytics на GPU з тих самих ваг
  trt_rect_fp16  FP16-ONNX 640 x 384
  trt_int8       weights/yolo26n_visdrone.int8_trt.onnx         Q/DQ int8 на згортках (scripts/quantize.py --trt), решта FP32
Швидкість: engine з входом уже в GPU (як trtexec, без копій) і виклик з numpy (копії CPU <-> GPU, як у пайплайні),
раунди по черзі. Точність: scripts/det_pipeline.py --ref fp32 (mAP і recall з CI), scripts/parity.py (IoU >= 0.9).
Результат - results/trt_t4.json, results/detp_trt_*.json, results/parity_t4.json.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from edgetrack import pipeline  # noqa: E402
from bench import bench_rounds  # noqa: E402

W = ROOT / "weights"
PT = W / "yolo26n_visdrone.pt"
VARIANTS = {
    "trt_fp32": W / "yolo26n_visdrone.onnx",
    "trt_fp16": W / "yolo26n_visdrone_fp16.onnx",
    "trt_rect_fp16": W / "yolo26n_visdrone_640x384_fp16.onnx",
    "trt_int8": W / "yolo26n_visdrone.int8_trt.onnx",
}


def env() -> dict:
    import tensorrt as trt
    import torch
    import ultralytics
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return {"gpu": smi, "tensorrt": trt.__version__, "torch": torch.__version__, "cuda": torch.version.cuda,
            "ultralytics": ultralytics.__version__, "python": sys.version.split()[0]}


def main():
    pipeline.export_onnx(PT, VARIANTS["trt_fp16"], 640, half=True)
    pipeline.export_onnx(PT, VARIANTS["trt_rect_fp16"], [384, 640], half=True)
    res = {"env": env(), "variants": {}}
    backends = {}
    for tag, onnx_path in VARIANTS.items():
        t = time.perf_counter()
        plan = pipeline.build_trt(onnx_path)
        b = pipeline.TrtBackend(plan)
        backends[tag] = b
        res["variants"][tag] = {"onnx": onnx_path.name, "build_s": round(time.perf_counter() - t, 1),
                                "plan_mb": round(plan.stat().st_size / 1e6, 2), "input": list(b.imgsz),
                                "input_dtype": str(b.in_dtype).replace("torch.", "")}
        print(tag, res["variants"][tag], flush=True)
    xs = {t: np.random.default_rng(0).random((1, 3, b.imgsz[1], b.imgsz[0]), dtype=np.float32)
          for t, b in backends.items()}
    for t, b in backends.items():
        b(xs[t])                                    # вхід лежить у GPU для заміру без копій
    gpu = bench_rounds({t: b.run_gpu for t, b in backends.items()}, warmup=50, iters=300, rounds=5)
    host = bench_rounds({t: (lambda b, x: (lambda: b(x)))(b, xs[t]) for t, b in backends.items()},
                        warmup=50, iters=300, rounds=5)
    for t in backends:
        res["variants"][t]["engine_ms"] = gpu[t]
        res["variants"][t]["call_with_copies_ms"] = host[t]
        print(f"{t}: engine p50 {gpu[t]['p50']:.3f} мс, з копіями {host[t]['p50']:.3f} мс", flush=True)
    del backends
    out = ROOT / "results" / "trt_t4.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    py = sys.executable
    for tag, onnx_path in VARIANTS.items():
        subprocess.run([py, "scripts/det_pipeline.py", "--backend", "tensorrt", "--model", str(onnx_path), "--tag", tag,
                        "--ref", "fp32", "--threads", "2"], cwd=ROOT, check=True)
    subprocess.run([py, "scripts/parity.py", "--device", "t4", "--threads", "2", "--tags", *VARIANTS], cwd=ROOT, check=True)
    print("->", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
