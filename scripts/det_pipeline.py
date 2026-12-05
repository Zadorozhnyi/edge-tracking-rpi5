"""mAP і recall за розміром для мого пайплайна на DET val, з різницею до опорної моделі (парний бутстреп).

    .venv/bin/python scripts/det_pipeline.py --backend pytorch --model weights/yolo26n_visdrone.pt --tag fp32
    .venv/bin/python scripts/det_pipeline.py --backend onnxruntime --model weights/yolo26n_visdrone.int8_ort.onnx \
        --tag int8_ort --ref fp32

Детекції кожного кадру зберігаються в runs/det_items/<tag>.npz, щоб порівнювати моделі без повторного прогону.
Результат - results/detp_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import det_metrics, pipeline  # noqa: E402

ITEMS = ROOT / "runs" / "det_items"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=("pytorch", "onnxruntime", "openvino", "ncnn", "tensorrt"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ref", help="tag опорної моделі, з якою порівнювати")
    ap.add_argument("--threads", type=int, default=8, help="потоки лише для швидкості оцінки, на метрики не впливають")
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()

    t = time.perf_counter()
    gt = det_metrics.load_det_gt(det_metrics.det_val_yaml())
    items = det_metrics.per_image(gt, det_metrics.predict_all(pipeline.make_backend(a.backend, a.model, a.threads), gt))
    det_metrics.save_items(items, ITEMS / f"{a.tag}.npz")
    res = {"tag": a.tag, "backend": a.backend, "model": Path(a.model).name, "conf": 0.001, "max_det": 1000,
           **det_metrics.summary(items)}
    if a.ref:
        res[f"vs_{a.ref}"] = det_metrics.paired_bootstrap(det_metrics.load_items(ITEMS / f"{a.ref}.npz"), items,
                                                          n=a.n_boot)
    res["wall_s"] = round(time.perf_counter() - t, 1)
    out = ROOT / "results" / f"detp_{a.tag}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    line = (f"{a.tag}: mAP50-95 {res['map50_95']}, mAP50 {res['map50']}, "
            f"recall < 32 px {res['recall_by_size_conf025']['lt32']['recall']}")
    if a.ref:
        v = res[f"vs_{a.ref}"]
        line += (f" | до {a.ref}: dmAP {100 * v['d_map50_95']:+.2f} п.п. (CI {100 * v['d_map50_95_ci'][0]:+.2f}.."
                 f"{100 * v['d_map50_95_ci'][1]:+.2f}), drecall<32 {100 * v['d_recall_lt32']:+.2f} п.п. "
                 f"(CI {100 * v['d_recall_lt32_ci'][0]:+.2f}..{100 * v['d_recall_lt32_ci'][1]:+.2f})")
    print(line + f" -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
