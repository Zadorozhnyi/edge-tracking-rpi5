"""Тайли для дрібних цілей на DET val: mAP, recall за розміром і різниця до одного проходу з 95 % CI.

    .venv/bin/python scripts/tiles_eval.py --model weights/yolo26n_visdrone_640x384.onnx

Варіанти: увесь кадр (1 виклик мережі), сітка 2 x 2 (4), сітка 2 x 2 + увесь кадр (5). Модель та сама, тож різниця -
лише від того, що ціль у тайлі вдвічі більша. Результат - results/tiles_eval.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import det_metrics, pipeline  # noqa: E402
from edgetrack.tiles import TiledDetector  # noqa: E402

ITEMS = ROOT / "runs" / "det_items"


def lt16_ci(ref, test, n=200, seed=0):
    """Різниця recall < 16 px (test - ref) і її 95 % CI, ті самі перевибрані кадри."""
    rng = np.random.default_rng(seed)
    f = lambda items: (np.array([(d["hit"] & (d["side"] < 16)).sum() for d in items]),  # noqa: E731
                       np.array([(d["side"] < 16).sum() for d in items]))
    hr, nr = f(ref)
    ht, _ = f(test)
    k, ds = len(ref), []
    for _ in range(n):
        i = rng.integers(0, k, k)
        ds.append((ht[i].sum() - hr[i].sum()) / max(nr[i].sum(), 1))
    return round(float((ht.sum() - hr.sum()) / nr.sum()), 4), [round(float(np.percentile(ds, q)), 4) for q in (2.5, 97.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="openvino")
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo26n_visdrone_640x384.onnx"))
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    backend = pipeline.make_backend(a.backend, a.model, a.threads)
    gt = det_metrics.load_det_gt(det_metrics.det_val_yaml())
    variants = {"full": TiledDetector(backend, (1, 1), 0.0, full=False),
                "tiles2x2": TiledDetector(backend, (2, 2), 0.1, full=False),
                "tiles2x2_full": TiledDetector(backend, (2, 2), 0.1, full=True)}
    items, rows = {}, []
    for name, det in variants.items():
        t = time.perf_counter()
        preds = [det(cv2.imread(str(img))) for img, *_ in gt]
        items[name] = det_metrics.per_image(gt, preds)
        det_metrics.save_items(items[name], ITEMS / f"tiles_{name}.npz")
        s = det_metrics.summary(items[name])
        r = {"variant": name, "calls_per_frame": det.calls, **s, "wall_s": round(time.perf_counter() - t, 1)}
        if name != "full":
            r["vs_full"] = det_metrics.paired_bootstrap(items["full"], items[name])
            r["vs_full"]["d_recall_lt16"], r["vs_full"]["d_recall_lt16_ci"] = lt16_ci(items["full"], items[name])
        rows.append(r)
        rb = s["recall_by_size_conf025"]
        print(f"{name}: {det.calls} викл., mAP50-95 {s['map50_95']}, recall <16 {rb['tiny']['recall']}, 16-32 "
              f"{rb['small']['recall']}, <32 {rb['lt32']['recall']}, 32-96 {rb['medium']['recall']}, "
              f">96 {rb['large']['recall']}", flush=True)
    res = {"model": Path(a.model).name, "backend": a.backend, "frames": len(gt), "overlap": 0.1, "merge_nms_iou": 0.6,
           "rows": rows}
    out = ROOT / "results" / "tiles_eval.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
