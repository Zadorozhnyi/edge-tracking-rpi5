"""Як вибір NMS і голови впливає на mAP на тому самому виході мережі: DET val, PyTorch FP32, мій letterbox.

    .venv/bin/python scripts/det_heads.py

- single-label: один клас на якір і NMS окремо для класів - так працює мій пайплайн і трекер;
- multi-label: якір дає бокси всіх класів вище порогу, як у валідаторі Ultralytics;
- NMS-free: голова one2one YOLO26 без NMS, top-1000.
Результат - results/det_heads.json.
"""
from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import det_metrics, pipeline  # noqa: E402

MAX_DET, MAX_NMS = 1000, 30000


def decode_multi(y, conf=0.001, iou=0.7):
    p = np.asarray(y, dtype=np.float32)[0].T
    a, c = np.nonzero(p[:, 4:] >= conf)
    sc = p[a, 4 + c]
    if len(sc) > MAX_NMS:                      # як max_nms в Ultralytics
        top = np.argsort(-sc)[:MAX_NMS]
        a, c, sc = a[top], c[top], sc[top]
    if not len(sc):
        return np.zeros((0, 6), np.float32)
    b = p[a, :4]
    xywh = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 2], b[:, 3]], 1)
    idx = np.asarray(cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), c.tolist(), conf, iou), np.int64).reshape(-1)
    idx = idx[np.argsort(-sc[idx])][:MAX_DET]
    return np.concatenate([xywh[idx, :2], xywh[idx, :2] + xywh[idx, 2:], sc[idx, None],
                           c[idx, None].astype(np.float32)], 1)


def end2end_model(weights):
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights)).model
    head = model.model[-1]
    assert getattr(head, "one2one_cv2", None) is not None, "у моделі немає голови one2one"
    head.end2end = True                        # у чекпойнті вимкнено, гілка one2one є
    head.max_det = MAX_DET
    model = model.fuse().eval()

    def run(x):
        with torch.inference_mode():
            y = model(torch.from_numpy(x))
        y = (y[0] if isinstance(y, (tuple, list)) else y).numpy()[0]
        return y[y[:, 4] >= 0.001]
    return run


def predict(gt, run, decode):
    preds = []
    for img, *_ in gt:
        frame = cv2.imread(str(img))
        lb = pipeline.Letterbox(frame.shape[1], frame.shape[0])
        det = decode(run(lb(frame)))
        det[:, :4] = lb.unmap(det[:, :4])
        preds.append(det)
    return preds


def main():
    weights = ROOT / "weights" / "yolo26n_visdrone.pt"
    gt = det_metrics.load_det_gt(det_metrics.det_val_yaml())
    torch_run = pipeline.TorchBackend(weights)
    variants = {
        "single_label_nms": (torch_run, lambda y: pipeline.decode(y, conf=0.001, max_det=MAX_DET)),
        "multi_label_nms": (torch_run, decode_multi),
        "nms_free_top1000": (end2end_model(weights), lambda y: y.astype(np.float32)),
    }
    res = {"weights": weights.name, "split": "VisDrone2019-DET val", "conf": 0.001, "iou": 0.7, "max_det": MAX_DET}
    for name, (run, dec) in variants.items():
        s = det_metrics.summary(det_metrics.per_image(gt, predict(gt, run, dec)))
        res[name] = {"map50_95": s["map50_95"], "map50": s["map50"],
                     "recall_lt32_conf025": s["recall_by_size_conf025"]["lt32"]["recall"]}
        print(name, res[name], flush=True)
    out = ROOT / "results" / "det_heads.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print("->", out.relative_to(ROOT))


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):
        main()
