"""Детекція на VisDrone2019-DET val: mAP50-95, mAP50 (валідатор Ultralytics) і recall за розміром цілі.

    .venv/bin/python scripts/det_eval.py --model weights/yolo26n_visdrone.pt
    .venv/bin/python scripts/det_eval.py --model weights/yolo26n_visdrone.onnx --tag yolo26n_onnx

Модель - будь-який формат, який читає Ultralytics (.pt, .onnx, тека OpenVINO чи NCNN). Recall рахую як у
занятті 16: розмір цілі - сторона бокса sqrt(w * h) на вході мережі 640, ціль знайдено, якщо є бокс того самого класу
з conf від 0.25 і IoU від 0.5. Результат - results/det_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import visdrone  # noqa: E402

BUCKETS = (("tiny", 0, 16), ("small", 16, 32), ("medium", 32, 96), ("large", 96, 1e9))


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def recall_by_size(model, yaml_path: Path, conf: float = 0.25, imgsz: int = 640, max_det: int = 1000) -> dict:
    root = yaml_path.parent
    hits = {k: [0, 0] for k, *_ in BUCKETS}
    for img in sorted((root / "images" / "val").glob("*.jpg")):
        h, w = cv2.imread(str(img)).shape[:2]
        lab = np.loadtxt(root / "labels" / "val" / f"{img.stem}.txt", ndmin=2).reshape(-1, 5)
        if not len(lab):
            continue
        gt = np.stack([(lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                       (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1)
        side = np.sqrt(lab[:, 3] * w * lab[:, 4] * h) * imgsz / max(w, h)
        r = model.predict(str(img), imgsz=imgsz, conf=conf, max_det=max_det, verbose=False)[0].boxes
        pred, pcls = r.xyxy.cpu().numpy(), r.cls.cpu().numpy()
        got = np.zeros(len(gt), bool)
        if len(pred):
            got = ((iou(gt, pred) >= 0.5) & (lab[:, :1] == pcls[None])).any(1)
        for name, lo, hi in BUCKETS:
            m = (side >= lo) & (side < hi)
            hits[name][0] += int(got[m].sum())
            hits[name][1] += int(m.sum())
    out = {k: {"recall": round(v[0] / v[1], 4) if v[1] else None, "found": v[0], "n_gt": v[1]} for k, v in hits.items()}
    f = hits["tiny"][0] + hits["small"][0]
    n = hits["tiny"][1] + hits["small"][1]
    out["lt32"] = {"recall": round(f / n, 4) if n else None, "found": f, "n_gt": n}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag")
    ap.add_argument("--batch", type=int, default=1, help="1 для ONNX / OpenVINO / NCNN зі статичним входом")
    ap.add_argument("--max-det", type=int, default=1000,
                    help="у VisDrone val на кадрі до 317 цілей, а детекцій до NMS ще більше: 300 (дефолт Ultralytics) "
                         "занижує mAP50 на 0.011")
    a = ap.parse_args()
    from ultralytics import YOLO

    yaml_path = visdrone.det_to_yolo()
    tag = a.tag or Path(a.model).stem + ("" if a.max_det == 1000 else f"_maxdet{a.max_det}")
    model = YOLO(a.model, task="detect")
    m = model.val(data=str(yaml_path), imgsz=640, batch=a.batch, conf=0.001, iou=0.7, max_det=a.max_det, plots=False, verbose=False,
                  project=str(ROOT / "runs" / "det"), name=tag, exist_ok=True)
    res = {"tag": tag, "model": Path(a.model).name, "max_det": a.max_det, "map50_95": round(float(m.box.map), 4),
           "map50": round(float(m.box.map50), 4), "precision": round(float(m.box.mp), 4),
           "recall": round(float(m.box.mr), 4), "speed_ms_ultralytics": {k: round(v, 2) for k, v in m.speed.items()},
           "recall_by_size_conf025": recall_by_size(model, yaml_path, max_det=a.max_det)}
    out = ROOT / "results" / f"det_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"{tag}: mAP50-95 {res['map50_95']}, mAP50 {res['map50']}, recall < 32 px "
          f"{res['recall_by_size_conf025']['lt32']['recall']} -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
