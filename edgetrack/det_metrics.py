"""mAP і recall за розміром цілі для мого пайплайна (letterbox, рантайм, decode), а не для предиктора Ultralytics.

Так оцінюється саме те, що поїде на плату. Зіставлення боксів і AP - як у валідаторі Ultralytics (match_predictions,
ap_per_class), тож числа порівнянні з det_eval.py (різниця зіставлення: mAP50-95 - у четвертому знаку, mAP50 - у третьому). Різниці між двома моделями - з 95 % CI парного бутстрепу за кадрами,
як у занятті 16: ті самі перевибрані кадри для обох моделей.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from . import pipeline, visdrone

IOUV = np.linspace(0.5, 0.95, 10)
BUCKETS = (("tiny", 0, 16), ("small", 16, 32), ("medium", 32, 96), ("large", 96, 1e9))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), 2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9)


def match(gt_cls: np.ndarray, gt_box: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """TP-матриця n_pred x 10 порогів IoU: зіставлення за IoU, як BaseValidator.match_predictions у старших версіях
    Ultralytics. У 8.4.189 зіставлення жадібне за впевненістю: mAP50-95 від цього змінюється в четвертому знаку
    (0.1512 -> 0.1513), mAP50 - у третьому (0.2704 -> 0.2712)."""
    correct = np.zeros((len(pred), len(IOUV)), bool)
    if not len(pred) or not len(gt_cls):
        return correct
    iou = iou_matrix(gt_box, pred[:, :4]) * (gt_cls[:, None] == pred[None, :, 5])
    for i, t in enumerate(IOUV):
        m = np.array(np.nonzero(iou >= t)).T
        if len(m):
            if len(m) > 1:
                m = m[iou[m[:, 0], m[:, 1]].argsort()[::-1]]
                m = m[np.unique(m[:, 1], return_index=True)[1]]
                m = m[np.unique(m[:, 0], return_index=True)[1]]
            correct[m[:, 1], i] = True
    return correct


def load_det_gt(yaml_path: Path):
    """DET val у форматі YOLO -> список (шлях кадру, класи, бокси xyxy у пікселях кадру)."""
    root = Path(yaml_path).parent
    out = []
    for img in sorted((root / "images" / "val").glob("*.jpg")):
        h, w = cv2.imread(str(img)).shape[:2]
        lab = np.loadtxt(root / "labels" / "val" / f"{img.stem}.txt", ndmin=2).reshape(-1, 5)
        box = np.stack([(lab[:, 1] - lab[:, 3] / 2) * w, (lab[:, 2] - lab[:, 4] / 2) * h,
                        (lab[:, 1] + lab[:, 3] / 2) * w, (lab[:, 2] + lab[:, 4] / 2) * h], 1)
        side = np.sqrt(lab[:, 3] * w * lab[:, 4] * h) * pipeline.IMGSZ / max(w, h)   # сторона на вході 640
        out.append((img, lab[:, 0].astype(int), box.astype(np.float32), side))
    return out


def predict_all(backend, gt, conf: float = 0.001, max_det: int = 1000) -> list[np.ndarray]:
    """Детекції пайплайна на всіх кадрах DET val: N x 6 (xyxy у пікселях кадру, score, cls)."""
    preds = []
    for img, *_ in gt:
        frame = cv2.imread(str(img))
        lb = pipeline.Letterbox(frame.shape[1], frame.shape[0], pipeline.input_size(backend))
        det = pipeline.decode(backend(lb(frame)), conf=conf, max_det=max_det)
        det[:, :4] = lb.unmap(det[:, :4])
        preds.append(det)
    return preds


def per_image(gt, preds, conf_recall: float = 0.25) -> list[dict]:
    """Усе, що треба для mAP і recall на кожному кадрі: TP-матриця, скори, класи, влучання по цілях."""
    out = []
    for (_, gcls, gbox, side), det in zip(gt, preds):
        work = det[det[:, 4] >= conf_recall]
        hit = np.zeros(len(gcls), bool)
        if len(work) and len(gcls):
            hit = ((iou_matrix(gbox, work[:, :4]) >= 0.5) & (gcls[:, None] == work[None, :, 5])).any(1)
        out.append({"tp": match(gcls, gbox, det), "conf": det[:, 4], "pcls": det[:, 5], "tcls": gcls,
                    "hit": hit, "side": side})
    return out


def map5095(items: list[dict]) -> tuple[float, float]:
    from ultralytics.utils.metrics import ap_per_class
    tp = np.concatenate([d["tp"] for d in items])
    conf = np.concatenate([d["conf"] for d in items])
    pcls = np.concatenate([d["pcls"] for d in items])
    tcls = np.concatenate([d["tcls"] for d in items])
    ap = ap_per_class(tp, conf, pcls, tcls)[5]
    return float(ap.mean()), float(ap[:, 0].mean())


def recall_by_size(items: list[dict]) -> dict:
    hit = np.concatenate([d["hit"] for d in items])
    side = np.concatenate([d["side"] for d in items])
    out = {}
    for name, lo, hi in BUCKETS:
        m = (side >= lo) & (side < hi)
        out[name] = {"recall": round(float(hit[m].mean()), 4) if m.any() else None, "found": int(hit[m].sum()),
                     "n_gt": int(m.sum())}
    m = side < 32
    out["lt32"] = {"recall": round(float(hit[m].mean()), 4), "found": int(hit[m].sum()), "n_gt": int(m.sum())}
    return out


def summary(items: list[dict]) -> dict:
    m, m50 = map5095(items)
    return {"map50_95": round(m, 4), "map50": round(m50, 4), "recall_by_size_conf025": recall_by_size(items)}


def paired_bootstrap(ref: list[dict], test: list[dict], n: int = 200, seed: int = 0) -> dict:
    """95 % CI для test - ref: mAP50-95 і recall < 32 px, ті самі перевибрані кадри для обох моделей."""
    rng = np.random.default_rng(seed)
    k = len(ref)
    small = lambda items: (np.array([(d["hit"] & (d["side"] < 32)).sum() for d in items]),  # noqa: E731
                           np.array([(d["side"] < 32).sum() for d in items]))
    hr, nr = small(ref)
    ht, _ = small(test)
    dm, dr = [], []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        dm.append(map5095([test[i] for i in idx])[0] - map5095([ref[i] for i in idx])[0])
        dr.append((ht[idx].sum() - hr[idx].sum()) / max(nr[idx].sum(), 1))
    pt_m = map5095(test)[0] - map5095(ref)[0]
    pt_r = (ht.sum() - hr.sum()) / nr.sum()
    ci = lambda a: [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]  # noqa: E731
    return {"d_map50_95": round(float(pt_m), 4), "d_map50_95_ci": ci(dm),
            "d_recall_lt32": round(float(pt_r), 4), "d_recall_lt32_ci": ci(dr), "n_boot": n}


def save_items(items: list[dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{f"{k}_{i}": d[k] for i, d in enumerate(items) for k in d}, n=len(items))


def load_items(path: Path) -> list[dict]:
    z = np.load(path)
    keys = ("tp", "conf", "pcls", "tcls", "hit", "side")
    return [{k: z[f"{k}_{i}"] for k in keys} for i in range(int(z["n"]))]


def det_val_yaml() -> Path:
    return visdrone.det_to_yolo()
