"""Звірка детекцій кожного рантайму з PyTorch FP32 на тих самих кадрах DET val (протокол заняття 17, демо 1).

Для кожного бокса еталона з conf >= поріг шукаю найкращий вільний бокс варіанта того самого класу; збіг - IoU >= 0.9.
Так видно тихі розбіжності експорту, які в mAP ховаються. Додатково IoU >= 0.5: чи бокс є, хоч і зсунутий. Малі - сторона < 32 px на вході 640, як у recall < 32 px.

    .venv/bin/python scripts/parity.py                       # усі варіанти ноутбука -> results/parity_laptop.json
    .venv/bin/python scripts/parity.py --device pi --tags pi_ncnn pi_ov pi_int8_ort_full   # на Pi

Детекції кожного варіанта (conf >= 0.1, як бере ByteTrack) зберігаються в runs/parity/<tag>.npz, тож порівняння з
еталоном можна перерахувати на іншому пристрої без нового прогону (еталон fp32.npz - з ноутбука).
Окремо пишу прапорці експорту ONNX і NCNN у results/export_flags.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import det_metrics, pipeline  # noqa: E402

OUT = ROOT / "runs" / "parity"
W = ROOT / "weights"
ONNX, NCNN = W / "yolo26n_visdrone.onnx", W / "yolo26n_visdrone_ncnn_model"
# tag -> (назва, рантайм, модель)
VARIANTS = {
    "fp32": ("PyTorch FP32 (еталон)", "pytorch", W / "yolo26n_visdrone.pt"),
    "ort_fp32": ("ONNX Runtime FP32", "onnxruntime", ONNX),
    "ov_default": ("OpenVINO, точність за замовчуванням", "openvino", ONNX),
    "ncnn": ("NCNN", "ncnn", NCNN),
    "int8_ort_full": ("ONNX Runtime INT8 (full)", "onnxruntime", W / "yolo26n_visdrone.int8_ort_full.onnx"),
    "int8_ov": ("OpenVINO INT8 (NNCF)", "openvino", W / "yolo26n_visdrone.int8_ov.xml"),
    "int8_ncnn_percentile": ("NCNN INT8 percentile", "ncnn", W / "yolo26n_visdrone_ncnn_model_int8_percentile"),
    "int8_ncnn_kl": ("NCNN INT8 KL", "ncnn", W / "yolo26n_visdrone_ncnn_model_int8_kl"),
    "pi_ncnn": ("Pi 5: NCNN FP16", "ncnn", NCNN),
    "pi_ov": ("Pi 5: OpenVINO FP16", "openvino", ONNX),
    "pi_int8_ort_full": ("Pi 5: ONNX Runtime INT8 (full)", "onnxruntime", W / "yolo26n_visdrone.int8_ort_full.onnx"),
    "pi_int8_ncnn_percentile": ("Pi 5: NCNN INT8 percentile", "ncnn",
                                W / "yolo26n_visdrone_ncnn_model_int8_percentile"),
    # GPU NVIDIA (Colab T4), scripts/trt_colab.py
    "trt_fp32": ("T4: TensorRT FP32", "tensorrt", ONNX),
    "trt_fp16": ("T4: TensorRT FP16", "tensorrt", W / "yolo26n_visdrone_fp16.onnx"),
    "trt_rect_fp16": ("T4: TensorRT FP16, вхід 640 x 384", "tensorrt", W / "yolo26n_visdrone_640x384_fp16.onnx"),
    "trt_int8": ("T4: TensorRT INT8 (Q/DQ, решта FP32)", "tensorrt", W / "yolo26n_visdrone.int8_trt.onnx"),
}
LAPTOP = ["ort_fp32", "ov_default", "ncnn", "int8_ort_full", "int8_ov", "int8_ncnn_percentile", "int8_ncnn_kl"]


def predictions(tag, gt, threads):
    f = OUT / f"{tag}.npz"
    if f.exists():
        z = np.load(f)
        return [z[f"d_{i}"] for i in range(int(z["n"]))], str(z["device"])
    _, kind, model = VARIANTS[tag]
    backend = pipeline.make_backend(kind, model, threads)
    t = time.perf_counter()
    preds = det_metrics.predict_all(backend, gt, conf=0.1, max_det=1000)
    device = f"{platform.node()} {platform.machine()}"
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, n=len(preds), device=device, **{f"d_{i}": p.astype(np.float32) for i, p in enumerate(preds)})
    print(f"{tag}: {len(preds)} кадрів за {time.perf_counter() - t:.0f} с")
    return preds, device


def iou_1n(b, boxes):
    x1, y1 = np.maximum(b[0], boxes[:, 0]), np.maximum(b[1], boxes[:, 1])
    x2, y2 = np.minimum(b[2], boxes[:, 2]), np.minimum(b[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    a = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (a + (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]) - inter + 1e-9)


def compare(ref, test, gt, conf, iou_thr=0.9, test_conf=None):
    """test_conf нижче за conf - запас порогу: бокс, чий score у варіанті ледь опустився під conf, не рахується втратою."""
    test_conf = conf if test_conf is None else test_conf
    ok, ds, small, n_test = [], [], [], 0
    for r, d, (img, *_) in zip(ref, test, gt):
        r, d = r[r[:, 4] >= conf], d[d[:, 4] >= test_conf]
        n_test += len(d)
        r = r[np.argsort(-r[:, 4])]
        used = np.zeros(len(d), bool)
        lb_scale = pipeline.IMGSZ / max(img_wh(img))
        for b in r:
            small.append(np.sqrt(max((b[2] - b[0]) * (b[3] - b[1]), 0)) * lb_scale < 32)
            hit, dscore = False, np.nan
            if len(d):
                iou = iou_1n(b, d) * (d[:, 5] == b[5]) * ~used
                j = int(iou.argmax())
                if iou[j] >= iou_thr:
                    used[j], hit, dscore = True, True, abs(float(d[j, 4] - b[4]))
            ok.append(hit)
            ds.append(dscore)
    ok, ds, small = np.array(ok), np.array(ds), np.array(small)
    return {"conf": conf, "test_conf": test_conf, "iou": iou_thr, "n_ref": int(len(ok)),
            "match_pct": round(100 * ok.mean(), 2),
            "n_ref_small": int(small.sum()), "match_small_pct": round(100 * ok[small].mean(), 2),
            "match_large_pct": round(100 * ok[~small].mean(), 2),
            "n_test": int(n_test), "extra_test_pct": round(100 * (n_test - ok.sum()) / max(n_test, 1), 2),
            "dscore_mean": round(float(np.nanmean(ds)), 6), "dscore_max": round(float(np.nanmax(ds)), 6)}


def fp16_grid_pct(test, gt, conf=0.1):
    """Частка лівих країв x1 у межах 256-512 px входу 640, що лежать на сітці 0.25 px - кроці FP16 у цьому діапазоні.

    Якщо голова рахує координати у FP16, частка близька до половини, у FP32 - кілька відсотків (випадковий збіг).
    """
    hit = []
    for d, (img, *_) in zip(test, gt):
        x = d[d[:, 4] >= conf, 0] * pipeline.IMGSZ / max(img_wh(img))   # по x паддінгу немає: кадри VisDrone широкі
        x = x[(x >= 256) & (x < 512)]
        hit.append(np.abs(x * 4 - np.round(x * 4)) < 0.02)
    hit = np.concatenate(hit)
    return round(100 * float(hit.mean()), 1)


_WH = {}


def img_wh(img):
    if img not in _WH:
        import cv2
        h, w = cv2.imread(str(img)).shape[:2]
        _WH[img] = (w, h)
    return _WH[img]


def export_flags():
    import onnx
    import yaml
    out = {}
    for f in sorted(W.glob("yolo26n_visdrone*.onnx")):
        m = onnx.load(f, load_external_data=False)
        meta = {p.key: p.value for p in m.metadata_props}
        out[f.name] = {"opset": next(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")),
                       "producer": f"{m.producer_name} {m.producer_version}",
                       "input": [[d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim] for i in m.graph.input],
                       "output": [[d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim] for o in m.graph.output],
                       "nodes": len(m.graph.node), "ultralytics": meta.get("version"), "end2end": meta.get("end2end"),
                       "export_args": meta.get("args")}
    for d in sorted(W.glob("yolo26n_visdrone_ncnn_model*")):
        meta = yaml.safe_load((d / "metadata.yaml").read_text())
        out[d.name] = {k: meta.get(k) for k in ("version", "imgsz", "batch", "end2end", "args")}
    out["_note"] = ("Експорт: edgetrack/pipeline.py export_onnx (batch 1, dynamic=False, simplify=True, nms вимкнено, "
                    "opset за замовчуванням Ultralytics) і export_ncnn; INT8 - scripts/quantize.py і quantize_ncnn.py. "
                    "Голова one-to-many (end2end False), NMS на хості в numpy і OpenCV.")
    (ROOT / "results" / "export_flags.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", default=LAPTOP)
    ap.add_argument("--device", default="laptop")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    gt = det_metrics.load_det_gt(det_metrics.det_val_yaml())
    ref, ref_dev = predictions("fp32", gt, a.threads)
    rows = []
    for tag in a.tags:
        test, dev = predictions(tag, gt, a.threads)
        grid = fp16_grid_pct(test, gt)
        # 0.5 - чи бокс є взагалі, лише зсунутий; test_conf 0.2 - скільки втрат дає лише перетин порогу 0.25
        for conf, iou, tc in ((0.25, 0.9, None), (0.1, 0.9, None), (0.25, 0.5, None), (0.25, 0.9, 0.2)):
            rows.append({"tag": tag, "variant": VARIANTS[tag][0], "device": dev, "fp16_grid_pct": grid,
                         **compare(ref, test, gt, conf, iou, tc)})
            r = rows[-1]
            print(f"{tag} conf {conf}/{r['test_conf']} IoU {iou}: збіг {r['match_pct']} % ({r['n_ref']} боксів), малі "
                  f"{r['match_small_pct']} % ({r['n_ref_small']}), зайві {r['extra_test_pct']} %, "
                  f"|dscore| {r['dscore_mean']} (макс {r['dscore_max']}), великі {r['match_large_pct']} %, сітка FP16 {grid} %")
    res = {"protocol": "еталон PyTorch FP32; збіг - той самий клас і IoU >= 0.9 (додатково 0.5), жадібно за спаданням score еталона; "
                       "малі - сторона < 32 px на вході 640; зайві - бокси варіанта без пари в еталоні; "
                       "test_conf < conf - запас порогу для боксів варіанта; fp16_grid_pct - частка x1 у 256-512 px входу "
                       "на сітці 0.25 px (крок FP16)",
           "frames": len(gt), "reference_device": ref_dev, "rows": rows}
    if a.device == "laptop":
        import openvino as ov
        c = ov.Core().compile_model(str(ONNX), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        res["openvino_default_precision"] = c.get_property("INFERENCE_PRECISION_HINT").get_type_name()
        res["cpu"] = platform.processor() or platform.machine()
        export_flags()
    out = ROOT / "results" / f"parity_{a.device}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
