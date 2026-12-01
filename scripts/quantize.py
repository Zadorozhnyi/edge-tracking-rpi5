"""INT8 PTQ для ноутбука: ONNX Runtime (QDQ, активації u8) і OpenVINO (NNCF), калібрування на кадрах MDMT.

    .venv/bin/python scripts/quantize.py --onnx weights/yolo26n_visdrone.onnx

Калібрую на кадрах іншого датасету з дрона (MDMT, 6 послідовностей), щоб не торкатися ні DET val, ні VID val, на яких
рахую метрики. Рецепт - заняття 16: квантую лише згортки, ваги int8 per-channel симетрично, вихідні згортки голови
(cv2.*.2 і cv3.*.2) лишаю у float. Активації для ONNX Runtime - u8 з zero-point: на x86 лише такі Q/DQ він зливає в
QLinearConv, а зі знаковими int8 рахує згортки у float і стає повільнішим за FP32 (перевірено в ДЗ 16).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import pipeline  # noqa: E402

MDMT = Path(os.environ.get("MDMT_ROOT", ROOT / "data" / "mdmt"))
HEAD_FLOAT = re.compile(r".*/model\.\d+/cv[23]\.\d+/cv[23]\.\d+\.2/Conv$")    # вихідні згортки голови


def calib_frames(n: int = 128) -> tuple[list[np.ndarray], list[str]]:
    """n кадрів MDMT рівномірно по всіх послідовностях і обох дронах -> входи мережі 1 x 3 x 640 x 640."""
    seqs = sorted(p for p in MDMT.glob("*/*/*") if p.is_dir() and any(p.glob("*.jpg")))
    per = int(np.ceil(n / len(seqs)))
    paths = []
    for s in seqs:
        files = sorted(s.glob("*.jpg"))
        paths += [files[i] for i in np.linspace(0, len(files) - 1, per).round().astype(int)]
    paths = paths[:n]
    xs = []
    for p in paths:
        fr = cv2.imread(str(p))
        xs.append(pipeline.Letterbox(fr.shape[1], fr.shape[0])(fr))
    return xs, [str(p.relative_to(MDMT)) for p in paths]


def quantize_ort(onnx_path: Path, xs, dst: Path, percentile: float) -> dict:
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    pre = dst.with_name(dst.stem + ".pre.onnx")
    quant_pre_process(str(onnx_path), str(pre))
    name = onnx.load(str(pre)).graph.input[0].name
    convs = [n.name for n in onnx.load(str(pre)).graph.node if n.op_type == "Conv"]
    head = [c for c in convs if HEAD_FLOAT.match(c)]

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(xs)

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {name: x}

    quantize_static(str(pre), str(dst), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, op_types_to_quantize=["Conv"],
                    nodes_to_exclude=head, calibrate_method=CalibrationMethod.Percentile,
                    extra_options={"CalibPercentile": percentile, "ActivationSymmetric": False,
                                   "WeightSymmetric": True})
    pre.unlink(missing_ok=True)
    return {"file": dst.name, "convs": len(convs), "convs_int8": len(convs) - len(head), "head_float": head,
            "activations": "uint8, асиметрично", "weights": "int8 per-channel, симетрично",
            "calibrator": f"percentile {percentile}"}


def quantize_ov(onnx_path: Path, xs, dst: Path) -> dict:
    import nncf
    import openvino as ov
    model = ov.Core().read_model(str(onnx_path))
    # як у занятті 16: у голові в int8 лишаються лише згортки й SiLU блоків Conv, вихідні згортки й декодування - float
    ignored = []
    for op in model.get_ordered_ops():
        nm, tp = op.get_friendly_name(), op.get_type_name()
        if "/model.23/" not in nm or tp in ("Constant", "Result", "Parameter"):
            continue
        if HEAD_FLOAT.match(nm) or tp not in ("Convolution", "GroupConvolution", "Swish"):
            ignored.append(nm)
    q = nncf.quantize(model, nncf.Dataset(xs), subset_size=len(xs),
                      ignored_scope=nncf.IgnoredScope(names=ignored, validate=False))
    ov.save_model(q, str(dst))
    return {"file": dst.name, "ignored_in_head": len(ignored), "preset": "nncf default (performance)"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=str(ROOT / "weights" / "yolo26n_visdrone.onnx"))
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--percentile", type=float, default=99.999)
    ap.add_argument("--only", choices=("ort", "ov"))
    a = ap.parse_args()
    src = Path(a.onnx)
    t = time.perf_counter()
    xs, names = calib_frames(a.n)
    info = {"source": src.name, "calib": {"dataset": "MDMT", "n": len(xs), "frames": names}}
    if a.only in (None, "ort"):
        info["ort"] = quantize_ort(src, xs, src.with_name(src.stem + ".int8_ort.onnx"), a.percentile)
        print("ONNX Runtime INT8:", info["ort"]["file"], f"{time.perf_counter() - t:.0f} с", flush=True)
    if a.only in (None, "ov"):
        info["ov"] = quantize_ov(src, xs, src.with_name(src.stem + ".int8_ov.xml"))
        print("OpenVINO INT8:", info["ov"]["file"], f"{time.perf_counter() - t:.0f} с", flush=True)
    out = ROOT / "results" / f"quant_{src.stem}.json"
    out.write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
