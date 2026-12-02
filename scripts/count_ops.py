"""Які вузли лишаються в графі ONNX Runtime після його оптимізацій - для кожного режиму INT8.

    .venv/bin/python scripts/count_ops.py

ONNX Runtime зливає Q -> op -> DQ в int8-ядра (QLinearConv тощо) лише там, де може. Те, що лишилось у float, і кількість
QuantizeLinear / DequantizeLinear пояснюють, чому INT8 буває повільнішим за FP32. Результат - results/ort_ops.json.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
MODELS = {"fp32": "yolo26n_visdrone.onnx", "conv": "yolo26n_visdrone.int8_ort.onnx",
          "silu": "yolo26n_visdrone.int8_ort_silu.onnx", "full": "yolo26n_visdrone.int8_ort_full.onnx"}
KEEP = ("Conv", "QLinearConv", "QuantizeLinear", "DequantizeLinear", "Sigmoid", "Mul", "QLinearSigmoid", "QLinearMul",
        "Add", "QLinearAdd", "Concat", "QLinearConcat")


def main():
    out_dir = ROOT / "runs" / "ort_optimized"
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"onnxruntime": ort.__version__, "graph_optimization": "ORT_ENABLE_ALL, CPUExecutionProvider"}
    for mode, name in MODELS.items():
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.optimized_model_filepath = str(out_dir / name)
        ort.InferenceSession(str(ROOT / "weights" / name), so, providers=["CPUExecutionProvider"])
        ops = collections.Counter(n.op_type for n in onnx.load(so.optimized_model_filepath).graph.node)
        res[mode] = {k: ops.get(k, 0) for k in KEEP}
        print(mode, res[mode], flush=True)
    (ROOT / "results" / "ort_ops.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
