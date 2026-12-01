"""Опис пристрою і версій для кожного результату."""
from __future__ import annotations

import platform
from pathlib import Path

import cv2
import numpy as np


def device_name() -> str:
    model = Path("/proc/device-tree/model")
    if model.exists():
        return model.read_text().strip("\x00\n")
    for ln in Path("/proc/cpuinfo").read_text().splitlines():
        if ln.startswith("model name"):
            return ln.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def versions() -> dict:
    out = {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}
    for mod in ("torch", "ultralytics", "onnxruntime", "openvino", "ncnn"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return out
