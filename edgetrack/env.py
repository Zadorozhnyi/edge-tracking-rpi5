"""Опис пристрою і версій для кожного результату."""
from __future__ import annotations

import os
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


def physical_cores(n: int) -> list[int]:
    """Перші n логічних CPU, що лежать на різних фізичних ядрах."""
    seen, out = set(), []
    for cpu in sorted(os.sched_getaffinity(0)):
        f = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id")
        pkg = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id")
        key = (pkg.read_text().strip() if pkg.exists() else "0", f.read_text().strip() if f.exists() else str(cpu))
        if key not in seen:
            seen.add(key)
            out.append(cpu)
    return out[:n]
