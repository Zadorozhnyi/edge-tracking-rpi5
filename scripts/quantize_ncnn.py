"""NCNN INT8 для Raspberry Pi: ncnn2table (пороги) -> ncnn2int8, калібрування на тих самих 128 кадрах MDMT.

    .venv/bin/python scripts/quantize_ncnn.py --method percentile
    .venv/bin/python scripts/quantize_ncnn.py --method kl

Інструменти - з релізу ncnn 20261020 (тієї самої версії, що pip ncnn у проєкті), тека NCNN_TOOLS, за замовчуванням
third_party/ncnn/ncnn-20261020-ubuntu-2204-shared. Кадри калібрування - уже після letterbox 640 x 640, тож ncnn2table
їх не масштабує і бачить той самий вхід, що й пайплайн: RGB, поділений на 255. Шість вихідних згорток голови (бокси й
класи) лишаю у float, як і в INT8 для ONNX Runtime та OpenVINO: прибираю їх із таблиці порогів.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.quantize import calib_frames  # noqa: E402

TOOLS = Path(os.environ.get("NCNN_TOOLS", ROOT / "third_party" / "ncnn" / "ncnn-20261020-ubuntu-2204-shared"))


def head_convs(param: Path, nc: int = 10) -> list[str]:
    """Вихідні згортки голови в param NCNN: Convolution з 4 (бокси) або nc (класи) вихідними каналами."""
    out = []
    for ln in param.read_text().splitlines():
        f = ln.split()
        if f and f[0] == "Convolution":
            n = next((int(x[2:]) for x in f if x.startswith("0=")), None)
            if n in (4, nc):
                out.append(f[1])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "weights" / "yolo26n_visdrone_ncnn_model"))
    ap.add_argument("--method", default="percentile", choices=("percentile", "kl", "aciq", "eq"))
    ap.add_argument("--percentile", default="0.99999")
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args()

    src = Path(a.src)
    dst = src.with_name(f"{src.name}_int8_{a.method}")
    work = ROOT / "runs" / "ncnn_calib"
    work.mkdir(parents=True, exist_ok=True)
    xs, names = calib_frames(a.n)
    files = []
    for i, x in enumerate(xs):               # вхід мережі 1 x 3 x 640 x 640 RGB [0, 1] -> PNG BGR без втрат
        img = (x[0].transpose(1, 2, 0) * 255).round().astype("uint8")[:, :, ::-1]
        f = work / f"{i:03d}.png"
        cv2.imwrite(str(f), img)
        files.append(str(f))
    lst = work / "list.txt"
    lst.write_text("\n".join(files) + "\n")

    env = {**os.environ, "LD_LIBRARY_PATH": str(TOOLS / "lib")}
    table = work / f"model_{a.method}.table"
    opts = ["mean=[0,0,0]", f"norm=[{1 / 255:.8f},{1 / 255:.8f},{1 / 255:.8f}]", "shape=[640,640,3]", "pixel=RGB",
            f"thread={os.cpu_count()}", f"method={a.method}"]
    if a.method == "percentile":
        opts.append(f"percentile=[{a.percentile}]")
    subprocess.run([str(TOOLS / "bin" / "ncnn2table"), str(src / "model.ncnn.param"), str(src / "model.ncnn.bin"),
                    str(lst), str(table), *opts], env=env, check=True, stdout=subprocess.DEVNULL)

    head = head_convs(src / "model.ncnn.param")
    pat = re.compile(r"^(" + "|".join(map(re.escape, head)) + r")(_param_\d+)?\s")
    lines = table.read_text().splitlines()
    kept = [ln for ln in lines if not pat.match(ln)]
    table_float_head = work / f"model_{a.method}_headfloat.table"
    table_float_head.write_text("\n".join(kept) + "\n")

    dst.mkdir(exist_ok=True)
    subprocess.run([str(TOOLS / "bin" / "ncnn2int8"), str(src / "model.ncnn.param"), str(src / "model.ncnn.bin"),
                    str(dst / "model.ncnn.param"), str(dst / "model.ncnn.bin"), str(table_float_head)],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    if (src / "metadata.yaml").exists():
        shutil.copy(src / "metadata.yaml", dst / "metadata.yaml")
    info = {"source": src.name, "dst": dst.name, "method": a.method,
            "percentile": a.percentile if a.method == "percentile" else None,
            "calib": {"dataset": "MDMT", "n": len(xs), "frames": names}, "head_float": head,
            "table_lines": len(lines), "table_lines_kept": len(kept)}
    (ROOT / "results" / f"quant_ncnn_{a.method}.json").write_text(json.dumps(info, indent=1, ensure_ascii=False) + "\n")
    print(f"{dst.name}: голова у float {head}, рядків таблиці {len(kept)} з {len(lines)}")


if __name__ == "__main__":
    main()
