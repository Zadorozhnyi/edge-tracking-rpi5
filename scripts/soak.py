"""Довгий прогін "кадр -> треки" до теплового плато: p50 / p99 по хвилинах, температура, частота, потужність, Дж на кадр.

    .venv/bin/python scripts/soak.py --backend ncnn --model weights/yolo26n_visdrone_ncnn_model --threads 3 \
        --prefetch 1 --minutes 30 --tag pi_cooler_ncnn_t3_pf1
    .venv/bin/python scripts/soak.py --idle 60 --tag pi_cooler_idle      # лише потужність у простої

Послідовності VID val ідуть по колу, доки не мине --minutes (поточна послідовність дограється). Точність тут не
рахую: треки ті самі, що в track_eval, мета - швидкість і нагрів на довгому відрізку. Плато - останні --plateau
хвилин; Дж на кадр = середня потужність PMIC / к/с за той самий відрізок. Результат - results/soak_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import pipeline, stream, visdrone  # noqa: E402
from edgetrack.env import device_name, versions  # noqa: E402
from edgetrack.thermal import ThermalLog  # noqa: E402


def pct(v, q):
    return round(float(np.percentile(v, q)), 1) if len(v) else None


def window(fr, th, t0, t1):
    """Кадри й показники датчиків, що закінчились у [t0, t1) секунд від старту."""
    m = (fr["t"] >= t0) & (fr["t"] < t1)
    s = [x for x in th if t0 <= x["t"] < t1]
    w = [x["pmic_w"] for x in s if "pmic_w" in x]
    n = int(m.sum())
    out = {"from_min": round(t0 / 60, 1), "to_min": round(t1 / 60, 1), "frames": n,
           "fps": round(n / (t1 - t0), 2) if t1 > t0 else None,
           "frame_p50": pct(fr["frame"][m], 50), "frame_p99": pct(fr["frame"][m], 99),
           "latency_p50": pct(fr["latency"][m], 50), "latency_p99": pct(fr["latency"][m], 99),
           "infer_p50": pct(fr["infer"][m], 50), "infer_p99": pct(fr["infer"][m], 99)}
    if s:
        out["temp_mean_c"] = round(float(np.mean([x["temp_c"] for x in s])), 1)
        out["temp_max_c"] = max(x["temp_c"] for x in s)
        out["arm_mhz_min"] = min(x["arm_mhz"] for x in s)
    if w:
        out["pmic_w_mean"] = round(float(np.mean(w)), 3)
        if n:
            out["j_per_frame"] = round(out["pmic_w_mean"] / out["fps"], 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="ncnn", choices=("pytorch", "onnxruntime", "openvino", "ncnn"))
    ap.add_argument("--model", help="ваги .pt, ONNX, OpenVINO IR або тека NCNN")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--prefetch", type=int, default=1, help="черга потоку читання (0 - усе в одному потоці)")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--plateau", type=float, default=10, help="скільки останніх хвилин вважати плато")
    ap.add_argument("--idle", type=float, help="лише записати датчики N секунд без навантаження")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    load1 = os.getloadavg()[0]
    res = {"tag": a.tag, "device": device_name(), "load1_at_start": round(load1, 2)}
    if a.idle:
        with ThermalLog() as tl:
            time.sleep(a.idle)
        res |= {"mode": "idle", "seconds": a.idle, "thermal": tl.summary()}
    else:
        backend = pipeline.make_backend(a.backend, Path(a.model), a.threads)
        iw, ih = pipeline.input_size(backend)
        backend(np.zeros((1, 3, ih, iw), np.float32))
        seqs = visdrone.sequences()
        cols = {k: [] for k in ("t", "frame", "latency", "infer")}
        passes, i = 0, 0
        t_start = time.time()
        with ThermalLog() as tl:
            while time.time() - t_start < a.minutes * 60:
                s = seqs[i % len(seqs)]
                paths = visdrone.frame_paths(s)
                t_seq = time.time() - t_start
                if a.prefetch:
                    _, tm, _ = stream.run_sequence(paths, backend, conf=0.1, classes=visdrone.MOT_CLASSES,
                                                   frame_rate=visdrone.FPS, depth=a.prefetch)
                    tm["frame"] = tm["wait"] + tm["infer"] + tm["post"] + tm["track"]
                else:
                    _, tm = pipeline.run_sequence(paths, backend, conf=0.1, classes=visdrone.MOT_CLASSES,
                                                  frame_rate=visdrone.FPS)
                    tm["frame"] = sum(tm[k] for k in pipeline.STAGES)
                    tm["latency"] = tm["frame"]
                cols["t"].append(t_seq + np.cumsum(tm["frame"]) / 1000)   # момент виходу кадру з ByteTrack
                for k in ("frame", "latency", "infer"):
                    cols[k].append(tm[k])
                i += 1
                passes = i // len(seqs)
                print(f"{(time.time() - t_start) / 60:5.1f} хв {s}: кадр p50 {np.median(tm['frame']):.1f} / p99 "
                      f"{np.percentile(tm['frame'], 99):.1f} мс, {tl.samples[-1].get('temp_c')} C, "
                      f"{tl.samples[-1].get('arm_mhz')} МГц, {tl.samples[-1].get('pmic_w')} Вт", flush=True)
        dur = time.time() - t_start
        fr = {k: np.concatenate(v) for k, v in cols.items()}
        th = [x | {"t": x["t"] - t_start} for x in tl.samples if "temp_c" in x]
        per_min = [window(fr, th, m * 60, min((m + 1) * 60, dur)) for m in range(int(np.ceil(dur / 60)))]
        res |= {"mode": "run", "backend": a.backend, "model": Path(a.model).name, "threads": a.threads,
                "prefetch": a.prefetch, "minutes": round(dur / 60, 2), "sequences_done": i, "full_passes": passes,
                "frames": int(len(fr["t"])), "versions": versions(), "thermal": tl.summary(),
                "whole": window(fr, th, 0, dur), "first_5_min": window(fr, th, 0, min(300, dur)),
                "plateau": window(fr, th, max(0, dur - a.plateau * 60), dur), "per_minute": per_min}
    out = ROOT / "results" / f"soak_{a.tag}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: res[k] for k in ("thermal", "plateau", "first_5_min") if k in res}, ensure_ascii=False))
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
