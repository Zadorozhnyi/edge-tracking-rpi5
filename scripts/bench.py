"""Швидкість мережі за протоколом занять 15-17: прогрів кожного варіанта, далі раунди по черзі A, B, C, A, B, C...
p50 - медіана p50 раундів, розмах - min і max p50 раундів, p99 - по всіх викликах.

    .venv/bin/python scripts/bench.py --threads 4 --tag laptop_t4 \
        fp32_pt=pytorch:weights/yolo26n_visdrone.pt fp32_ort=onnxruntime:weights/yolo26n_visdrone.onnx ...

Процес прив'язується до --threads різних фізичних ядер (на ноутбуці з Hyper-Threading перші логічні ядра - це пари
потоків одного ядра, див. ДЗ 16). Стан живлення й температура записуються поруч із числами.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import pipeline, visdrone  # noqa: E402
from edgetrack.env import device_name, versions  # noqa: E402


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


def power_state() -> dict:
    def rd(p):
        try:
            return Path(p).read_text().strip()
        except OSError:
            return None
    st = {"no_turbo": rd("/sys/devices/system/cpu/intel_pstate/no_turbo"),
          "epp": rd("/sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference"),
          "governor": rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
          "scaling_max_mhz": (int(rd("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq") or 0) // 1000) or None,
          "load1": round(os.getloadavg()[0], 2)}
    for key, cmd in (("temp", "measure_temp"), ("throttled", "get_throttled"), ("arm_clock", "measure_clock arm")):
        try:
            st[key] = subprocess.run(["vcgencmd", *cmd.split()], capture_output=True, text=True, timeout=5).stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {k: v for k, v in st.items() if v is not None}


def bench(step, warmup: int, iters: int) -> np.ndarray:
    for _ in range(warmup):
        step()
    t = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        step()
        t[i] = (time.perf_counter_ns() - t0) / 1e6
    return t


def bench_rounds(steps: dict, warmup: int = 30, iters: int = 200, rounds: int = 5) -> dict:
    for step in steps.values():
        bench(step, warmup, 0)
    times = {k: [] for k in steps}
    for _ in range(rounds):
        for k, step in steps.items():
            times[k].append(bench(step, 3, iters))
    out = {}
    for k, ts in times.items():
        p50 = [float(np.percentile(t, 50)) for t in ts]
        out[k] = {"p50": round(float(np.median(p50)), 3), "p50_min": round(min(p50), 3), "p50_max": round(max(p50), 3),
                  "p99": round(float(np.percentile(np.concatenate(ts), 99)), 3), "rounds": rounds, "iters": iters}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variants", nargs="+", help="назва=рантайм:шлях")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cores", help="явний список ядер через кому (інакше - різні фізичні ядра)")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()

    cores = [int(c) for c in a.cores.split(",")] if a.cores else physical_cores(a.threads)
    os.sched_setaffinity(0, cores)              # до створення сесій: їхні потоки успадковують прив'язку
    frame = cv2.imread(str(visdrone.frame_paths(visdrone.sequences()[0])[0]))
    x = pipeline.Letterbox(frame.shape[1], frame.shape[0])(frame)
    steps = {}
    for v in a.variants:
        name, spec = v.split("=", 1)
        kind, path = spec.split(":", 1)
        be = pipeline.make_backend(kind, ROOT / path if not Path(path).is_absolute() else path, a.threads)
        steps[name] = (lambda b: (lambda: b(x)))(be)
    before = power_state()
    res = bench_rounds(steps, a.warmup, a.iters, a.rounds)
    out = {"tag": a.tag, "device": device_name(), "threads": a.threads, "cores": cores, "versions": versions(),
           "protocol": {"warmup": a.warmup, "iters": a.iters, "rounds": a.rounds,
                        "what": "лише мережа: вхід 1 x 3 x 640 x 640, синхронний виклик, без пре- і постпроцесингу"},
           "power_before": before, "power_after": power_state(), "variants": {v.split("=")[0]: v.split("=", 1)[1]
                                                                             for v in a.variants},
           "results": res}
    path = ROOT / "results" / f"bench_{a.tag}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    ref = next(iter(res.values()))["p50"]
    print(f"{device_name()}, {a.threads} пот., ядра {cores}, {before}")
    for k, r in res.items():
        print(f"  {k:12s} p50 {r['p50']:8.2f} мс ({r['p50_min']:.2f}-{r['p50_max']:.2f}), p99 {r['p99']:8.2f}, "
              f"до першого {r['p50'] / ref:.2f}")
    print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
