"""Метрики трекінгу асинхронного режиму демо: детектор рідше за відео й із затримкою, рамки між детекціями зсуваються.

    .venv/bin/python scripts/async_eval.py

У живому демо (`edgetrack/live.py`, AsyncTracker) детектор бере найсвіжіший кадр, рахує його det_ms і одразу бере
наступний найсвіжіший; головний цикл малює кожен кадр з останніми треками, зсунутими на швидкість треку (не далі 15
кадрів). Тут те саме відтворено на VID val за розкладом часу: кадр f приходить у момент f / 30 с, результат детекції
кадру s видно з першого кадру після s / 30 + det_ms. Детекції кожного кадру рахую один раз (той самий детектор, що
в track_eval), далі різні розклади ганяють лише ByteTrack і зсув. det_ms = 0 - синхронний режим, має дати ту саму
HOTA, що й track_eval. Результат - results/async_eval[_<tag>].json.

    .venv/bin/python scripts/async_eval.py --model weights/yolo26n_visdrone_640x384.onnx --tag rect384 --det-ms 80
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import mot_eval, pipeline, visdrone  # noqa: E402
from edgetrack.tiles import TiledDetector  # noqa: E402

FPS = visdrone.FPS


def detections(backend_kind: str, model: Path, threads: int, tiles: bool = False):
    """{послідовність: (детекції K x 7 = кадр, x1, y1, x2, y2, score, cls; кількість кадрів; (w, h))}, кеш у runs/async."""
    CACHE = ROOT / "runs" / "async" / f"dets_{model.stem}{'_tiles' if tiles else ''}.npz"
    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        return z["dets"].item()
    backend = pipeline.make_backend(backend_kind, model, threads)
    tiled = TiledDetector(backend) if tiles else None
    out = {}
    for s in visdrone.sequences():
        paths = visdrone.frame_paths(s)
        rows, lb = [], None
        for i, p in enumerate(paths):
            frame = cv2.imread(str(p))
            if tiled:
                det = tiled(frame, conf=0.1, classes=visdrone.MOT_CLASSES)
            else:
                if lb is None:
                    lb = pipeline.Letterbox(frame.shape[1], frame.shape[0], pipeline.input_size(backend))
                det = pipeline.decode(backend(lb(frame)), conf=0.1, classes=visdrone.MOT_CLASSES)
                det[:, :4] = lb.unmap(det[:, :4])
            rows.append(np.c_[np.full(len(det), i), det])
        out[s] = (np.concatenate(rows).astype(np.float32), len(paths), (frame.shape[1], frame.shape[0]))
        print(f"{s}: {len(paths)} кадрів", flush=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, dets=np.array(out, dtype=object))
    return out


def schedule(n: int, det_ms: float, latency: bool = True):
    """[(кадр, який бере детектор; перший кадр, на якому видно результат)] для детектора, що працює без пауз."""
    dt, eps = 1000 / FPS, 1e-6
    out, s, t = [], 0, 0.0
    while s < n:
        ready = t + det_ms
        out.append((s, math.ceil(ready / dt - eps) if latency else s))
        nxt = max(int(math.floor(ready / dt + eps)), s + 1)    # найсвіжіший кадр на момент готовності
        t, s = max(ready, nxt * dt), nxt
    return out


def simulate(dets: np.ndarray, n: int, shape, det_ms: float, latency=True, extrapolate=True, max_extra=15,
             vel_mode="two"):
    """Треки на кожному з n кадрів, як їх малює демо, і вік показаного результату (кадрів).

    vel_mode: two - швидкість з двох останніх оновлень треку (як у live.py), ema - її ковзне середнє з вагою 0.5,
    kalman - швидкість зі стану фільтра Калмана ByteTrack (на одне оновлення, поділена на кадри між оновленнями).
    """
    track = pipeline.make_tracker(FPS)
    per_frame = [dets[dets[:, 0] == i, 1:] for i in range(n)]
    sched, j = schedule(n, det_ms, latency), 0
    tr, s_cur, vel, prev = np.zeros((0, 7), np.float32), None, {}, {}
    out, ages = [], []
    for f in range(n):
        while j < len(sched) and sched[j][1] <= f:                # результати, що встигли до показу кадру f
            s = sched[j][0]
            gap = s - s_cur if s_cur is not None else 1
            tr = np.asarray(track(per_frame[s], shape), dtype=np.float32).reshape(-1, 8)[:, :7]
            v2, p2 = {}, {}
            if vel_mode == "kalman":
                st = {t.track_id: t for t in track.tracker.tracked_stracks}
                for row in tr:
                    t = st.get(int(row[4]))
                    if t is not None and t.mean is not None:
                        vx, vy = t.mean[4:6] / max(gap, 1)
                        v2[int(row[4])] = np.array([vx, vy, vx, vy], np.float32)
            for row in tr:                                       # швидкість з двох останніх оновлень, як у live.py
                tid = int(row[4])
                if vel_mode != "kalman" and tid in prev and s > prev[tid][1]:
                    v = (row[:4] - prev[tid][0]) / (s - prev[tid][1])
                    v2[tid] = 0.5 * v + 0.5 * vel[tid] if vel_mode == "ema" and tid in vel else v
                p2[tid] = (row[:4].copy(), s)
            vel, prev, s_cur, j = v2, p2, s, j + 1
        if s_cur is None:
            out.append(np.zeros((0, 7), np.float32))
            continue
        k = min(f - s_cur, max_extra) if extrapolate else 0
        shown = tr.copy()
        for i, row in enumerate(shown):
            v = vel.get(int(row[4]))
            if v is not None and k > 0:
                shown[i, :4] = row[:4] + v * k
        out.append(shown)
        ages.append(f - s_cur)
    return out, np.array(ages), len(sched)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", default="openvino")
    ap.add_argument("--model", default=str(ROOT / "weights" / "yolo26n_visdrone.onnx"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--tag", help="суфікс результату (за замовчуванням - основна модель 640 x 640)")
    ap.add_argument("--det-ms", type=float, nargs="*", default=[], help="додаткові затримки детектора, мс")
    ap.add_argument("--tiles", action="store_true", help="детекції тайлами (edgetrack/tiles.py)")
    a = ap.parse_args()
    D = detections(a.backend, Path(a.model), a.threads, a.tiles)
    dt = 1000 / FPS
    # (мітка, det_ms, затримка, зсув, швидкість); 109 мс - детектор у демо на Pi (results/live_pi_demo_async.json)
    configs = [("sync", 0, True, True, "two")]
    for ms in sorted({dt, 2 * dt, 3 * dt, 109, 150, 200, 300, *a.det_ms}):
        name = f"d{ms:.0f}" if abs(ms - round(ms)) < 0.05 else f"d{ms:.1f}"     # d33.3, d66.7, d67.1, d109
        configs.append((name, ms, True, True, "two"))
        configs.append((f"{name}_noextra", ms, True, False, "two"))
    configs += [("d109_nolat", 109, False, True, "two"), ("d109_nolat_noextra", 109, False, False, "two"),
                ("d109_ema", 109, True, True, "ema"), ("d109_kalman", 109, True, True, "kalman")]
    runs, info = {}, {}
    for tag, ms, lat, ex, vm in configs:
        tracks, ages, upd = {}, [], 0
        for s, (dets, n, wh) in D.items():
            tracks[s], ag, u = simulate(dets, n, (wh[1], wh[0], 3), ms, lat, ex, vel_mode=vm)
            ages.append(ag)
            upd += u
        ages = np.concatenate(ages)
        runs[tag] = tracks
        n_all = sum(n for _, n, _ in D.values())
        info[tag] = {"det_ms": round(ms, 1), "latency": lat, "extrapolate": ex, "velocity": vm,
                     "detector_hz": round(FPS * upd / n_all, 2),
                     "age_frames_p50": float(np.percentile(ages, 50)), "age_frames_p99": float(np.percentile(ages, 99)),
                     "age_ms_p50": round(float(np.percentile(ages, 50)) * dt, 1),
                     "age_ms_p99": round(float(np.percentile(ages, 99)) * dt, 1)}
    sizes = {s: wh for s, (_, _, wh) in D.items()}
    metrics = mot_eval.evaluate(runs, ROOT / "runs" / "trackeval" / f"async_{a.tag or 'base'}", sizes)
    rows = []
    for tag, *_ in configs:
        c = metrics[tag]["COMBINED_SEQ"]
        rows.append({"tag": tag, **info[tag], **{k: round(float(c[k]), 4) for k in ("HOTA", "DetA", "AssA", "MOTA", "IDF1", "DetRe", "DetPr")},
                     **{k: int(c[k]) for k in ("IDSW", "FP", "FN")}})
        r = rows[-1]
        print(f"{tag:22s} {r['detector_hz']:5.1f} Гц, вік p50/p99 {r['age_ms_p50']:.0f}/{r['age_ms_p99']:.0f} мс: "
              f"HOTA {r['HOTA']:.3f} DetA {r['DetA']:.3f} AssA {r['AssA']:.3f} IDF1 {r['IDF1']:.3f} MOTA {r['MOTA']:.3f}")
    res = {"protocol": "VID val, 30 к/с; детектор без пауз бере найсвіжіший кадр, рахує det_ms (стала), результат видно з "
                       "першого кадру після готовності; рамки зсуваються на швидкість з двох останніх оновлень треку, "
                       "не далі 15 кадрів (як edgetrack/live.py). nolat - та сама частота, але результат видно одразу.",
           "detector": f"{a.backend}: {Path(a.model).name}", "rows": rows}
    out = ROOT / "results" / (f"async_eval_{a.tag}.json" if a.tag else "async_eval.json")
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    print(f"-> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
