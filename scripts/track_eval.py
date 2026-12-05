"""Детектор + ByteTrack на VisDrone-VID val: HOTA / MOTA / IDF1 (TrackEval) і час кожної стадії кадру.

    .venv/bin/python scripts/track_eval.py --weights weights/yolo26n_visdrone.pt --backend pytorch --threads 4
    .venv/bin/python scripts/track_eval.py --weights weights/yolo26n_visdrone.pt --backend openvino --threads 4

Для onnxruntime / openvino модель береться з --model або експортується з --weights у weights/<ім'я>.onnx.
Результат - results/track_<tag>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import mot_eval, pipeline, stream, visdrone  # noqa: E402
from edgetrack.env import device_name, physical_cores, versions  # noqa: E402
from edgetrack.thermal import ThermalLog  # noqa: E402
from edgetrack.tiles import TiledDetector  # noqa: E402
from edgetrack import tiles as tiles_mod  # noqa: E402

COCO_TO_MOT = (0, 2, 5, 7)   # person, car, bus, truck - лише щоб перевірити обв'язку на вагах COCO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="ваги Ultralytics (.pt)")
    ap.add_argument("--backend", default="pytorch", choices=("pytorch", "onnxruntime", "openvino", "ncnn", "tensorrt"))
    ap.add_argument("--model", help="ONNX або OpenVINO IR для onnxruntime / openvino (інакше експорт з --weights)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--conf", type=float, default=0.1, help="поріг детектора: ByteTrack бере й слабкі бокси від 0.1")
    ap.add_argument("--seqs", nargs="*", help="послідовності VID val (за замовчуванням усі)")
    ap.add_argument("--max-frames", type=int, help="лише перші N кадрів кожної послідовності (швидка перевірка)")
    ap.add_argument("--tag", help="назва прогону (за замовчуванням <ваги>_<рантайм>_t<потоки>)")
    ap.add_argument("--pin", type=int, default=0, help="прив'язати процес до N різних фізичних ядер (0 - не прив'язувати)")
    ap.add_argument("--prefetch", type=int, default=0,
                    help="читати й готувати кадри в окремому потоці, черга на N кадрів (0 - усе в одному потоці); "
                         "для заміру затримки - 1")
    ap.add_argument("--tiles", action="store_true", help="детекція тайлами: сітка 2 x 2 з перекриттям 10 %% + увесь кадр")
    a = ap.parse_args()

    cores = physical_cores(a.pin) if a.pin else sorted(os.sched_getaffinity(0))
    if a.pin:
        os.sched_setaffinity(0, cores)          # до створення сесії й потоку читання: вони успадковують прив'язку
    weights = Path(a.weights)
    tag = a.tag or f"{weights.stem}_{a.backend}_t{a.threads}"
    model_path = weights
    if a.backend != "pytorch":
        if a.model:
            model_path = Path(a.model)
        elif a.backend == "ncnn":
            model_path = pipeline.export_ncnn(weights, ROOT / "weights" / f"{weights.stem}_ncnn_model")
        else:
            model_path = pipeline.export_onnx(weights, ROOT / "weights" / f"{weights.stem}.onnx")
    backend = pipeline.make_backend(a.backend, model_path, a.threads)

    iw, ih = pipeline.input_size(backend)
    probe = backend(np.zeros((1, 3, ih, iw), np.float32))
    nc = probe.shape[1] - 4
    assert probe.ndim == 3 and nc in (10, 80), f"очікую сирий вихід 1 x (4 + nc) x A, маю {probe.shape}"
    classes = visdrone.MOT_CLASSES if nc == 10 else COCO_TO_MOT

    load1 = os.getloadavg()[0]
    seqs = a.seqs or visdrone.sequences()
    tracks, times, sizes, throughput = {}, {}, {}, []
    t_all = time.perf_counter()
    thermal = ThermalLog().__enter__()
    for s in seqs:
        paths = visdrone.frame_paths(s)[:a.max_frames]
        h, w = cv2.imread(str(paths[0])).shape[:2]
        sizes[s] = (w, h)
        if a.tiles:
            tracks[s], tm = tiles_mod.run_sequence(paths, TiledDetector(backend), conf=a.conf, classes=classes,
                                                   frame_rate=visdrone.FPS)
            tm["frame"] = tm["read"] + tm["detect"] + tm["track"]
            tm["latency"] = tm["frame"]
            dur = float(tm["frame"].sum()) / 1000
        elif a.prefetch:
            tracks[s], tm, dur = stream.run_sequence(paths, backend, conf=a.conf, classes=classes,
                                                     frame_rate=visdrone.FPS, depth=a.prefetch)
            tm["frame"] = tm["wait"] + tm["infer"] + tm["post"] + tm["track"]
        else:
            tracks[s], tm = pipeline.run_sequence(paths, backend, conf=a.conf, classes=classes, frame_rate=visdrone.FPS)
            tm["frame"] = sum(tm[k] for k in pipeline.STAGES)
            tm["latency"] = tm["frame"]        # без потоку читання кадр обробляється від початку до кінця сам
            dur = float(tm["frame"].sum()) / 1000
        for k, v in tm.items():
            times.setdefault(k, []).append(v)
        throughput.append(len(paths) / dur)
        print(f"{s}: {len(paths)} кадрів, кадр p50 {np.median(tm['frame']):.1f} мс, {len(paths) / dur:.1f} к/с", flush=True)
    wall = time.perf_counter() - t_all
    thermal.__exit__(None, None, None)

    metrics = mot_eval.evaluate({tag: tracks}, ROOT / "runs" / "trackeval" / tag, sizes)[tag]
    stage = {k: pipeline.summarize(np.concatenate(v)) for k, v in times.items()}
    frame = np.concatenate(times["frame"])
    res = {
        "tag": tag, "weights": weights.name, "model": Path(model_path).name, "backend": a.backend,
        "threads": a.threads, "prefetch": a.prefetch, "tiles": a.tiles, "cores": cores if a.pin else "усі", "conf": a.conf, "classes_nc": nc, "seqs": seqs, "max_frames": a.max_frames,
        "device": device_name(), "load1_at_start": round(load1, 2), "versions": versions(),
        "tracking": metrics, "latency_ms": stage,
        "fps_p50": round(1000 / float(np.percentile(frame, 50)), 2),
        "fps_sequence_mean": round(float(np.mean(throughput)), 2), "wall_s": round(wall, 1),
        "thermal": thermal.summary(),
    }
    out = ROOT / "results" / f"track_{tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    c = metrics["COMBINED_SEQ"]
    print(f"{tag}: HOTA {c['HOTA']:.3f} (DetA {c['DetA']:.3f}, AssA {c['AssA']:.3f}), MOTA {c['MOTA']:.3f}, "
          f"IDF1 {c['IDF1']:.3f}, IDSW {c['IDSW']} | кадр p50 {res['latency_ms']['frame']['p50']:.1f} мс, "
          f"{res['fps_p50']} к/с -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
