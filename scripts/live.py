"""Живий режим для демо: кадри як із камери -> детектор + ByteTrack -> рамки треків у браузері.

    # MJPEG: відкрити http://<host>:8080/ у браузері
    .venv/bin/python scripts/live.py --backend openvino --model weights/yolo26n_visdrone.int8_ov.xml --out mjpeg
    # WebRTC: спершу запустити MediaMTX, потім відкрити http://<host>:8889/edge
    .venv/bin/python scripts/live.py --backend ncnn --model weights/yolo26n_visdrone_ncnn_model --out rtsp

За замовчуванням джерело - послідовність VisDrone, що програється з частотою 30 к/с, як камера, а --source 0 - камера.
Після --seconds секунд пише results/live_<tag>.json: к/с, частку викинутих кадрів, затримку від захоплення кадру до
відправки і час кожної стадії.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import live, pipeline, visdrone  # noqa: E402
from edgetrack.env import device_name, physical_cores, versions  # noqa: E402
from edgetrack.ladder import Ladder  # noqa: E402
from edgetrack.thermal import ThermalLog  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=str(visdrone.VID / "sequences" / "uav0000086_00000_v"))
    ap.add_argument("--fps", type=float, default=30.0, help="темп джерела-теки чи відеофайлу")
    ap.add_argument("--backend", default="openvino", choices=("pytorch", "onnxruntime", "openvino", "ncnn"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=3, help="3 потоки мережі + потік джерела на 4 ядрах")
    ap.add_argument("--pin", type=int, default=0, help="прив'язати процес до N фізичних ядер")
    ap.add_argument("--out", default="mjpeg", choices=("mjpeg", "rtsp"))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--rtsp", default="rtsp://127.0.0.1:8554/edge")
    ap.add_argument("--width", type=int, default=960, help="ширина кадру трансляції (кадри VisDrone бувають 4K)")
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--mode", default="sync", choices=("sync", "async"),
                    help="sync - кадр показується після своєї детекції, async - відео з частотою джерела, детектор окремо")
    ap.add_argument("--encoder-threads", type=int, default=1)
    ap.add_argument("--tag")
    ap.add_argument("--ladder", action="store_true", help="драбина деградації L1 / L3 / L4 (лише --mode async)")
    ap.add_argument("--l1-hot", type=float, default=80.0, help="L1: вмикати вище цієї температури, °C")
    ap.add_argument("--l1-cool", type=float, default=70.0, help="L1: вимикати нижче цієї температури ...")
    ap.add_argument("--l1-cool-s", type=float, default=30.0, help="... протягом стількох секунд")
    ap.add_argument("--l1-hz", type=float, default=4.0, help="L1: стеля частоти детектора, Гц")
    ap.add_argument("--stall-at", type=float, help="перевірка L4: на цій секунді детектор зависає ...")
    ap.add_argument("--stall-s", type=float, default=3.0, help="... на стільки секунд")
    a = ap.parse_args()
    if a.ladder and a.mode != "async":
        ap.error("--ladder працює лише з --mode async")

    if a.pin:
        os.sched_setaffinity(0, physical_cores(a.pin))
    backend = pipeline.make_backend(a.backend, a.model, a.threads)
    src = live.LatestSource(a.source, fps=a.fps)
    first = src.latest(0)
    h, w = first[0].shape[:2]
    scale = min(1.0, a.width / w)
    ow, oh = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    if a.out == "mjpeg":
        pub = live.MjpegServer(a.port)
        print(f"браузер: http://<адреса цього пристрою>:{a.port}/", flush=True)
    else:
        def make_pub():
            return live.RtspPublisher(ow, oh, a.fps, a.rtsp, threads=a.encoder_threads)
        pub = make_pub()
        print(f"браузер (WebRTC через MediaMTX): http://<адреса цього пристрою>:8889/{a.rtsp.rsplit('/', 1)[-1]}",
              flush=True)
    names = dict(enumerate(visdrone.NAMES))
    tag = a.tag or f"{a.backend}_t{a.threads}_{a.out}_{a.mode}"
    with ThermalLog() as tl:
        if a.mode == "async":
            lad = Ladder(a.l1_hot, a.l1_cool, a.l1_cool_s, a.l1_hz) if a.ladder else None
            stats = live.run_async(src, backend, names, pub, a.seconds, classes=visdrone.MOT_CLASSES, scale=scale,
                                   ladder=lad, sensor=lambda: tl.samples[-1] if tl.samples else {},
                                   make_publisher=make_pub if a.out == "rtsp" else None,
                                   tracks_log=ROOT / "runs" / f"tracks_{tag}.jsonl",
                                   stall=(a.stall_at, a.stall_s) if a.stall_at is not None else None)
        else:
            stats = live.run(src, backend, names, pub, a.seconds, classes=visdrone.MOT_CLASSES, scale=scale)
    pub = stats.pop("publisher", pub)
    pub.close()
    res = {"tag": tag, "device": device_name(), "backend": a.backend, "model": Path(a.model).name,
           "threads": a.threads, "mode": a.mode, "ladder": a.ladder, "encoder_threads": a.encoder_threads, "source": Path(a.source).name, "source_fps": a.fps, "out": a.out,
           "stream_size": [ow, oh], "versions": versions(), "stats": stats, "thermal": tl.summary()}
    if a.ladder:            # посекундний слід датчиків: секунда, °C, МГц, прапорці троттлінгу, Вт
        t0 = tl.samples[0]["t"] if tl.samples else 0
        res["thermal_trace"] = [[round(x["t"] - t0, 1), x.get("temp_c"), x.get("arm_mhz"), hex(x.get("throttled", 0)),
                                 x.get("pmic_w")] for x in tl.samples]
    out = ROOT / "results" / f"live_{tag}.json"
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
    s = stats
    extra = (f"детектор {s['detector_hz']} Гц, вік треків p50 {s['track_age_frames']['p50']} кадрів" if a.mode == "async"
             else f"інференс p50 {s['infer']['p50']} мс")
    print(f"{tag}: відео {s['fps']} к/с, викинуто {s['dropped_pct']} % кадрів, затримка кадру p50 {s['e2e']['p50']} мс "
          f"(p99 {s['e2e']['p99']}), {extra} -> {out.relative_to(ROOT)}", flush=True)
    # потік джерела й сервер - daemon, а деструктори рантаймів при зупинці інтерпретатора з ними сваряться
    os._exit(0)


if __name__ == "__main__":
    main()
