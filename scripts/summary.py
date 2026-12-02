"""Підсумкова таблиця "точність проти швидкості" з results/*.json -> results/summary.md і блок у README.

    .venv/bin/python scripts/summary.py

Рядки описано нижче: для кожного варіанта - звідки брати точність детекції (det_pipeline / compare_det), трекінг і
швидкість усього кадру (track_eval), швидкість мережі (bench, для всіх варіантів пристрою - з того самого заміру).
Прискорення рахую до baseline того самого пристрою.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

# (пристрій, варіант, detp, track, (bench, ключ))
ROWS = [
    ("ноутбук i7-1260P", "PyTorch FP32, 4 потоки (baseline)", "fp32", "track_e2e_fp32_pt_t4_pf0",
     ("bench_laptop_all_t4", "fp32_pt")),
    ("ноутбук i7-1260P", "ONNX Runtime INT8, 3 + потік читання", "int8_ort_full", "track_e2e_int8_ort_full_t3_pf4",
     ("bench_laptop_all_t4", "int8_ort_full")),
    ("ноутбук i7-1260P", "OpenVINO INT8, 3 + потік читання", "int8_ov", "track_e2e_int8_ov_t3_pf4",
     ("bench_laptop_all_t4", "int8_ov")),
    ("Raspberry Pi 5, вентилятор", "PyTorch FP32, 4 потоки (baseline)", "fp32", "track_pi_fan_e2e_fp32_pt_t4_pf0",
     ("bench_pi_fan_t4", "fp32_pt")),
    ("Raspberry Pi 5, вентилятор", "ONNX Runtime INT8, 4 потоки", "pi_int8_ort_full", None,
     ("bench_pi_fan_t4", "int8_ort_full")),
    ("Raspberry Pi 5, вентилятор", "OpenVINO FP16, 4 потоки", "pi_ov", None, ("bench_pi_fan_t4", "ov")),
    ("Raspberry Pi 5, вентилятор", "NCNN FP16, 3 + потік читання", "pi_ncnn", "track_pi_fan_e2e_ncnn_t3_pf4",
     ("bench_pi_fan_t4", "ncnn")),
]

START, END = "<!-- summary:start -->", "<!-- summary:end -->"


def load(name):
    f = RES / f"{name}.json"
    return json.loads(f.read_text()) if name and f.exists() else None


def fmt(v, spec):
    return "" if v is None else format(v, spec)


def main():
    lines = ["| Пристрій | Варіант | mAP50-95 | recall < 32 px | HOTA | IDF1 | к/с усього кадру | мережа p50, мс | "
             "прискорення к/с |", "|---|---|---|---|---|---|---|---|---|"]
    base_fps, notes = {}, []
    for dev, name, det, trk, (bench, key) in ROWS:
        d, t, b = load(f"detp_{det}"), load(trk), load(bench)
        m = d["map50_95"] if d else None
        r = d["recall_by_size_conf025"]["lt32"]["recall"] if d else None
        c = t["tracking"]["COMBINED_SEQ"] if t else {}
        fps = t.get("fps_sequence_mean") if t else None
        if t and t.get("max_frames"):
            notes.append(f"{dev}, {name}: трекінг на перших {t['max_frames']} кадрах кожної послідовності")
        net = b["results"][key]["p50"] if b and key in b["results"] else None
        if "baseline" in name:
            base_fps[dev] = fps
        speed = fps / base_fps[dev] if fps and base_fps.get(dev) else None
        lines.append(f"| {dev} | {name} | {fmt(m, '.3f')} | {fmt(r, '.3f')} | {fmt(c.get('HOTA'), '.3f')} | "
                     f"{fmt(c.get('IDF1'), '.3f')} | {fmt(fps, '.1f')} | {fmt(net, '.1f')} | "
                     f"{fmt(speed, '.2f') + ' x' if speed else ''} |")
    text = "\n".join(lines) + "\n"
    text += ("\nmAP50-95 і recall < 32 px - мого пайплайна на DET val; HOTA й IDF1 - на VID val; к/с - увесь кадр (читання, "
             "letterbox, мережа, NMS, ByteTrack), середнє по послідовностях; мережа p50 - окремий замір лише мережі на "
             "4 потоках, раунди по черзі; прискорення - к/с до baseline того самого пристрою.\n")
    if notes:
        text += "\n" + "\n".join(f"- {n}" for n in notes) + "\n"
    (RES / "summary.md").write_text(text)
    readme = ROOT / "README.md"
    s = readme.read_text()
    if START in s and END in s:
        a, b = s.index(START) + len(START), s.index(END)
        readme.write_text(s[:a] + "\n" + text + s[b:])
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
