"""Наскільки рамка в браузері оператора відстає від реального світу: шлях відео від скла до скла + вік рамки на кадрі.

    .venv/bin/python scripts/operator_lag.py      # -> results/operator_lag.json

Від скла до скла я міряв камерою CSI (results/glass_to_glass_modes.json), а вік рамки на кадрі (на скільки кадрів
трек старший за кадр, на якому його намальовано) пише сам live.py. Головний рядок - той самий прогін з камерою
(поле pi_run у файлі від скла до скла): оператор на дроні дивиться саме на камеру. Другий рядок - для порівняння:
вік рамки з демо на відео з диска, де детектор повільніший, бо декодування JPEG ділить з ним ядра.

p50 = медіана від скла до скла + вік рамки p50. Хвіст - оцінка зверху, а не виміряний p99: стадії на Pi беру за p99,
решту ланцюга (x264, RTSP, MediaMTX, мережа, екран) - за найгіршим з 6 знімків, буфер браузера й декодування - за
найбільшим зі знімків. Та сама формула стоїть у моєму ДЗ 18 (клітинка 5.2), числа збігаються.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FPS = 30.0            # частота відео з камери в демо; вік рамки live.py рахує в кадрах


def load(name: str) -> dict:
    return json.loads((RES / name).read_text(encoding="utf-8"))


def lag(g2g: dict, age: dict) -> dict:
    fr = 1000 / FPS
    cam, enc, glass = g2g["camera_ms"], g2g["pi_capture_to_encoder_ms"], g2g["glass_to_glass_ms"]
    jit, dec = g2g["jitter_buffer_ms_mean"], g2g["decode_ms_mean"]
    rest_p50 = glass["median"] - cam["p50"] - enc["p50"] - jit - dec      # від скла до скла мінус виміряні частини
    rest_tail = rest_p50 + glass["max"] - glass["median"]                 # найгірший знімок замість медіани
    p50 = cam["p50"] + age["p50"] * fr + enc["p50"] + rest_p50 + jit + dec   # = медіана від скла до скла + вік рамки
    tail = (cam["p99"] + age["p99"] * fr + enc["p99"] + rest_tail
            + max(r["jitter_buffer_ms"] for r in g2g["readings"]) + max(r["decode_ms"] for r in g2g["readings"]))
    return {"glass_to_glass_median_ms": glass["median"], "box_age_frames": {"p50": age["p50"], "p99": age["p99"]},
            "box_age_ms": {"p50": round(age["p50"] * fr, 1), "p99": round(age["p99"] * fr, 1)},
            "rest_of_chain_ms": {"p50": round(rest_p50, 1), "tail": round(rest_tail, 1)},
            "operator_lag_ms": {"p50": round(p50, 1), "tail": round(tail, 1)}}


def main() -> None:
    g2gm = load("glass_to_glass_modes.json")
    g2g = g2gm["a_960x540_30fps"]                                   # режим демо: 960 x 540, 30 к/с
    cam_run = load(Path(g2g["pi_run"]).name)                        # той самий прогін з боку Pi
    file_run = load("live_pi_demo_async_rect.json")                 # демо на відео з диска, вхід 640 x 384
    rows = []
    for name, run, src in (("камера CSI (той самий прогін, що й від скла до скла)", cam_run, g2g["pi_run"]),
                           ("відео з диска (вік рамки з демо, шлях відео - з заміру камерою)", file_run,
                            "results/live_pi_demo_async_rect.json")):
        r = {"case": name, "pi_run": src, "detector_ms_p50": run["stats"]["detector_ms"]["p50"],
             "detector_hz": run["stats"]["detector_hz"], **lag(g2g, run["stats"]["track_age_frames"])}
        rows.append(r)
        print(f"{name}: детектор {r['detector_ms_p50']:.0f} мс ({r['detector_hz']:.1f} Гц), вік рамки "
              f"{r['box_age_frames']['p50']:g} / {r['box_age_frames']['p99']:g} кадрів -> рамка в оператора "
              f"{r['operator_lag_ms']['p50']:.0f} мс p50, хвіст {r['operator_lag_ms']['tail']:.0f} мс")
    res = {"method": "від скла до скла (results/glass_to_glass_modes.json, режим a_960x540_30fps, 6 знімків, браузер "
                     "у локальній мережі) + вік рамки на кадрі з прогону на Pi; хвіст - оцінка зверху (p99 стадій Pi, "
                     "найгірший знімок для решти ланцюга)",
           "budget_ms": 200, "rows": rows}
    (RES / "operator_lag.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
