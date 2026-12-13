"""Чи різниця HOTA / IDF1 / MOTA між двома прогонами більша за розкид між послідовностями VID val.

    .venv/bin/python scripts/seq_compare.py      # -> results/seq_compare.json і таблиця в консолі

TrackEval дає метрики для кожної з 7 послідовностей і загальні (COMBINED_SEQ). Детектор і трекер детерміновані,
тож повторний прогін дає ті самі числа: шум тут - не від запуску, а від того, які відео потрапили у val. Тому для
кожної пари я дивлюся різницю по кожній послідовності: у скількох краще і в скількох гірше, розмах і точний
двобічний тест знаків (нічиї відкидаю). Довірчий інтервал бутстрепом на 7 послідовностях був би надто грубим,
а COMBINED_SEQ не є середнім по послідовностях, тож його я не перераховую, а беру з файлу як є.
"""
from __future__ import annotations

import json
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
METRICS = ("HOTA", "IDF1", "MOTA")

# (назва, опорний прогін, прогін для порівняння) - ті самі файли, що й у підсумковій таблиці README
PAIRS = [
    ("ноутбук: baseline -> ONNX Runtime INT8, 3 + читання", "track_e2e_fp32_pt_t4_pf0", "track_e2e_int8_ort_full_t3_pf4"),
    ("ноутбук: baseline -> OpenVINO INT8, 3 + читання", "track_e2e_fp32_pt_t4_pf0", "track_e2e_int8_ov_t3_pf4"),
    ("Pi: baseline -> NCNN FP16, 3 + читання", "track_pi_cooler_e2e_fp32_pt_t4_pf0", "track_pi_cooler_e2e_ncnn_t3_pf4"),
    ("Pi: baseline -> NCNN FP16 640 x 384, без черги", "track_pi_cooler_e2e_fp32_pt_t4_pf0",
     "track_pi_cooler_e2e_rect_ncnn_t4_pf0"),
    ("Pi: baseline -> NCNN FP16 640 x 384, 3 + читання", "track_pi_cooler_e2e_fp32_pt_t4_pf0",
     "track_pi_cooler_e2e_rect_ncnn_t3_pf1"),
    ("Pi: 640 x 384 -> тайли 2 x 2 + увесь кадр", "track_pi_cooler_e2e_rect_ncnn_t4_pf0",
     "track_pi_cooler_e2e_rect_tiles_ncnn_t4"),
    ("ноутбук: YOLO26n -> YOLO11n, PyTorch FP32", "track_e2e_fp32_pt_t4_pf0", "track_e2e_y11_fp32_pt_t4_pf0"),
]


def load(tag: str) -> dict:
    return json.loads((RES / f"{tag}.json").read_text(encoding="utf-8"))["tracking"]


def sign_test(better: int, worse: int) -> float:
    """Точний двобічний тест знаків: імовірність такого або ще більшого перекосу при p = 0.5."""
    n, k = better + worse, min(better, worse)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    out = []
    for name, ref_tag, test_tag in PAIRS:
        ref, test = load(ref_tag), load(test_tag)
        seqs = sorted(s for s in ref if s.startswith("uav"))
        assert seqs == sorted(s for s in test if s.startswith("uav")), (ref_tag, test_tag)
        row = {"pair": name, "ref": ref_tag, "test": test_tag, "metrics": {}}
        print(name)
        for m in METRICS:
            d = [round(100 * (test[s][m] - ref[s][m]), 2) for s in seqs]
            better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
            r = {"combined_pp": round(100 * (test["COMBINED_SEQ"][m] - ref["COMBINED_SEQ"][m]), 2),
                 "per_seq_pp": dict(zip(seqs, d)), "min_pp": min(d), "max_pp": max(d),
                 "better": better, "worse": worse, "sign_test_p": round(sign_test(better, worse), 3)}
            row["metrics"][m] = r
            print(f"  {m:4s} загалом {r['combined_pp']:+6.2f} п.п.; по послідовностях від {r['min_pp']:+.2f} до "
                  f"{r['max_pp']:+.2f}, краще {better} / гірше {worse} з {len(seqs)}, тест знаків p = {r['sign_test_p']}")
        out.append(row)
    res = {"protocol": "різниця test - ref у п.п. для кожної з 7 послідовностей VID val (TrackEval, ті самі "
                       "файли results/track_*.json); тест знаків - точний двобічний, нічиї відкинуто",
           "pairs": out}
    (RES / "seq_compare.json").write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
