"""Різниця mAP50-95 і recall < 32 px між двома прогонами det_pipeline.py з 95 % CI парного бутстрепу.

Прогони могли йти на різних пристроях: на Pi рахую лише детекції по кадрах (runs/det_items/<tag>.npz), а бутстреп,
який на Pi йде десятки хвилин, - тут.

    .venv/bin/python scripts/compare_det.py --ref fp32 --test pi_ncnn
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import det_metrics  # noqa: E402

ITEMS = ROOT / "runs" / "det_items"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    ref = det_metrics.load_items(ITEMS / f"{a.ref}.npz")
    for tag in a.test:
        test = det_metrics.load_items(ITEMS / f"{tag}.npz")
        res = {"tag": tag, **det_metrics.summary(test),
               f"vs_{a.ref}": det_metrics.paired_bootstrap(ref, test, n=a.n_boot)}
        out = ROOT / "results" / f"detp_{tag}.json"
        old = json.loads(out.read_text()) if out.exists() else {}
        out.write_text(json.dumps({**old, **res}, indent=1, ensure_ascii=False) + "\n")
        v = res[f"vs_{a.ref}"]
        print(f"{tag}: mAP50-95 {res['map50_95']}, recall < 32 px {res['recall_by_size_conf025']['lt32']['recall']} | "
              f"до {a.ref}: mAP {100 * v['d_map50_95']:+.2f} п.п. (CI {100 * v['d_map50_95_ci'][0]:+.2f}..."
              f"{100 * v['d_map50_95_ci'][1]:+.2f}), recall<32 {100 * v['d_recall_lt32']:+.2f} п.п. "
              f"(CI {100 * v['d_recall_lt32_ci'][0]:+.2f}...{100 * v['d_recall_lt32_ci'][1]:+.2f})")


if __name__ == "__main__":
    main()
