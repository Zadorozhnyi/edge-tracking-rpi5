"""Перевірка протоколу оцінки трекінгу: розмітка VID val, подана як вихід трекера, має дати 1.0 за всіма метриками,
і бокси відволікачів (інші класи, зони ігнорування) не мають цього змінити.

    .venv/bin/python scripts/check_eval.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edgetrack import mot_eval, visdrone  # noqa: E402


def gt_as_tracks(seq: str, with_distractors: bool) -> list[np.ndarray]:
    target, distractor, _ = visdrone.split_gt(visdrone.vid_gt(seq))
    rows = np.concatenate([target, distractor]) if with_distractors else target
    out = []
    for t in range(1, len(visdrone.frame_paths(seq)) + 1):
        r = rows[rows[:, 0] == t]
        out.append(np.stack([r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5], r[:, 1], np.ones(len(r)),
                             r[:, 7] - 1], 1).astype(np.float32).reshape(-1, 7))
    return out


seqs = visdrone.sequences()
sizes = {s: cv2.imread(str(visdrone.frame_paths(s)[0])).shape[1::-1] for s in seqs}
runs = {"gt": {s: gt_as_tracks(s, False) for s in seqs}, "gt_and_distractors": {s: gt_as_tracks(s, True) for s in seqs}}
res = mot_eval.evaluate(runs, ROOT / "runs" / "trackeval" / "_check", sizes)
ok = True
for name, r in res.items():
    c = r["COMBINED_SEQ"]
    good = all(abs(c[m] - 1) < 1e-9 for m in ("HOTA", "DetA", "AssA", "MOTA", "IDF1")) and c["IDSW"] == 0
    ok &= good
    print(f"{name}: HOTA {c['HOTA']:.4f}, MOTA {c['MOTA']:.4f}, IDF1 {c['IDF1']:.4f}, IDSW {c['IDSW']} "
          f"-> {'ok' if good else 'НЕ 1.0'}")
sys.exit(0 if ok else 1)
