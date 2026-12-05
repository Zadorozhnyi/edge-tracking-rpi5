"""HOTA / DetA / AssA / MOTA / IDF1 на VisDrone-VID val через офіційний TrackEval (MotChallenge2DBox).

Протокол близький до VisDrone-MOT: цілі - 5 класів (pedestrian, car, van, truck, bus), рахую їх як один клас.
Об'єкти інших класів ідуть у GT як "distractor" (клас 8 у MOTChallenge): TrackEval прибирає бокси трекера, що
збіглися з ними, і не штрафує за них. Бокси трекера з центром у зоні ігнорування прибираю сам перед записом.
"""
from __future__ import annotations

import contextlib
import io
import shutil
from pathlib import Path

import numpy as np

from . import visdrone

DISTRACTOR = 8      # клас "distractor" у нумерації MOTChallenge


def _import_trackeval():
    # TrackEval досі звертається до np.float / np.int і друкує помилки необов'язкових залежностей
    for name, typ in (("float", float), ("int", int), ("bool", bool)):
        if not hasattr(np, name):
            setattr(np, name, typ)
    with contextlib.redirect_stdout(io.StringIO()):
        import trackeval
    return trackeval


def _write_gt(seq: str, n_frames: int, wh: tuple[int, int], gt_dir: Path, fps: int):
    target, distractor, zones = visdrone.split_gt(visdrone.vid_gt(seq))
    # ціль з центром у зоні ігнорування теж стає відволікачем: бокси трекера там прибираються, тож і GT не штрафує
    in_zone = np.zeros(len(target), bool)
    for t in np.unique(target[:, 0]):
        m = target[:, 0] == t
        xyxy = np.stack([target[m, 2], target[m, 3], target[m, 2] + target[m, 4], target[m, 3] + target[m, 5]], 1)
        in_zone[m] = visdrone.in_ignored(xyxy, zones[zones[:, 0] == t])
    distractor = np.concatenate([distractor, target[in_zone]])
    target = target[~in_zone]
    rows = [(r[0], r[1], r[2], r[3], r[4], r[5], 1) for r in target]
    rows += [(r[0], r[1], r[2], r[3], r[4], r[5], DISTRACTOR) for r in distractor]
    rows = [r for r in rows if r[0] <= n_frames]       # прогін міг бути лише на перших кадрах послідовності
    d = gt_dir / seq
    (d / "gt").mkdir(parents=True, exist_ok=True)
    with open(d / "gt" / "gt.txt", "w") as f:
        for t, tid, x, y, w, h, c in sorted(rows):
            f.write(f"{t},{tid},{x},{y},{w},{h},1,{c},1\n")
    (d / "seqinfo.ini").write_text(f"[Sequence]\nname={seq}\nimDir=img1\nframeRate={fps}\nseqLength={n_frames}\n"
                                   f"imWidth={wh[0]}\nimHeight={wh[1]}\nimExt=.jpg\n")


def _write_tracks(seq: str, tracks: list[np.ndarray], path: Path) -> int:
    """Треки по кадрах (M x 7: x1, y1, x2, y2, id, score, cls) -> MOT-файл, бокси в зонах ігнорування - геть."""
    _, _, zones = visdrone.split_gt(visdrone.vid_gt(seq))
    dropped = 0
    with open(path, "w") as f:
        for t, tr in enumerate(tracks, 1):
            if not len(tr):
                continue
            bad = visdrone.in_ignored(tr[:, :4], zones[zones[:, 0] == t])
            dropped += int(bad.sum())
            for x1, y1, x2, y2, tid, score, _ in tr[~bad]:
                f.write(f"{t},{int(tid)},{x1:.1f},{y1:.1f},{x2 - x1:.1f},{y2 - y1:.1f},{score:.3f},-1,-1,-1\n")
    return dropped


def evaluate(runs: dict[str, dict[str, list[np.ndarray]]], work: Path, frame_size: dict[str, tuple[int, int]],
             fps: int = visdrone.FPS) -> dict:
    """runs = {трекер: {послідовність: треки по кадрах}} -> {трекер: {послідовність або COMBINED_SEQ: метрики}}."""
    trackeval = _import_trackeval()
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    seqs = sorted({s for per in runs.values() for s in per})
    gt_dir, tr_dir = work / "gt" / "VisDrone-val", work / "trackers" / "VisDrone-val"
    n_frames = {s: len(next(per[s] for per in runs.values() if s in per)) for s in seqs}
    for s in seqs:
        _write_gt(s, n_frames[s], frame_size[s], gt_dir, fps)
    (work / "gt" / "seqmaps").mkdir(parents=True, exist_ok=True)
    (work / "gt" / "seqmaps" / "VisDrone-val.txt").write_text("name\n" + "\n".join(seqs) + "\n")
    dropped = {}
    for tracker, per in runs.items():
        (tr_dir / tracker / "data").mkdir(parents=True, exist_ok=True)
        dropped[tracker] = sum(_write_tracks(s, per[s], tr_dir / tracker / "data" / f"{s}.txt") for s in seqs)

    with contextlib.redirect_stdout(io.StringIO()):
        ev = trackeval.Evaluator(dict(trackeval.Evaluator.get_default_eval_config(), PRINT_CONFIG=False,
                                      PRINT_RESULTS=False, OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False,
                                      PLOT_CURVES=False, USE_PARALLEL=False, TIME_PROGRESS=False))
        ds = trackeval.datasets.MotChallenge2DBox(dict(
            trackeval.datasets.MotChallenge2DBox.get_default_dataset_config(), PRINT_CONFIG=False,
            GT_FOLDER=str(work / "gt"), TRACKERS_FOLDER=str(work / "trackers"), BENCHMARK="VisDrone",
            SPLIT_TO_EVAL="val", TRACKERS_TO_EVAL=list(runs), DO_PREPROC=True))
        metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()]
        res, _ = ev.evaluate([ds], metrics)
    out = {}
    for tracker in runs:
        per = res["MotChallenge2DBox"][tracker]
        out[tracker] = {"dropped_in_ignored_zones": dropped[tracker]}
        for name in seqs + ["COMBINED_SEQ"]:
            c = per[name]["pedestrian"]
            out[tracker][name] = dict(HOTA=float(c["HOTA"]["HOTA"].mean()), DetA=float(c["HOTA"]["DetA"].mean()),
                                      AssA=float(c["HOTA"]["AssA"].mean()), MOTA=float(c["CLEAR"]["MOTA"]),
                                      IDF1=float(c["Identity"]["IDF1"]), IDSW=int(c["CLEAR"]["IDSW"]),
                                      DetRe=float(c["HOTA"]["DetRe"].mean()), DetPr=float(c["HOTA"]["DetPr"].mean()),
                                      FP=int(c["CLEAR"]["CLR_FP"]), FN=int(c["CLEAR"]["CLR_FN"]))
    return out
