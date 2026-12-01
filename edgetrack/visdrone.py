"""VisDrone2019: кадри й розмітка VID val для трекінгу і DET val у форматі YOLO для валідатора Ultralytics.

Корінь даних - змінна середовища VISDRONE_ROOT, за замовчуванням data/visdrone у корені проєкту. Там мають бути
VisDrone2019-VID-val (sequences/, annotations/) і VisDrone2019-DET-val (images/, annotations/), як їх розпаковує
скрипт курсу tools/fetch_visdrone.py.

Рядок розмітки VisDrone: frame, id, left, top, w, h, score, category, truncation, occlusion. У VID score = 0
означає "не рахувати", category 0 - зона ігнорування, 1-10 - класи з NAMES, 11 - "інше".
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VISDRONE = Path(os.environ.get("VISDRONE_ROOT", ROOT / "data" / "visdrone"))
VID = VISDRONE / "VisDrone2019-VID-val"
DET = VISDRONE / "VisDrone2019-DET-val"

NAMES = ("pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle", "awning-tricycle", "bus", "motor")
# класи, на яких VisDrone рахує MOT: pedestrian, car, van, truck, bus (індекси в NAMES, тобто category - 1)
MOT_CLASSES = (0, 3, 4, 5, 8)
FPS = 30   # кадрова частота для ByteTrack і seqinfo.ini. У VisDrone-VID її не вказано, кадри знято з відео 25-30 к/с


def sequences() -> list[str]:
    return sorted(p.name for p in (VID / "sequences").iterdir() if p.is_dir())


def frame_paths(seq: str) -> list[Path]:
    return sorted((VID / "sequences" / seq).glob("*.jpg"))


def load_annotations(path: Path, cols: int = 10) -> np.ndarray:
    """Файл розмітки VisDrone -> масив N x cols (int). У VID 10 колонок, у DET 8 (без frame і id)."""
    rows = [list(map(int, ln.strip().rstrip(",").split(",")[:cols])) for ln in path.read_text().splitlines()
            if ln.strip()]
    return np.array(rows, dtype=np.int64).reshape(-1, cols)


def vid_gt(seq: str) -> np.ndarray:
    return load_annotations(VID / "annotations" / f"{seq}.txt")


def split_gt(ann: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Розмітка VID -> (цілі, відволікачі, зони ігнорування).

    Цілі - класи MOT_CLASSES зі score = 1. Відволікачі - решта класів (people, bicycle, ..., "інше"): трекер за них
    не штрафують, його бокс, що збігся з таким об'єктом, просто прибирається перед оцінкою. Зони ігнорування -
    category 0: детекції з центром усередині зони теж прибираються.
    """
    cat = ann[:, 7]
    target = np.isin(cat - 1, MOT_CLASSES) & (ann[:, 6] == 1)
    ignore = cat == 0
    distractor = ~target & ~ignore
    return ann[target], ann[distractor], ann[ignore]


def in_ignored(boxes_xyxy: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """Маска боксів (xyxy), центр яких лежить у будь-якій із зон ігнорування (рядки розмітки одного кадру)."""
    if not len(boxes_xyxy) or not len(zones):
        return np.zeros(len(boxes_xyxy), bool)
    cx = (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) / 2
    cy = (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) / 2
    x0, y0 = zones[:, 2], zones[:, 3]
    x1, y1 = x0 + zones[:, 4], y0 + zones[:, 5]
    return ((cx[:, None] >= x0) & (cx[:, None] <= x1) & (cy[:, None] >= y0) & (cy[:, None] <= y1)).any(1)


def det_to_yolo(out: Path | None = None) -> Path:
    """DET val -> формат YOLO (images/ + labels/) і data.yaml для валідатора Ultralytics.

    Перетворення те саме, що в VisDrone.yaml з Ultralytics, на якому вчиться детектор: рядки зі score = 0
    (зони ігнорування) відкидаються, класи 1-10 -> 0-9. Клас 11 ("інше") у DET val завжди має score = 0.
    """
    import cv2
    out = Path(out or ROOT / "data" / "visdrone_det_val_yolo")
    img_dir, lab_dir = out / "images" / "val", out / "labels" / "val"
    lab_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    for img in sorted((DET / "images").glob("*.jpg")):
        link = img_dir / img.name
        if not link.exists():
            link.symlink_to(img.resolve())
        h, w = cv2.imread(str(img)).shape[:2]
        ann = load_annotations(DET / "annotations" / f"{img.stem}.txt", cols=8)   # left, top, w, h, score, cat, ...
        keep = ann[:, 4] != 0           # як у VisDrone.yaml: відкидаються лише рядки зі score = 0
        lines = []
        for x, y, bw, bh, cat in ann[keep][:, [0, 1, 2, 3, 5]]:
            lines.append(f"{cat - 1} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
        (lab_dir / f"{img.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out}\ntrain: images/val\nval: images/val\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    return yaml
