"""Детекція тайлами для найдрібніших цілей: кадр ріжу на сітку з перекриттям, кожен тайл іде на той самий вхід мережі
(тобто ціль у ньому більша), бокси повертаються в координати кадру й зливаються NMS за класами.

Як у SAHI: разом із тайлами можна прогнати й увесь кадр, щоб великі цілі, розрізані межею тайла, не губились.
Ціна - кількість викликів мережі на кадр: сітка 2 x 2 + весь кадр = 5.
"""
from __future__ import annotations

import cv2
import numpy as np

from .pipeline import Letterbox, decode, input_size


class TiledDetector:
    def __init__(self, backend, grid=(2, 2), overlap: float = 0.1, full: bool = True, merge_iou: float = 0.6):
        self.backend, self.grid, self.overlap, self.full, self.merge_iou = backend, grid, overlap, full, merge_iou
        self.size = input_size(backend)
        self._lb = {}

    def windows(self, w: int, h: int):
        """Тайли (x0, y0, x1, y1): сітка gx x gy, кожен тайл більший за свою клітинку на overlap з кожного боку."""
        gx, gy = self.grid
        tw, th = w / gx, h / gy
        ox, oy = tw * self.overlap, th * self.overlap
        out = []
        for j in range(gy):
            for i in range(gx):
                x0, y0 = max(0, round(i * tw - ox)), max(0, round(j * th - oy))
                x1, y1 = min(w, round((i + 1) * tw + ox)), min(h, round((j + 1) * th + oy))
                out.append((x0, y0, x1, y1))
        return out

    def _run(self, img, conf, classes, max_det):
        key = img.shape[:2]
        if key not in self._lb:
            self._lb[key] = Letterbox(img.shape[1], img.shape[0], self.size)
        lb = self._lb[key]
        det = decode(self.backend(lb(img)), conf=conf, max_det=max_det, classes=classes)
        det[:, :4] = lb.unmap(det[:, :4])
        return det

    def __call__(self, frame: np.ndarray, conf: float = 0.001, classes=None, max_det: int = 1000) -> np.ndarray:
        h, w = frame.shape[:2]
        parts = [self._run(frame, conf, classes, max_det)] if self.full else []
        for x0, y0, x1, y1 in self.windows(w, h):
            d = self._run(frame[y0:y1, x0:x1], conf, classes, max_det)
            d[:, [0, 2]] += x0
            d[:, [1, 3]] += y0
            parts.append(d)
        det = np.concatenate(parts) if parts else np.zeros((0, 6), np.float32)
        if not len(det):
            return det
        xywh = np.c_[det[:, :2], det[:, 2:4] - det[:, :2]]
        idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), det[:, 4].tolist(), det[:, 5].astype(int).tolist(), conf,
                                      self.merge_iou)
        idx = np.asarray(idx, dtype=np.int64).reshape(-1)
        idx = idx[np.argsort(-det[idx, 4])][:max_det]
        return det[idx]

    @property
    def calls(self) -> int:
        return self.grid[0] * self.grid[1] + int(self.full)


def run_sequence(paths, det: TiledDetector, conf: float = 0.1, classes=None, frame_rate: int = 30):
    """Кадри з диска -> тайлова детекція -> ByteTrack. Час стадій: read, detect (усі виклики мережі, NMS і злиття), track."""
    import time
    from .pipeline import make_tracker
    track = make_tracker(frame_rate)
    clock = time.perf_counter_ns
    n = len(paths)
    times = {k: np.zeros(n) for k in ("read", "detect", "track")}
    out = []
    for i, p in enumerate(paths):
        t0 = clock()
        frame = cv2.imread(str(p))
        t1 = clock()
        d = det(frame, conf=conf, classes=classes)
        t2 = clock()
        tr = track(d, frame.shape)
        t3 = clock()
        out.append(np.asarray(tr, dtype=np.float32).reshape(-1, 8)[:, :7])
        times["read"][i], times["detect"][i], times["track"][i] = (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6
    return out, times
