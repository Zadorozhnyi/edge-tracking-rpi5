"""Читання й letterbox кадрів в окремому потоці, поки мережа рахує попередній кадр.

Черга обмежена (depth кадрів) і зберігає порядок: для оцінки на записаних послідовностях жоден кадр не губиться.
Для живої камери - інша політика, найсвіжіший кадр (Latest(1)), вона в edgetrack/live.py. Глибина черги додає затримку:
кожен кадр чекає, поки мережа обробить попередні, тож для заміру затримки беру depth = 1.
cv2.imread і cv2.resize відпускають GIL, тож потік справді працює паралельно з інференсом.
"""
from __future__ import annotations

import queue
import threading
import time

import cv2
import numpy as np

from .pipeline import STAGES, Letterbox, decode, input_size, make_tracker

_END = object()


class Prefetch:
    def __init__(self, paths, depth: int = 4, size=640):
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.size = size
        self.t = threading.Thread(target=self._run, args=(list(paths),), daemon=True)
        self.t.start()

    def _run(self, paths):
        clock = time.perf_counter_ns
        lb = None
        try:
            for p in paths:
                t0 = clock()
                frame = cv2.imread(str(p))
                t1 = clock()
                if lb is None:
                    lb = Letterbox(frame.shape[1], frame.shape[0], self.size)
                x = lb(frame)
                t2 = clock()
                self.q.put((frame.shape, lb, x, (t1 - t0) / 1e6, (t2 - t1) / 1e6, t0))
        finally:
            self.q.put(_END)            # навіть якщо читання впало, головний цикл не зависне

    def __iter__(self):
        while (item := self.q.get()) is not _END:
            yield item


def run_sequence(paths, backend, conf: float = 0.1, iou: float = 0.7, classes=None, frame_rate: int = 30,
                 depth: int = 4):
    """Те саме, що pipeline.run_sequence, але read і pre йдуть у фоновому потоці.

    Повертає (треки по кадрах, час стадій у мс, тривалість усієї послідовності в с). read і pre міряються в потоці
    читання й перекриваються з інференсом, "wait" - скільки головний потік чекав на кадр, "frame" = wait + infer +
    post + track - період головного циклу (з нього к/с), а "latency" - справжня затримка кадру: від початку читання
    до виходу з ByteTrack, разом із часом у черзі.
    """
    track = make_tracker(frame_rate)
    n = len(paths)
    times = {k: np.zeros(n) for k in (*STAGES, "wait", "latency")}
    out = []
    clock = time.perf_counter_ns
    t_start = clock()
    t_prev = t_start
    for i, (shape, lb, x, t_read, t_pre, t_in) in enumerate(Prefetch(paths, depth, input_size(backend))):
        t0 = clock()
        y = backend(x)
        t1 = clock()
        det = decode(y, conf=conf, iou=iou, classes=classes)
        det[:, :4] = lb.unmap(det[:, :4])
        t2 = clock()
        tr = track(det, shape)
        t3 = clock()
        out.append(np.asarray(tr, dtype=np.float32).reshape(-1, 8)[:, :7])
        times["read"][i], times["pre"][i] = t_read, t_pre
        times["wait"][i] = (t0 - t_prev) / 1e6
        times["infer"][i], times["post"][i], times["track"][i] = (t1 - t0) / 1e6, (t2 - t1) / 1e6, (t3 - t2) / 1e6
        times["latency"][i] = (t3 - t_in) / 1e6
        t_prev = t3
    if len(out) != n:
        raise RuntimeError(f"потік читання віддав {len(out)} кадрів із {n}")
    return out, times, (clock() - t_start) / 1e9
