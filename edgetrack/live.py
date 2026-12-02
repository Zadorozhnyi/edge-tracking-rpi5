"""Живий режим: джерело кадрів -> найсвіжіший кадр -> детектор + ByteTrack -> рамки треків -> браузер.

Джерело - тека кадрів (послідовність VisDrone, програється з рідною частотою, як камера), відеофайл або камера.
Черга Latest(1), як у занятті 10: детектор завжди бере найсвіжіший кадр, а старі викидаються, тож затримка не росте,
навіть якщо детектор повільніший за камеру. Вихід - MJPEG по HTTP (будь-який браузер, без сторонніх програм) або
H.264 через ffmpeg у RTSP, звідки MediaMTX віддає його браузеру по WebRTC.
"""
from __future__ import annotations

import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Letterbox, decode, make_tracker

PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
           (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0)]


class LatestSource:
    """Читає кадри у фоновому потоці й тримає лише останній (Latest(1)). Тека кадрів і відеофайл програються з
    частотою fps, як жива камера, а кадри, які детектор не встиг узяти, рахуються як викинуті."""

    def __init__(self, source: str, fps: float = 30.0, loop: bool = True):
        self.fps, self.loop = fps, loop
        self.camera = source.isdigit()       # камера сама задає темп, файли програю з частотою fps
        p = Path(source)
        if p.is_dir():
            self.files = sorted(p.glob("*.jpg"))
            self.cap = None
        else:
            self.files = None
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
        self.cv = threading.Condition()
        self.frame, self.seq, self.t_capture = None, 0, 0.0
        self.produced, self.done = 0, False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _read(self, i: int):
        if self.files is not None:
            if i >= len(self.files):
                if not self.loop:
                    return None
                i %= len(self.files)
            return cv2.imread(str(self.files[i]))
        ok, fr = self.cap.read()
        if not ok and self.loop and not self.camera:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, fr = self.cap.read()
        return fr if ok else None

    def _run(self):
        period, t_next, i = 1.0 / self.fps, time.perf_counter(), 0
        while True:
            fr = self._read(i)
            if fr is None:
                break
            if not self.camera:
                t_next += period
                delay = t_next - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)       # темп живої камери
            with self.cv:
                self.frame, self.t_capture = fr, time.perf_counter()
                self.seq += 1
                self.produced += 1
                self.cv.notify_all()
            i += 1
        with self.cv:
            self.done = True
            self.cv.notify_all()

    def latest(self, last_seq: int, timeout: float = 2.0):
        """Чекає кадр, новіший за last_seq. -> (кадр, його номер, час захоплення) або None, якщо джерело скінчилось."""
        with self.cv:
            self.cv.wait_for(lambda: self.seq > last_seq or self.done, timeout)
            if self.seq <= last_seq:
                return None
            return self.frame, self.seq, self.t_capture


def draw(frame: np.ndarray, tracks: np.ndarray, names: dict, hud: str, scale: float) -> np.ndarray:
    out = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) if scale != 1 else frame.copy()
    for x1, y1, x2, y2, tid, score, cls in tracks:
        c = PALETTE[int(tid) % len(PALETTE)]
        p1, p2 = (int(x1 * scale), int(y1 * scale)), (int(x2 * scale), int(y2 * scale))
        cv2.rectangle(out, p1, p2, c, 2)
        cv2.putText(out, f"{int(tid)} {names.get(int(cls), int(cls))}", (p1[0], max(p1[1] - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


class MjpegServer:
    """http://<host>:<port>/ - сторінка з потоком, /stream - multipart MJPEG з останнього кадру."""

    def __init__(self, port: int = 8080, quality: int = 80):
        self.quality, self.jpg, self.cv = quality, None, threading.Condition()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/":
                    body = (b"<html><body style='margin:0;background:#111'>"
                            b"<img src='/stream' style='width:100%'></body></html>")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path != "/stream":
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                last = None
                try:
                    while True:
                        with srv.cv:
                            srv.cv.wait_for(lambda: srv.jpg is not None and srv.jpg is not last, 5)
                            last = jpg = srv.jpg
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass

        self.httpd = ThreadingHTTPServer(("0.0.0.0", port), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def publish(self, img: np.ndarray):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        with self.cv:
            self.jpg = buf.tobytes()
            self.cv.notify_all()

    def close(self):
        self.httpd.shutdown()


class RtspPublisher:
    """Кадри BGR -> ffmpeg (libx264, ultrafast, zerolatency) -> RTSP, звідки MediaMTX віддає потік браузеру по WebRTC:
    http://<host>:8889/<path>.

    Ключовий кадр (IDR) - раз на секунду: браузер, що під'єднався посеред потоку, починає показ лише з IDR. Intra-refresh
    з заняття 10 вирівнює затримку, але IDR тоді немає зовсім, і WebRTC-переглядач чекає нескінченно (ffprobe такий
    потік читає, браузер - ні). Мітки часу беру з годинника, а не з номера кадру: пристрій видає менше кадрів, ніж fps
    джерела, і з мітками "по 30 к/с" браузер програвав би потік не в тому темпі.
    """

    def __init__(self, width: int, height: int, fps: float, url: str = "rtsp://127.0.0.1:8554/edge",
                 bitrate: str = "2M", intra_refresh: bool = False):
        gop = ["-x264-params", f"keyint={int(fps * 2)}:intra-refresh=1"] if intra_refresh else \
              ["-force_key_frames", "expr:gte(t,n_forced*1)"]
        cmd = ["ffmpeg", "-loglevel", "error", "-use_wallclock_as_timestamps", "1",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-i", "-",
               "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-b:v", bitrate, "-maxrate", bitrate,
               "-bufsize", bitrate, "-pix_fmt", "yuv420p", *gop, "-fps_mode", "passthrough",
               "-f", "rtsp", "-rtsp_transport", "tcp", url]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def publish(self, img: np.ndarray):
        self.p.stdin.write(img.tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=10)


def run(source: LatestSource, backend, names: dict, publisher, seconds: float, conf: float = 0.1, classes=None,
        scale: float = 0.5, frame_rate: int = 30) -> dict:
    """Головний цикл: найсвіжіший кадр -> мережа -> треки -> рамки -> publisher. Повертає статистику прогону."""
    track = make_tracker(frame_rate)
    lb, last, stats = None, 0, {k: [] for k in ("e2e", "infer", "post", "track", "draw", "publish")}
    t0 = time.perf_counter()
    processed, fps_hist = 0, []
    while time.perf_counter() - t0 < seconds:
        got = source.latest(last)
        if got is None:
            break
        frame, last, t_cap = got
        if lb is None:
            lb = Letterbox(frame.shape[1], frame.shape[0])
        ta = time.perf_counter()
        y = backend(lb(frame))
        tb = time.perf_counter()
        det = decode(y, conf=conf, classes=classes)
        det[:, :4] = lb.unmap(det[:, :4])
        tc = time.perf_counter()
        tr = np.asarray(track(det, frame.shape), dtype=np.float32).reshape(-1, 8)[:, :7]
        td = time.perf_counter()
        fps_hist.append(td)
        fps_hist = [t for t in fps_hist if td - t < 1.0]
        e2e_ms = (td - t_cap) * 1000
        hud = (f"{len(fps_hist)} fps | e2e {e2e_ms:.0f} ms | tracks {len(tr)} | "
               f"dropped {100 * (1 - (processed + 1) / max(source.produced, 1)):.0f}%")
        img = draw(frame, tr, names, hud, scale)
        te = time.perf_counter()
        publisher.publish(img)
        tf = time.perf_counter()
        for k, v in (("e2e", (tf - t_cap)), ("infer", tb - ta), ("post", tc - tb), ("track", td - tc),
                     ("draw", te - td), ("publish", tf - te)):
            stats[k].append(v * 1000)
        processed += 1
    wall = time.perf_counter() - t0
    out = {k: {"p50": round(float(np.percentile(v, 50)), 2), "p99": round(float(np.percentile(v, 99)), 2)}
           for k, v in stats.items() if v}
    out.update(processed=processed, produced=source.produced, seconds=round(wall, 1),
               fps=round(processed / wall, 2), dropped_pct=round(100 * (1 - processed / max(source.produced, 1)), 1))
    return out
