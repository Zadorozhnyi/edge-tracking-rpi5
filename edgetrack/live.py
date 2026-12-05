"""Живий режим: джерело кадрів -> найсвіжіший кадр -> детектор + ByteTrack -> рамки треків -> браузер.

Джерело - тека кадрів (послідовність VisDrone, програється з рідною частотою, як камера), відеофайл або камера.
Черга Latest(1), як у занятті 10: детектор завжди бере найсвіжіший кадр, а старі викидаються, тож затримка не росте,
навіть якщо детектор повільніший за камеру. Вихід - MJPEG по HTTP (будь-який браузер, без сторонніх програм) або
H.264 через ffmpeg у RTSP, звідки MediaMTX віддає його браузеру по WebRTC.
"""
from __future__ import annotations

import json
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .pipeline import Letterbox, decode, input_size, make_tracker

PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72),
           (23, 204, 146), (134, 219, 61), (52, 147, 26), (187, 212, 0), (168, 153, 44), (255, 194, 0)]


def open_picam(spec: str, fps: float):
    """Камера CSI на Raspberry Pi 5 через picamera2 (libcamera). spec - "picam", "picam:960x540",
    "picam:960x540:180" (камера закріплена догори дриґом - поворот робить ISP, без витрат CPU) або
    "picam:640x360:180:640x480" (режим сенсора: 640 x 480 з біннінгом OV5647 дає до 58 к/с при тому самому полі зору).

    Кадр одразу потрібного розміру й формату робить апаратний ISP (PiSP): ні JPEG, ні resize на CPU. Режим сенсора -
    1296 x 972 з біннінгом (усе поле зору OV5647), ISP обрізає його до 16:9 і зменшує. picamera2 і libcamera ставляться
    з apt у системний Python, тож додаю системні пакети в кінець шляху: пакети .venv лишаються першими.
    """
    import sys
    try:
        from picamera2 import Picamera2
    except ImportError:
        sys.path.append("/usr/lib/python3/dist-packages")
        from picamera2 import Picamera2
    from libcamera import Transform
    parts = spec.split(":")
    w, h = (int(v) for v in parts[1].split("x")) if len(parts) > 1 and parts[1] else (960, 540)
    rot = Transform(hflip=1, vflip=1) if len(parts) > 2 and parts[2] == "180" else Transform()
    mode = tuple(int(v) for v in parts[3].split("x")) if len(parts) > 3 else (1296, 972)
    cam = Picamera2()
    cfg = cam.create_video_configuration(main={"size": (w, h), "format": "RGB888"}, buffer_count=3,
                                         sensor={"output_size": mode}, transform=rot,
                                         controls={"FrameRate": fps})
    cam.configure(cfg)
    cam.start()
    return cam


class LatestSource:
    """Читає кадри у фоновому потоці й тримає лише останній (Latest(1)). Тека кадрів і відеофайл програються з
    частотою fps, як жива камера, а кадри, які споживач (детектор у sync, показ у async) не встиг узяти, рахуються як викинуті.
    Джерело: тека JPEG, відеофайл, номер камери OpenCV (USB) або "picam" - камера CSI на Raspberry Pi."""

    def __init__(self, source: str, fps: float = 30.0, loop: bool = True):
        self.fps, self.loop = fps, loop
        self.picam = open_picam(source, fps) if source.startswith("picam") else None
        self.camera_ms = []        # камера CSI: від мітки сенсора до кадру в програмі, мс
        self.camera = source.isdigit() or self.picam is not None    # камера сама задає темп, файли - з частотою fps
        p = Path(source)
        if self.picam is not None:
            self.files, self.cap = None, None
        elif p.is_dir():
            self.files = sorted(p.glob("*.jpg"))
            self.cap = None
        else:
            self.files = None
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if self.camera:
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # не накопичувати кадри в драйвері камери
        self.cv = threading.Condition()
        self.frame, self.seq, self.t_capture = None, 0, 0.0
        self.produced, self.done = 0, False
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _read(self, i: int):
        if self.picam is not None:
            req = self.picam.capture_request()
            try:
                fr = req.make_array("main")              # RGB888 у picamera2 - порядок байтів B, G, R, як в OpenCV
                ts = req.get_metadata().get("SensorTimestamp")
            finally:
                req.release()
            if ts:      # мітка сенсора (початок експозиції першого рядка, CLOCK_BOOTTIME = монотонний без сну)
                self.camera_ms.append((time.clock_gettime_ns(time.CLOCK_BOOTTIME) - ts) / 1e6)
            return fr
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
                        if jpg is None:                     # перший кадр ще не готовий
                            continue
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
                 bitrate: str = "2M", intra_refresh: bool = False, threads: int = 1):
        gop = ["-x264-params", f"keyint={int(fps * 2)}:intra-refresh=1"] if intra_refresh else \
              ["-force_key_frames", "expr:gte(t,n_forced*1)"]
        cmd = ["ffmpeg", "-loglevel", "error", "-use_wallclock_as_timestamps", "1",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-i", "-",
               "-c:v", "libx264", "-threads", str(threads),          # 1 потік: кодер не відбирає ядра в мережі
               "-preset", "ultrafast", "-tune", "zerolatency", "-b:v", bitrate, "-maxrate", bitrate,
               "-bufsize", bitrate, "-pix_fmt", "yuv420p", *gop, "-fps_mode", "passthrough",
               "-f", "rtsp", "-rtsp_transport", "tcp", url]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def publish(self, img: np.ndarray):
        self.p.stdin.write(img.tobytes())

    def close(self):
        try:
            self.p.stdin.close()
        except (BrokenPipeError, ConnectionResetError, ValueError):
            pass
        try:
            self.p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.p.kill()


def run(source: LatestSource, backend, names: dict, publisher, seconds: float, conf: float = 0.1, classes=None,
        scale: float = 0.5, frame_rate: int = 30) -> dict:
    """Головний цикл: найсвіжіший кадр -> мережа -> треки -> рамки -> publisher. Повертає статистику прогону."""
    track = make_tracker(frame_rate)
    lb, last, stats = None, 0, {k: [] for k in ("e2e", "infer", "post", "track", "draw", "publish")}
    t0 = time.perf_counter()
    p0 = max(source.produced - 1, 0)  # кадри до старту заміру не рахую, крім того, що вже чекає в буфері
    processed, fps_hist = 0, []
    while time.perf_counter() - t0 < seconds:
        got = source.latest(last)
        if got is None:
            break
        frame, last, t_cap = got
        if lb is None:
            lb = Letterbox(frame.shape[1], frame.shape[0], input_size(backend))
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
               f"dropped {100 * (1 - (processed + 1) / max(source.produced - p0, 1)):.0f}%")
        img = draw(frame, tr, names, hud, scale)
        te = time.perf_counter()
        try:
            publisher.publish(img)
        except (BrokenPipeError, ConnectionResetError):
            break                                   # приймач зник (MediaMTX чи браузер) - статистику все одно пишу
        tf = time.perf_counter()
        for k, v in (("e2e", (tf - t_cap)), ("infer", tb - ta), ("post", tc - tb), ("track", td - tc),
                     ("draw", te - td), ("publish", tf - te)):
            stats[k].append(v * 1000)
        processed += 1
    wall = time.perf_counter() - t0
    out = {k: {"p50": round(float(np.percentile(v, 50)), 2), "p99": round(float(np.percentile(v, 99)), 2)}
           for k, v in stats.items() if v}
    out.update(processed=processed, produced=source.produced - p0, seconds=round(wall, 1),
               fps=round(processed / wall, 2), dropped_pct=round(100 * (1 - processed / max(source.produced - p0, 1)), 1))
    return out


class AsyncTracker:
    """Мережа й ByteTrack в окремому потоці на найсвіжішому кадрі, зі своєю швидкістю. Головний цикл тим часом малює
    кожен кадр джерела з останніми треками, зсуваючи їх на швидкість, оцінену з двох останніх оновлень треку.
    Так відео йде з частотою джерела, а детектор - з тією, яку тягне пристрій."""

    def __init__(self, backend, conf: float = 0.1, classes=None, frame_rate: int = 30, max_extrapolate: int = 15,
                 stall: tuple[float, float] | None = None):
        self.backend, self.conf, self.classes = backend, conf, classes
        self.min_period = 0.0          # стеля частоти детектора (L1), 0 - без стелі
        self.stall, self.t_start = stall, time.monotonic()     # (на якій секунді, скільки) - штучне зависання для L4
        self.track, self.max_extra = make_tracker(frame_rate), max_extrapolate
        self.cv = threading.Condition()
        self.job, self.result, self.vel, self.prev = None, (np.zeros((0, 7), np.float32), 0), {}, {}
        self.times, self.updates, self._stop = [], 0, False
        self.lb = None
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, frame: np.ndarray, seq: int):
        with self.cv:
            self.job = (frame, seq)                   # Latest(1): незабраний кадр замінюється свіжішим
            self.cv.notify()

    def _run(self):
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.job is not None or self._stop)
                if self._stop:
                    return
                frame, seq = self.job
                self.job = None
            if self.stall and time.monotonic() - self.t_start >= self.stall[0]:
                time.sleep(self.stall[1])
                self.stall = None
            t = time.perf_counter()
            if self.lb is None:
                self.lb = Letterbox(frame.shape[1], frame.shape[0], input_size(self.backend))
            det = decode(self.backend(self.lb(frame)), conf=self.conf, classes=self.classes)
            det[:, :4] = self.lb.unmap(det[:, :4])
            tr = np.asarray(self.track(det, frame.shape), dtype=np.float32).reshape(-1, 8)[:, :7]
            vel, prev = {}, {}
            for row in tr:
                tid = int(row[4])
                if tid in self.prev:
                    box0, s0 = self.prev[tid]
                    if seq > s0:
                        vel[tid] = (row[:4] - box0) / (seq - s0)
                prev[tid] = (row[:4].copy(), seq)
            with self.cv:
                self.result, self.vel, self.prev = (tr, seq), vel, prev
                self.updates += 1
                self.times.append((time.perf_counter() - t) * 1000)
            rest = self.min_period - (time.perf_counter() - t)
            if rest > 0:
                time.sleep(rest)

    def tracks_at(self, seq: int) -> np.ndarray:
        """Треки останнього оновлення, зсунуті до кадру seq (не далі max_extrapolate кадрів)."""
        with self.cv:
            tr, s = self.result
            vel = self.vel
        if not len(tr):
            return tr
        out = tr.copy()
        k = min(max(seq - s, 0), self.max_extra)
        for i, row in enumerate(out):
            v = vel.get(int(row[4]))
            if v is not None:
                out[i, :4] = row[:4] + v * k
        return out

    def stop(self):
        with self.cv:
            self._stop = True
            self.cv.notify()


def run_async(source: LatestSource, backend, names: dict, publisher, seconds: float, conf: float = 0.1, classes=None,
              scale: float = 0.5, frame_rate: int = 30, ladder=None, sensor=None, make_publisher=None,
              tracks_log=None, stall=None) -> dict:
    """Відео з частотою джерела, детектор асинхронно. Статистика: к/с відео й детектора, затримка показу кадру,
    вік треків на кадрі (на скільки кадрів позаду детекція, яку малює головний цикл).

    ladder (edgetrack.ladder.Ladder) вмикає драбину деградації: sensor() дає останній показ датчиків (L1),
    make_publisher() створює відправника заново після обриву (L3), tracks_log - файл, куди йдуть треки, поки каналу
    немає. stall = (секунда, тривалість) - штучне зависання детектора, щоб перевірити L4.
    """
    worker = AsyncTracker(backend, conf, classes, frame_rate, stall=stall)
    log = open(tracks_log, "a") if tracks_log and ladder else None
    t_sensor, link_lost = 0.0, 0
    last, stats = 0, {k: [] for k in ("e2e", "draw", "publish", "track_age_frames")}
    t0 = time.perf_counter()
    p0 = max(source.produced - 1, 0)  # кадри до старту заміру не рахую, крім того, що вже чекає в буфері
    shown, fps_hist = 0, []
    while time.perf_counter() - t0 < seconds:
        got = source.latest(last)
        if got is None:
            break
        frame, last, t_cap = got
        worker.submit(frame, last)
        ta = time.perf_counter()
        tr = worker.tracks_at(last)
        with worker.cv:
            age = last - worker.result[1]
        if ladder:
            ladder.tick()
            if sensor and ta - t_sensor >= 1.0:
                ladder.thermal(sensor())
                t_sensor = ta
            worker.min_period = 1.0 / ladder.l1_hz if ladder.on["L1"] else 0.0
            ladder.track_age(age)
            if ladder.on["L4"]:
                tr = tr[:0]               # старі рамки на живому відео вводять в оману: краще без них
        fps_hist.append(ta)
        fps_hist = [t for t in fps_hist if ta - t < 1.0]
        det_fps = worker.updates / max(ta - t0, 1e-6)
        hud = f"video {len(fps_hist)} fps | detector {det_fps:.1f} Hz | tracks {len(tr)} | track age {age} fr"
        if ladder and any(ladder.on.values()):
            hud += " | " + " ".join(k for k, v in ladder.on.items() if v)
            if ladder.on["L4"]:
                hud += " DETECTOR STALLED"
        img = draw(frame, tr, names, hud, scale)
        tb = time.perf_counter()
        if ladder and ladder.on["L3"]:
            log and log.write(json.dumps({"seq": last, "t": round(ta - t0, 3),
                                          "tracks": np.round(tr, 1).tolist()}) + "\n")
            if make_publisher and ladder.should_retry():
                publisher.close()
                publisher = make_publisher()
        try:
            publisher.publish(img)
            if ladder:
                ladder.link_ok()
        except (BrokenPipeError, ConnectionResetError, ValueError):
            if not (ladder and make_publisher):
                break
            if not ladder.on["L3"]:
                link_lost += 1
            ladder.link_failed("відправка кадру не пройшла")
        tc = time.perf_counter()
        for k, v in (("e2e", (tc - t_cap) * 1000), ("draw", (tb - ta) * 1000), ("publish", (tc - tb) * 1000),
                     ("track_age_frames", age)):
            stats[k].append(v)
        shown += 1
    worker.stop()
    if log:
        log.close()
    wall = time.perf_counter() - t0
    out = {k: {"p50": round(float(np.percentile(v, 50)), 2), "p99": round(float(np.percentile(v, 99)), 2)}
           for k, v in stats.items() if v}
    if worker.times:
        out["detector_ms"] = {"p50": round(float(np.percentile(worker.times, 50)), 2),
                              "p99": round(float(np.percentile(worker.times, 99)), 2)}
    out.update(shown=shown, produced=source.produced - p0, seconds=round(wall, 1), fps=round(shown / wall, 2),
               detector_hz=round(worker.updates / wall, 2),
               dropped_pct=round(100 * (1 - shown / max(source.produced - p0, 1)), 1))
    if getattr(source, "camera_ms", None):
        cm = source.camera_ms[len(source.camera_ms) // 10:]     # без перших секунд, поки камера стартує
        out["camera_ms"] = {"p50": round(float(np.percentile(cm, 50)), 2), "p99": round(float(np.percentile(cm, 99)), 2),
                            "what": "від мітки SensorTimestamp (початок експозиції) до кадру в програмі"}
    if ladder:
        out["ladder"] = ladder.summary()
    out["publisher"] = publisher        # останній відправник (після L3 - новий), його закриває викликач
    return out
