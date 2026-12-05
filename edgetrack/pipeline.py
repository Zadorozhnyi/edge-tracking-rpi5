"""Кадр -> детекції -> треки. Стадії однакові для всіх рантаймів, різниться лише інференс.

Детектор віддає сирий вихід 1 x (4 + nc) x 8400 (cx, cy, w, h і скори класів), NMS робиться тут, у numpy і OpenCV.
Так один постпроцесинг працює і для PyTorch, і для ONNX Runtime, OpenVINO та NCNN: експорт NCNN в Ultralytics
NMS-free голову YOLO26 все одно вимикає, тож для чесного порівняння всі рантайми отримують той самий вихід.
"""
from __future__ import annotations

import contextlib
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

IMGSZ = 640


class Letterbox:
    """Кадр BGR -> вхід 1 x 3 x H x W float32 RGB [0, 1] з сірими полями (114) і назад для боксів.

    size - сторона квадратного входу або (W, H): для кадрів 16:9 вхід 640 x 384 має той самий масштаб, що й 640 x 640,
    але без 44 % сірих полів.
    """

    def __init__(self, w: int, h: int, size=IMGSZ):
        self.W, self.H = (size, size) if isinstance(size, int) else tuple(size)
        self.s = min(self.W / w, self.H / h)
        self.nw, self.nh = round(w * self.s), round(h * self.s)
        self.px, self.py = (self.W - self.nw) // 2, (self.H - self.nh) // 2

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        im = cv2.resize(frame, (self.nw, self.nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.H, self.W, 3), 114, np.uint8)
        canvas[self.py:self.py + self.nh, self.px:self.px + self.nw] = im
        x = canvas[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return np.ascontiguousarray(x)

    def unmap(self, xyxy: np.ndarray) -> np.ndarray:
        b = xyxy.astype(np.float32).copy()
        b[:, [0, 2]] = (b[:, [0, 2]] - self.px) / self.s
        b[:, [1, 3]] = (b[:, [1, 3]] - self.py) / self.s
        return b


def decode(y: np.ndarray, conf: float = 0.1, iou: float = 0.7, max_det: int = 1000, classes=None) -> np.ndarray:
    """Сирий вихід 1 x (4 + nc) x A -> N x 6 (x1, y1, x2, y2, score, cls) у пікселях входу мережі.

    Як у Ultralytics: один клас на якір (найкращий), NMS окремо для кожного класу, не більше max_det боксів.
    max_det 1000, а не 300: у VisDrone на кадрі буває понад 300 цілей.
    """
    p = np.asarray(y, dtype=np.float32)[0].T
    scores = p[:, 4:]
    cls = scores.argmax(1)
    sc = scores[np.arange(len(p)), cls]
    keep = sc >= conf
    if classes is not None:
        keep &= np.isin(cls, classes)
    p, cls, sc = p[keep], cls[keep], sc[keep]
    if not len(p):
        return np.zeros((0, 6), np.float32)
    xywh = np.stack([p[:, 0] - p[:, 2] / 2, p[:, 1] - p[:, 3] / 2, p[:, 2], p[:, 3]], 1)
    idx = cv2.dnn.NMSBoxesBatched(xywh.tolist(), sc.tolist(), cls.tolist(), conf, iou)
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    idx = idx[np.argsort(-sc[idx])][:max_det]
    b = xywh[idx]
    return np.concatenate([b[:, :2], b[:, :2] + b[:, 2:], sc[idx, None], cls[idx, None].astype(np.float32)], 1)


# ------------------------------------------------------------------ рантайми: x (1x3x640x640 float32) -> сирий вихід
class TorchBackend:
    """PyTorch FP32 на CPU - baseline. Голову перемикаю на сирий вихід, як в експорті без NMS."""
    name = "pytorch"

    def __init__(self, weights, threads: int | None = None):
        import torch
        from ultralytics import YOLO
        if threads:
            torch.set_num_threads(threads)
        model = YOLO(str(weights)).model
        head = model.model[-1]
        if hasattr(head, "end2end"):
            with contextlib.suppress(Exception):
                head.end2end = False
        self.model = model.fuse().eval()
        for prm in self.model.parameters():
            prm.requires_grad_(False)
        self.torch = torch
        self.names = model.names
        self.imgsz = (IMGSZ, IMGSZ)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            y = self.model(self.torch.from_numpy(x))
        y = y[0] if isinstance(y, (tuple, list)) else y
        return y.numpy()


class OrtBackend:
    name = "onnxruntime"

    def __init__(self, onnx_path, threads: int | None = None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        if threads:
            so.intra_op_num_threads, so.inter_op_num_threads = threads, 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        shape = self.sess.get_inputs()[0].shape
        self.imgsz = (shape[3], shape[2]) if all(isinstance(d, int) for d in shape[2:]) else (IMGSZ, IMGSZ)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.sess.run(None, {self.inp: x})[0]


class OvBackend:
    name = "openvino"

    def __init__(self, model_path, threads: int | None = None, precision: str | None = None):
        import openvino as ov
        cfg = {"PERFORMANCE_HINT": "LATENCY"}
        if threads:
            cfg["INFERENCE_NUM_THREADS"] = threads
        if precision:
            cfg["INFERENCE_PRECISION_HINT"] = precision
        self.compiled = ov.Core().compile_model(str(model_path), "CPU", cfg)
        self.req = self.compiled.create_infer_request()
        shape = list(self.compiled.input(0).get_shape())
        self.imgsz = (int(shape[3]), int(shape[2]))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.req.infer({0: x})[0]


class NcnnBackend:
    """NCNN на CPU (на Raspberry Pi його використовує заняття 17). Модель - тека експорту Ultralytics з model.ncnn.param
    і model.ncnn.bin; голова в ній уже з сирим виходом (NMS-free Ultralytics при експорті вимикає)."""
    name = "ncnn"

    def __init__(self, model_dir, threads: int | None = None):
        import ncnn
        self.ncnn = ncnn
        d = Path(model_dir)
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = threads or 4
        self.net.load_param(str(d / "model.ncnn.param"))
        self.net.load_model(str(d / "model.ncnn.bin"))
        self.inp, self.out = self.net.input_names()[0], self.net.output_names()[0]
        self.imgsz = (IMGSZ, IMGSZ)
        meta = d / "metadata.yaml"            # експорт Ultralytics пише туди imgsz: [h, w]
        if meta.exists():
            import yaml
            hw = yaml.safe_load(meta.read_text()).get("imgsz")
            if hw:
                self.imgsz = (int(hw[1]), int(hw[0]))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        ex = self.net.create_extractor()
        ex.input(self.inp, self.ncnn.Mat(np.ascontiguousarray(x[0])))
        _, y = ex.extract(self.out)
        return np.array(y)[None]


class TrtBackend:
    """TensorRT на GPU NVIDIA (у проєкті - Colab T4, бо в Pi 5 такого GPU немає). Модель - .plan або ONNX: з ONNX
    engine збирається поруч (<ім'я>.plan) і далі береться готовий. Точність задає сам ONNX: у TensorRT 11 мережа строго
    типізована (FP16-ONNX -> FP16 engine, Q/DQ -> INT8), як у занятті 17; на гілці 10.x - так само, через STRONGLY_TYPED.
    Вхід і вихід - numpy, як в інших рантаймів, тож у час виклику входять копії CPU <-> GPU."""
    name = "tensorrt"

    def __init__(self, model_path, threads: int | None = None):
        import tensorrt as trt
        import torch
        self.trt, self.torch = trt, torch
        path = Path(model_path)
        plan = path if path.suffix == ".plan" else build_trt(path)
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(plan.read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.in_dtype = dt[self.engine.get_tensor_dtype(self.inp)]
        shape = tuple(self.engine.get_tensor_shape(self.inp))
        self.imgsz = (shape[3], shape[2])
        self.x = torch.zeros(shape, dtype=self.in_dtype, device="cuda")
        self.y = torch.zeros(tuple(self.engine.get_tensor_shape(self.out)),
                             dtype=dt[self.engine.get_tensor_dtype(self.out)], device="cuda")
        self.ctx.set_tensor_address(self.inp, self.x.data_ptr())
        self.ctx.set_tensor_address(self.out, self.y.data_ptr())
        self.stream = torch.cuda.current_stream()

    def run_gpu(self):
        """Лише engine на вже покладеному у GPU вході - для заміру без копій."""
        self.ctx.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        self.x.copy_(self.torch.from_numpy(np.ascontiguousarray(x)).to(self.in_dtype))
        self.run_gpu()
        return self.y.float().cpu().numpy()


def build_trt(onnx_path, plan=None) -> Path:
    """ONNX -> serialized engine (.plan) поруч з ONNX; готовий plan береться з диска."""
    import tensorrt as trt
    onnx_path = Path(onnx_path)
    plan = Path(plan) if plan else onnx_path.with_suffix(".plan")
    if plan.exists():
        return plan
    log = trt.Logger(trt.Logger.WARNING)
    b = trt.Builder(log)
    flags = 0 if int(trt.__version__.split(".")[0]) >= 11 else 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    net = b.create_network(flags)
    parser = trt.OnnxParser(net, log)
    if not parser.parse_from_file(str(onnx_path)):
        raise RuntimeError("TensorRT не розібрав ONNX: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    blob = b.build_serialized_network(net, b.create_builder_config())
    if blob is None:
        raise RuntimeError(f"TensorRT не зібрав engine з {onnx_path.name}")
    plan.write_bytes(bytes(blob))
    return plan


def input_size(backend) -> tuple[int, int]:
    """(W, H) входу мережі цього рантайму."""
    return getattr(backend, "imgsz", (IMGSZ, IMGSZ))


def export_ncnn(weights, out_dir: Path, imgsz=IMGSZ) -> Path:
    """Ваги Ultralytics -> тека NCNN (pnnx), batch 1. imgsz - сторона або [h, w], як у Ultralytics."""
    import shutil
    from ultralytics import YOLO
    out_dir = Path(out_dir)
    if (out_dir / "model.ncnn.param").exists():
        return out_dir
    work = out_dir.parent / f"_export_{out_dir.name}"
    work.mkdir(parents=True, exist_ok=True)
    w = work / Path(weights).name
    shutil.copy(weights, w)
    f = YOLO(str(w)).export(format="ncnn", imgsz=imgsz, batch=1, device="cpu", verbose=False)
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.move(str(f), out_dir)
    shutil.rmtree(work, ignore_errors=True)
    return out_dir


def export_onnx(weights, out: Path, imgsz=IMGSZ, half: bool = False) -> Path:
    """Ваги Ultralytics -> ONNX з сирим виходом (NMS поза графом), batch 1, статичний вхід."""
    import shutil
    from ultralytics import YOLO
    out = Path(out)
    if out.exists():
        return out
    work = out.parent / f"_export_{out.stem}"
    work.mkdir(parents=True, exist_ok=True)
    w = work / Path(weights).name
    shutil.copy(weights, w)
    if half:        # FP16-ONNX для TensorRT; Ultralytics експортує його лише на GPU (як rt17.export_onnx заняття 17)
        kw = dict(format="onnx", imgsz=imgsz, batch=1, dynamic=False, simplify=True, device=0, verbose=False)
        try:
            f = YOLO(str(w)).export(quantize=16, **kw)
        except Exception:
            f = YOLO(str(w)).export(half=True, **kw)
    else:
        f = YOLO(str(w)).export(format="onnx", imgsz=imgsz, batch=1, dynamic=False, simplify=True, device="cpu",
                                verbose=False)
    shutil.move(str(f), out)
    shutil.rmtree(work, ignore_errors=True)
    return out


def make_backend(kind: str, model_path, threads: int | None = None):
    if kind == "pytorch":
        return TorchBackend(model_path, threads)
    if kind == "onnxruntime":
        return OrtBackend(model_path, threads)
    if kind == "openvino":
        return OvBackend(model_path, threads)
    if kind == "ncnn":
        return NcnnBackend(model_path, threads)
    if kind == "tensorrt":
        return TrtBackend(model_path, threads)
    raise ValueError(f"невідомий рантайм {kind}")


# ------------------------------------------------------------------ трекер
def make_tracker(frame_rate: int = 30):
    """ByteTrack з Ultralytics з параметрами заняття 17: update(det N x 6 у пікселях кадру, shape) -> треки.

    Трек: x1, y1, x2, y2, id, score, cls, індекс детекції.
    """
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    # у Ultralytics 8.4 трек живе без детекцій track_buffer кадрів, тож буфер = 1 с відео
    tracker = BYTETracker(SimpleNamespace(track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                                          track_buffer=frame_rate, match_thresh=0.8, fuse_score=True))

    def update(det: np.ndarray, shape) -> np.ndarray:
        return tracker.update(Boxes(np.asarray(det, dtype=np.float32).reshape(-1, 6), shape[:2]))

    update.tracker = tracker           # стан треків (фільтр Калмана) - для експериментів зі зсувом рамок
    return update


# ------------------------------------------------------------------ прогін послідовності
STAGES = ("read", "pre", "infer", "post", "track")


def run_sequence(paths, backend, conf: float = 0.1, iou: float = 0.7, classes=None, frame_rate: int = 30):
    """Кадри з диска -> треки. Повертає (треки по кадрах, час кожної стадії в мс по кадрах).

    Трек кадру: масив M x 7 (x1, y1, x2, y2, id, score, cls) у пікселях кадру.
    """
    track = make_tracker(frame_rate)
    lb = None
    out, times = [], {k: np.zeros(len(paths)) for k in STAGES}
    clock = time.perf_counter_ns
    for i, p in enumerate(paths):
        t0 = clock()
        frame = cv2.imread(str(p))
        t1 = clock()
        if lb is None:
            lb = Letterbox(frame.shape[1], frame.shape[0], input_size(backend))
        x = lb(frame)
        t2 = clock()
        y = backend(x)
        t3 = clock()
        det = decode(y, conf=conf, iou=iou, classes=classes)
        det[:, :4] = lb.unmap(det[:, :4])
        t4 = clock()
        tr = track(det, frame.shape)
        t5 = clock()
        out.append(np.asarray(tr, dtype=np.float32).reshape(-1, 8)[:, :7])
        for k, a, b in zip(STAGES, (t0, t1, t2, t3, t4), (t1, t2, t3, t4, t5)):
            times[k][i] = (b - a) / 1e6
    return out, times


def summarize(ms: np.ndarray) -> dict:
    a = np.asarray(ms, dtype=np.float64)
    return {"p50": round(float(np.percentile(a, 50)), 3), "p99": round(float(np.percentile(a, 99)), 3),
            "mean": round(float(a.mean()), 3), "n": int(len(a))}
