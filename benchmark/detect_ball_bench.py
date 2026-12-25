#!/usr/bin/env python3
"""
detect_ball_bench.py - Pipeline de benchmark conforme à protocol.md :
  - Pré-processing figé (--preproc) :
      rgb  (défaut, correspond à ball_yolo26n) : letterbox -> BGR->RGB -> /255
      edge (ancienne variante) : niveaux de gris -> letterbox -> passe-haut Laplacien
           -> normalisation -> réplication 3 canaux (modèle entraîné sur images filtrées)
    Même OpenCV et mêmes threads sur toutes les plateformes.
  - Distance de la balle (postprocessing.py) : camera.json (--camera) si fourni,
    sinon valeurs d'une Pi Camera v2 ; --no-distance pour désactiver.
  - Boucle séquentielle par défaut ("une image en vol", politique "dernière image") ;
    option --pipelined disponible séparément pour tester le débit.
  - Chargement des séquences rejouées en RAM pour éviter les effets disque.
  - Horodates t1 -> t4, règle de confirmation sur N images consécutives et envoi d'alerte
    (UDP ou MQTT) vers le récepteur (qui mesure t0 -> t5 sur une horloge commune).
  - Phase de warmup conservée et taguée ("warmup") jusqu'à stabilisation sur 60 s
    (pente T° < 0.5 °C/min, FPS à +/- 2 %, pas de nouvel événement bit 3 / 0x8).
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import queue
import socket
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
_ROOT_DIR = os.path.dirname(_BENCH_DIR)
if _ROOT_DIR not in sys.path:
    sys.path.append(_ROOT_DIR)

from postprocessing import (TENNIS_BALL_DIAMETER_M, CameraModel, DistanceSmoother,  # noqa: E402
                            estimate_distance)

try:
    from hardware_monitor import HardwareMonitor, max_rss_mb
except ImportError:
    HardwareMonitor = None  # type: ignore

    def max_rss_mb() -> Any:
        try:
            import resource

            return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 3)
        except ImportError:
            return ""

try:
    from power_logger import PowerRecorder, compute_energy_metrics
except ImportError:
    PowerRecorder = None  # type: ignore
    compute_energy_metrics = None  # type: ignore

PAD_VALUE = 114
INTERP = cv2.INTER_LINEAR
_SENTINEL = object()
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# --------------------------------------------------------------------------
# Pré-processing : niveaux de gris -> letterbox -> filtre passe-haut -> norm -> 3 canaux
# --------------------------------------------------------------------------
def letterbox_gray(img_bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Convertit en niveaux de gris, redimensionne en gardant le ratio et ajoute un padding centré."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        gray = cv2.resize(gray, (nw, nh), interpolation=INTERP)
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(py - 0.1)), int(round(py + 0.1))
    left, right = int(round(px - 0.1)), int(round(px + 0.1))
    out = cv2.copyMakeBorder(
        gray,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=PAD_VALUE,
    )
    return out, r, (left, top)


def letterbox_bgr(img_bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Redimensionne en gardant le ratio et ajoute un padding centré gris (114) - image couleur."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=INTERP)
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(py - 0.1)), int(round(py + 0.1))
    left, right = int(round(px - 0.1)), int(round(px + 0.1))
    out = cv2.copyMakeBorder(img_bgr, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return out, r, (left, top)


def highpass_filter(gray_lb: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Filtre passe-haut Laplacien normalisé en uint8 [0, 255] sur image en niveaux de gris."""
    lap = cv2.Laplacian(gray_lb, ddepth=cv2.CV_32F, ksize=ksize)
    lap_abs = np.abs(lap)
    max_val = float(lap_abs.max())
    if max_val > 1e-6:
        norm_u8 = np.clip((lap_abs / max_val) * 255.0, 0.0, 255.0).astype(np.uint8)
    else:
        norm_u8 = np.zeros_like(gray_lb, dtype=np.uint8)
    return norm_u8


def preprocess(
    img_bgr: np.ndarray,
    size: int,
    layout: str,
    hp_ksize: int = 3,
    replicate_3ch: bool = True,
    mode: str = "rgb",
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """layout = 'nchw_float', 'nchw_float16' ou 'nhwc_uint8' (Hailo).
    mode = 'rgb' (défaut, modèle entraîné sur images couleur) ou 'edge' (passe-haut)."""
    if mode == "rgb":
        lb, r, pad = letterbox_bgr(img_bgr, size)
        img_3ch = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)  # (H, W, 3) uint8
    else:
        lb, r, pad = letterbox_gray(img_bgr, size)
        hp = highpass_filter(lb, ksize=hp_ksize)  # (H, W) uint8 normalisé [0, 255]
        if replicate_3ch:
            img_3ch = np.repeat(hp[:, :, None], 3, axis=2)  # (H, W, 3)
        else:
            img_3ch = hp[:, :, None]

    if layout == "nhwc_uint8":
        x = np.ascontiguousarray(img_3ch[None], dtype=np.uint8)
    elif layout == "nchw_float16":
        x = np.ascontiguousarray(img_3ch.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        x = x.astype(np.float16)
    else:
        x = np.ascontiguousarray(img_3ch.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, r, pad


# --------------------------------------------------------------------------
# Post-traitement, règle de confirmation et émission d'alerte (t3 -> t4)
# --------------------------------------------------------------------------
def decode(raw: Any, conf_thr: float, iou_thr: float = 0.5) -> np.ndarray:
    a = np.asarray(raw, dtype=np.float32)
    a = a[0] if a.ndim == 3 else a
    if a.ndim != 2:
        raise ValueError(f"Format de sortie inattendu : {np.shape(raw)}")

    if a.shape[-1] == 6:
        return a[a[:, 4] >= conf_thr]

    if a.shape[0] < a.shape[1]:
        a = a.T
    scores_all = a[:, 4:]
    cls = scores_all.argmax(1)
    scores = scores_all[np.arange(len(a)), cls]
    keep = scores >= conf_thr
    if not keep.any():
        return np.zeros((0, 6), np.float32)
    b, scores, cls = a[keep, :4], scores[keep], cls[keep]
    x1y1 = b[:, :2] - b[:, 2:4] / 2.0
    boxes_xywh = np.concatenate([x1y1, b[:, 2:4]], 1)
    idx = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), conf_thr, iou_thr)
    if len(idx) == 0:
        return np.zeros((0, 6), np.float32)
    idx = np.array(idx, dtype=np.int64).reshape(-1)
    x2y2 = x1y1 + b[:, 2:4]
    out = np.concatenate([x1y1, x2y2, scores[:, None], cls[:, None]], 1)
    return out[idx].astype(np.float32)


def unletterbox(
    dets: np.ndarray, r: float, pad: Tuple[int, int], orig_shape: Tuple[int, ...]
) -> np.ndarray:
    if len(dets) == 0:
        return dets
    d = dets.copy()
    d[:, [0, 2]] = (d[:, [0, 2]] - pad[0]) / r
    d[:, [1, 3]] = (d[:, [1, 3]] - pad[1]) / r
    h, w = orig_shape[:2]
    d[:, [0, 2]] = d[:, [0, 2]].clip(0, w)
    d[:, [1, 3]] = d[:, [1, 3]].clip(0, h)
    return d


class AlertSender:
    """Émetteur d'alerte sur canal fixé (UDP ou MQTT) après confirmation sur N images."""

    def __init__(
        self,
        mode: str = "none",
        host: str = "127.0.0.1",
        port: int = 5005,
        topic: str = "edge/ball/alert",
    ) -> None:
        self.mode = mode
        self.host = host
        self.port = port
        self.topic = topic
        self._sock: Optional[socket.socket] = None
        self._mqtt: Any = None

        if mode == "udp":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        elif mode == "mqtt":
            import paho.mqtt.client as mqtt  # type: ignore

            client = mqtt.Client()
            client.connect(host, port, keepalive=60)
            client.loop_start()
            self._mqtt = client

    def send(self, payload_dict: Dict[str, Any]) -> None:
        if self.mode == "none":
            return
        raw = json.dumps(payload_dict, separators=(",", ":")).encode("utf-8")
        if self.mode == "udp" and self._sock is not None:
            self._sock.sendto(raw, (self.host, self.port))
        elif self.mode == "mqtt" and self._mqtt is not None:
            self._mqtt.publish(self.topic, raw, qos=0)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
        if self._mqtt is not None:
            self._mqtt.loop_stop()
            self._mqtt.disconnect()


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class UltralyticsBackend:
    layout = "nchw_float"

    def __init__(self, model: str, half: bool = False, device: Optional[str] = None) -> None:
        import torch
        from ultralytics.nn.autobackend import AutoBackend

        self.torch = torch
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.m = AutoBackend(model, device=self.device, fp16=half, verbose=False)
        self.half = bool(getattr(self.m, "fp16", False))

    def infer(self, x: np.ndarray) -> np.ndarray:
        t = self.torch.from_numpy(x).to(self.device)
        t = t.half() if self.half else t
        with self.torch.inference_mode():
            y = self.m(t)
        y = y[0] if isinstance(y, (list, tuple)) else y
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        return y.float().cpu().numpy()


class OnnxBackend:
    layout = "nchw_float"

    def __init__(
        self, model: str, threads: int = 4, providers: Optional[List[str]] = None
    ) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        avail = ort.get_available_providers()
        if providers:
            chosen = [pr for pr in providers if pr in avail]
            if not chosen:
                raise RuntimeError(
                    f"Aucun provider demandé disponible. Demandés={providers}, Disponibles={avail}"
                )
        else:
            chosen = ["CPUExecutionProvider"] if "CPUExecutionProvider" in avail else avail

        self.s = ort.InferenceSession(model, so, providers=chosen)
        self.active_providers = self.s.get_providers()
        inp_meta = self.s.get_inputs()[0]
        self.inp = inp_meta.name
        if "float16" in str(inp_meta.type):
            self.layout = "nchw_float16"

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.s.run(None, {self.inp: x})[0]


class TensorRTBackend:
    """TensorRT backend pour fichiers .engine (Jetson Orin)."""

    layout = "nchw_float"

    def __init__(self, model: str, device: Optional[str] = None) -> None:
        import tensorrt as trt
        import torch

        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(model, "rb") as f:
            engine_data = f.read()

        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_data)
        self.trt_context = self.engine.create_execution_context()

        self.d_buffers = []
        self.h_outputs = {}
        self.bindings = []
        self.d_tensors = []

        for i in range(self.engine.num_bindings):
            binding_name = self.engine.get_binding_name(i)
            shape = self.trt_context.get_binding_shape(i)
            dtype = self.engine.get_binding_dtype(i)
            size = int(np.prod(shape))

            d_tensor = torch.empty(size, dtype=torch.float32, device='cuda')
            d_ptr = d_tensor.data_ptr()
            self.d_buffers.append(d_ptr)
            self.bindings.append(d_ptr)
            self.d_tensors.append(d_tensor)

            if not self.engine.binding_is_input(i):
                h_buffer = np.zeros(shape, dtype=np.float32)
                self.h_outputs[i] = (d_tensor, h_buffer, shape)

    def infer(self, x: np.ndarray) -> np.ndarray:
        import torch

        x_gpu = torch.from_numpy(np.ascontiguousarray(x.astype(np.float32))).cuda()
        torch.cuda.default_stream().synchronize()

        self.trt_context.execute_v2(self.bindings)
        torch.cuda.default_stream().synchronize()

        output_idx = max(self.h_outputs.keys())
        d_tensor, h_buf, shape = self.h_outputs[output_idx]
        h_buf[:] = d_tensor.cpu().numpy().reshape(shape)

        return h_buf


class HailoBackend:
    """HailoRT >= 4.18 (API create_infer_model)."""

    layout = "nhwc_uint8"

    def __init__(self, model: str) -> None:
        from hailo_platform import FormatType, VDevice

        self.vdev = VDevice(VDevice.create_params())
        self.im = self.vdev.create_infer_model(model)
        self.im.input().set_format_type(FormatType.UINT8)
        for o in self.im.outputs:
            o.set_format_type(FormatType.FLOAT32)
        self.cm = self.im.configure()
        self.b = self.cm.create_bindings()
        self.outs = {o.name: np.empty(o.shape, dtype=np.float32) for o in self.im.outputs}
        for name, buf in self.outs.items():
            self.b.output(name).set_buffer(buf)

    def infer(self, x: np.ndarray) -> np.ndarray:
        self.b.input().set_buffer(np.ascontiguousarray(x[0]))
        self.cm.run([self.b], 1000)
        if len(self.outs) == 1:
            return next(iter(self.outs.values()))[None]
        raise NotImplementedError(
            f"HEF à sorties multiples {[(k, v.shape) for k, v in self.outs.items()]} : adapter le décodage."
        )


def make_backend(args: argparse.Namespace) -> Any:
    # Détecter les fichiers .engine pour TensorRT
    if args.model.endswith(".engine"):
        return TensorRTBackend(args.model, device=args.device)
    if args.backend == "ultralytics":
        return UltralyticsBackend(args.model, half=args.half, device=args.device)
    if args.backend == "onnx":
        provs = [pr.strip() for pr in args.providers.split(",") if pr.strip()] if args.providers else None
        return OnnxBackend(args.model, threads=args.threads, providers=provs)
    if args.backend == "hailo":
        return HailoBackend(args.model)
    raise ValueError(args.backend)


# --------------------------------------------------------------------------
# Source avec chargement en RAM pour éviter les effets disque lors du rejeu
# --------------------------------------------------------------------------
class Source:
    def __init__(
        self,
        spec: str,
        width: Optional[int] = None,
        height: Optional[int] = None,
        preload_ram: bool = True,
    ) -> None:
        self.picam = None
        self.is_file = False
        self.is_dir = False
        self.image_paths: List[str] = []
        self._img_idx = 0
        self.cap = None
        self.current_name: str = ""
        self.ram_frames: Optional[List[Tuple[str, np.ndarray, float]]] = None
        self._ram_idx = 0
        self.fps = 30.0

        if spec == "picam":
            from picamera2 import Picamera2

            self.picam = Picamera2()
            size = (width or 1280, height or 720)
            cfg = self.picam.create_video_configuration(main={"size": size, "format": "RGB888"})
            self.picam.configure(cfg)
            self.picam.start()
        elif os.path.isdir(spec):
            self.is_dir = True
            self.image_paths = sorted(
                p
                for p in glob.glob(os.path.join(spec, "*"))
                if os.path.splitext(p)[1].lower() in IMAGE_EXTS
            )
            if not self.image_paths:
                raise RuntimeError(f"Aucune image trouvée dans le dossier {spec}")
            if preload_ram:
                loaded: List[Tuple[str, np.ndarray, float]] = []
                for idx, p in enumerate(self.image_paths):
                    im = cv2.imread(p)
                    if im is not None:
                        loaded.append((os.path.basename(p), im, float(idx)))
                self.ram_frames = loaded
        else:
            self.is_file = not spec.isdigit()
            self.cap = cv2.VideoCapture(spec if self.is_file else int(spec))
            if not self.cap.isOpened():
                raise RuntimeError(f"Impossible d'ouvrir la source {spec}")
            if width and not self.is_file:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height and not self.is_file:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.is_file and preload_ram:
                loaded_v: List[Tuple[str, np.ndarray, float]] = []
                f_idx = 0
                while True:
                    ok, fr = self.cap.read()
                    if not ok or fr is None:
                        break
                    pos = self.cap.get(cv2.CAP_PROP_POS_MSEC)
                    loaded_v.append((f"frame_{f_idx}", fr, float(pos if pos >= 0 else f_idx)))
                    f_idx += 1
                self.ram_frames = loaded_v
                self.cap.release()
                self.cap = None

    def rewind(self) -> None:
        if self.ram_frames is not None:
            self._ram_idx = 0
        elif self.is_dir:
            self._img_idx = 0
        elif self.is_file and self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        if self.picam is not None:
            self.current_name = "picam"
            return True, self.picam.capture_array(), -1.0
        if self.ram_frames is not None:
            if self._ram_idx >= len(self.ram_frames):
                return False, None, -1.0
            name, fr, pos = self.ram_frames[self._ram_idx]
            self._ram_idx += 1
            self.current_name = name
            return True, fr, pos
        if self.is_dir:
            if self._img_idx >= len(self.image_paths):
                return False, None, -1.0
            path = self.image_paths[self._img_idx]
            self.current_name = os.path.basename(path)
            img = cv2.imread(path)
            idx = self._img_idx
            self._img_idx += 1
            return (img is not None), img, float(idx)
        assert self.cap is not None
        ok, frame = self.cap.read()
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) if self.is_file else -1.0
        self.current_name = f"frame_{int(pos)}" if self.is_file else "cam"
        return ok, frame, pos

    def grab(self) -> None:
        if self.ram_frames is not None:
            self._ram_idx = min(len(self.ram_frames), self._ram_idx + 1)
        elif self.is_dir:
            self._img_idx += 1
        elif self.picam is None and self.cap is not None:
            self.cap.grab()

    def close(self) -> None:
        if self.picam is not None:
            self.picam.stop()
        elif self.cap is not None:
            self.cap.release()


# --------------------------------------------------------------------------
# Contrôle de stabilisation du warmup (fenêtre glissante de 60 s)
# --------------------------------------------------------------------------
class WarmupStabilizer:
    """Vérifie les 3 critères de stabilisation sur 60 s :
    1) pente T° < 0.5 °C/min ; 2) FPS moyen à +/- 2 % ; 3) pas de nouvel événement bit 3 (0x8) depuis 60 s."""

    def __init__(self, window_s: float = 60.0) -> None:
        self.window_s = window_s
        self.history: deque[Tuple[float, Optional[float], int, int]] = deque()
        self.prev_window_fps: Optional[float] = None
        self.last_bit3_time_s: Optional[float] = None

    def update(
        self,
        now_s: float,
        temp_c: Optional[float],
        n_frames: int,
        soft_temp_bit3: int,
    ) -> bool:
        if soft_temp_bit3:
            self.last_bit3_time_s = now_s
        self.history.append((now_s, temp_c, n_frames, soft_temp_bit3))
        while self.history and (now_s - self.history[0][0]) > self.window_s:
            self.history.popleft()

        if len(self.history) < 2:
            return False
        dt_span = self.history[-1][0] - self.history[0][0]
        if dt_span < self.window_s * 0.95:
            return False

        d_frames = self.history[-1][2] - self.history[0][2]
        cur_fps = d_frames / max(1e-6, dt_span)
        fps_ok = True
        if self.prev_window_fps is not None and self.prev_window_fps > 1e-6:
            fps_ok = abs(cur_fps - self.prev_window_fps) / self.prev_window_fps <= 0.02
        self.prev_window_fps = cur_fps

        t0_val, t1_val = self.history[0][1], self.history[-1][1]
        temp_ok = True
        if t0_val is not None and t1_val is not None:
            slope_per_min = ((t1_val - t0_val) / max(1e-6, dt_span)) * 60.0
            temp_ok = abs(slope_per_min) < 0.5

        bit3_ok = (self.last_bit3_time_s is None) or ((now_s - self.last_bit3_time_s) >= self.window_s)
        return bool(fps_ok and temp_ok and bit3_ok)


def _fallback_telemetry() -> Dict[str, Any]:
    return {
        "cpu_temp_c": "",
        "hailo_temp_c": "",
        "cpu_freq_mhz": "",
        "throttled": 0,
        "soft_temp_limit_now": 0,
        "mem_used_mb": "",
    }


def _fmt(v: Any, spec: str = ".2f") -> Any:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        return format(v, spec) if spec else v
    return v


def _postprocess_and_confirm(
    raw: Any,
    conf: float,
    iou: float,
    classes: Optional[List[int]],
    r: float,
    pad: Tuple[int, int],
    orig_shape: Tuple[int, ...],
    consec_streak: int,
    confirm_n: int,
) -> Tuple[np.ndarray, Any, Any, Any, Any, Any, int, int]:
    dets = decode(raw, conf, iou_thr=iou)
    if classes is not None and len(dets):
        dets = dets[np.isin(dets[:, 5].astype(int), classes)]
    dets = unletterbox(dets, r, pad, orig_shape)

    has_ball = len(dets) > 0
    new_streak = (consec_streak + 1) if has_ball else 0
    confirmed = 1 if new_streak >= confirm_n else 0

    if has_ball:
        b = dets[dets[:, 4].argmax()]
        score: Any = float(b[4])
        cx: Any = float((b[0] + b[2]) / 2.0)
        cy: Any = float((b[1] + b[3]) / 2.0)
        bw: Any = float(b[2] - b[0])
        bh: Any = float(b[3] - b[1])
    else:
        score = cx = cy = bw = bh = ""
    return dets, score, cx, cy, bw, bh, new_streak, confirmed


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--backend", choices=["ultralytics", "onnx", "hailo"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--source", required=True, help="vidéo, dossier d'images, index caméra, ou 'picam'")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--preproc", choices=["rgb", "edge"], default="rgb",
                   help="rgb (défaut, ball_yolo26n) ou edge (passe-haut, modèle entraîné sur images filtrées)")
    p.add_argument("--hp-ksize", type=int, default=3, help="taille de noyau du filtre passe-haut Laplacien (mode edge)")
    p.add_argument("--camera", help="camera.json (postprocessing.py calibrate) pour la distance de la balle")
    p.add_argument("--hfov", type=float, help="à défaut de --camera : champ de vision horizontal (degrés)")
    p.add_argument("--no-distance", action="store_true",
                   help="désactive la distance (par défaut : valeurs d'une Pi Camera v2)")
    p.add_argument("--ball-diameter", type=float, default=TENNIS_BALL_DIAMETER_M, help="m")
    p.add_argument("--diam-method", choices=["mean", "max", "min"], default="mean")
    p.add_argument("--smooth", type=int, default=5, help="médiane glissante de la distance (1 = aucune)")
    p.add_argument("--no-replicate-3ch", action="store_true", help="garde 1 canal au lieu de répliquer sur 3 canaux")
    p.add_argument("--confirm-n", type=int, default=1, help="nombre d'images consécutives pour confirmer l'alerte")
    p.add_argument("--alert-mode", choices=["none", "udp", "mqtt"], default="none")
    p.add_argument("--alert-host", default="127.0.0.1")
    p.add_argument("--alert-port", type=int, default=5005)
    p.add_argument("--alert-topic", default="edge/ball/alert")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.50)
    p.add_argument("--classes", type=int, nargs="*", default=None)
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--providers", default=None)
    p.add_argument("--warmup-min-iters", type=int, default=100)
    p.add_argument("--warmup-max-s", type=float, default=90.0)
    p.add_argument("--warmup-require-60s-stable", action="store_true")
    p.add_argument("--duration", type=float, default=120.0, help="durée de mesure post-warmup (s)")
    p.add_argument("--loop", action="store_true")
    p.add_argument("--realtime", action="store_true")
    p.add_argument("--pipelined", action="store_true", help="test optionnel en pipeline parallèle")
    p.add_argument("--queue-size", type=int, default=2)
    p.add_argument("--deadline-ms", type=float, default=500.0)
    p.add_argument("--width", type=int)
    p.add_argument("--height", type=int)
    p.add_argument("--telemetry-period", type=float, default=0.5)
    p.add_argument("--out", default="detections.csv")
    p.add_argument("--save-preds", default=None)
    p.add_argument("--log-power", action="store_true")
    p.add_argument("--power-period", type=float, default=0.05)
    p.add_argument("--p-idle", type=float, default=0.0)
    p.add_argument("--no-ram-preload", action="store_true")
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    replicate_3ch = not args.no_replicate_3ch

    t_load0 = time.perf_counter_ns()
    backend = make_backend(args)
    load_compile_ms = (time.perf_counter_ns() - t_load0) / 1e6

    src = Source(args.source, args.width, args.height, preload_ram=not args.no_ram_preload)
    ok, first_frame, _ = src.read()
    if not ok or first_frame is None:
        sys.exit("Source vide")
    src.rewind()

    fh0, fw0 = first_frame.shape[:2]
    cam: Optional[CameraModel] = None
    if args.camera:
        cam = CameraModel.from_json(args.camera).scaled_to(fw0, fh0)
    elif args.hfov:
        cam = CameraModel.from_fov(fw0, fh0, args.hfov)
    elif not args.no_distance:
        cam = CameraModel.pi_camera_v2(fw0, fh0)
    smoother = DistanceSmoother(args.smooth) if args.smooth > 1 else None
    last_dist: Tuple[Any, Any] = (None, None)  # (BallMeasurement, distance lissée) de la dernière image

    hw = HardwareMonitor() if HardwareMonitor is not None else None
    platform_info = hw.platform_info if hw is not None else {
        "target": "generic",
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "node": platform.node(),
    }
    alerter = AlertSender(args.alert_mode, args.alert_host, args.alert_port, args.alert_topic)

    power_csv = os.path.splitext(args.out)[0] + ".power.csv"
    power_rec = None
    power_started = False
    if args.log_power and PowerRecorder is not None:
        power_rec = PowerRecorder(out_csv=power_csv, period_s=args.power_period)
        power_started = power_rec.start()

    t0_perf = time.perf_counter_ns()
    t0_unix = time.time_ns()

    fields = [
        "frame",
        "phase",
        "source_name",
        "video_ms",
        "t1_mem_ns",
        "t2_pre_ns",
        "t3_dec_ns",
        "t4_alert_ns",
        "pre_ms",
        "inf_ms",
        "post_ms",
        "pipeline_t1_t4_ms",
        "inter_det_ms",
        "n_det",
        "confirmed",
        "score",
        "cx",
        "cy",
        "bw",
        "bh",
        "depth_m",
        "range_m",
        "azimuth_deg",
        "range_smooth_m",
        "ball_truncated",
        "dropped_total",
        "cpu_temp_c",
        "hailo_temp_c",
        "cpu_freq_mhz",
        "throttled",
        "soft_temp_limit_now",
        "mem_used_mb",
    ]

    f = open(args.out, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(fields)
    preds_f = open(args.save_preds, "w", encoding="utf-8") if args.save_preds else None

    frame_period_ns = int(1e9 / max(1e-3, src.fps))
    stabilizer = WarmupStabilizer(window_s=60.0)
    tel = hw.sample() if hw is not None else _fallback_telemetry()
    t_tel = time.perf_counter()

    warmup_done = False
    warmup_iters = 0
    t_warmup_start = time.perf_counter_ns()
    t_sync_perf: Optional[int] = None
    t_sync_unix: Optional[int] = None

    measure_frames = 0
    dropped = 0
    useful_frames = 0
    throttled_samples = 0
    streak = 0
    prev_t4_ns: Optional[int] = None

    ms = lambda a, b: (b - a) / 1e6

    def process_one(
        frame: np.ndarray,
        src_name: str,
        video_ms: float,
        t1_ns: int,
        precomputed: Optional[Tuple[np.ndarray, float, Tuple[int, int], int, int, Any]] = None,
    ) -> Tuple[int, int, int, int, np.ndarray, Any, Any, Any, Any, Any, int]:
        nonlocal streak, last_dist
        if precomputed is None:
            x, r, pad = preprocess(frame, args.imgsz, backend.layout, args.hp_ksize, replicate_3ch, args.preproc)
            t2_ns = time.perf_counter_ns()
            t_inf0 = t2_ns
            raw = backend.infer(x)
            t_inf1 = time.perf_counter_ns()
        else:
            x, r, pad, t2_ns, t_inf1, raw = precomputed
            t_inf0 = t2_ns

        dets, score, cx, cy, bw, bh, streak, confirmed = _postprocess_and_confirm(
            raw, args.conf, args.iou, args.classes, r, pad, frame.shape, streak, args.confirm_n
        )
        meas = None
        if cam is not None and len(dets):
            meas = estimate_distance(dets[dets[:, 4].argmax()][:4], cam, args.ball_diameter, args.diam_method)
        rng_s = smoother.update(meas.range_m if meas else None) if smoother is not None \
            else (meas.range_m if meas else None)
        last_dist = (meas, rng_s)
        t3_ns = time.perf_counter_ns()

        if confirmed:
            alerter.send(
                {
                    "src": src_name,
                    "t3_ns": t3_ns,
                    "score": float(score) if score != "" else 0.0,
                    "cx": float(cx) if cx != "" else 0.0,
                    "cy": float(cy) if cy != "" else 0.0,
                    "range_m": round(meas.range_m, 3) if meas else None,
                    "azimuth_deg": round(meas.azimuth_deg, 2) if meas else None,
                }
            )
        t4_ns = time.perf_counter_ns()
        return t2_ns, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed

    def record_row(
        phase: str,
        idx_val: int,
        src_name: str,
        video_ms: float,
        t1_ns: int,
        t2_ns: int,
        t_inf0: int,
        t_inf1: int,
        t3_ns: int,
        t4_ns: int,
        dets: np.ndarray,
        score: Any,
        cx: Any,
        cy: Any,
        bw: Any,
        bh: Any,
        confirmed: int,
        dropped_snap: int,
    ) -> None:
        nonlocal tel, t_tel, prev_t4_ns, useful_frames, throttled_samples, measure_frames
        if time.perf_counter() - t_tel >= args.telemetry_period:
            tel = hw.sample() if hw is not None else _fallback_telemetry()
            t_tel = time.perf_counter()
            if tel.get("throttled"):
                throttled_samples += 1

        pipe_t1_t4 = ms(t1_ns, t4_ns)
        inter_ms = ms(prev_t4_ns, t4_ns) if prev_t4_ns is not None else ""
        prev_t4_ns = t4_ns

        if phase == "measure":
            measure_frames += 1
            if pipe_t1_t4 <= args.deadline_ms:
                useful_frames += 1

        w.writerow(
            [
                idx_val,
                phase,
                src_name,
                f"{video_ms:.1f}",
                t1_ns,
                t2_ns,
                t3_ns,
                t4_ns,
                f"{ms(t1_ns, t2_ns):.3f}",
                f"{ms(t_inf0, t_inf1):.3f}",
                f"{ms(t_inf1, t4_ns):.3f}",
                f"{pipe_t1_t4:.3f}",
                "" if inter_ms == "" else f"{inter_ms:.3f}",
                len(dets),
                confirmed,
                score if score == "" else f"{score:.4f}",
                cx if cx == "" else f"{cx:.1f}",
                cy if cy == "" else f"{cy:.1f}",
                bw if bw == "" else f"{bw:.1f}",
                bh if bh == "" else f"{bh:.1f}",
                f"{last_dist[0].depth_m:.3f}" if last_dist[0] else "",
                f"{last_dist[0].range_m:.3f}" if last_dist[0] else "",
                f"{last_dist[0].azimuth_deg:.2f}" if last_dist[0] else "",
                f"{last_dist[1]:.3f}" if last_dist[1] is not None else "",
                int(last_dist[0].truncated) if last_dist[0] else "",
                dropped_snap,
                _fmt(tel.get("cpu_temp_c"), ".2f"),
                _fmt(tel.get("hailo_temp_c"), ".2f"),
                _fmt(tel.get("cpu_freq_mhz"), ".1f"),
                tel.get("throttled", 0),
                tel.get("soft_temp_limit_now", 0),
                _fmt(tel.get("mem_used_mb"), ".1f"),
            ]
        )

        if preds_f is not None:
            rec = {
                "frame": idx_val,
                "phase": phase,
                "source_name": src_name,
                "confirmed": confirmed,
                "boxes": [
                    [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2]), 2), round(float(b[3]), 2), round(float(b[4]), 5), int(b[5])]
                    for b in dets
                ],
            }
            preds_f.write(json.dumps(rec) + "\n")

    def check_warmup_transition(now_perf_ns: int) -> None:
        nonlocal warmup_done, t_sync_perf, t_sync_unix
        if warmup_done:
            return
        elapsed_w_s = (now_perf_ns - t_warmup_start) / 1e9
        temp_val = tel.get("cpu_temp_c") if isinstance(tel.get("cpu_temp_c"), (int, float)) else None
        bit3_val = int(tel.get("soft_temp_limit_now") or 0)
        stable_60s = stabilizer.update(elapsed_w_s, temp_val, warmup_iters, bit3_val)

        software_ok = warmup_iters >= args.warmup_min_iters
        if args.warmup_require_60s_stable:
            done_cond = software_ok and (stable_60s or elapsed_w_s >= args.warmup_max_s)
        else:
            done_cond = software_ok

        if done_cond:
            warmup_done = True
            t_sync_perf = time.perf_counter_ns()
            t_sync_unix = time.time_ns()

    t_measure_start: Optional[int] = None

    try:
        if not args.pipelined:
            while True:
                if args.realtime and (src.is_file or src.is_dir):
                    base_ns = t_measure_start if t_measure_start is not None else t_warmup_start
                    expected = (time.perf_counter_ns() - base_ns) // frame_period_ns
                    while (warmup_iters + measure_frames + dropped) < expected:
                        src.grab()
                        dropped += 1

                t1_ns = time.perf_counter_ns()
                ok, frame, video_ms = src.read()
                src_name = src.current_name
                if not ok or frame is None:
                    if args.loop and (src.is_file or src.is_dir):
                        src.rewind()
                        continue
                    break

                t2_ns, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed = process_one(
                    frame, src_name, video_ms, t1_ns
                )

                if not warmup_done:
                    warmup_iters += 1
                    record_row("warmup", warmup_iters - 1, src_name, video_ms, t1_ns, t2_ns, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed, dropped)
                    check_warmup_transition(time.perf_counter_ns())
                    if warmup_done:
                        t_measure_start = time.perf_counter_ns()
                else:
                    if t_measure_start is None:
                        t_measure_start = t1_ns
                    record_row("measure", measure_frames, src_name, video_ms, t1_ns, t2_ns, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed, dropped)
                    if args.duration and (time.perf_counter_ns() - t_measure_start) / 1e9 >= args.duration:
                        break
        else:
            q_size = max(1, args.queue_size)
            q_infer: queue.Queue[Any] = queue.Queue(maxsize=q_size)
            q_post: queue.Queue[Any] = queue.Queue(maxsize=q_size)
            stop_ev = threading.Event()
            dropped_lock = threading.Lock()

            def stage_cap_pre() -> None:
                nonlocal dropped
                while not stop_ev.is_set():
                    if args.duration and t_measure_start is not None:
                        if (time.perf_counter_ns() - t_measure_start) / 1e9 >= args.duration:
                            break
                    t1_ns = time.perf_counter_ns()
                    ok_f, fr, vms = src.read()
                    sname = src.current_name
                    if not ok_f or fr is None:
                        if args.loop and (src.is_file or src.is_dir):
                            src.rewind()
                            continue
                        break
                    x, r, pad = preprocess(fr, args.imgsz, backend.layout, args.hp_ksize, replicate_3ch, args.preproc)
                    t2_ns = time.perf_counter_ns()
                    item = (sname, vms, fr.shape, x, r, pad, t1_ns, t2_ns)
                    if q_infer.full():
                        try:
                            q_infer.get_nowait()
                            with dropped_lock:
                                dropped += 1
                        except queue.Empty:
                            pass
                    while not stop_ev.is_set():
                        try:
                            q_infer.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            continue
                while True:
                    try:
                        q_infer.put(_SENTINEL, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

            def stage_infer() -> None:
                while not stop_ev.is_set():
                    try:
                        item = q_infer.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if item is _SENTINEL:
                        break
                    sname, vms, oshape, x, r, pad, t1_ns, t2_ns = item
                    raw = backend.infer(x)
                    t_inf1 = time.perf_counter_ns()
                    out_item = (sname, vms, oshape, x, r, pad, t1_ns, t2_ns, t_inf1, raw)
                    while not stop_ev.is_set():
                        try:
                            q_post.put(out_item, timeout=0.1)
                            break
                        except queue.Full:
                            continue
                while True:
                    try:
                        q_post.put(_SENTINEL, timeout=0.1)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

            th1 = threading.Thread(target=stage_cap_pre, daemon=True)
            th2 = threading.Thread(target=stage_infer, daemon=True)
            th1.start()
            th2.start()

            while True:
                item = q_post.get()
                if item is _SENTINEL:
                    break
                sname, vms, oshape, x, r, pad, t1_ns, t2_ns, t_inf1, raw = item
                dummy = np.empty(oshape, dtype=np.uint8)
                _, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed = process_one(
                    dummy, sname, vms, t1_ns, precomputed=(x, r, pad, t2_ns, t_inf1, raw)
                )
                with dropped_lock:
                    d_snap = dropped
                if not warmup_done:
                    warmup_iters += 1
                    record_row("warmup", warmup_iters - 1, sname, vms, t1_ns, t2_ns, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed, d_snap)
                    check_warmup_transition(time.perf_counter_ns())
                    if warmup_done:
                        t_measure_start = time.perf_counter_ns()
                else:
                    if t_measure_start is None:
                        t_measure_start = t1_ns
                    record_row("measure", measure_frames, sname, vms, t1_ns, t2_ns, t_inf0, t_inf1, t3_ns, t4_ns, dets, score, cx, cy, bw, bh, confirmed, d_snap)
                    if args.duration and (time.perf_counter_ns() - t_measure_start) / 1e9 >= args.duration:
                        stop_ev.set()
                        break

            stop_ev.set()
            th1.join(timeout=3.0)
            th2.join(timeout=3.0)

    except KeyboardInterrupt:
        pass
    finally:
        t_end = time.perf_counter_ns()
        f.close()
        if preds_f is not None:
            preds_f.close()
        src.close()
        alerter.close()

        m_start = t_measure_start if t_measure_start is not None else t_warmup_start
        elapsed_measure = max(1e-9, (t_end - m_start) / 1e9)

        power_summary: Dict[str, Any] = {"available": False}
        if power_rec is not None and power_started:
            power_rec.stop()
            if compute_energy_metrics is not None:
                power_summary = compute_energy_metrics(
                    power_rec.samples,
                    n_inferences=measure_frames,
                    n_useful=useful_frames,
                    p_idle_w=args.p_idle,
                    t_start_ns=m_start,
                    t_end_ns=t_end,
                )
                power_summary["power_csv"] = power_csv

        meta: Dict[str, Any] = {
            "args": vars(args),
            "execution_mode": "pipelined" if args.pipelined else "sequential",
            "preprocessing": {
                "mode": args.preproc,
                "steps": (
                    ["letterbox", "bgr_to_rgb", "normalize_0_1"]
                    if args.preproc == "rgb"
                    else [
                        "grayscale",
                        "letterbox",
                        "highpass_laplacian",
                        "normalize",
                        "replicate_3ch" if replicate_3ch else "single_ch",
                    ]
                ),
                "hp_kernel": "Laplacian" if args.preproc == "edge" else None,
                "hp_ksize": args.hp_ksize if args.preproc == "edge" else None,
                "interpolation": "INTER_LINEAR",
                "pad_value": PAD_VALUE,
                "layout": backend.layout,
                "opencv_version": cv2.__version__,
                "threads": args.threads,
            },
            "distance": None if cam is None else {
                "camera": vars(cam),
                "source": args.camera or (f"hfov={args.hfov}" if args.hfov else "pi_camera_v2 (défaut)"),
                "ball_diameter_m": args.ball_diameter,
                "diam_method": args.diam_method,
                "smooth_window": args.smooth,
            },
            "confirmation_rule": {
                "confirm_n_frames": args.confirm_n,
                "alert_mode": args.alert_mode,
            },
            "timing": {
                "load_compile_ms": round(load_compile_ms, 3),
                "warmup_iters": warmup_iters,
                "warmup_done": warmup_done,
                "warmup_ms": round(((m_start - t_warmup_start) / 1e6), 3),
            },
            "clock": {
                "t0_perf_counter_ns": t0_perf,
                "t0_unix_ns": t0_unix,
                "sync_perf_counter_ns": t_sync_perf,
                "sync_unix_ns": t_sync_unix,
                "measure_start_perf_ns": m_start,
                "run_end_perf_ns": t_end,
            },
            "platform": platform_info,
            "power": power_summary,
            "summary": {
                "warmup_frames": warmup_iters,
                "measure_frames": measure_frames,
                "dropped": dropped,
                "dropped_pct": round(100.0 * dropped / max(1, measure_frames + dropped), 3),
                "useful_frames_within_deadline": useful_frames,
                "deadline_ms": args.deadline_ms,
                "elapsed_measure_s": round(elapsed_measure, 4),
                "fps": round(measure_frames / elapsed_measure, 3),
                "max_rss_mb": max_rss_mb(),
            },
        }
        with open(os.path.splitext(args.out)[0] + ".meta.json", "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, default=str)
        print(json.dumps(meta["summary"], indent=2))


if __name__ == "__main__":
    main()