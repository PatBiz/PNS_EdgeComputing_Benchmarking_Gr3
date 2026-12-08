#!/usr/bin/env python3
"""
detect_ball_bench.py - Version benchmark étendue de detect_ball.py avec horodatage
complet par étage, mode séquentiel ou parallélisé (--pipelined), télémétrie
multi-plateformes et journalisation puissance/opérateurs pour Raspberry Pi 4,
Raspberry Pi 5 (+ Hailo), et NVIDIA Jetson Orin.

Le prétraitement est fait ICI (et pas par la librairie) pour qu'il soit
strictement identique sur toutes les plateformes :
    1. letterbox : redimensionnement en conservant le ratio (cv2.INTER_LINEAR),
       padding centré gris (114,114,114) jusqu'à imgsz x imgsz
    2. BGR -> RGB
    3. backends float : /255 -> float32 (ou float16 si modèle FP16), NCHW (1,3,H,W)
       backend Hailo  : uint8 NHWC (1,H,W,3), normalisation intégrée au HEF
Ces paramètres sont écrits dans <out>.meta.json.

Backends :
    ultralytics : .pt, .onnx, dossier *_ncnn_model, .engine (TensorRT) via AutoBackend
    onnx        : onnxruntime direct (CPU / CUDA / TensorRT EP)
    hailo       : HailoRT (hailo_platform), fichier .hef

Sources :
    --source video.mp4      flux enregistré rejoué (mode benchmark)
    --source /path/to/imgs  dossier d'images annotées (évaluation précision / mAP)
    --source 0              webcam USB (OpenCV)
    --source picam          caméra CSI via Picamera2 (étape capteur RPi 4/5)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import platform
import queue
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

try:
    from hardware_monitor import HardwareMonitor, max_rss_mb
except ImportError:  # pragma: no cover
    HardwareMonitor = None  # type: ignore

    def max_rss_mb() -> Any:
        try:
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            return ""


try:
    from power_logger import PowerRecorder, compute_energy_metrics
except ImportError:  # pragma: no cover
    PowerRecorder = None  # type: ignore
    compute_energy_metrics = None  # type: ignore

try:
    from op_coverage import inspect_model
except ImportError:  # pragma: no cover
    inspect_model = None  # type: ignore

PAD_VALUE = 114
INTERP = cv2.INTER_LINEAR
_SENTINEL = object()
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# --------------------------------------------------------------------------
# Prétraitement
# --------------------------------------------------------------------------
def letterbox(img_bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Redimensionne en gardant le ratio et ajoute un padding centré.
    Renvoie l'image (size x size, BGR uint8), le facteur d'échelle et le padding (px, py)."""
    h, w = img_bgr.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img_bgr = cv2.resize(img_bgr, (nw, nh), interpolation=INTERP)
    px, py = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(py - 0.1)), int(round(py + 0.1))
    left, right = int(round(px - 0.1)), int(round(px + 0.1))
    out = cv2.copyMakeBorder(
        img_bgr,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(PAD_VALUE,) * 3,
    )
    return out, r, (left, top)


def preprocess(
    img_bgr: np.ndarray, size: int, layout: str
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """layout = 'nchw_float', 'nchw_float16' ou 'nhwc_uint8' (Hailo)."""
    lb, r, pad = letterbox(img_bgr, size)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    if layout == "nhwc_uint8":
        x = np.ascontiguousarray(rgb[None])  # (1,H,W,3) uint8
    elif layout == "nchw_float16":
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        x = x.astype(np.float16)
    else:
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
    return x, r, pad


# --------------------------------------------------------------------------
# Post-traitement
# --------------------------------------------------------------------------
def decode(raw: Any, conf_thr: float, iou_thr: float = 0.5) -> np.ndarray:
    """Renvoie un tableau (N,6) : x1,y1,x2,y2,score,classe en pixels de l'entrée réseau.
    Gère les formats :
      - end-to-end sans NMS : (1,K,6) ou (K,6)  [x1,y1,x2,y2,score,cls]
      - one-to-many brut    : (1,4+nc,A)        [cx,cy,w,h,scores...] -> NMS OpenCV
    """
    a = np.asarray(raw, dtype=np.float32)
    a = a[0] if a.ndim == 3 else a
    if a.ndim != 2:
        raise ValueError(f"Format de sortie inattendu : {np.shape(raw)}")

    if a.shape[-1] == 6:  # end-to-end
        return a[a[:, 4] >= conf_thr]

    if a.shape[0] < a.shape[1]:  # (4+nc, A) -> (A, 4+nc)
        a = a.T
    scores_all = a[:, 4:]
    cls = scores_all.argmax(1)
    scores = scores_all[np.arange(len(a)), cls]
    keep = scores >= conf_thr
    if not keep.any():
        return np.zeros((0, 6), np.float32)
    b, scores, cls = a[keep, :4], scores[keep], cls[keep]
    x1y1 = b[:, :2] - b[:, 2:4] / 2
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
    """Ramène les boîtes dans le repère de l'image originale."""
    if len(dets) == 0:
        return dets
    d = dets.copy()
    d[:, [0, 2]] = (d[:, [0, 2]] - pad[0]) / r
    d[:, [1, 3]] = (d[:, [1, 3]] - pad[1]) / r
    h, w = orig_shape[:2]
    d[:, [0, 2]] = d[:, [0, 2]].clip(0, w)
    d[:, [1, 3]] = d[:, [1, 3]].clip(0, h)
    return d


# --------------------------------------------------------------------------
# Backends : chacun expose .layout et .infer(x) -> sortie brute (np.ndarray)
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
            self.torch.cuda.synchronize()  # sinon le timer mesure un appel asynchrone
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
            chosen = [p for p in providers if p in avail]
            if not chosen:
                raise RuntimeError(
                    f"Aucun provider demandé disponible. Demandés={providers}, Disponibles={avail}"
                )
        else:
            # Ordre préférentiel sur Jetson Orin / RPi
            pref = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            chosen = [p for p in pref if p in avail] or avail

        self.s = ort.InferenceSession(model, so, providers=chosen)
        self.active_providers = self.s.get_providers()
        inp_meta = self.s.get_inputs()[0]
        self.inp = inp_meta.name
        if "float16" in str(inp_meta.type):
            self.layout = "nchw_float16"

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.s.run(None, {self.inp: x})[0]


class HailoBackend:
    """HailoRT >= 4.18 (API create_infer_model). La forme de sortie dépend de la
    compilation du HEF (NMS intégré ou non) : vérifier avec `hailortcli parse-hef`."""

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
        self.b.input().set_buffer(np.ascontiguousarray(x[0]))  # (H,W,3)
        self.cm.run([self.b], 1000)
        if len(self.outs) == 1:
            return next(iter(self.outs.values()))[None]
        raise NotImplementedError(
            f"HEF à sorties multiples {[(k, v.shape) for k, v in self.outs.items()]} : "
            "adapter le décodage à ce HEF."
        )


def make_backend(args: argparse.Namespace) -> Any:
    if args.backend == "ultralytics":
        return UltralyticsBackend(args.model, half=args.half, device=args.device)
    if args.backend == "onnx":
        provs = [p.strip() for p in args.providers.split(",") if p.strip()] if args.providers else None
        return OnnxBackend(args.model, threads=args.threads, providers=provs)
    if args.backend == "hailo":
        return HailoBackend(args.model)
    raise ValueError(args.backend)


# --------------------------------------------------------------------------
# Sources (vidéo, dossier d'images, webcam USB, Picamera2 CSI)
# --------------------------------------------------------------------------
class Source:
    def __init__(self, spec: str, width: Optional[int] = None, height: Optional[int] = None) -> None:
        self.picam = None
        self.is_file = False
        self.is_dir = False
        self.image_paths: List[str] = []
        self._img_idx = 0
        self.cap = None
        self.current_name: str = ""

        if spec == "picam":
            from picamera2 import Picamera2

            self.picam = Picamera2()
            size = (width or 1280, height or 720)
            # "RGB888" de Picamera2 = ordre BGR en mémoire, directement compatible OpenCV
            cfg = self.picam.create_video_configuration(main={"size": size, "format": "RGB888"})
            self.picam.configure(cfg)
            self.picam.start()
            self.fps = 30.0
        elif os.path.isdir(spec):
            self.is_dir = True
            self.image_paths = sorted(
                p
                for p in glob.glob(os.path.join(spec, "*"))
                if os.path.splitext(p)[1].lower() in IMAGE_EXTS
            )
            if not self.image_paths:
                raise RuntimeError(f"Aucune image trouvée dans le dossier {spec}")
            self.fps = 30.0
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

    def rewind(self) -> None:
        if self.is_dir:
            self._img_idx = 0
        elif self.is_file and self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """Renvoie (ok, image BGR, timestamp vidéo en ms ou -1)."""
        if self.picam is not None:
            self.current_name = "picam"
            return True, self.picam.capture_array(), -1.0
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
        """Saute une image sans la décoder (mode --realtime)."""
        if self.is_dir:
            self._img_idx += 1
        elif self.picam is None and self.cap is not None:
            self.cap.grab()

    def close(self) -> None:
        if self.picam is not None:
            self.picam.stop()
        elif self.cap is not None:
            self.cap.release()


# --------------------------------------------------------------------------
# Helpers télémétrie & écriture prédictions
# --------------------------------------------------------------------------
def _read_int(path: str) -> Optional[int]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _fallback_telemetry() -> Dict[str, Any]:
    t = _read_int("/sys/class/thermal/thermal_zone0/temp")
    f = _read_int("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return {
        "cpu_temp_c": round(t / 1000.0, 2) if t is not None else "",
        "gpu_temp_c": "",
        "hailo_temp_c": "",
        "cpu_freq_mhz": round(f / 1000.0, 1) if f is not None else "",
        "gpu_freq_mhz": "",
        "throttled": 0,
        "mem_used_mb": "",
    }


def _fmt(v: Any, spec: str = ".2f") -> Any:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        return format(v, spec) if spec else v
    return v


def _postprocess_frame(
    raw: Any,
    conf: float,
    iou: float,
    classes: Optional[List[int]],
    r: float,
    pad: Tuple[int, int],
    orig_shape: Tuple[int, ...],
) -> Tuple[np.ndarray, Any, Any, Any, Any, Any]:
    dets = decode(raw, conf, iou_thr=iou)
    if classes is not None and len(dets):
        dets = dets[np.isin(dets[:, 5].astype(int), classes)]
    dets = unletterbox(dets, r, pad, orig_shape)
    if len(dets):
        b = dets[dets[:, 4].argmax()]  # balle la plus probable
        score: Any = float(b[4])
        cx: Any = float((b[0] + b[2]) / 2)
        cy: Any = float((b[1] + b[3]) / 2)
        bw: Any = float(b[2] - b[0])
        bh: Any = float(b[3] - b[1])
    else:
        score = cx = cy = bw = bh = ""
    return dets, score, cx, cy, bw, bh


def _draw_detections(frame: np.ndarray, dets: np.ndarray) -> None:
    """Dessine toutes les détections retenues avec leur classe et score (mode --show)."""
    for b in dets:
        x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
        score, cls_id = float(b[4]), int(b[5])
        color = (0, 255, 0) if cls_id == 32 else (255, 180, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            frame,
            f"cls {cls_id} {score:.2f}",
            (x1, max(15, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )


# --------------------------------------------------------------------------
# Boucle principale
# --------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--backend", choices=["ultralytics", "onnx", "hailo"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--source", required=True, help="vidéo, dossier d'images, index caméra, ou 'picam'")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.50)
    p.add_argument(
        "--classes",
        type=int,
        nargs="*",
        default=None,
        help="classes à garder (ex. 32 = sports ball pour un modèle COCO)",
    )
    p.add_argument("--half", action="store_true", help="FP16 (TensorRT / CUDA)")
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=4, help="threads onnxruntime")
    p.add_argument(
        "--providers",
        default=None,
        help="Providers ORT séparés par virgule (ex: CUDAExecutionProvider,CPUExecutionProvider)",
    )
    p.add_argument("--warmup", type=int, default=50, help="inférences de préchauffage (non loguées)")
    p.add_argument("--duration", type=float, default=0, help="durée max en s (0 = toute la source)")
    p.add_argument("--loop", action="store_true", help="reboucler la vidéo/images jusqu'à --duration")
    p.add_argument(
        "--realtime",
        action="store_true",
        help="rejouer à la cadence de la source et sauter les images en retard (images perdues)",
    )
    p.add_argument(
        "--pipelined",
        action="store_true",
        help="active le pipeline parallélisé 3 étages (cap+pre // infer // post)",
    )
    p.add_argument(
        "--queue-size",
        type=int,
        default=2,
        help="taille des files bornées en mode --pipelined (défaut: 2)",
    )
    p.add_argument("--deadline-ms", type=float, default=200.0, help="budget latence CPS en ms")
    p.add_argument("--width", type=int), p.add_argument("--height", type=int)
    p.add_argument("--telemetry-period", type=float, default=0.5, help="s entre deux lectures télémétrie")
    p.add_argument("--out", default="detections.csv")
    p.add_argument(
        "--save-preds",
        default=None,
        help="sauvegarde toutes les boîtes par frame en JSONL (pour eval_accuracy.py)",
    )
    p.add_argument(
        "--log-power",
        action="store_true",
        help="enregistre automatiquement la puissance sysfs (INA3221/hwmon) dans <out>.power.csv",
    )
    p.add_argument("--power-period", type=float, default=0.05, help="période d'échantillonnage puissance (s)")
    p.add_argument("--p-idle", type=float, default=0.0, help="P_idle (W) pour calcul E_inf")
    p.add_argument(
        "--check-ops",
        action="store_true",
        help="exécute l'audit de couverture opérateurs / fallbacks CPU dans <out>.meta.json",
    )
    p.add_argument("--show", action="store_true", help="affichage (fausse les mesures)")
    args = p.parse_args()

    out_dir = os.path.dirname(os.path.abspath(args.out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # 1) Chargement / compilation modèle
    t_load0 = time.perf_counter_ns()
    backend = make_backend(args)
    load_compile_ms = (time.perf_counter_ns() - t_load0) / 1e6

    # 2) Ouverture source & préchauffage
    src = Source(args.source, args.width, args.height)
    ok, frame, _ = src.read()
    if not ok or frame is None:
        sys.exit("Source vide")
    x0, _, _ = preprocess(frame, args.imgsz, backend.layout)
    t_warm0 = time.perf_counter_ns()
    for _ in range(args.warmup):
        backend.infer(x0)
    warmup_ms = (time.perf_counter_ns() - t_warm0) / 1e6
    src.rewind()

    # 3) Monitoring matériel & puissance
    hw = HardwareMonitor() if HardwareMonitor is not None else None
    platform_info = hw.platform_info if hw is not None else {
        "target": "generic",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "node": platform.node(),
    }

    op_report = None
    if args.check_ops and inspect_model is not None:
        op_report = inspect_model(
            args.backend,
            args.model,
            imgsz=args.imgsz,
            threads=args.threads,
            half=args.half,
            device=args.device,
        )

    power_csv = os.path.splitext(args.out)[0] + ".power.csv"
    power_rec = None
    power_started = False
    if args.log_power and PowerRecorder is not None:
        power_rec = PowerRecorder(out_csv=power_csv, period_s=args.power_period)
        power_started = power_rec.start()

    # Référence d'horloge : perf_counter (monotone) <-> temps Unix
    t0_perf = time.perf_counter_ns()
    t0_unix = time.time_ns()

    meta: Dict[str, Any] = {
        "args": vars(args),
        "execution_mode": "pipelined" if args.pipelined else "sequential",
        "preprocessing": {
            "resize": "letterbox, ratio conservé",
            "interpolation": "INTER_LINEAR",
            "pad_value": PAD_VALUE,
            "pad": "centré",
            "color_order": "RGB",
            "normalization": (
                "uint8 brut (normalisation dans le HEF)"
                if backend.layout == "nhwc_uint8"
                else f"x/255 -> [0,1] {backend.layout}"
            ),
            "layout": backend.layout,
        },
        "timing": {
            "load_compile_ms": round(load_compile_ms, 3),
            "warmup_ms": round(warmup_ms, 3),
            "warmup_iters": args.warmup,
        },
        "clock": {
            "t0_perf_counter_ns": t0_perf,
            "t0_unix_ns": t0_unix,
            "note": "t_unix = t0_unix + (t_perf - t0_perf)",
        },
        "platform": platform_info,
        "backend_details": {
            "active_providers": getattr(backend, "active_providers", None),
            "half": getattr(backend, "half", args.half),
        },
        "op_coverage": op_report,
        "source_fps": src.fps,
    }

    fields = [
        "frame",
        "source_name",
        "video_ms",
        "t_cap_start_ns",
        "t_cap_end_ns",
        "t_pre_end_ns",
        "t_inf_start_ns",
        "t_inf_end_ns",
        "t_post_end_ns",
        "cap_ms",
        "pre_ms",
        "q_wait_ms",
        "inf_ms",
        "post_ms",
        "pipeline_ms",
        "frame_total_ms",
        "inter_det_ms",
        "n_det",
        "score",
        "cx",
        "cy",
        "bw",
        "bh",
        "dropped_total",
        "cpu_temp_c",
        "gpu_temp_c",
        "hailo_temp_c",
        "cpu_freq_mhz",
        "gpu_freq_mhz",
        "throttled",
        "mem_used_mb",
    ]

    f = open(args.out, "w", newline="", encoding="utf-8")
    w = csv.writer(f)
    w.writerow(fields)

    preds_f = open(args.save_preds, "w", encoding="utf-8") if args.save_preds else None

    frame_period_ns = int(1e9 / max(1e-3, src.fps))
    i = 0
    dropped = 0
    useful_frames = 0
    deadline_missed = 0
    throttled_samples = 0

    tel = hw.sample() if hw is not None else _fallback_telemetry()
    t_tel = time.perf_counter()
    t_start = time.perf_counter_ns()
    prev_post_ns: Optional[int] = None
    ms = lambda a, b: (b - a) / 1e6

    def log_frame(
        frame_idx: int,
        src_name: str,
        video_ms: float,
        t_cap0: int,
        t_cap1: int,
        t_pre: int,
        t_inf0: int,
        t_inf1: int,
        t_post: int,
        dets: np.ndarray,
        score: Any,
        cx: Any,
        cy: Any,
        bw: Any,
        bh: Any,
        dropped_snap: int,
    ) -> None:
        nonlocal tel, t_tel, prev_post_ns, useful_frames, deadline_missed, throttled_samples
        if time.perf_counter() - t_tel >= args.telemetry_period:
            tel = hw.sample() if hw is not None else _fallback_telemetry()
            t_tel = time.perf_counter()
            if tel.get("throttled"):
                throttled_samples += 1

        pipe_ms = ms(t_cap1, t_post)
        total_ms = ms(t_cap0, t_post)
        inter_ms = ms(prev_post_ns, t_post) if prev_post_ns is not None else ""
        prev_post_ns = t_post

        if pipe_ms <= args.deadline_ms:
            useful_frames += 1
        else:
            deadline_missed += 1

        w.writerow(
            [
                frame_idx,
                src_name,
                f"{video_ms:.1f}",
                t_cap0,
                t_cap1,
                t_pre,
                t_inf0,
                t_inf1,
                t_post,
                f"{ms(t_cap0, t_cap1):.3f}",
                f"{ms(t_cap1, t_pre):.3f}",
                f"{ms(t_pre, t_inf0):.3f}",
                f"{ms(t_inf0, t_inf1):.3f}",
                f"{ms(t_inf1, t_post):.3f}",
                f"{pipe_ms:.3f}",
                f"{total_ms:.3f}",
                "" if inter_ms == "" else f"{inter_ms:.3f}",
                len(dets),
                score if score == "" else f"{score:.4f}",
                cx if cx == "" else f"{cx:.1f}",
                cy if cy == "" else f"{cy:.1f}",
                bw if bw == "" else f"{bw:.1f}",
                bh if bh == "" else f"{bh:.1f}",
                dropped_snap,
                _fmt(tel.get("cpu_temp_c"), ".2f"),
                _fmt(tel.get("gpu_temp_c"), ".2f"),
                _fmt(tel.get("hailo_temp_c"), ".2f"),
                _fmt(tel.get("cpu_freq_mhz"), ".1f"),
                _fmt(tel.get("gpu_freq_mhz"), ".1f"),
                tel.get("throttled", 0),
                _fmt(tel.get("mem_used_mb"), ".1f"),
            ]
        )

        if preds_f is not None:
            rec = {
                "frame": frame_idx,
                "source_name": src_name,
                "boxes": [
                    [round(float(b[0]), 2), round(float(b[1]), 2), round(float(b[2]), 2), round(float(b[3]), 2), round(float(b[4]), 5), int(b[5])]
                    for b in dets
                ],
            }
            preds_f.write(json.dumps(rec) + "\n")

    try:
        if not args.pipelined:
            # ------------------------------------------------------------------
            # MODE SÉQUENTIEL
            # ------------------------------------------------------------------
            while True:
                if args.realtime and (src.is_file or src.is_dir):
                    expected = (time.perf_counter_ns() - t_start) // frame_period_ns
                    while i + dropped < expected:
                        src.grab()
                        dropped += 1
                    wait = t_start + (i + dropped) * frame_period_ns - time.perf_counter_ns()
                    if wait > 0:
                        time.sleep(wait / 1e9)

                t_cap0 = time.perf_counter_ns()
                ok, frame, video_ms = src.read()
                src_name = src.current_name
                if not ok or frame is None:
                    if args.loop and (src.is_file or src.is_dir):
                        src.rewind()
                        continue
                    break
                t_cap1 = time.perf_counter_ns()

                x, r, pad = preprocess(frame, args.imgsz, backend.layout)
                t_pre = time.perf_counter_ns()

                t_inf0 = t_pre
                raw = backend.infer(x)
                t_inf1 = time.perf_counter_ns()

                dets, score, cx, cy, bw, bh = _postprocess_frame(
                    raw, args.conf, args.iou, args.classes, r, pad, frame.shape
                )
                t_post = time.perf_counter_ns()

                log_frame(
                    i, src_name, video_ms, t_cap0, t_cap1, t_pre, t_inf0, t_inf1, t_post,
                    dets, score, cx, cy, bw, bh, dropped,
                )

                if args.show:
                    if len(dets):
                        _draw_detections(frame, dets)
                    cv2.imshow("ball", frame)
                    if cv2.waitKey(1) == 27:
                        break

                i += 1
                if args.duration and (time.perf_counter_ns() - t_start) / 1e9 >= args.duration:
                    break
        else:
            # ------------------------------------------------------------------
            # MODE PARALLÉLISÉ (3 étages : Capture+Pre -> Infer -> Post)
            # ------------------------------------------------------------------
            q_size = max(1, args.queue_size)
            q_infer: queue.Queue[Any] = queue.Queue(maxsize=q_size)
            q_post: queue.Queue[Any] = queue.Queue(maxsize=q_size)
            stop_ev = threading.Event()
            worker_err: List[BaseException] = []
            dropped_lock = threading.Lock()

            def stage_cap_pre() -> None:
                nonlocal dropped
                cap_idx = 0
                try:
                    while not stop_ev.is_set():
                        if args.duration and (time.perf_counter_ns() - t_start) / 1e9 >= args.duration:
                            break
                        if args.realtime and (src.is_file or src.is_dir):
                            with dropped_lock:
                                cur_drop = dropped
                            expected = (time.perf_counter_ns() - t_start) // frame_period_ns
                            while cap_idx + cur_drop < expected:
                                src.grab()
                                cur_drop += 1
                            with dropped_lock:
                                dropped = cur_drop
                            wait = t_start + (cap_idx + cur_drop) * frame_period_ns - time.perf_counter_ns()
                            if wait > 0:
                                time.sleep(wait / 1e9)

                        t_cap0 = time.perf_counter_ns()
                        ok, frame, video_ms = src.read()
                        src_name = src.current_name
                        if not ok or frame is None:
                            if args.loop and (src.is_file or src.is_dir):
                                src.rewind()
                                continue
                            break
                        t_cap1 = time.perf_counter_ns()

                        x, r, pad = preprocess(frame, args.imgsz, backend.layout)
                        t_pre = time.perf_counter_ns()
                        item = (
                            cap_idx,
                            src_name,
                            video_ms,
                            frame if args.show else None,
                            frame.shape,
                            x,
                            r,
                            pad,
                            t_cap0,
                            t_cap1,
                            t_pre,
                        )
                        cap_idx += 1

                        if args.realtime:
                            # Sémantique "dernière image" : remplace une image non consommée en file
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
                        else:
                            while not stop_ev.is_set():
                                try:
                                    q_infer.put(item, timeout=0.1)
                                    break
                                except queue.Full:
                                    continue
                except BaseException as exc:  # pragma: no cover
                    worker_err.append(exc)
                finally:
                    while True:
                        try:
                            q_infer.put(_SENTINEL, timeout=0.1)
                            break
                        except queue.Full:
                            if stop_ev.is_set():
                                break

            def stage_infer() -> None:
                try:
                    while not stop_ev.is_set():
                        try:
                            item = q_infer.get(timeout=0.1)
                        except queue.Empty:
                            continue
                        if item is _SENTINEL:
                            break
                        (
                            cap_idx,
                            src_name,
                            video_ms,
                            frame_vis,
                            orig_shape,
                            x,
                            r,
                            pad,
                            t_cap0,
                            t_cap1,
                            t_pre,
                        ) = item
                        t_inf0 = time.perf_counter_ns()
                        raw = backend.infer(x)
                        t_inf1 = time.perf_counter_ns()
                        out_item = (
                            cap_idx,
                            src_name,
                            video_ms,
                            frame_vis,
                            orig_shape,
                            raw,
                            r,
                            pad,
                            t_cap0,
                            t_cap1,
                            t_pre,
                            t_inf0,
                            t_inf1,
                        )
                        while not stop_ev.is_set():
                            try:
                                q_post.put(out_item, timeout=0.1)
                                break
                            except queue.Full:
                                continue
                except BaseException as exc:  # pragma: no cover
                    worker_err.append(exc)
                finally:
                    while True:
                        try:
                            q_post.put(_SENTINEL, timeout=0.1)
                            break
                        except queue.Full:
                            if stop_ev.is_set():
                                break

            th_cap = threading.Thread(target=stage_cap_pre, name="stage_cap_pre", daemon=True)
            th_inf = threading.Thread(target=stage_infer, name="stage_infer", daemon=True)
            th_cap.start()
            th_inf.start()

            while True:
                item = q_post.get()
                if item is _SENTINEL:
                    break
                (
                    cap_idx,
                    src_name,
                    video_ms,
                    frame_vis,
                    orig_shape,
                    raw,
                    r,
                    pad,
                    t_cap0,
                    t_cap1,
                    t_pre,
                    t_inf0,
                    t_inf1,
                ) = item
                dets, score, cx, cy, bw, bh = _postprocess_frame(
                    raw, args.conf, args.iou, args.classes, r, pad, orig_shape
                )
                t_post = time.perf_counter_ns()
                with dropped_lock:
                    dropped_snap = dropped

                log_frame(
                    i, src_name, video_ms, t_cap0, t_cap1, t_pre, t_inf0, t_inf1, t_post,
                    dets, score, cx, cy, bw, bh, dropped_snap,
                )

                if args.show and frame_vis is not None:
                    if len(dets):
                        _draw_detections(frame_vis, dets)
                    cv2.imshow("ball", frame_vis)
                    if cv2.waitKey(1) == 27:
                        stop_ev.set()
                        break

                i += 1
                if args.duration and (time.perf_counter_ns() - t_start) / 1e9 >= args.duration:
                    stop_ev.set()
                    break

            stop_ev.set()
            th_cap.join(timeout=3.0)
            th_inf.join(timeout=3.0)
            if worker_err:
                raise worker_err[0]

    except KeyboardInterrupt:
        pass
    finally:
        t_end = time.perf_counter_ns()
        elapsed = (t_end - t_start) / 1e9
        f.close()
        if preds_f is not None:
            preds_f.close()
        src.close()

        meta["clock"]["run_start_perf_ns"] = t_start
        meta["clock"]["run_end_perf_ns"] = t_end

        power_summary: Dict[str, Any] = {"available": False}
        if power_rec is not None and power_started:
            power_rec.stop()
            if compute_energy_metrics is not None:
                power_summary = compute_energy_metrics(
                    power_rec.samples,
                    n_inferences=i,
                    n_useful=useful_frames,
                    p_idle_w=args.p_idle,
                    t_start_ns=t_start,
                    t_end_ns=t_end,
                )
                power_summary["power_csv"] = power_csv

        meta["power"] = power_summary
        meta["summary"] = {
            "frames": i,
            "dropped": dropped,
            "dropped_pct": round(100.0 * dropped / max(1, i + dropped), 3),
            "useful_frames_within_deadline": useful_frames,
            "deadline_ms": args.deadline_ms,
            "deadline_missed": deadline_missed,
            "throttled_telemetry_hits": throttled_samples,
            "elapsed_s": round(elapsed, 4),
            "fps": round(i / elapsed, 3) if elapsed else 0.0,
            "max_rss_mb": max_rss_mb(),
        }
        with open(os.path.splitext(args.out)[0] + ".meta.json", "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, default=str)
        print(json.dumps(meta["summary"], indent=2))


if __name__ == "__main__":
    main()
