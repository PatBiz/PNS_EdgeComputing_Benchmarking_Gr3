#!/usr/bin/env python3
"""
detect_ball.py - Prétraitement + détection de balle (YOLO26n, 1 classe) avec
horodatage de chaque étage, pour le benchmark Pi 4/5, Pi 5 + Hailo, Jetson Orin.

Le prétraitement est fait ICI (et pas par la librairie) pour qu'il soit
strictement identique sur toutes les plateformes :
    1. letterbox : redimensionnement en conservant le ratio (cv2.INTER_LINEAR),
       padding centré gris (114,114,114) jusqu'à imgsz x imgsz
    2. BGR -> RGB
    3. backends float : /255 -> float32 [0,1], NCHW (1,3,H,W)
       backend Hailo  : uint8 NHWC (1,H,W,3), normalisation intégrée au HEF
Ces paramètres sont écrits dans <out>.meta.json.

Backends :
    ultralytics : .pt, .onnx, dossier *_ncnn_model, .engine (TensorRT) via
                  AutoBackend (on lui passe NOTRE tenseur déjà prétraité)
    onnx        : onnxruntime direct (sans torch)
    hailo       : HailoRT (hailo_platform), fichier .hef

Sources :
    --source video.mp4      flux enregistré rejoué (mode benchmark)
    --source 0              webcam USB (OpenCV)
    --source picam          caméra CSI via Picamera2 (étape capteur)

Exemples :
    python detect_ball.py --backend ultralytics --model best_ncnn_model \
        --source run_ball.mp4 --imgsz 320 --out pi5_ncnn_320_run1.csv
    python detect_ball.py --backend hailo --model best.hef \
        --source run_ball.mp4 --imgsz 640 --realtime --out hailo_640_run1.csv
    python detect_ball.py --backend ultralytics --model best.engine \
        --source run_ball.mp4 --imgsz 320 --half --out orin_fp16_320_run1.csv
"""

import argparse
import csv
import json
import os
import platform
import sys
import time

import cv2
import numpy as np

from postprocessing import (TENNIS_BALL_DIAMETER_M, CameraModel, DistanceSmoother,
                            estimate_distance)

PAD_VALUE = 114
INTERP = cv2.INTER_LINEAR


# --------------------------------------------------------------------------
# Prétraitement
# --------------------------------------------------------------------------
def letterbox(img_bgr, size):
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
    out = cv2.copyMakeBorder(img_bgr, top, bottom, left, right,
                             cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
    return out, r, (left, top)


def preprocess(img_bgr, size, layout):
    """layout = 'nchw_float' (CPU/GPU) ou 'nhwc_uint8' (Hailo)."""
    lb, r, pad = letterbox(img_bgr, size)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    if layout == "nhwc_uint8":
        x = np.ascontiguousarray(rgb[None])                       # (1,H,W,3) uint8
    else:
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None],
                                 dtype=np.float32) / 255.0         # (1,3,H,W) float32
    return x, r, pad


# --------------------------------------------------------------------------
# Post-traitement
# --------------------------------------------------------------------------
def decode(raw, conf_thr, iou_thr=0.5):
    """Renvoie un tableau (N,6) : x1,y1,x2,y2,score,classe en pixels de l'entrée réseau.
    Gère les deux formats de sortie YOLO26 :
      - end-to-end sans NMS : (1,K,6) ou (K,6)  [x1,y1,x2,y2,score,cls]
      - one-to-many brut    : (1,4+nc,A)        [cx,cy,w,h,scores...] -> NMS OpenCV
    """
    a = np.asarray(raw, dtype=np.float32)
    a = a[0] if a.ndim == 3 else a
    if a.ndim != 2:
        raise ValueError(f"Format de sortie inattendu : {np.shape(raw)}")

    if a.shape[-1] == 6:                                   # end-to-end
        return a[a[:, 4] >= conf_thr]

    if a.shape[0] < a.shape[1]:                            # (4+nc, A) -> (A, 4+nc)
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
    idx = np.array(idx).reshape(-1)
    x2y2 = x1y1 + b[:, 2:4]
    out = np.concatenate([x1y1, x2y2, scores[:, None], cls[:, None]], 1)
    return out[idx].astype(np.float32)


def unletterbox(dets, r, pad, orig_shape):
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

    def __init__(self, model, half=False, device=None):
        import torch
        from ultralytics.nn.autobackend import AutoBackend
        self.torch = torch
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.m = AutoBackend(model, device=self.device, fp16=half, verbose=False)
        self.half = bool(getattr(self.m, "fp16", False))

    def infer(self, x):
        t = self.torch.from_numpy(x).to(self.device)
        t = t.half() if self.half else t
        with self.torch.inference_mode():
            y = self.m(t)
        y = y[0] if isinstance(y, (list, tuple)) else y
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()       # sinon le timer mesure un appel asynchrone
        return y.float().cpu().numpy()


class OnnxBackend:
    layout = "nchw_float"

    def __init__(self, model, threads=4):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.s = ort.InferenceSession(model, so, providers=ort.get_available_providers())
        self.inp = self.s.get_inputs()[0].name

    def infer(self, x):
        return self.s.run(None, {self.inp: x})[0]


class HailoBackend:
    """HailoRT >= 4.18 (API create_infer_model). La forme de sortie dépend de la
    compilation du HEF (NMS intégré ou non) : vérifier avec `hailortcli parse-hef`."""
    layout = "nhwc_uint8"

    def __init__(self, model):
        from hailo_platform import VDevice, FormatType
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

    def infer(self, x):
        self.b.input().set_buffer(np.ascontiguousarray(x[0]))   # (H,W,3)
        self.cm.run([self.b], 1000)
        if len(self.outs) == 1:
            return next(iter(self.outs.values()))[None]
        raise NotImplementedError(
            f"HEF à sorties multiples {[ (k, v.shape) for k, v in self.outs.items() ]} : "
            "adapter le décodage à ce HEF.")


def make_backend(args):
    if args.backend == "ultralytics":
        return UltralyticsBackend(args.model, half=args.half, device=args.device)
    if args.backend == "onnx":
        return OnnxBackend(args.model, threads=args.threads)
    if args.backend == "hailo":
        return HailoBackend(args.model)
    raise ValueError(args.backend)


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
class Source:
    def __init__(self, spec, width=None, height=None):
        self.picam = None
        self.is_file = False
        if spec == "picam":
            from picamera2 import Picamera2
            self.picam = Picamera2()
            size = (width or 1280, height or 720)
            # "RGB888" de Picamera2 = ordre BGR en mémoire, directement compatible OpenCV
            cfg = self.picam.create_video_configuration(main={"size": size, "format": "RGB888"})
            self.picam.configure(cfg)
            self.picam.start()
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

    def read(self):
        """Renvoie (ok, image BGR, timestamp vidéo en ms ou -1)."""
        if self.picam is not None:
            return True, self.picam.capture_array(), -1.0
        ok, frame = self.cap.read()
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) if self.is_file else -1.0
        return ok, frame, pos

    def grab(self):
        """Saute une image sans la décoder (mode --realtime)."""
        if self.picam is None:
            self.cap.grab()

    def close(self):
        if self.picam is not None:
            self.picam.stop()
        else:
            self.cap.release()


# --------------------------------------------------------------------------
# Télémétrie système (sysfs, coût de l'ordre de la µs)
# --------------------------------------------------------------------------
def read_int(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def sys_telemetry():
    t = read_int("/sys/class/thermal/thermal_zone0/temp")
    f = read_int("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return (t / 1000 if t is not None else ""), (f / 1000 if f is not None else "")


def max_rss_mb():
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024   # Linux : Ko
    except ImportError:
        return ""


# --------------------------------------------------------------------------
# Boucle principale
# --------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=["ultralytics", "onnx", "hailo"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--source", required=True, help="vidéo, index caméra, ou 'picam'")
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--classes", type=int, nargs="*", default=None,
                   help="classes à garder (ex. 32 = sports ball pour un modèle COCO)")
    p.add_argument("--half", action="store_true", help="FP16 (TensorRT / CUDA)")
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=4, help="threads onnxruntime")
    p.add_argument("--warmup", type=int, default=50, help="inférences de préchauffage (non loguées)")
    p.add_argument("--duration", type=float, default=0, help="durée max en s (0 = toute la vidéo)")
    p.add_argument("--loop", action="store_true", help="reboucler la vidéo jusqu'à --duration")
    p.add_argument("--realtime", action="store_true",
                   help="rejouer à la cadence de la vidéo et sauter les images en retard (images perdues)")
    p.add_argument("--width", type=int), p.add_argument("--height", type=int)
    p.add_argument("--telemetry-period", type=float, default=0.5, help="s entre deux lectures temp/fréq")
    p.add_argument("--out", default="detections.csv")
    g = p.add_argument_group("distance de la balle (postprocessing.py)")
    g.add_argument("--camera", help="camera.json issu de `postprocessing.py calibrate` (recommandé)")
    g.add_argument("--hfov", type=float, help="champ de vision horizontal en degrés")
    g.add_argument("--no-distance", action="store_true",
                   help="désactive la distance (par défaut : valeurs d'une Pi Camera v2)")
    g.add_argument("--ball-diameter", type=float, default=TENNIS_BALL_DIAMETER_M, help="m")
    g.add_argument("--diam-method", choices=["mean", "max", "min"], default="mean")
    g.add_argument("--smooth", type=int, default=5, help="médiane glissante de la distance (1 = aucune)")
    p.add_argument("--show", action="store_true", help="affichage (fausse les mesures)")
    args = p.parse_args()

    backend = make_backend(args)
    src = Source(args.source, args.width, args.height)
    cam = None          # caméra pour la distance, mise à l'échelle sur la 1re image
    smoother = DistanceSmoother(args.smooth) if args.smooth > 1 else None

    # Préchauffage sur une image réelle
    ok, frame, _ = src.read()
    if not ok:
        sys.exit("Source vide")
    fh, fw = frame.shape[:2]
    if args.camera:
        cam = CameraModel.from_json(args.camera).scaled_to(fw, fh)
    elif args.hfov:
        cam = CameraModel.from_fov(fw, fh, args.hfov)
    elif not args.no_distance:
        cam = CameraModel.pi_camera_v2(fw, fh)
    x, _, _ = preprocess(frame, args.imgsz, backend.layout)
    for _ in range(args.warmup):
        backend.infer(x)
    if src.is_file:
        src.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # Référence d'horloge : perf_counter (monotone) <-> temps Unix, pour aligner la trace de puissance
    t0_perf = time.perf_counter_ns()
    t0_unix = time.time_ns()
    meta = {
        "args": vars(args),
        "preprocessing": {
            "resize": "letterbox, ratio conservé", "interpolation": "INTER_LINEAR",
            "pad_value": PAD_VALUE, "pad": "centré", "color_order": "RGB",
            "normalization": "x/255 -> [0,1] float32" if backend.layout == "nchw_float"
                             else "uint8 brut (normalisation dans le HEF)",
            "layout": backend.layout,
        },
        "clock": {"t0_perf_counter_ns": t0_perf, "t0_unix_ns": t0_unix,
                  "note": "t_unix = t0_unix + (t_perf - t0_perf)"},
        "platform": {"machine": platform.machine(), "python": platform.python_version(),
                     "node": platform.node()},
        "source_fps": src.fps,
        "distance": None if cam is None else {
            "camera": vars(cam),
            "source": args.camera or (f"hfov={args.hfov}" if args.hfov else "pi_camera_v2 (défaut)"),
            "ball_diameter_m": args.ball_diameter, "diam_method": args.diam_method,
            "smooth_window": args.smooth},
    }

    fields = ["frame", "video_ms", "t_cap_start_ns", "t_cap_end_ns", "t_pre_end_ns",
              "t_inf_end_ns", "t_post_end_ns", "cap_ms", "pre_ms", "inf_ms", "post_ms",
              "pipeline_ms", "n_det", "score", "cx", "cy", "bw", "bh", "depth_m", "range_m",
              "azimuth_deg", "range_smooth_m", "ball_truncated", "dropped_total",
              "cpu_temp_c", "cpu_freq_mhz"]
    f = open(args.out, "w", newline="")
    w = csv.writer(f)
    w.writerow(fields)

    frame_period_ns = int(1e9 / src.fps)
    i, dropped = 0, 0
    temp, freq = sys_telemetry()
    t_tel = time.perf_counter()
    t_start = time.perf_counter_ns()
    ms = lambda a, b: (b - a) / 1e6

    try:
        while True:
            # --- Mode temps réel : sauter les images dont l'instant d'arrivée est dépassé
            if args.realtime and src.is_file:
                expected = (time.perf_counter_ns() - t_start) // frame_period_ns
                while i + dropped < expected:
                    src.grab()
                    dropped += 1
                # attendre l'instant d'arrivée de l'image suivante si on est en avance
                wait = t_start + (i + dropped) * frame_period_ns - time.perf_counter_ns()
                if wait > 0:
                    time.sleep(wait / 1e9)

            t_cap0 = time.perf_counter_ns()
            ok, frame, video_ms = src.read()
            if not ok:
                if args.loop and src.is_file:
                    src.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            t_cap1 = time.perf_counter_ns()

            x, r, pad = preprocess(frame, args.imgsz, backend.layout)
            t_pre = time.perf_counter_ns()

            raw = backend.infer(x)
            t_inf = time.perf_counter_ns()

            dets = decode(raw, args.conf)
            if args.classes is not None and len(dets):
                dets = dets[np.isin(dets[:, 5].astype(int), args.classes)]
            dets = unletterbox(dets, r, pad, frame.shape)
            if len(dets):
                b = dets[dets[:, 4].argmax()]                  # décision : balle la plus probable
                score = float(b[4])
                cx, cy = float((b[0] + b[2]) / 2), float((b[1] + b[3]) / 2)
                bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
            else:
                score = cx = cy = bw = bh = ""
            meas = estimate_distance(b[:4], cam, args.ball_diameter, args.diam_method) \
                if (cam is not None and len(dets)) else None
            rng_s = smoother.update(meas.range_m if meas else None) if smoother \
                else (meas.range_m if meas else None)
            t_post = time.perf_counter_ns()

            if time.perf_counter() - t_tel >= args.telemetry_period:
                temp, freq = sys_telemetry()
                t_tel = time.perf_counter()

            w.writerow([i, f"{video_ms:.1f}", t_cap0, t_cap1, t_pre, t_inf, t_post,
                        f"{ms(t_cap0, t_cap1):.3f}", f"{ms(t_cap1, t_pre):.3f}",
                        f"{ms(t_pre, t_inf):.3f}", f"{ms(t_inf, t_post):.3f}",
                        f"{ms(t_cap1, t_post):.3f}", len(dets),
                        score if score == "" else f"{score:.4f}",
                        cx if cx == "" else f"{cx:.1f}", cy if cy == "" else f"{cy:.1f}",
                        bw if bw == "" else f"{bw:.1f}", bh if bh == "" else f"{bh:.1f}",
                        f"{meas.depth_m:.3f}" if meas else "", f"{meas.range_m:.3f}" if meas else "",
                        f"{meas.azimuth_deg:.2f}" if meas else "",
                        f"{rng_s:.3f}" if rng_s is not None else "",
                        int(meas.truncated) if meas else "",
                        dropped, temp, freq])

            if args.show:
                if len(dets):
                    cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
                    if meas:
                        cv2.putText(frame, f"{rng_s or meas.range_m:.2f} m  {meas.azimuth_deg:+.0f} deg",
                                    (int(b[0]), max(20, int(b[1]) - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("ball", frame)
                if cv2.waitKey(1) == 27:
                    break

            i += 1
            if args.duration and (time.perf_counter_ns() - t_start) / 1e9 >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        elapsed = (time.perf_counter_ns() - t_start) / 1e9
        f.close()
        src.close()
        meta["summary"] = {"frames": i, "dropped": dropped, "elapsed_s": elapsed,
                           "fps": i / elapsed if elapsed else 0, "max_rss_mb": max_rss_mb()}
        with open(os.path.splitext(args.out)[0] + ".meta.json", "w") as mf:
            json.dump(meta, mf, indent=2, default=str)
        print(json.dumps(meta["summary"], indent=2))


if __name__ == "__main__":
    main()
