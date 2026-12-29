"""Pipeline complet et instrumenté : pré-processing → détection → post-processing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .alerting import AlertSender
from .backends import Backend, make_backend
from .config import ProgramConfig
from .decode import decode, unletterbox
from .distance import DistanceSmoother, estimate_horizontal_distance_from_box
from .preprocess import preprocess


@dataclass
class PreparedFrame:
    """Résultat de l'étape pré-processing, prêt pour l'inférence."""

    tensor: np.ndarray
    scale: float
    pad: tuple[int, int]
    original_shape: tuple[int, ...]
    t1_ns: int
    t2_ns: int


@dataclass
class FrameResult:
    t1_ns: int
    t2_ns: int
    t3_ns: int
    t4_ns: int
    t_inf_end_ns: int
    t_dist_end_ns: int
    n_det: int
    confirmed: int
    score: float | None
    cx: float | None
    cy: float | None
    bw: float | None
    bh: float | None
    horizontal_distance_m: float | None
    dets: np.ndarray
    raw_horizontal_distance_m: float | None = None

    @property
    def pre_ms(self) -> float:
        return (self.t2_ns - self.t1_ns) / 1e6

    @property
    def inf_ms(self) -> float:
        return (self.t_inf_end_ns - self.t2_ns) / 1e6

    @property
    def decode_ms(self) -> float:
        return (self.t3_ns - self.t_inf_end_ns) / 1e6

    @property
    def detection_ms(self) -> float:
        return (self.t3_ns - self.t2_ns) / 1e6

    @property
    def distance_ms(self) -> float:
        """Sous-mesure du post-processing : estimation de la distance."""
        return (self.t_dist_end_ns - self.t3_ns) / 1e6

    @property
    def post_ms(self) -> float:
        """Post-processing complet (t3 → t4), distance incluse."""
        return (self.t4_ns - self.t3_ns) / 1e6

    @property
    def pipeline_ms(self) -> float:
        return (self.t4_ns - self.t1_ns) / 1e6


class Pipeline:
    """Programme benchmarké : ne contient aucune politique de campagne."""

    def __init__(
        self,
        cfg: ProgramConfig,
        *,
        repo_root: Path | None = None,
        backend: Backend | None = None,
    ) -> None:
        self.cfg = cfg
        self.repo_root = Path(repo_root or Path.cwd())
        self.backend = backend or make_backend(cfg.model, self.repo_root)
        self.alerter = AlertSender(cfg.alert)
        self._streak = 0
        self._smoother = (
            DistanceSmoother(
                cfg.distance.smooth_window, cfg.distance.smooth_max_gap
            )
            if cfg.distance.smooth_window > 1
            else None
        )
        if getattr(self.backend, "layout", None) == "nchw_float16":
            self.cfg.preprocess.layout = "nchw_float16"

    # ------------------------------------------------------------------
    # Étapes séparées (utilisées par le mode séquentiel et le mode pipeliné)
    # ------------------------------------------------------------------
    def prepare(self, frame_bgr: np.ndarray, t1_ns: int) -> PreparedFrame:
        x, scale, pad = preprocess(frame_bgr, self.cfg.preprocess, self.cfg.model.imgsz)
        t2_ns = time.perf_counter_ns()
        return PreparedFrame(
            tensor=x,
            scale=scale,
            pad=pad,
            original_shape=frame_bgr.shape,
            t1_ns=t1_ns,
            t2_ns=t2_ns,
        )

    def infer(self, prepared: PreparedFrame) -> tuple[np.ndarray, int]:
        raw = self.backend.infer(prepared.tensor)
        t_inf_end_ns = time.perf_counter_ns()
        return raw, t_inf_end_ns

    def finalize(
        self,
        prepared: PreparedFrame,
        raw: np.ndarray,
        t_inf_end_ns: int,
    ) -> FrameResult:
        cfg = self.cfg
        dets = decode(raw, cfg.postprocess.conf, cfg.postprocess.iou)
        classes = cfg.postprocess.classes
        if classes is not None and len(dets):
            dets = dets[np.isin(dets[:, 5].astype(int), classes)]
        dets = unletterbox(dets, prepared.scale, prepared.pad, prepared.original_shape)
        t3_ns = time.perf_counter_ns()

        has_ball = len(dets) > 0
        score = cx = cy = bw = bh = None
        raw_distance_m = None
        distance_m = None
        if has_ball:
            b = dets[dets[:, 4].argmax()]
            score = float(b[4])
            cx = float((b[0] + b[2]) / 2.0)
            cy = float((b[1] + b[3]) / 2.0)
            bw = float(b[2] - b[0])
            bh = float(b[3] - b[1])
            if bw > 0 and bh > 0:
                img_h, img_w = prepared.original_shape[:2]
                raw_distance_m = estimate_horizontal_distance_from_box(
                    float(b[0]),
                    float(b[1]),
                    float(b[2]),
                    float(b[3]),
                    cfg.distance,
                    image_width_px=int(img_w),
                    image_height_px=int(img_h),
                )
                distance_m = (
                    self._smoother.update(raw_distance_m)
                    if self._smoother is not None
                    else raw_distance_m
                )
            elif self._smoother is not None:
                self._smoother.update(None)
            self._streak += 1
        else:
            if self._smoother is not None:
                self._smoother.update(None)
            self._streak = 0
        t_dist_end_ns = time.perf_counter_ns()

        confirmed = 1 if self._streak >= cfg.postprocess.confirm_n else 0
        if confirmed:
            self.alerter.send(
                {
                    "t3_ns": t3_ns,
                    "score": score or 0.0,
                    "cx": cx or 0.0,
                    "cy": cy or 0.0,
                    "horizontal_distance_m": distance_m,
                }
            )
        t4_ns = time.perf_counter_ns()

        return FrameResult(
            t1_ns=prepared.t1_ns,
            t2_ns=prepared.t2_ns,
            t3_ns=t3_ns,
            t4_ns=t4_ns,
            t_inf_end_ns=t_inf_end_ns,
            t_dist_end_ns=t_dist_end_ns,
            n_det=len(dets),
            confirmed=confirmed,
            score=score,
            cx=cx,
            cy=cy,
            bw=bw,
            bh=bh,
            horizontal_distance_m=distance_m,
            dets=dets,
            raw_horizontal_distance_m=raw_distance_m,
        )

    def process_frame(self, frame_bgr: np.ndarray, t1_ns: int) -> FrameResult:
        """Traite une frame complète en mode séquentiel."""
        prepared = self.prepare(frame_bgr, t1_ns)
        raw, t_inf_end_ns = self.infer(prepared)
        return self.finalize(prepared, raw, t_inf_end_ns)

    def metadata(self) -> dict[str, Any]:
        import cv2

        return {
            "program": self.cfg.to_dict(),
            "preprocessing": {
                "opencv_version": cv2.__version__,
                "layout": self.cfg.preprocess.layout,
                "config": self.cfg.preprocess.__dict__,
            },
            "backends": {
                "active_providers": getattr(self.backend, "active_providers", None),
            },
        }

    def close(self) -> None:
        self.alerter.close()
        self.backend.close()
