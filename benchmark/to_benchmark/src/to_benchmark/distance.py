"""Calcul de la distance horizontale de la balle depuis l'origine du robot.

Constantes par défaut issues de ``roscket_burger.urdf.xacro`` :

- caméra couleur : 640 x 480, FOV horizontal 66° ;
- caméra dans ``base_footprint`` : (0.0925, -0.0015, 0.1425) m, pitch 28° vers le bas ;
- balle de tennis : diamètre 6,7 cm.

On suppose que les images du jeu de validation respectent ce profil caméra.
La distance horizontale depuis l'origine de ``base_footprint`` est la métrique
officielle ; les autres grandeurs restent disponibles pour le débogage,
notamment ``azimuth_deg`` et ``elevation_deg``.
"""

from __future__ import annotations

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .config import CameraConfig, DistanceConfig

DIAMETER_METHODS = ("mean", "max", "min")
TENNIS_BALL_DIAMETER_M = 0.067


@dataclass(frozen=True)
class BallDistanceEstimate:
    camera_depth_m: float
    camera_distance_m: float
    horizontal_distance_m: float
    distance_3d_m: float
    x_m: float
    y_m: float
    z_m: float
    apparent_diameter_px: float
    # Champs de débogage uniquement (la métrique officielle reste
    # horizontal_distance_m).
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    truncated: bool = False
    diameter_method: str = "mean"


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    def scaled_to(self, width: int, height: int) -> "CameraIntrinsics":
        if width <= 0 or height <= 0:
            raise ValueError("Résolution image invalide")
        if (width, height) == (self.width, self.height):
            return self
        sx = width / self.width
        sy = height / self.height
        return CameraIntrinsics(
            width,
            height,
            self.fx * sx,
            self.fy * sy,
            self.cx * sx,
            self.cy * sy,
        )


def _load_calibration_data(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if "camera_matrix" in data:
        k = data["camera_matrix"]
        data = dict(data)
        data.setdefault("fx", k[0][0])
        data.setdefault("fy", k[1][1])
        data.setdefault("cx", k[0][2])
        data.setdefault("cy", k[1][2])
    return data


def _default_fx(width: int, hfov_deg: float) -> float:
    if width <= 0 or hfov_deg <= 0:
        raise ValueError("Paramètres caméra invalides")
    return (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def camera_intrinsics(
    camera: CameraConfig,
    *,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
) -> CameraIntrinsics:
    """Résout les intrinsèques effectives (config/calibration + résolution cible)."""
    if camera.width_px <= 0 or camera.height_px <= 0:
        raise ValueError("Paramètres caméra invalides")
    out_w = int(image_width_px if image_width_px is not None else camera.width_px)
    out_h = int(image_height_px if image_height_px is not None else camera.height_px)
    if out_w <= 0 or out_h <= 0:
        raise ValueError("Résolution image invalide")

    default_fx = _default_fx(camera.width_px, camera.hfov_deg)
    base_fx = camera.fx if camera.fx is not None else default_fx
    base_fy = camera.fy if camera.fy is not None else base_fx
    base_cx = camera.cx if camera.cx is not None else camera.width_px / 2.0
    base_cy = camera.cy if camera.cy is not None else camera.height_px / 2.0

    if camera.calibration_path:
        data = _load_calibration_data(camera.calibration_path)
        cal_w = int(data.get("width") or data.get("image_width") or camera.width_px)
        cal_h = int(data.get("height") or data.get("image_height") or camera.height_px)
        if cal_w <= 0 or cal_h <= 0:
            raise ValueError("Résolution de calibration invalide")
        cal_fx_default = default_fx * cal_w / camera.width_px
        cal_fy_default = base_fy * cal_h / camera.height_px
        cal = CameraIntrinsics(
            cal_w,
            cal_h,
            float(data.get("fx", cal_fx_default)),
            float(data.get("fy", cal_fy_default)),
            float(data.get("cx", cal_w / 2.0)),
            float(data.get("cy", cal_h / 2.0)),
        ).scaled_to(out_w, out_h)
        result = CameraIntrinsics(
            out_w,
            out_h,
            camera.fx if camera.fx is not None else cal.fx,
            camera.fy if camera.fy is not None else cal.fy,
            camera.cx if camera.cx is not None else cal.cx,
            camera.cy if camera.cy is not None else cal.cy,
        )
    else:
        result = CameraIntrinsics(
            camera.width_px,
            camera.height_px,
            base_fx,
            base_fy,
            base_cx,
            base_cy,
        ).scaled_to(out_w, out_h)

    # Les champs explicites de la config sont exprimés dans la résolution
    # configurée (camera.width_px x camera.height_px).
    explicit = CameraIntrinsics(
        camera.width_px,
        camera.height_px,
        base_fx,
        base_fy,
        base_cx,
        base_cy,
    ).scaled_to(out_w, out_h)
    return CameraIntrinsics(
        out_w,
        out_h,
        explicit.fx if camera.fx is not None else result.fx,
        explicit.fy if camera.fy is not None else result.fy,
        explicit.cx if camera.cx is not None else result.cx,
        explicit.cy if camera.cy is not None else result.cy,
    )


def focal_length_px(camera: CameraConfig) -> float:
    if camera.width_px <= 0 or camera.hfov_deg <= 0:
        raise ValueError("Paramètres caméra invalides")
    return camera_intrinsics(camera).fx


def apparent_diameter(
    box: Sequence[float],
    img_w: int,
    img_h: int,
    method: str = "mean",
    border_px: float = 2.0,
) -> tuple[float, bool]:
    """Diamètre apparent (pixels) d'une boîte (x1, y1, x2, y2).

    Si la boîte touche un bord de l'image, la dimension coupée est ignorée.
    """
    if len(box) < 4:
        raise ValueError("Boîte englobante invalide")
    if img_w <= 0 or img_h <= 0:
        raise ValueError("Dimensions d'image invalides")
    if method not in DIAMETER_METHODS:
        raise ValueError(f"Méthode de diamètre invalide : {method!r}")
    if border_px < 0:
        raise ValueError("border_px doit être >= 0")
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        raise ValueError("Les dimensions de la boîte englobante doivent être > 0")
    cut_x = x1 <= border_px or x2 >= img_w - border_px
    cut_y = y1 <= border_px or y2 >= img_h - border_px
    if cut_x and not cut_y:
        return h, True
    if cut_y and not cut_x:
        return w, True
    truncated = cut_x and cut_y
    if method == "max":
        return max(w, h), truncated
    if method == "min":
        return min(w, h), truncated
    return (w + h) / 2.0, truncated


def _estimate_from_geometry(
    u: float,
    v: float,
    d_px: float,
    cam: CameraConfig,
    intr: CameraIntrinsics,
    ball_diameter_m: float,
    diameter_method: str,
    truncated: bool,
) -> BallDistanceEstimate:
    if d_px <= 0:
        raise ValueError("Diamètre apparent nul")
    if ball_diameter_m <= 0:
        raise ValueError("ball_diameter_m doit être > 0")

    f_px = (intr.fx + intr.fy) / 2.0
    z_cam = f_px * ball_diameter_m / d_px

    a = -(u - intr.cx) / intr.fx
    b = -(v - intr.cy) / intr.fy

    pitch = math.radians(cam.pitch_deg)
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)

    x_m = cam.forward_m + z_cam * (cos_p + b * sin_p)
    y_m = cam.y_m + z_cam * a
    z_m = cam.height_m + z_cam * (-sin_p + b * cos_p)

    camera_distance_m = z_cam * math.sqrt(1.0 + a * a + b * b)
    horizontal_distance_m = math.hypot(x_m, y_m)
    distance_3d_m = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)
    azimuth_deg = math.degrees(math.atan(-a))
    elevation_deg = math.degrees(math.atan(b))

    return BallDistanceEstimate(
        camera_depth_m=z_cam,
        camera_distance_m=camera_distance_m,
        horizontal_distance_m=horizontal_distance_m,
        distance_3d_m=distance_3d_m,
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        apparent_diameter_px=d_px,
        azimuth_deg=azimuth_deg,
        elevation_deg=elevation_deg,
        truncated=truncated,
        diameter_method=diameter_method,
    )


def _diameter_from_sides(
    bbox_width_px: float,
    bbox_height_px: float,
    method: str = "mean",
) -> float:
    if bbox_width_px <= 0 or bbox_height_px <= 0:
        raise ValueError("Les dimensions de la boîte englobante doivent être > 0")
    if method not in DIAMETER_METHODS:
        raise ValueError(f"Méthode de diamètre invalide : {method!r}")
    if method == "max":
        return max(bbox_width_px, bbox_height_px)
    if method == "min":
        return min(bbox_width_px, bbox_height_px)
    return (bbox_width_px + bbox_height_px) / 2.0


def estimate_ball_distance(
    u: float,
    v: float,
    bbox_width_px: float,
    bbox_height_px: float,
    *,
    camera: CameraConfig | None = None,
    ball_diameter_m: float = TENNIS_BALL_DIAMETER_M,
    diameter_method: str = "mean",
    truncated: bool = False,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
) -> BallDistanceEstimate:
    """Estime la position 3D de la balle depuis sa boîte englobante (pixels)."""
    cam = camera or CameraConfig()
    d_px = _diameter_from_sides(bbox_width_px, bbox_height_px, diameter_method)
    intr = camera_intrinsics(
        cam, image_width_px=image_width_px, image_height_px=image_height_px
    )
    return _estimate_from_geometry(
        u,
        v,
        d_px,
        cam,
        intr,
        ball_diameter_m,
        diameter_method,
        truncated,
    )


def estimate_ball_distance_from_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    camera: CameraConfig | None = None,
    ball_diameter_m: float = TENNIS_BALL_DIAMETER_M,
    diameter_method: str = "mean",
    border_px: float = 2.0,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
) -> BallDistanceEstimate:
    """Variante recevant la boîte complète pour gérer les bords d'image."""
    cam = camera or CameraConfig()
    intr = camera_intrinsics(
        cam, image_width_px=image_width_px, image_height_px=image_height_px
    )
    d_px, truncated = apparent_diameter(
        (x1, y1, x2, y2),
        intr.width,
        intr.height,
        method=diameter_method,
        border_px=border_px,
    )
    return _estimate_from_geometry(
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
        d_px,
        cam,
        intr,
        ball_diameter_m,
        diameter_method,
        truncated,
    )


def estimate_horizontal_distance(
    u: float,
    v: float,
    bbox_width_px: float,
    bbox_height_px: float,
    cfg: DistanceConfig | None = None,
    *,
    diameter_method: str | None = None,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
) -> float:
    """Distance horizontale officielle (m) depuis l'origine du robot."""
    dc = cfg or DistanceConfig()
    return estimate_ball_distance(
        u,
        v,
        bbox_width_px,
        bbox_height_px,
        camera=dc.camera,
        ball_diameter_m=dc.ball_diameter_m,
        diameter_method=diameter_method or dc.diameter_method,
        image_width_px=image_width_px,
        image_height_px=image_height_px,
    ).horizontal_distance_m


def estimate_horizontal_distance_from_box(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    cfg: DistanceConfig | None = None,
    *,
    border_px: float | None = None,
    image_width_px: int | None = None,
    image_height_px: int | None = None,
) -> float:
    """Distance horizontale officielle depuis une boîte (x1, y1, x2, y2)."""
    dc = cfg or DistanceConfig()
    return estimate_ball_distance_from_box(
        x1,
        y1,
        x2,
        y2,
        camera=dc.camera,
        ball_diameter_m=dc.ball_diameter_m,
        diameter_method=dc.diameter_method,
        border_px=dc.border_px if border_px is None else border_px,
        image_width_px=image_width_px,
        image_height_px=image_height_px,
    ).horizontal_distance_m


def calibrate_focal(
    samples: Iterable[tuple[float, float]],
    ball_diameter_m: float = TENNIS_BALL_DIAMETER_M,
) -> tuple[float, list[dict]]:
    """Estime la focale (px) depuis des couples (distance_m, diamètre_px)."""
    if ball_diameter_m <= 0:
        raise ValueError("ball_diameter_m doit être > 0")
    samples = list(samples)
    if not samples:
        raise ValueError("Aucune mesure pour calibrer")
    for z, d in samples:
        if z <= 0 or d <= 0:
            raise ValueError("Les distances et diamètres doivent être > 0")
    fs = sorted(z * d / ball_diameter_m for z, d in samples)
    f_px = fs[len(fs) // 2]
    report = []
    for z in sorted({z for z, _ in samples}):
        ds = sorted(d for zz, d in samples if zz == z)
        d_med = ds[len(ds) // 2]
        z_est = f_px * ball_diameter_m / d_med
        report.append(
            {
                "distance_m": z,
                "n": len(ds),
                "diam_px_median": round(d_med, 2),
                "distance_estimee_m": round(z_est, 3),
                "erreur_pct": round(100.0 * (z_est - z) / z, 1),
            }
        )
    return f_px, report


class DistanceSmoother:
    """Médiane glissante, remise à zéro après ``max_gap`` images sans balle."""

    def __init__(self, window: int = 5, max_gap: int = 3):
        if window < 1:
            raise ValueError("window doit être >= 1")
        if max_gap < 0:
            raise ValueError("max_gap doit être >= 0")
        self.buf: deque[float] = deque(maxlen=window)
        self.max_gap = max_gap
        self.gap = 0

    def update(self, value: float | None) -> float | None:
        if value is None:
            self.gap += 1
            if self.gap > self.max_gap:
                self.buf.clear()
            return None
        self.gap = 0
        self.buf.append(value)
        values = sorted(self.buf)
        return values[len(values) // 2]
