"""Calcul de la distance horizontale de la balle depuis l'origine du robot.

Constantes par défaut issues de ``roscket_burger.urdf.xacro`` :

- caméra couleur : 640 x 480, FOV horizontal 66° ;
- caméra dans ``base_footprint`` : (0.0925, -0.0015, 0.1425) m, pitch 28° vers le bas ;
- balle de tennis : diamètre 6,7 cm.

On suppose que les images du jeu de validation respectent ce profil caméra.
La distance horizontale depuis l'origine de ``base_footprint`` est la métrique
officielle ; les autres grandeurs restent disponibles pour le débogage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .config import CameraConfig, DistanceConfig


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


def focal_length_px(camera: CameraConfig) -> float:
    if camera.width_px <= 0 or camera.hfov_deg <= 0:
        raise ValueError("Paramètres caméra invalides")
    return (camera.width_px / 2.0) / math.tan(math.radians(camera.hfov_deg) / 2.0)


def estimate_ball_distance(
    u: float,
    v: float,
    bbox_width_px: float,
    bbox_height_px: float,
    *,
    camera: CameraConfig | None = None,
    ball_diameter_m: float = 0.067,
) -> BallDistanceEstimate:
    """Estime la position 3D de la balle depuis sa boîte englobante (pixels)."""
    cam = camera or CameraConfig()
    if bbox_width_px <= 0 or bbox_height_px <= 0:
        raise ValueError("Les dimensions de la boîte englobante doivent être > 0")
    if ball_diameter_m <= 0:
        raise ValueError("ball_diameter_m doit être > 0")

    f_px = focal_length_px(cam)
    d_px = math.sqrt(bbox_width_px * bbox_height_px)
    if d_px <= 0:
        raise ValueError("Diamètre apparent nul")

    # Profondeur le long de l'axe optique (modèle sténopé).
    z_cam = f_px * ball_diameter_m / d_px

    cx = cam.width_px / 2.0
    cy = cam.height_px / 2.0
    a = -(u - cx) / f_px
    b = -(v - cy) / f_px

    pitch = math.radians(cam.pitch_deg)
    cos_p = math.cos(pitch)
    sin_p = math.sin(pitch)

    x_m = cam.forward_m + z_cam * (cos_p + b * sin_p)
    y_m = cam.y_m + z_cam * a
    z_m = cam.height_m + z_cam * (-sin_p + b * cos_p)

    camera_distance_m = z_cam * math.sqrt(1.0 + a * a + b * b)
    horizontal_distance_m = math.hypot(x_m, y_m)
    distance_3d_m = math.sqrt(x_m * x_m + y_m * y_m + z_m * z_m)

    return BallDistanceEstimate(
        camera_depth_m=z_cam,
        camera_distance_m=camera_distance_m,
        horizontal_distance_m=horizontal_distance_m,
        distance_3d_m=distance_3d_m,
        x_m=x_m,
        y_m=y_m,
        z_m=z_m,
        apparent_diameter_px=d_px,
    )


def estimate_horizontal_distance(
    u: float,
    v: float,
    bbox_width_px: float,
    bbox_height_px: float,
    cfg: DistanceConfig | None = None,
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
    ).horizontal_distance_m
