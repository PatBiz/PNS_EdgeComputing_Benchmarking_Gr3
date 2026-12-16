#!/usr/bin/env python3
"""
postprocessing.py - Distance de la balle à la caméra à partir de sa boîte détectée.

Principe (modèle sténopé) : un objet de diamètre réel D, à la profondeur Z,
apparaît avec un diamètre d (en pixels) tel que

        d = f * D / Z     =>     Z = f * D / d

f est la focale en pixels. Elle s'obtient :
  - par calibration (recommandé) : on mesure d à des distances connues -> commande `calibrate`
  - depuis le champ de vision horizontal : f = (W / 2) / tan(HFOV / 2)
  - PAR DÉFAUT : caractéristiques de la Raspberry Pi Camera v2 (Sony IMX219),
    focale 3,04 mm, pixels de 1,12 µm, 3280 px de large -> f ≈ 2714 px à pleine
    résolution, remise à l'échelle selon la largeur de l'image (HFOV ≈ 62,2°).
    Valable pour un mode capteur qui garde tout le champ horizontal (binning ou
    réduction) ; un mode recadré (ex. 1920x1080 natif de l'IMX219) réduit le champ
    et fausse la distance : dans ce cas, calibrer.

On renvoie aussi la distance euclidienne (range, utile si la balle n'est pas
au centre de l'image) et les angles de visée (azimut, élévation).

Hypothèses et limites :
  - boîte en pixels de l'IMAGE ORIGINALE (après unletterbox), à la même
    résolution que celle de la calibration (sinon f est remise à l'échelle) ;
  - distorsion de l'objectif ignorée (erreur faible au centre, plus forte aux bords) ;
  - balle coupée par le bord de l'image : on utilise la dimension non coupée ;
  - flou de bougé ou balle partiellement cachée : la boîte n'est plus carrée,
    d'où le choix de méthode pour le diamètre apparent (--diam-method).

Utilisation comme module :
    from postprocessing import CameraModel, estimate_distance
    cam = CameraModel.from_json("camera.json")            # ou CameraModel.from_fov(1280, 720, 62.2)
    m = estimate_distance((x1, y1, x2, y2), cam, ball_diameter_m=0.067)
    print(m.depth_m, m.range_m, m.azimuth_deg)

En ligne de commande :
    # 1) Calibrer f : un run de detect_ball.py par distance connue, balle immobile
    python postprocessing.py calibrate --width 1280 --height 720 \
        --runs 0.5:cal_050.csv 1.0:cal_100.csv 2.0:cal_200.csv --out camera.json

    # 2) Ajouter la distance à un CSV de detect_ball.py déjà enregistré
    python postprocessing.py estimate --csv detections.csv --camera camera.json --out detections_dist.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from dataclasses import asdict, dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

TENNIS_BALL_DIAMETER_M = 0.067     # norme ITF : 6,54 à 6,86 cm

# Raspberry Pi Camera v2 (Sony IMX219), valeurs constructeur
PICAM_V2_FOCAL_MM = 3.04
PICAM_V2_PIXEL_UM = 1.12
PICAM_V2_SENSOR_W_PX = 3280
PICAM_V2_SENSOR_H_PX = 2464
PICAM_V2_F_PX_FULL = PICAM_V2_FOCAL_MM / (PICAM_V2_PIXEL_UM / 1000)   # ≈ 2714,3 px


# --------------------------------------------------------------------------
# Modèle de caméra
# --------------------------------------------------------------------------
@dataclass
class CameraModel:
    width: int                  # résolution de l'image sur laquelle f a été mesurée
    height: int
    fx: float                   # focale en pixels (horizontal)
    fy: float                   # focale en pixels (vertical)
    cx: float                   # centre optique (pixels)
    cy: float

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float,
                 vfov_deg: Optional[float] = None) -> "CameraModel":
        fx = (width / 2) / math.tan(math.radians(hfov_deg) / 2)
        fy = (height / 2) / math.tan(math.radians(vfov_deg) / 2) if vfov_deg else fx  # pixels carrés
        return cls(width, height, fx, fy, width / 2, height / 2)

    @classmethod
    def from_focal(cls, width: int, height: int, f_px: float) -> "CameraModel":
        return cls(width, height, f_px, f_px, width / 2, height / 2)

    @classmethod
    def pi_camera_v2(cls, width: int, height: int) -> "CameraModel":
        """Pi Camera v2, image de `width` px de large couvrant tout le champ horizontal
        du capteur (pixels carrés, centre optique au centre de l'image)."""
        return cls.from_focal(width, height, PICAM_V2_F_PX_FULL * width / PICAM_V2_SENSOR_W_PX)

    @classmethod
    def from_json(cls, path: str) -> "CameraModel":
        with open(path) as fh:
            d = json.load(fh)
        if "camera_matrix" in d:                         # sortie de cv2.calibrateCamera
            k = d["camera_matrix"]
            return cls(d["width"], d["height"], k[0][0], k[1][1], k[0][2], k[1][2])
        return cls(d["width"], d["height"], d["fx"], d["fy"], d["cx"], d["cy"])

    def to_json(self, path: str, **extra) -> None:
        with open(path, "w") as fh:
            json.dump({**asdict(self), **extra}, fh, indent=2)

    def scaled_to(self, width: int, height: int) -> "CameraModel":
        """Adapte la caméra à une autre résolution (même capteur, même cadrage)."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        return CameraModel(width, height, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


# --------------------------------------------------------------------------
# Estimation
# --------------------------------------------------------------------------
@dataclass
class BallMeasurement:
    depth_m: float              # distance le long de l'axe optique (Z)
    range_m: float              # distance euclidienne caméra -> balle
    azimuth_deg: float          # > 0 : balle à droite de l'axe
    elevation_deg: float        # > 0 : balle au-dessus de l'axe
    diameter_px: float          # diamètre apparent utilisé
    truncated: bool             # balle coupée par un bord de l'image


def apparent_diameter(box: Sequence[float], img_w: int, img_h: int,
                      method: str = "mean", border_px: float = 2.0) -> Tuple[float, bool]:
    """Diamètre apparent (pixels) d'une boîte (x1, y1, x2, y2).

    method : 'mean' (défaut, compromis), 'max' (robuste à une occultation partielle),
             'min' (robuste au flou de bougé, qui allonge la boîte).
    Si la balle touche un bord, la dimension coupée est ignorée.
    """
    x1, y1, x2, y2 = box[:4]
    w, h = x2 - x1, y2 - y1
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
    return (w + h) / 2, truncated


def estimate_distance(box: Sequence[float], cam: CameraModel,
                      ball_diameter_m: float = TENNIS_BALL_DIAMETER_M,
                      diam_method: str = "mean") -> Optional[BallMeasurement]:
    """Mesure à partir d'une boîte en pixels de l'image originale. None si la boîte est vide."""
    d_px, truncated = apparent_diameter(box, cam.width, cam.height, diam_method)
    if d_px <= 1:
        return None
    f = (cam.fx + cam.fy) / 2
    z = f * ball_diameter_m / d_px
    u = ((box[0] + box[2]) / 2 - cam.cx) / cam.fx          # tan(azimut)
    v = (cam.cy - (box[1] + box[3]) / 2) / cam.fy          # tan(élévation)
    return BallMeasurement(
        depth_m=z,
        range_m=z * math.sqrt(1 + u * u + v * v),
        azimuth_deg=math.degrees(math.atan(u)),
        elevation_deg=math.degrees(math.atan(v)),
        diameter_px=d_px,
        truncated=truncated,
    )


class DistanceSmoother:
    """Médiane glissante sur les N dernières mesures, remise à zéro après `max_gap`
    images sans balle (pour ne pas mélanger deux apparitions différentes)."""

    def __init__(self, window: int = 5, max_gap: int = 3):
        self.buf: deque = deque(maxlen=window)
        self.max_gap, self.gap = max_gap, 0

    def update(self, value: Optional[float]) -> Optional[float]:
        if value is None:
            self.gap += 1
            if self.gap > self.max_gap:
                self.buf.clear()
            return None
        self.gap = 0
        self.buf.append(value)
        s = sorted(self.buf)
        return s[len(s) // 2]


# --------------------------------------------------------------------------
# Calibration de la focale
# --------------------------------------------------------------------------
def calibrate_focal(samples: Iterable[Tuple[float, float]],
                    ball_diameter_m: float = TENNIS_BALL_DIAMETER_M) -> Tuple[float, List[dict]]:
    """samples : (distance réelle en m, diamètre apparent en px).
    Renvoie f (médiane des f individuelles, robuste aux détections aberrantes)
    et un rapport d'erreur par distance."""
    samples = list(samples)
    if not samples:
        raise ValueError("Aucune mesure pour calibrer")
    fs = sorted(z * d / ball_diameter_m for z, d in samples)
    f = fs[len(fs) // 2]
    report = []
    for z in sorted({z for z, _ in samples}):
        ds = sorted(d for zz, d in samples if zz == z)
        d_med = ds[len(ds) // 2]
        z_est = f * ball_diameter_m / d_med
        report.append({"distance_m": z, "n": len(ds), "diam_px_median": round(d_med, 2),
                       "distance_estimee_m": round(z_est, 3),
                       "erreur_pct": round(100 * (z_est - z) / z, 1)})
    return f, report


def _boxes_from_csv(path: str):
    """Lit un CSV de detect_ball.py : renvoie (ligne, boîte x1y1x2y2) ; boîte None si pas de détection."""
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                cx, cy, bw, bh = (float(row[k]) for k in ("cx", "cy", "bw", "bh"))
                yield row, (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)
            except (KeyError, ValueError):
                yield row, None


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _cmd_calibrate(a):
    samples = []
    for spec in a.runs:
        dist, path = spec.split(":", 1)
        for _, box in _boxes_from_csv(path):
            if box is None:
                continue
            d, truncated = apparent_diameter(box, a.width, a.height, a.diam_method)
            if not truncated and d > 1:
                samples.append((float(dist), d))
    f, report = calibrate_focal(samples, a.ball_diameter)
    cam = CameraModel.from_focal(a.width, a.height, f)
    cam.to_json(a.out, ball_diameter_m=a.ball_diameter, diam_method=a.diam_method,
                hfov_equivalent_deg=round(math.degrees(2 * math.atan(a.width / 2 / f)), 2),
                calibration=report)
    print(f"Focale estimée : f = {f:.1f} px "
          f"(champ horizontal équivalent {math.degrees(2 * math.atan(a.width / 2 / f)):.1f}°)")
    print(f"{'distance':>9} {'n':>5} {'diam px':>8} {'estimée':>8} {'erreur':>7}")
    for r in report:
        print(f"{r['distance_m']:>8.2f}m {r['n']:>5} {r['diam_px_median']:>8.1f} "
              f"{r['distance_estimee_m']:>7.3f}m {r['erreur_pct']:>6.1f}%")
    print(f"Caméra enregistrée : {a.out}")


def _cmd_estimate(a):
    if a.camera:
        cam = CameraModel.from_json(a.camera)
    elif a.hfov:
        cam = CameraModel.from_fov(a.width, a.height, a.hfov)
    else:
        cam = CameraModel.pi_camera_v2(a.width, a.height)
    if a.width and a.height:
        cam = cam.scaled_to(a.width, a.height)
    smoother = DistanceSmoother(a.smooth) if a.smooth > 1 else None
    rows = list(_boxes_from_csv(a.csv))
    if not rows:
        raise SystemExit("CSV vide")
    cols = list(rows[0][0].keys()) + ["depth_m", "range_m", "azimuth_deg", "elevation_deg",
                                       "ball_truncated", "range_smooth_m"]
    n_ok = 0
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for row, box in rows:
            m = estimate_distance(box, cam, a.ball_diameter, a.diam_method) if box else None
            sm = smoother.update(m.range_m if m else None) if smoother else (m.range_m if m else None)
            row.update({
                "depth_m": f"{m.depth_m:.3f}" if m else "",
                "range_m": f"{m.range_m:.3f}" if m else "",
                "azimuth_deg": f"{m.azimuth_deg:.2f}" if m else "",
                "elevation_deg": f"{m.elevation_deg:.2f}" if m else "",
                "ball_truncated": int(m.truncated) if m else "",
                "range_smooth_m": f"{sm:.3f}" if sm is not None else "",
            })
            n_ok += m is not None
            w.writerow(row)
    print(f"{n_ok}/{len(rows)} images avec distance -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--ball-diameter", type=float, default=TENNIS_BALL_DIAMETER_M, help="m")
    common.add_argument("--diam-method", choices=["mean", "max", "min"], default="mean")

    c = sub.add_parser("calibrate", parents=[common], help="estimer la focale à partir de distances connues")
    c.add_argument("--runs", nargs="+", required=True, help="distance_m:fichier.csv (un par distance)")
    c.add_argument("--width", type=int, required=True, help="largeur des images du run (px)")
    c.add_argument("--height", type=int, required=True)
    c.add_argument("--out", default="camera.json")
    c.set_defaults(func=_cmd_calibrate)

    e = sub.add_parser("estimate", parents=[common], help="ajouter la distance à un CSV de detect_ball.py")
    e.add_argument("--csv", required=True)
    e.add_argument("--camera", help="camera.json (calibration, recommandé)")
    e.add_argument("--hfov", type=float, help="champ horizontal en degrés (défaut : valeurs Pi Camera v2)")
    e.add_argument("--width", type=int, help="largeur des images du CSV (obligatoire sans --camera)")
    e.add_argument("--height", type=int)
    e.add_argument("--smooth", type=int, default=5, help="fenêtre de médiane glissante (1 = aucun lissage)")
    e.add_argument("--out", default="detections_dist.csv")
    e.set_defaults(func=_cmd_estimate)

    a = ap.parse_args()
    if a.cmd == "estimate" and not a.camera and not (a.width and a.height):
        ap.error("estimate : --camera ou bien --width/--height requis (caméra par défaut : Pi Camera v2)")
    a.func(a)


if __name__ == "__main__":
    main()
