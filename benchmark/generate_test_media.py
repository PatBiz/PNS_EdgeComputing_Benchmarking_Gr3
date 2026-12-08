#!/usr/bin/env python3
"""
generate_test_media.py - Génère des jeux de test reproductibles pour le benchmark :
  - Vidéos de rejeu identiques : 0 balle, 1 balle (0,5 m/s sur 4 s), 100 balles
  - Jeu d'images de test annoté par distance (0.5m, 1.0m, 1.5m, 2.0m)
  - Jeu de calibration INT8 strictement disjoint (seed séparée)

Note : Pour l'évaluation finale, remplacer ou compléter par les vraies vidéos et photos
du robot dans l'arène en conservant la même structure de dossiers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _draw_arena_bg(w: int, h: int, brightness: float, rng: np.random.Generator) -> np.ndarray:
    base = np.full((h, w, 3), int(95 * brightness), dtype=np.uint8)
    # Sol texturé + lignes d'arène pour éviter une image uniforme irréaliste
    cv2.rectangle(base, (0, int(h * 0.25)), (w, h), (int(70 * brightness), int(95 * brightness), int(75 * brightness)), -1)
    for x in range(0, w, 160):
        cv2.line(base, (x, int(h * 0.25)), (x, h), (int(120 * brightness), int(125 * brightness), int(120 * brightness)), 1)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    return np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _draw_ball(img: np.ndarray, cx: int, cy: int, radius: int) -> Tuple[int, int, int, int]:
    # Balle orange texturée avec reflet et ombre portée
    cv2.ellipse(img, (cx, cy + radius), (radius, max(2, radius // 3)), 0, 0, 360, (35, 45, 35), -1)
    cv2.circle(img, (cx, cy), radius, (20, 115, 240), -1)
    cv2.circle(img, (cx, cy), radius, (10, 60, 160), max(1, radius // 8))
    hl = max(2, radius // 3)
    cv2.circle(img, (cx - hl // 2, cy - hl // 2), max(1, radius // 4), (110, 190, 255), -1)
    x1, y1 = max(0, cx - radius), max(0, cy - radius)
    x2, y2 = min(img.shape[1], cx + radius), min(img.shape[0], cy + radius)
    return x1, y1, x2, y2


def _radius_for_distance(dist_m: float, img_h: int) -> int:
    # Modèle sténopé approximatif : balle diamètre ~6.5 cm, focale ~750 px à 720p
    scale = img_h / 720.0
    r = int(round((28.0 / max(0.3, dist_m)) * scale))
    return max(5, r)


def make_video(
    out_path: str,
    n_balls: int,
    duration_s: float = 10.0,
    fps: float = 30.0,
    w: int = 1280,
    h: int = 720,
    seed: int = 42,
) -> Dict[str, Any]:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    rng = np.random.default_rng(seed)
    n_frames = int(round(duration_s * fps))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"Impossible de créer la vidéo {out_path}")

    bg = _draw_arena_bg(w, h, 1.0, rng)
    balls = []
    for b_idx in range(n_balls):
        dist_m = 0.5 + 1.5 * ((b_idx % 10) / 9.0) if n_balls > 1 else 1.0
        bx = float(rng.integers(80, w - 80))
        by = float(rng.integers(int(h * 0.35), h - 60))
        vx = float(rng.uniform(-4.0, 4.0)) if n_balls > 1 else (w * 0.65) / max(1, n_frames)
        vy = float(rng.uniform(-2.0, 2.0)) if n_balls > 1 else 0.0
        if n_balls == 1:
            bx = w * 0.15
            by = h * 0.62
        balls.append([bx, by, vx, vy, dist_m])

    gt_frames: List[Dict[str, Any]] = []
    for f_idx in range(n_frames):
        frame = bg.copy()
        boxes: List[List[float]] = []
        frame_dist = None
        for b in balls:
            if n_balls == 1:
                # Simule distance 0.5m -> 2.0m sur 4s (puis boucle)
                t_mod = (f_idx / fps) % 4.0
                b[4] = 0.5 + (t_mod / 4.0) * 1.5
                frame_dist = round(b[4], 3)
            rad = _radius_for_distance(b[4], h)
            b[0] += b[2]
            b[1] += b[3]
            if b[0] < rad + 10 or b[0] > w - rad - 10:
                b[2] *= -1
                b[0] = float(np.clip(b[0], rad + 10, w - rad - 10))
            if b[1] < int(h * 0.3) + rad or b[1] > h - rad - 10:
                b[3] *= -1
                b[1] = float(np.clip(b[1], int(h * 0.3) + rad, h - rad - 10))
            x1, y1, x2, y2 = _draw_ball(frame, int(b[0]), int(b[1]), rad)
            boxes.append([float(x1), float(y1), float(x2), float(y2)])
        vw.write(frame)
        gt_frames.append({"frame": f_idx, "source_name": f"frame_{f_idx}", "distance_m": frame_dist, "boxes": boxes})

    vw.release()
    gt_path = os.path.splitext(out_path)[0] + ".gt.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump({"n_balls": n_balls, "fps": fps, "frames": gt_frames}, f)
    return {"video": out_path, "gt": gt_path, "frames": n_frames}


def make_image_set(
    out_dir: str,
    distances: Tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    per_distance: int = 20,
    w: int = 1280,
    h: int = 720,
    seed: int = 100,
) -> Dict[str, Any]:
    img_dir = os.path.join(out_dir, "images")
    lbl_dir = os.path.join(out_dir, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    gt_frames: List[Dict[str, Any]] = []
    for d in distances:
        for k in range(per_distance):
            brightness = float(rng.uniform(0.65, 1.35))
            frame = _draw_arena_bg(w, h, brightness, rng)
            rad = _radius_for_distance(d, h)
            cx = int(rng.integers(rad + 40, w - rad - 40))
            cy = int(rng.integers(int(h * 0.35) + rad, h - rad - 20))
            x1, y1, x2, y2 = _draw_ball(frame, cx, cy, rad)

            fname = f"d{d:.2f}m_{k:03d}.jpg"
            cv2.imwrite(os.path.join(img_dir, fname), frame)

            # Label YOLO normalisé (classe 0)
            ncx = ((x1 + x2) / 2.0) / w
            ncy = ((y1 + y2) / 2.0) / h
            nbw = (x2 - x1) / w
            nbh = (y2 - y1) / h
            with open(os.path.join(lbl_dir, f"d{d:.2f}m_{k:03d}.txt"), "w", encoding="utf-8") as lf:
                lf.write(f"0 {ncx:.6f} {ncy:.6f} {nbw:.6f} {nbh:.6f}\n")

            gt_frames.append({"source_name": fname, "distance_m": d, "boxes": [[float(x1), float(y1), float(x2), float(y2)]]})

    gt_path = os.path.join(out_dir, "ground_truth.json")
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump({"frames": gt_frames}, f, indent=2)
    return {"images_dir": img_dir, "labels_dir": lbl_dir, "gt_json": gt_path, "count": len(gt_frames)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-root", default="datasets")
    p.add_argument("--duration", type=float, default=10.0, help="durée des vidéos générées (s)")
    p.add_argument("--per-dist", type=int, default=20, help="images par tranche de distance")
    args = p.parse_args()

    vdir = os.path.join(args.out_root, "videos")
    summary = {
        "video_0ball": make_video(os.path.join(vdir, "scene_0ball.mp4"), 0, duration_s=args.duration, seed=11),
        "video_1ball": make_video(os.path.join(vdir, "scene_1ball_0.5ms.mp4"), 1, duration_s=args.duration, seed=22),
        "video_100balls": make_video(os.path.join(vdir, "scene_100balls.mp4"), 100, duration_s=args.duration, seed=33),
        "test_dist": make_image_set(os.path.join(args.out_root, "test_dist"), per_distance=args.per_dist, seed=101),
        "calib_disjoint": make_image_set(os.path.join(args.out_root, "calib"), per_distance=max(10, args.per_dist // 2), seed=999),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
