"""Prétraitement de l'image, configurable par profil de modèle."""


from __future__ import annotations

import cv2
import numpy as np

from .config import PreprocessConfig

PAD_VALUE = 114
INTERP = cv2.INTER_LINEAR


def highpass_filter(gray_lb: np.ndarray, ksize: int = 3) -> np.ndarray:
    """Filtre passe-haut Laplacien normalisé en uint8 [0, 255]."""
    lap = cv2.Laplacian(gray_lb, ddepth=cv2.CV_32F, ksize=ksize)
    lap_abs = np.abs(lap)
    max_val = float(lap_abs.max())
    if max_val > 1e-6:
        return np.clip((lap_abs / max_val) * 255.0, 0.0, 255.0).astype(np.uint8)
    return np.zeros_like(gray_lb, dtype=np.uint8)


def letterbox(img: np.ndarray, size: int, pad_value: int = PAD_VALUE):
    """Redimensionne en gardant le ratio et ajoute un padding centré."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=INTERP)
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    top, bottom = int(round(py - 0.1)), int(round(py + 0.1))
    left, right = int(round(px - 0.1)), int(round(px + 0.1))
    if img.ndim == 3:
        value = (pad_value,) * img.shape[2]
    else:
        value = pad_value
    out = cv2.copyMakeBorder(
        img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=value
    )
    return out, r, (left, top)


def preprocess(
    img_bgr: np.ndarray, cfg: PreprocessConfig, size: int
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Retourne ``(tenseur, facteur_échelle, padding)``."""
    img = img_bgr
    if img.ndim == 3 and cfg.color_order == "rgb":
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if cfg.grayscale:
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    lb, r, pad = letterbox(img, size, pad_value=cfg.pad_value)

    if cfg.filter == "laplacian":
        if lb.ndim == 3:
            lb = cv2.cvtColor(lb, cv2.COLOR_BGR2GRAY)
        lb = highpass_filter(lb, ksize=cfg.kernel_size)
    elif cfg.filter != "none":
        raise ValueError(f"Filtre inconnu : {cfg.filter}")

    if lb.ndim == 2:
        if cfg.replicate_3ch:
            out = np.repeat(lb[:, :, None], 3, axis=2)
        else:
            out = lb[:, :, None]
    else:
        out = lb

    if cfg.layout == "nhwc_uint8":
        x = np.ascontiguousarray(out[None], dtype=np.uint8)
    else:
        if cfg.normalize == "div255":
            arr = out.astype(np.float32) / 255.0
        else:
            arr = out.astype(np.float32)
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None], dtype=np.float32)
        if cfg.layout == "nchw_float16":
            x = x.astype(np.float16)
    return x, r, pad
