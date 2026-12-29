"""Décodage des sorties YOLO et remise en coordonnées de l'image d'origine."""


from __future__ import annotations

import cv2
import numpy as np


def decode(raw: object, conf_thr: float, iou_thr: float = 0.5) -> np.ndarray:
    """Renvoie un tableau (N, 6) : ``x1, y1, x2, y2, score, classe``."""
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
    x1y1 = b[:, :2] - b[:, 2:4] / 2.0
    boxes_xywh = np.concatenate([x1y1, b[:, 2:4]], 1)
    idx = cv2.dnn.NMSBoxes(boxes_xywh.tolist(), scores.tolist(), conf_thr, iou_thr)
    idx = np.array(idx, dtype=np.int64).reshape(-1)
    if len(idx) == 0:
        return np.zeros((0, 6), np.float32)
    x2y2 = x1y1 + b[:, 2:4]
    out = np.concatenate([x1y1, x2y2, scores[:, None], cls[:, None]], 1)
    return out[idx].astype(np.float32)


def unletterbox(
    dets: np.ndarray, r: float, pad: tuple[int, int], orig_shape: tuple[int, ...]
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
