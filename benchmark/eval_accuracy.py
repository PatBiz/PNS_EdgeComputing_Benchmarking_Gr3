#!/usr/bin/env python3
"""
eval_accuracy.py - Évaluation de la précision sur cible (Recall, Precision, F1, mAP@50,
mAP@50-95, Recall par distance et écart vs FP32).

Entrées :
  --preds preds.jsonl      Sortie générée par `detect_ball.py --save-preds`
  --gt    gt_dir_or_json   Soit un dossier de labels YOLO (.txt normalisés + images),
                           soit un fichier JSONL/JSON généré par `generate_test_media.py`
  --baseline fp32.eval.json (optionnel) pour calculer delta_mAP50 et delta_Recall vs FP32
  --meta  run.meta.json     (optionnel) pour calculer l'énergie par vrai positif (mJ/TP)
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """boxes_a: (N,4) xyxy, boxes_b: (M,4) xyxy -> (N,M) IoU."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def load_ground_truth(gt_path: str) -> Dict[str, Dict[str, Any]]:
    """Retourne un dict keyed par `source_name` -> {'boxes': [[x1,y1,x2,y2], ...], 'distance_m': float|None}."""
    gt: Dict[str, Dict[str, Any]] = {}
    if os.path.isfile(gt_path):
        with open(gt_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "frames" in data:
            for item in data["frames"]:
                key = str(item.get("source_name") or item.get("frame"))
                gt[key] = {
                    "boxes": item.get("boxes", []),
                    "distance_m": item.get("distance_m"),
                }
            return gt
        if isinstance(data, list):
            for item in data:
                key = str(item.get("source_name") or item.get("frame"))
                gt[key] = {
                    "boxes": item.get("boxes", []),
                    "distance_m": item.get("distance_m"),
                }
            return gt

    if os.path.isdir(gt_path):
        # Dossier contenant images + .txt YOLO (ou sous-dossiers images/ et labels/)
        img_files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            img_files.extend(glob.glob(os.path.join(gt_path, ext)))
            img_files.extend(glob.glob(os.path.join(gt_path, "images", ext)))
        for ipath in sorted(img_files):
            bname = os.path.basename(ipath)
            stem = os.path.splitext(bname)[0]
            lbl_candidates = [
                os.path.join(gt_path, stem + ".txt"),
                os.path.join(gt_path, "labels", stem + ".txt"),
            ]
            lbl_path = next((c for c in lbl_candidates if os.path.exists(c)), None)
            im = cv2.imread(ipath)
            if im is None:
                continue
            h, w = im.shape[:2]
            boxes: List[List[float]] = []
            if lbl_path:
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            _, cx, cy, bw, bh = map(float, parts[:5])
                            x1 = (cx - bw / 2.0) * w
                            y1 = (cy - bh / 2.0) * h
                            x2 = (cx + bw / 2.0) * w
                            y2 = (cy + bh / 2.0) * h
                            boxes.append([x1, y1, x2, y2])
            dist_m: Optional[float] = None
            # Heuristique nom de fichier ex: d1.5m_001.jpg
            for tok in stem.split("_"):
                if tok.startswith("d") and tok.endswith("m"):
                    try:
                        dist_m = float(tok[1:-1])
                    except ValueError:
                        pass
            gt[bname] = {"boxes": boxes, "distance_m": dist_m}
        return gt

    raise FileNotFoundError(f"Ground truth introuvable : {gt_path}")


def load_predictions(preds_path: str) -> Dict[str, List[List[float]]]:
    preds: Dict[str, List[List[float]]] = {}
    with open(preds_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = str(rec.get("source_name") or rec.get("frame"))
            preds[key] = rec.get("boxes", [])
    return preds


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def eval_at_iou(
    gt: Dict[str, Dict[str, Any]],
    preds: Dict[str, List[List[float]]],
    iou_thr: float,
    single_class: bool = True,
) -> Dict[str, Any]:
    all_dets: List[Tuple[float, str, np.ndarray]] = []
    total_gt = 0
    matched_gt: Dict[str, np.ndarray] = {}

    for key, ginfo in gt.items():
        gboxes = np.asarray(ginfo["boxes"], dtype=np.float32).reshape(-1, 4)
        total_gt += len(gboxes)
        matched_gt[key] = np.zeros(len(gboxes), dtype=bool)
        for p in preds.get(key, []):
            all_dets.append((float(p[4]), key, np.asarray(p[:4], dtype=np.float32)))

    all_dets.sort(key=lambda x: -x[0])
    tp = np.zeros(len(all_dets), dtype=np.float32)
    fp = np.zeros(len(all_dets), dtype=np.float32)

    for idx, (_, key, pbox) in enumerate(all_dets):
        gboxes = np.asarray(gt[key]["boxes"], dtype=np.float32).reshape(-1, 4)
        if len(gboxes) == 0:
            fp[idx] = 1.0
            continue
        ious = box_iou_matrix(pbox[None, :], gboxes)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thr and not matched_gt[key][best_j]:
            tp[idx] = 1.0
            matched_gt[key][best_j] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(1, total_gt)
    precisions = tp_cum / np.maximum(1.0, tp_cum + fp_cum)

    ap = compute_ap(recalls, precisions) if total_gt > 0 else 0.0
    tp_total = int(tp_cum[-1]) if len(tp_cum) else 0
    fp_total = int(fp_cum[-1]) if len(fp_cum) else 0
    fn_total = max(0, total_gt - tp_total)

    recall = tp_total / max(1, total_gt)
    precision = tp_total / max(1, tp_total + fp_total)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    # Recall par distance
    dist_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"tp": 0, "gt": 0})
    for key, ginfo in gt.items():
        dm = ginfo.get("distance_m")
        if dm is None:
            continue
        dkey = f"{dm:.2f}m"
        m_arr = matched_gt[key]
        dist_stats[dkey]["gt"] += len(m_arr)
        dist_stats[dkey]["tp"] += int(np.sum(m_arr))

    recall_by_dist = {
        k: round(v["tp"] / max(1, v["gt"]), 4) for k, v in sorted(dist_stats.items())
    }

    return {
        "iou_thr": iou_thr,
        "total_gt": total_gt,
        "tp": tp_total,
        "fp": fp_total,
        "fn": fn_total,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "ap": round(ap, 4),
        "recall_by_distance": recall_by_dist,
    }


def evaluate(
    preds_path: str,
    gt_path: str,
    baseline_path: Optional[str] = None,
    meta_path: Optional[str] = None,
) -> Dict[str, Any]:
    gt = load_ground_truth(gt_path)
    preds = load_predictions(preds_path)

    res_50 = eval_at_iou(gt, preds, 0.50)
    aps = [eval_at_iou(gt, preds, thr)["ap"] for thr in np.linspace(0.50, 0.95, 10)]

    report: Dict[str, Any] = {
        "frames_gt": len(gt),
        "frames_pred": len(preds),
        "tp": res_50["tp"],
        "fp": res_50["fp"],
        "fn": res_50["fn"],
        "precision": res_50["precision"],
        "recall": res_50["recall"],
        "f1": res_50["f1"],
        "map50": res_50["ap"],
        "map50_95": round(float(np.mean(aps)), 4),
        "recall_by_distance": res_50["recall_by_distance"],
    }

    if baseline_path and os.path.exists(baseline_path):
        with open(baseline_path, "r", encoding="utf-8") as bf:
            base = json.load(bf)
        report["delta_map50_vs_fp32"] = round(report["map50"] - float(base.get("map50", 0.0)), 4)
        report["delta_recall_vs_fp32"] = round(report["recall"] - float(base.get("recall", 0.0)), 4)

    if meta_path and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        dyn_j = meta.get("power", {}).get("dynamic_energy_j")
        if dyn_j is not None and report["tp"] > 0:
            report["energy_per_tp_mj"] = round(float(dyn_j) * 1000.0 / report["tp"], 3)

    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preds", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--baseline", default=None)
    p.add_argument("--meta", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rep = evaluate(args.preds, args.gt, baseline_path=args.baseline, meta_path=args.meta)
    txt = json.dumps(rep, indent=2)
    print(txt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
