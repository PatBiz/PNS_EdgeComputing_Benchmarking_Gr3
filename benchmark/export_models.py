#!/usr/bin/env python3
"""
export_models.py - Export et compilation multi-plateformes depuis un poids PyTorch (.pt).

Formats générés selon la cible :
  - RPi 4 / RPi 5 (CPU) : ONNX Runtime = runtime principal (FP32 / INT8 QDQ via calibration disjointe) ;
                          NCNN seulement en comparaison optionnelle (--formats ncnn)
  - Jetson Orin (GPU)   : TensorRT .engine (FP32, FP16, INT8 avec jeu de calibration disjoint), ONNX
  - RPi 5 + Hailo       : Export ONNX propre + instructions/gabarit compilation HEF (sur hôte x86_64)

Exemple :
  python export_models.py --weights models/ball_yolo26n.pt --imgsz 320 640 --formats onnx onnx_int8
  python export_models.py --weights models/ball_yolo26n.pt --imgsz 320 --formats ncnn   # comparaison optionnelle
  python export_models.py --weights models/ball_yolo26n.pt --imgsz 320 640 --formats engine_fp16 engine_int8 --calib-yaml data_calib.yaml
"""

from __future__ import annotations

import argparse
import glob
import os
import shutil
from typing import List, Optional

import cv2
import numpy as np


def quantize_onnx_static(
    onnx_fp32: str,
    onnx_int8: str,
    calib_dir: str,
    imgsz: int,
    max_images: int = 100,
) -> None:
    """Quantification statique ONNX Runtime (QDQ INT8) sur jeu de calibration disjoint."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    import onnx
    import sys

    _bench_dir = os.path.dirname(os.path.abspath(__file__))
    if _bench_dir not in sys.path:
        sys.path.insert(0, _bench_dir)
    from detect_ball_bench import preprocess

    m = onnx.load(onnx_fp32)
    input_name = m.graph.input[0].name
    img_paths = sorted(
        p
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp")
        for p in glob.glob(os.path.join(calib_dir, ext))
    )[:max_images]
    if not img_paths:
        raise RuntimeError(f"Aucune image de calibration dans {calib_dir}")

    class _CalibReader(CalibrationDataReader):
        def __init__(self) -> None:
            self._idx = 0

        def get_next(self) -> Optional[dict]:
            if self._idx >= len(img_paths):
                return None
            img = cv2.imread(img_paths[self._idx])
            self._idx += 1
            if img is None:
                return self.get_next()
            x, _, _ = preprocess(img, imgsz, "nchw_float")
            return {input_name: x}

    quantize_static(
        model_input=onnx_fp32,
        model_output=onnx_int8,
        calibration_data_reader=_CalibReader(),
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
    )


def export_one(
    weights: str,
    imgsz: int,
    formats: List[str],
    out_dir: str,
    calib_dir: Optional[str],
    calib_yaml: Optional[str],
) -> None:
    from ultralytics import YOLO

    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(weights))[0]
    model = YOLO(weights)

    if "onnx" in formats or "onnx_int8" in formats:
        exported = model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True)
        dst = os.path.join(out_dir, f"{stem}_{imgsz}_fp32.onnx")
        shutil.copy2(str(exported), dst)
        print(f"[OK] ONNX FP32 -> {dst}")

        if "onnx_int8" in formats:
            if not calib_dir:
                raise SystemExit("--calib-dir requis pour onnx_int8 (calibration disjointe obligatoire)")
            dst_q = os.path.join(out_dir, f"{stem}_{imgsz}_int8.onnx")
            quantize_onnx_static(dst, dst_q, calib_dir, imgsz)
            print(f"[OK] ONNX INT8 -> {dst_q}")

    if "ncnn" in formats:
        exported = model.export(format="ncnn", imgsz=imgsz)
        dst = os.path.join(out_dir, f"{stem}_{imgsz}_ncnn_model")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        shutil.copytree(str(exported), dst)
        print(f"[OK] NCNN -> {dst}")

    if "engine_fp32" in formats:
        exported = model.export(format="engine", imgsz=imgsz, half=False, int8=False)
        dst = os.path.join(out_dir, f"{stem}_{imgsz}_fp32.engine")
        shutil.copy2(str(exported), dst)
        print(f"[OK] TensorRT FP32 -> {dst}")

    if "engine_fp16" in formats:
        exported = model.export(format="engine", imgsz=imgsz, half=True, int8=False)
        dst = os.path.join(out_dir, f"{stem}_{imgsz}_fp16.engine")
        shutil.copy2(str(exported), dst)
        print(f"[OK] TensorRT FP16 -> {dst}")

    if "engine_int8" in formats:
        if not calib_yaml:
            raise SystemExit("--calib-yaml requis pour engine_int8 (jeu de calibration disjoint)")
        exported = model.export(format="engine", imgsz=imgsz, int8=True, data=calib_yaml)
        dst = os.path.join(out_dir, f"{stem}_{imgsz}_int8.engine")
        shutil.copy2(str(exported), dst)
        print(f"[OK] TensorRT INT8 -> {dst}")

    if "hailo_info" in formats:
        onnx_path = os.path.join(out_dir, f"{stem}_{imgsz}_fp32.onnx")
        print(
            "\n[INFO HAILO] La compilation .hef se fait sur hôte x86_64 via Hailo Dataflow Compiler :\n"
            f"  hailomz compile --ckpt {onnx_path} --calib-path {calib_dir or 'datasets/calib/images'} "
            "--yaml <model_yaml> --hw-arch hailo8l --classes 1\n"
            "Puis copiez le fichier .hef généré sur la Raspberry Pi 5 + Hailo."
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, help="Chemin vers .pt (ex: yolo26n.pt)")
    p.add_argument("--imgsz", type=int, nargs="+", default=[320, 640])
    p.add_argument(
        "--formats",
        nargs="+",
        default=["onnx"],
        choices=["onnx", "onnx_int8", "ncnn", "engine_fp32", "engine_fp16", "engine_int8", "hailo_info"],
    )
    p.add_argument("--out-dir", default="models")
    p.add_argument("--calib-dir", default="datasets/calib/images", help="Dossier calibration INT8 (disjoint du test)")
    p.add_argument("--calib-yaml", default=None, help="Fichier YAML Ultralytics pointant vers calib (pour TRT INT8)")
    args = p.parse_args()

    for sz in args.imgsz:
        export_one(args.weights, sz, args.formats, args.out_dir, args.calib_dir, args.calib_yaml)


if __name__ == "__main__":
    main()
