#!/usr/bin/env python3
"""
op_coverage.py - Audit de couverture des opérateurs et détection des CPU fallbacks.

Analyse un modèle pour :
  - ONNX Runtime (.onnx) : providers actifs, profilage ORT d'une inférence réelle pour
    compter les nœuds exécutés sur accélérateur vs CPUExecutionProvider (fallbacks).
  - Hailo (.hef)         : inspection via HailoRT / hailortcli parse-hef (couches NPU vs NMS CPU).
  - Ultralytics          : inspection AutoBackend (.pt, .engine TensorRT, NCNN).

Usage :
  python op_coverage.py --backend onnx --model yolo26n.onnx --imgsz 320
  python op_coverage.py --backend hailo --model best.hef
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np


def inspect_onnx_coverage(model_path: str, imgsz: int = 320, threads: int = 4) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "backend": "onnx",
        "model": model_path,
        "graph_ops": {},
        "total_graph_nodes": None,
        "providers_available": [],
        "providers_active": [],
        "executed_nodes": 0,
        "accelerator_nodes": 0,
        "cpu_fallback_nodes": 0,
        "coverage_pct": None,
        "cpu_fallback_ops": {},
        "provider_breakdown": {},
    }

    try:
        import onnx

        m = onnx.load(model_path)
        op_counts = Counter(n.op_type for n in m.graph.node)
        report["graph_ops"] = dict(op_counts.most_common())
        report["total_graph_nodes"] = len(m.graph.node)
    except Exception as e:
        report["onnx_graph_note"] = f"onnx package non disponible ou erreur: {e}"

    try:
        import onnxruntime as ort
    except ImportError as e:
        report["error"] = f"onnxruntime indisponible: {e}"
        return report

    avail = ort.get_available_providers()
    report["providers_available"] = avail

    # Préférer TensorRT / CUDA si disponibles, puis CPU en fallback
    preferred = [
        p
        for p in ("TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider")
        if p in avail
    ]
    if not preferred:
        preferred = avail

    with tempfile.TemporaryDirectory() as tmpdir:
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.enable_profiling = True
        so.profile_file_prefix = os.path.join(tmpdir, "ort_prof")

        sess = ort.InferenceSession(model_path, so, providers=preferred)
        report["providers_active"] = sess.get_providers()
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) and d > 0 else imgsz for d in inp.shape]
        if len(shape) == 4:
            shape[0] = 1
        dtype = np.float16 if "float16" in str(inp.type) else np.float32
        dummy = np.zeros(shape, dtype=dtype)
        sess.run(None, {inp.name: dummy})
        prof_path = sess.end_profiling()

        with open(prof_path, "r", encoding="utf-8") as pf:
            events = json.load(pf)

    prov_counter: Counter[str] = Counter()
    cpu_ops: Counter[str] = Counter()
    node_events = [e for e in events if e.get("cat") == "Node"]

    for ev in node_events:
        args = ev.get("args", {})
        prov = args.get("provider", "UnknownProvider")
        op_name = args.get("op_name", ev.get("name", "unknown"))
        prov_counter[prov] += 1
        if "CPU" in prov:
            cpu_ops[op_name] += 1

    total_exec = sum(prov_counter.values())
    cpu_count = sum(v for k, v in prov_counter.items() if "CPU" in k)
    accel_count = total_exec - cpu_count

    # Si seul CPUExecutionProvider est actif (ex: RPi 4/5 CPU), la couverture accélérateur est 0%
    has_hw_ep = any("CPU" not in p for p in report["providers_active"])
    coverage = (100.0 * accel_count / total_exec) if (total_exec > 0 and has_hw_ep) else 0.0

    report.update(
        {
            "executed_nodes": total_exec,
            "accelerator_nodes": accel_count,
            "cpu_fallback_nodes": cpu_count if has_hw_ep else 0,
            "cpu_total_nodes": cpu_count,
            "coverage_pct": round(coverage, 2),
            "provider_breakdown": dict(prov_counter),
            "cpu_fallback_ops": dict(cpu_ops.most_common()) if has_hw_ep else {},
            "note": (
                "Exécution pure CPU (pas d'EP matériel actif)"
                if not has_hw_ep
                else f"{cpu_count} nœud(s) en fallback CPU sur {total_exec} exécutés"
            ),
        }
    )
    return report


def inspect_hailo_coverage(model_path: str) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "backend": "hailo",
        "model": model_path,
        "network_groups": [],
        "streams": [],
        "nms_on_chip": None,
        "cpu_fallback_note": "Prétraitement letterbox/RGB et décodage post-inférence (si hors-HEF) sur CPU hôte.",
    }

    if shutil.which("hailortcli"):
        try:
            res = subprocess.run(
                ["hailortcli", "parse-hef", model_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=10.0,
                check=False,
            )
            out = res.stdout.strip()
            report["parse_hef_output"] = out
            report["nms_on_chip"] = "nms" in out.lower()
        except (OSError, subprocess.SubprocessError) as e:
            report["parse_hef_error"] = str(e)

    try:
        from hailo_platform import HEF

        hef = HEF(model_path)
        report["network_groups"] = hef.get_network_group_names()
        in_infos = [
            {"name": i.name, "shape": tuple(i.shape), "format": str(i.format.type)}
            for i in hef.get_input_vstream_infos()
        ]
        out_infos = [
            {"name": o.name, "shape": tuple(o.shape), "format": str(o.format.type)}
            for o in hef.get_output_vstream_infos()
        ]
        report["streams"] = {"inputs": in_infos, "outputs": out_infos}
        if report["nms_on_chip"] is None:
            report["nms_on_chip"] = any("nms" in o["name"].lower() for o in out_infos)
    except Exception as e:
        report["hailo_platform_note"] = str(e)

    return report


def inspect_ultralytics_coverage(model_path: str, half: bool = False, device: Optional[str] = None) -> Dict[str, Any]:
    report: Dict[str, Any] = {"backend": "ultralytics", "model": model_path}
    try:
        import torch
        from ultralytics.nn.autobackend import AutoBackend

        dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ab = AutoBackend(model_path, device=torch.device(dev), fp16=half, verbose=False)
        report["device"] = str(dev)
        report["fp16"] = bool(getattr(ab, "fp16", False))
        report["format_flags"] = {
            "pt": bool(getattr(ab, "pt", False)),
            "engine_tensorrt": bool(getattr(ab, "engine", False)),
            "onnx": bool(getattr(ab, "onnx", False)),
            "ncnn": bool(getattr(ab, "ncnn", False)),
        }
        if getattr(ab, "engine", False):
            report["coverage_pct"] = 100.0
            report["note"] = "Moteur TensorRT compilé (.engine) exécuté sur GPU ; NMS/décodage sur CPU si non fusionné."
        elif getattr(ab, "ncnn", False):
            report["coverage_pct"] = 0.0
            report["note"] = "Exécution CPU ARM optimisée via NCNN (NEON/FP16/FP32)."
        else:
            report["coverage_pct"] = 100.0 if "cuda" in str(dev) else 0.0
            report["note"] = f"Exécution PyTorch/AutoBackend sur {dev}."
    except Exception as e:
        report["error"] = str(e)
    return report


def inspect_model(backend: str, model: str, imgsz: int = 320, threads: int = 4, half: bool = False, device: Optional[str] = None) -> Dict[str, Any]:
    if backend == "onnx":
        return inspect_onnx_coverage(model, imgsz=imgsz, threads=threads)
    if backend == "hailo":
        return inspect_hailo_coverage(model)
    if backend == "ultralytics":
        return inspect_ultralytics_coverage(model, half=half, device=device)
    return {"backend": backend, "model": model, "error": "backend inconnu"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=["ultralytics", "onnx", "hailo"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--imgsz", type=int, default=320)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--half", action="store_true")
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None)
    args = p.parse_args()

    rep = inspect_model(args.backend, args.model, imgsz=args.imgsz, threads=args.threads, half=args.half, device=args.device)
    txt = json.dumps(rep, indent=2, default=str)
    print(txt)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(txt + "\n")


if __name__ == "__main__":
    main()
