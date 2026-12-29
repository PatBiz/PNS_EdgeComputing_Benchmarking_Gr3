"""Agrégation des runs d'une campagne et calcul des métriques de synthèse."""

from __future__ import annotations

import csv
import json
import math
import statistics
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

from .collector import integrate_local_power, load_json_file, write_json

LATENCY_FIELDS = {
    "pipeline": "pipeline_ms",
    "pre": "pre_ms",
    "inference": "inf_ms",
    "decode": "decode_ms",
    "detection": "detection_ms",
    "distance": "distance_ms",
    "post": "post_ms",
}


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(ordered[lo], 3)
    frac = rank - lo
    return round(ordered[lo] * (1 - frac) + ordered[hi] * frac, 3)


def latency_summary(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "mean": round(statistics.fmean(values), 3) if values else None,
        "p50": percentile(values, 50),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "max": round(max(values), 3) if values else None,
    }


def _float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _read_frames(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    warmup: list[dict[str, Any]] = []
    measure: list[dict[str, Any]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("phase") == "measure":
                measure.append(row)
            else:
                warmup.append(row)
    return warmup, measure


def _image_size(path: Path) -> tuple[int, int] | None:
    """Lit (largeur, hauteur) d'un PNG ou JPEG sans dépendance externe."""
    try:
        with open(path, "rb") as f:
            head = f.read(32)
            if head.startswith(b"\x89PNG\r\n\x1a\n") and len(head) >= 24:
                w, h = struct.unpack(">II", head[16:24])
                return int(w), int(h)
            if not head.startswith(b"\xff\xd8"):
                return None
            f.seek(2)
            while True:
                marker = f.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    return None
                while marker[1] == 0xFF:
                    b = f.read(1)
                    if not b:
                        return None
                    marker = bytes([0xFF, b[0]])
                code = marker[1]
                if code in (0xD8, 0xD9):
                    continue
                size_raw = f.read(2)
                if len(size_raw) < 2:
                    return None
                size = struct.unpack(">H", size_raw)[0]
                if code in {
                    0xC0,
                    0xC1,
                    0xC2,
                    0xC3,
                    0xC5,
                    0xC6,
                    0xC7,
                    0xC9,
                    0xCA,
                    0xCB,
                    0xCD,
                    0xCE,
                    0xCF,
                }:
                    payload = f.read(5)
                    if len(payload) < 5:
                        return None
                    h, w = struct.unpack(">HH", payload[1:5])
                    return int(w), int(h)
                f.seek(max(0, size - 2), 1)
    except OSError:
        return None


def _labels_dir(source_dir: str, repo_root: Path) -> Path | None:
    parts = Path(source_dir).parts
    if "images" in parts:
        idx = parts.index("images")
        rel = Path(*parts[:idx], "labels", *parts[idx + 1 :])
        return repo_root / rel
    return None


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _evaluate_quality(
    predictions_path: Path, source_dir: str, repo_root: Path
) -> dict[str, Any] | None:
    if not predictions_path.exists():
        return None
    labels_dir = _labels_dir(source_dir, repo_root)
    images_dir = repo_root / source_dir
    if labels_dir is None or not labels_dir.exists():
        return None

    gt_cache: dict[str, tuple[float, float, float, float] | None] = {}

    def ground_truth(name: str) -> tuple[float, float, float, float] | None:
        if name in gt_cache:
            return gt_cache[name]
        stem = Path(name).stem
        label_path = labels_dir / f"{stem}.txt"
        image_path = images_dir / name
        box: tuple[float, float, float, float] | None = None
        try:
            line = next(
                (ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()),
                "",
            )
            parts = line.split()
            size = _image_size(image_path) if image_path.exists() else None
            if len(parts) >= 5 and size is not None:
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                w, h = size
                box = (
                    (cx - bw / 2.0) * w,
                    (cy - bh / 2.0) * h,
                    (cx + bw / 2.0) * w,
                    (cy + bh / 2.0) * h,
                )
        except (OSError, ValueError):
            box = None
        gt_cache[name] = box
        return box

    tp = fp = fn = 0
    with open(predictions_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("phase") != "measure":
                continue
            name = str(rec.get("source_name") or "")
            gt = ground_truth(name)
            if gt is None:
                continue
            boxes = rec.get("boxes") or []
            best_iou = 0.0
            for b in boxes:
                if len(b) < 5:
                    continue
                if len(b) > 5 and int(b[5]) != 0:
                    continue
                pred = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                best_iou = max(best_iou, _iou(pred, gt))
            if not boxes:
                fn += 1
            elif best_iou >= 0.5:
                tp += 1
                fp += max(0, len(boxes) - 1)
            else:
                fn += 1
                fp += len(boxes)

    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4) if precision is not None else None,
        "recall": round(recall, 4) if recall is not None else None,
        "iou_threshold": 0.5,
    }


def summarize_run(
    run_dir: Path,
    repo_root: Path,
    *,
    p_idle_w: float | None = None,
) -> dict[str, Any]:
    result_path = run_dir / "result.json"
    if not result_path.exists():
        return {"run_dir": str(run_dir), "status": "missing", "reason": "result.json absent"}
    result = load_json_file(result_path)
    base: dict[str, Any] = {
        "run_dir": str(run_dir),
        "job_id": result.get("job_id"),
        "status": result.get("status"),
        "reason": result.get("reason"),
    }
    if result.get("status") != "ok":
        return base

    meta = load_json_file(run_dir / "meta.json") if (run_dir / "meta.json").exists() else {}
    job = meta.get("job", {})
    base["model_id"] = job.get("model_id")
    base["rep"] = job.get("rep")
    program = job.get("program", {})
    model_cfg = program.get("model", {})
    base["model_name"] = model_cfg.get("name")
    base["model"] = {
        "backend": model_cfg.get("backend"),
        "precision": model_cfg.get("precision"),
        "imgsz": model_cfg.get("imgsz"),
        "path": model_cfg.get("path"),
    }
    base["result_summary"] = result.get("summary", {})

    warmup_rows, measure_rows = _read_frames(run_dir / "frames.csv")
    base["frames"] = {
        "warmup": len(warmup_rows),
        "measure": len(measure_rows),
    }
    latency: dict[str, Any] = {}
    for key, column in LATENCY_FIELDS.items():
        values = [
            v
            for row in measure_rows
            if (v := _float(row.get(column))) is not None
        ]
        latency[key] = latency_summary(values)
    base["latency_ms"] = latency

    temps = [v for row in measure_rows if (v := _float(row.get("cpu_temp_c"))) is not None]
    base["thermal"] = {
        "cpu_temp_max_c": max(temps) if temps else None,
        "throttled_samples": sum(
            1 for row in measure_rows if str(row.get("throttled") or "0") not in ("", "0")
        ),
        "soft_temp_limit_samples": sum(
            1
            for row in measure_rows
            if str(row.get("soft_temp_limit_now") or "0") not in ("", "0")
        ),
    }
    base["throughput"] = {
        "fps": result.get("summary", {}).get("fps"),
        "dropped": result.get("summary", {}).get("dropped"),
        "dropped_pct": result.get("summary", {}).get("dropped_pct"),
    }

    source_dir = str(job.get("source_dir") or "dataset/images/val")
    base["quality"] = _evaluate_quality(
        run_dir / "predictions.jsonl", source_dir, repo_root
    )

    idle = (
        p_idle_w
        if p_idle_w is not None
        else float(job.get("run", {}).get("p_idle_w", 0.0) or 0.0)
    )
    n_frames = int(result.get("summary", {}).get("measure_frames") or len(measure_rows))
    base["energy"] = integrate_local_power(
        run_dir / "power.csv", meta, n_frames=n_frames, p_idle_w=idle
    )
    write_json(run_dir / "summary.json", base)
    return base


def _aggregate_metric(values: list[float]) -> dict[str, Any] | None:
    if not values:
        return None
    return {
        "n": len(values),
        "median": round(statistics.median(values), 3),
        "q25": percentile(values, 25),
        "q75": percentile(values, 75),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
    }


def _collect_metric(run: dict[str, Any], path: tuple[str, ...]) -> float | None:
    cur: Any = run
    for key in path:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    if cur is None:
        return None
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


AGGREGATED_METRICS: dict[str, tuple[str, ...]] = {
    "pipeline_p50_ms": ("latency_ms", "pipeline", "p50"),
    "pipeline_p95_ms": ("latency_ms", "pipeline", "p95"),
    "pipeline_p99_ms": ("latency_ms", "pipeline", "p99"),
    "pre_p95_ms": ("latency_ms", "pre", "p95"),
    "inference_p95_ms": ("latency_ms", "inference", "p95"),
    "decode_p95_ms": ("latency_ms", "decode", "p95"),
    "detection_p95_ms": ("latency_ms", "detection", "p95"),
    "distance_p95_ms": ("latency_ms", "distance", "p95"),
    "post_p95_ms": ("latency_ms", "post", "p95"),
    "fps": ("throughput", "fps"),
    "recall": ("quality", "recall"),
    "precision": ("quality", "precision"),
    "energy_mj_per_image_gross": ("energy", "energy_per_image_mj_gross"),
    "energy_mj_per_image_net": ("energy", "energy_per_image_mj_net"),
    "p_avg_w": ("energy", "p_avg_w"),
    "cpu_temp_max_c": ("thermal", "cpu_temp_max_c"),
}


def summarize_campaign(
    results_dir: Path, repo_root: Path, *, p_idle_w: float | None = None
) -> dict[str, Any]:
    results_dir = results_dir.resolve()
    plan_path = results_dir / "campaign_plan.json"
    plan = load_json_file(plan_path) if plan_path.exists() else {}
    runs_root = results_dir / "runs"
    runs: list[dict[str, Any]] = []
    if runs_root.exists():
        for run_dir in sorted(p for p in runs_root.iterdir() if p.is_dir()):
            runs.append(summarize_run(run_dir, repo_root, p_idle_w=p_idle_w))

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for run in runs:
        if run.get("status") == "ok":
            groups[str(run.get("model_id") or "unknown")].append(run)

    models: list[dict[str, Any]] = []
    for model_id, model_runs in sorted(groups.items()):
        metrics: dict[str, Any] = {}
        for name, path in AGGREGATED_METRICS.items():
            values = [
                v
                for run in model_runs
                if (v := _collect_metric(run, path)) is not None
            ]
            agg = _aggregate_metric(values)
            if agg is not None:
                metrics[name] = agg
        models.append(
            {
                "model_id": model_id,
                "model_name": model_runs[0].get("model_name"),
                "model": model_runs[0].get("model"),
                "n_runs": len(model_runs),
                "metrics": metrics,
            }
        )

    summary = {
        "schema_version": 1,
        "target": plan.get("target") or results_dir.parent.name,
        "campaign_id": plan.get("campaign_id") or results_dir.name,
        "seed": plan.get("seed"),
        "total_runs": len(runs),
        "ok_runs": sum(1 for r in runs if r.get("status") == "ok"),
        "not_feasible_runs": sum(
            1 for r in runs if r.get("status") == "not_feasible"
        ),
        "error_runs": sum(
            1 for r in runs if r.get("status") not in {"ok", "not_feasible"}
        ),
        "models": models,
        "runs": runs,
    }
    write_json(results_dir / "campaign_summary.json", summary)
    return summary


def load_summary(path: str | Path) -> dict[str, Any]:
    return load_json_file(Path(path))
