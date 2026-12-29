"""Écriture standardisée des résultats d'un run sur la cible."""

from __future__ import annotations

import csv
import json
import os
import time
from typing import Any

from .telemetry import max_rss_mb

FRAMES_FIELDS = [
    "frame",
    "phase",
    "source_name",
    "video_ms",
    "t1_ns",
    "t2_ns",
    "t3_ns",
    "t4_ns",
    "pre_ms",
    "inf_ms",
    "decode_ms",
    "detection_ms",
    "distance_ms",
    "post_ms",
    "pipeline_ms",
    "horizontal_distance_m",
    "n_det",
    "confirmed",
    "score",
    "cx",
    "cy",
    "bw",
    "bh",
    "dropped_total",
    "cpu_temp_c",
    "cpu_freq_mhz",
    "throttled",
    "soft_temp_limit_now",
    "mem_used_mb",
]

TELEMETRY_FIELDS = [
    "t_ns",
    "phase",
    "cpu_temp_c",
    "gpu_freq_mhz",
    "cpu_freq_mhz",
    "throttled",
    "soft_temp_limit_now",
    "throttled_raw",
    "mem_used_mb",
    "mem_total_mb",
]


def _fmt(v: Any, spec: str = "") -> Any:
    if v is None or v == "":
        return ""
    if isinstance(v, (int, float)):
        return format(v, spec) if spec else v
    return v


class RunResults:
    def __init__(self, out_dir: str, save_predictions: bool = True) -> None:
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.frames_path = os.path.join(out_dir, "frames.csv")
        self.telemetry_path = os.path.join(out_dir, "telemetry.csv")
        self.preds_path = os.path.join(out_dir, "predictions.jsonl") if save_predictions else None
        self._f = open(self.frames_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(FRAMES_FIELDS)
        self._tf = open(self.telemetry_path, "w", newline="", encoding="utf-8")
        self._tw = csv.writer(self._tf)
        self._tw.writerow(TELEMETRY_FIELDS)
        self._pf = (
            open(self.preds_path, "w", encoding="utf-8") if self.preds_path else None
        )

    def write_frame(
        self,
        *,
        frame: int,
        phase: str,
        source_name: str,
        video_ms: float,
        result: Any,
        dropped: int,
        tel: dict[str, Any],
    ) -> None:
        self._w.writerow(
            [
                frame,
                phase,
                source_name,
                f"{video_ms:.1f}",
                result.t1_ns,
                result.t2_ns,
                result.t3_ns,
                result.t4_ns,
                f"{result.pre_ms:.3f}",
                f"{result.inf_ms:.3f}",
                f"{result.decode_ms:.3f}",
                f"{result.detection_ms:.3f}",
                f"{result.distance_ms:.3f}",
                f"{result.post_ms:.3f}",
                f"{result.pipeline_ms:.3f}",
                _fmt(result.horizontal_distance_m, ".4f"),
                result.n_det,
                result.confirmed,
                _fmt(result.score, ".5f"),
                _fmt(result.cx, ".2f"),
                _fmt(result.cy, ".2f"),
                _fmt(result.bw, ".2f"),
                _fmt(result.bh, ".2f"),
                dropped,
                _fmt(tel.get("cpu_temp_c"), ".2f"),
                _fmt(tel.get("cpu_freq_mhz"), ".1f"),
                tel.get("throttled", 0),
                tel.get("soft_temp_limit_now", 0),
                _fmt(tel.get("mem_used_mb"), ".1f"),
            ]
        )
        if self._pf is not None:
            boxes = [
                [
                    round(float(b[0]), 2),
                    round(float(b[1]), 2),
                    round(float(b[2]), 2),
                    round(float(b[3]), 2),
                    round(float(b[4]), 5),
                    int(b[5]),
                ]
                for b in result.dets
            ]
            rec = {
                "frame": frame,
                "phase": phase,
                "source_name": source_name,
                "confirmed": result.confirmed,
                "horizontal_distance_m": result.horizontal_distance_m,
                "boxes": boxes,
            }
            self._pf.write(json.dumps(rec) + "\n")

    def write_telemetry(self, phase: str, tel: dict[str, Any]) -> None:
        self._tw.writerow(
            [
                time.perf_counter_ns(),
                phase,
                _fmt(tel.get("cpu_temp_c"), ".3f"),
                _fmt(tel.get("gpu_freq_mhz"), ".2f"),
                _fmt(tel.get("cpu_freq_mhz"), ".2f"),
                tel.get("throttled", 0),
                tel.get("soft_temp_limit_now", 0),
                tel.get("throttled_raw") or "",
                _fmt(tel.get("mem_used_mb"), ".2f"),
                _fmt(tel.get("mem_total_mb"), ".2f"),
            ]
        )

    def close(self) -> None:
        self._f.close()
        self._tf.close()
        if self._pf is not None:
            self._pf.close()


def write_json(path: str, data: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def write_result_and_meta(
    out_dir: str,
    *,
    status: str,
    job_id: str,
    target: str,
    meta: dict[str, Any],
    summary: dict[str, Any],
    reason: str | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": 1,
        "job_id": job_id,
        "target": target,
        "status": status,
        "reason": reason,
        "summary": summary,
    }
    write_json(os.path.join(out_dir, "result.json"), payload)
    meta_full = dict(meta)
    meta_full.setdefault("schema_version", 1)
    meta_full["job_id"] = job_id
    meta_full["target"] = target
    meta_full["max_rss_mb"] = max_rss_mb()
    write_json(os.path.join(out_dir, "meta.json"), meta_full)
