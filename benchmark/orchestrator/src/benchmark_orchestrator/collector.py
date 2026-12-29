"""Collecte, validation des schémas et synthèse énergétique externe."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

REQUIRED_FRAME_COLUMNS = {
    "frame",
    "phase",
    "t1_ns",
    "t2_ns",
    "t3_ns",
    "t4_ns",
    "pre_ms",
    "inf_ms",
    "detection_ms",
    "distance_ms",
    "post_ms",
    "pipeline_ms",
    "n_det",
    "confirmed",
    "horizontal_distance_m",
}

VALID_STATUSES = {"ok", "not_feasible", "error"}


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")


def write_failure_result(
    run_dir: Path,
    *,
    job_id: str,
    target: str,
    status: str,
    reason: str,
    summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "schema_version": 1,
        "job_id": job_id,
        "target": target,
        "status": status,
        "reason": reason,
        "summary": summary or {},
    }
    write_json(run_dir / "result.json", payload)
    return payload


def ensure_result(
    run_dir: Path,
    *,
    job_id: str,
    target: str,
    result: Any,
) -> dict[str, Any]:
    """Garantit la présence d'un result.json valide après exécution."""
    path = run_dir / "result.json"
    if not path.exists():
        reason = "Le runner n'a pas produit result.json"
        if getattr(result, "timed_out", False):
            reason = "Timeout du runner avant production de result.json"
        elif getattr(result, "returncode", 1) != 0:
            reason = (
                f"Le runner a échoué (code {getattr(result, 'returncode', '?')}) "
                "sans produire result.json"
            )
        return write_failure_result(
            run_dir,
            job_id=job_id,
            target=target,
            status="error",
            reason=reason,
        )
    return validate_result(run_dir)


def validate_result(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "result.json"
    if not path.exists():
        raise ValueError(f"result.json manquant dans {run_dir}")
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"result.json invalide (schema_version) dans {run_dir}")
    status = data.get("status")
    if status not in VALID_STATUSES:
        raise ValueError(f"Statut de résultat invalide : {status!r}")
    for key in ("job_id", "target", "summary"):
        if key not in data:
            raise ValueError(f"result.json : clé {key!r} manquante")
    if status == "ok":
        frames = run_dir / "frames.csv"
        if not frames.exists():
            raise ValueError(f"frames.csv manquant pour un run ok : {run_dir}")
        with open(frames, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration as exc:
                raise ValueError(f"frames.csv vide : {run_dir}") from exc
        missing = REQUIRED_FRAME_COLUMNS - set(header)
        if missing:
            raise ValueError(
                f"Colonnes manquantes dans frames.csv ({run_dir}) : {sorted(missing)}"
            )
        if not (run_dir / "meta.json").exists():
            raise ValueError(f"meta.json manquant pour un run ok : {run_dir}")
        if not (run_dir / "telemetry.csv").exists():
            raise ValueError(f"telemetry.csv manquant pour un run ok : {run_dir}")
    return data


# --------------------------------------------------------------------- puissance
def _read_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _power_csv_samples(
    path: Path,
) -> list[tuple[float | None, float | None, float]]:
    """Retourne des échantillons ``(t_perf_ns, t_unix_ns, power_w)``."""
    rows: list[tuple[float | None, float | None, float]] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return []
        cols = {c.strip().lower(): c for c in reader.fieldnames}
        for row in reader:
            power = None
            for key in ("power_w", "watts", "p_w", "power"):
                if key in cols:
                    power = _read_float(row.get(cols[key]))
                    if power is not None:
                        break
            if power is None and "voltage_v" in cols and "current_a" in cols:
                voltage = _read_float(row.get(cols["voltage_v"]))
                current = _read_float(row.get(cols["current_a"]))
                if voltage is not None and current is not None:
                    power = voltage * current
            if power is None:
                continue

            t_perf = None
            t_unix = None
            if "t_perf_ns" in cols:
                t_perf = _read_float(row.get(cols["t_perf_ns"]))
            if "t_unix_ns" in cols:
                t_unix = _read_float(row.get(cols["t_unix_ns"]))
            for key in ("timestamp_ns", "timestamp_ms", "timestamp_s", "time_s"):
                if t_perf is None and t_unix is None and key in cols:
                    raw = _read_float(row.get(cols[key]))
                    if raw is not None:
                        if key == "timestamp_ns":
                            if raw > 1e15:
                                t_unix = raw
                            else:
                                t_perf = raw
                        elif key == "timestamp_ms":
                            t_unix = raw * 1e6
                        elif key == "timestamp_s":
                            t_unix = raw * 1e9
                        else:  # time_s relatif
                            t_perf = raw * 1e9
            if "t_ns" in cols and t_perf is None and t_unix is None:
                t_perf = _read_float(row.get(cols["t_ns"]))
            if t_perf is None and t_unix is None:
                continue
            rows.append((t_perf, t_unix, power))
    return rows


def _measure_window_unix(meta: dict[str, Any]) -> tuple[int, int]:
    clock = meta.get("clock", {})
    run_start_perf = int(clock.get("run_start_perf_ns") or 0)
    run_start_unix = int(clock.get("run_start_unix_ns") or 0)
    m_start_perf = int(clock.get("measure_start_perf_ns") or run_start_perf)
    m_end_perf = int(clock.get("measure_end_perf_ns") or run_start_perf)
    offset_ns = run_start_unix - run_start_perf
    return m_start_perf + offset_ns, m_end_perf + offset_ns


def _integrate(
    samples: list[tuple[int, float]], n_frames: int, p_idle_w: float
) -> dict[str, Any]:
    if len(samples) < 2 or n_frames <= 0:
        return {"available": False, "reason": "échantillons insuffisants"}
    samples.sort(key=lambda item: item[0])
    total_j = 0.0
    net_j = 0.0
    for i in range(1, len(samples)):
        dt_s = max(0.0, (samples[i][0] - samples[i - 1][0]) / 1e9)
        p0, p1 = samples[i - 1][1], samples[i][1]
        total_j += 0.5 * (p0 + p1) * dt_s
        net_j += 0.5 * ((p0 - p_idle_w) + (p1 - p_idle_w)) * dt_s
    duration_s = max(0.0, (samples[-1][0] - samples[0][0]) / 1e9)
    powers = [p for _, p in samples]
    return {
        "available": True,
        "samples": len(samples),
        "duration_s": round(duration_s, 3),
        "p_avg_w": round(sum(powers) / len(powers), 4),
        "p_peak_w": round(max(powers), 4),
        "p_idle_w": round(p_idle_w, 4),
        "total_energy_j": round(total_j, 4),
        "net_energy_j": round(net_j, 4),
        "energy_per_image_mj_gross": round(total_j * 1000.0 / n_frames, 3),
        "energy_per_image_mj_net": round(net_j * 1000.0 / n_frames, 3),
        "n_frames": n_frames,
    }


def integrate_local_power(
    power_csv: Path,
    meta: dict[str, Any],
    n_frames: int,
    p_idle_w: float = 0.0,
) -> dict[str, Any]:
    """Intègre power.csv (horloge perf_counter de la cible) sur la fenêtre mesurée."""
    clock = meta.get("clock", {})
    start = int(clock.get("measure_start_perf_ns") or clock.get("run_start_perf_ns") or 0)
    end = int(clock.get("measure_end_perf_ns") or 0)
    if not power_csv.exists() or end <= 0:
        return {"available": False, "reason": "power.csv ou horloge absente"}
    samples = []
    with open(power_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "t_ns" not in reader.fieldnames:
            return {"available": False, "reason": "format power.csv inconnu"}
        for row in reader:
            t = _read_float(row.get("t_ns"))
            p = _read_float(row.get("power_w"))
            if t is not None and p is not None and start <= int(t) <= end:
                samples.append((int(t), p))
    return _integrate(samples, n_frames, p_idle_w)


def integrate_external_power(
    power_csv: Path,
    meta: dict[str, Any],
    n_frames: int,
    p_idle_w: float = 0.0,
) -> dict[str, Any]:
    """Aligne une trace de wattmètre externe (horodatages UNIX) via meta.json."""
    if not power_csv.exists():
        return {"available": False, "reason": "fichier de puissance absent"}
    start_unix, end_unix = _measure_window_unix(meta)
    if end_unix <= 0:
        return {"available": False, "reason": "horloge de mesure absente dans meta.json"}
    raw = _power_csv_samples(power_csv)
    samples: list[tuple[int, float]] = []
    clock = meta.get("clock", {})
    start_local = int(clock.get("measure_start_perf_ns") or 0)
    end_local = int(clock.get("measure_end_perf_ns") or 0)
    for t_perf, t_unix, power in raw:
        if t_unix is not None:
            t = int(t_unix)
            if start_unix <= t <= end_unix:
                samples.append((t, power))
        elif t_perf is not None and end_local > 0:
            # Trace issue de la cible : t_ns est sur l'horloge perf_counter.
            t = int(t_perf)
            if start_local <= t <= end_local:
                samples.append((t, power))
    return _integrate(samples, n_frames, p_idle_w)


def load_json_file(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
