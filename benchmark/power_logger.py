#!/usr/bin/env python3
"""
power_logger.py - Acquisition et calcul énergétique pour le benchmark Edge AI.

Supporte :
  1. Rails internes NVIDIA Jetson Orin (INA3221 via sysfs hwmon : VDD_IN, VDD_CPU_GPU_CV, VDD_SOC)
  2. Capteur hwmon I2C générique (ex. INA219/INA226 sur Raspberry Pi si driver chargé)
  3. Import / alignement d'une trace CSV de wattmètre USB-C / DC-Jack externe
  4. Mesure de ligne de base à vide P_idle (>= 60 s) et calcul par intégration trapézoïdale :
       E_inf (mJ) = (∫_0^T (P(t) - P_idle) dt) * 1000 / N

Exemples :
  # Mesure à vide de 60 s sur Jetson Orin
  python power_logger.py idle --duration 60 --out idle_orin.csv

  # Calcul d'énergie à partir d'une trace externe alignée sur run.meta.json
  python power_logger.py integrate --power ext_wattmeter.csv --meta run.meta.json --idle 3.45
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple


def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_float(path: str) -> Optional[float]:
    s = _read_text(path)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


class SysfsPowerReader:
    """Découvre et lit les rails de puissance sysfs (INA3221 Jetson Orin / INA2xx hwmon)."""

    def __init__(self) -> None:
        self.channels: List[Dict[str, Any]] = []
        self._discover()

    def _discover(self) -> None:
        # Priorité aux drivers INA3221 (Jetson Orin) puis autres hwmon avec power/curr+in
        hwmon_dirs = sorted(
            set(
                glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*")
                + glob.glob("/sys/bus/i2c/drivers/ina2xx/*/hwmon/hwmon*")
                + glob.glob("/sys/class/hwmon/hwmon*")
            )
        )
        seen_real: set[str] = set()
        for hdir in hwmon_dirs:
            real_hdir = os.path.realpath(hdir)
            if real_hdir in seen_real:
                continue
            seen_real.add(real_hdir)
            name = (_read_text(os.path.join(real_hdir, "name")) or "").lower()
            if not any(k in name for k in ("ina3221", "ina219", "ina226", "ina238", "power")):
                continue

            # Chercher indices 1..8
            for idx in range(1, 9):
                p_path = os.path.join(real_hdir, f"power{idx}_input")
                v_path = os.path.join(real_hdir, f"in{idx}_input")
                c_path = os.path.join(real_hdir, f"curr{idx}_input")
                label = (
                    _read_text(os.path.join(real_hdir, f"curr{idx}_label"))
                    or _read_text(os.path.join(real_hdir, f"in{idx}_label"))
                    or f"{name}_ch{idx}"
                )
                if os.path.exists(p_path):
                    self.channels.append(
                        {"label": label, "mode": "power_uw", "p_path": p_path, "v_path": v_path, "c_path": c_path}
                    )
                elif os.path.exists(v_path) and os.path.exists(c_path):
                    self.channels.append(
                        {"label": label, "mode": "vi_mv_ma", "v_path": v_path, "c_path": c_path}
                    )

    @property
    def available(self) -> bool:
        return len(self.channels) > 0

    def read(self) -> Dict[str, Any]:
        if not self.channels:
            return {"power_w": None, "rails": {}}

        rails: Dict[str, float] = {}
        total_vdd_in: Optional[float] = None
        sum_w = 0.0

        for ch in self.channels:
            w: Optional[float] = None
            if ch["mode"] == "power_uw":
                uw = _read_float(ch["p_path"])
                if uw is not None:
                    w = uw / 1e6
            else:
                mv = _read_float(ch["v_path"])
                ma = _read_float(ch["c_path"])
                if mv is not None and ma is not None:
                    w = (mv / 1000.0) * (ma / 1000.0)
            if w is not None:
                lbl = ch["label"]
                rails[lbl] = round(w, 4)
                low = lbl.lower()
                if "vdd_in" in low or "total" in low or "sum" in low:
                    total_vdd_in = w
                else:
                    sum_w += w

        # Sur Jetson Orin, VDD_IN est la puissance totale d'entrée du module ;
        # sinon on somme les rails individuels si un seul rail total n'est pas identifié.
        if total_vdd_in is not None:
            total_w = total_vdd_in
        elif rails:
            total_w = sum_w if sum_w > 0 else next(iter(rails.values()))
        else:
            total_w = None

        return {
            "power_w": round(total_w, 4) if total_w is not None else None,
            "rails": rails,
        }


class PowerRecorder:
    """Enregistreur de puissance en arrière-plan synchronisé sur time.perf_counter_ns()."""

    def __init__(self, out_csv: str, period_s: float = 0.05) -> None:
        self.out_csv = out_csv
        self.period_s = max(0.01, period_s)
        self.reader = SysfsPowerReader()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Tuple[int, float]] = []  # (t_perf_ns, power_w)
        self.rail_names: List[str] = [ch["label"] for ch in self.reader.channels]

    @property
    def available(self) -> bool:
        return self.reader.available

    def start(self) -> bool:
        if not self.available:
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="power_logger", daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.out_csv)), exist_ok=True)
        with open(self.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_perf_ns", "t_unix_ns", "power_w"] + self.rail_names)
            while not self._stop.is_set():
                t_perf = time.perf_counter_ns()
                t_unix = time.time_ns()
                data = self.reader.read()
                pw = data["power_w"]
                if pw is not None:
                    self.samples.append((t_perf, pw))
                    rails = data["rails"]
                    w.writerow(
                        [t_perf, t_unix, f"{pw:.4f}"]
                        + [f"{rails.get(name, ''):.4f}" if name in rails else "" for name in self.rail_names]
                    )
                self._stop.wait(self.period_s)

    def stop(self) -> Dict[str, Any]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
        return summarize_power_samples(self.samples)


def summarize_power_samples(samples: List[Tuple[int, float]]) -> Dict[str, Any]:
    if not samples:
        return {"available": False, "samples": 0}
    powers = [p for _, p in samples]
    n = len(powers)
    mean_w = sum(powers) / n
    var = sum((p - mean_w) ** 2 for p in powers) / max(1, n - 1)
    # Intégrale trapézoïdale sur [t0, t_end]
    energy_j = 0.0
    for i in range(1, n):
        dt_s = max(0.0, (samples[i][0] - samples[i - 1][0]) / 1e9)
        energy_j += 0.5 * (samples[i][1] + samples[i - 1][1]) * dt_s
    duration_s = max(0.0, (samples[-1][0] - samples[0][0]) / 1e9)
    return {
        "available": True,
        "samples": n,
        "duration_s": round(duration_s, 3),
        "p_avg_w": round(mean_w, 4),
        "p_std_w": round(var ** 0.5, 4),
        "p_min_w": round(min(powers), 4),
        "p_peak_w": round(max(powers), 4),
        "total_energy_j": round(energy_j, 4),
    }


def load_power_csv(
    path: str,
    t0_perf_ns: Optional[int] = None,
    t0_unix_ns: Optional[int] = None,
) -> List[Tuple[int, float]]:
    """Charge un CSV de puissance interne ou externe (wattmètre USB-C/DC).

    Colonnes reconnues :
      - Temps : t_perf_ns | t_unix_ns | timestamp_ns | timestamp_ms | timestamp_s | time_s
      - Puissance : power_w | watts | p_w  (ou calculée via voltage_v * current_a)
    """
    samples: List[Tuple[int, float]] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return samples
        cols = {c.strip().lower(): c for c in reader.fieldnames}

        for row in reader:
            # Puissance
            pw: Optional[float] = None
            for k in ("power_w", "watts", "p_w", "power"):
                if k in cols and row[cols[k]]:
                    pw = float(row[cols[k]])
                    break
            if pw is None and "power_mw" in cols and row[cols["power_mw"]]:
                pw = float(row[cols["power_mw"]]) / 1000.0
            if pw is None and "voltage_v" in cols and "current_a" in cols:
                if row[cols["voltage_v"]] and row[cols["current_a"]]:
                    pw = float(row[cols["voltage_v"]]) * float(row[cols["current_a"]])
            if pw is None:
                continue

            # Horodatage aligné en perf_counter_ns si possible
            t_ns: Optional[int] = None
            if "t_perf_ns" in cols and row[cols["t_perf_ns"]]:
                t_ns = int(float(row[cols["t_perf_ns"]]))
            elif "t_unix_ns" in cols and row[cols["t_unix_ns"]]:
                tu = int(float(row[cols["t_unix_ns"]]))
                t_ns = (t0_perf_ns + (tu - t0_unix_ns)) if (t0_perf_ns is not None and t0_unix_ns is not None) else tu
            elif "timestamp_ns" in cols and row[cols["timestamp_ns"]]:
                tu = int(float(row[cols["timestamp_ns"]]))
                t_ns = (t0_perf_ns + (tu - t0_unix_ns)) if (t0_perf_ns is not None and t0_unix_ns is not None and tu > 1e15) else tu
            elif "timestamp_ms" in cols and row[cols["timestamp_ms"]]:
                tu = int(float(row[cols["timestamp_ms"]]) * 1e6)
                t_ns = (t0_perf_ns + (tu - t0_unix_ns)) if (t0_perf_ns is not None and t0_unix_ns is not None and tu > 1e15) else tu
            elif "timestamp_s" in cols and row[cols["timestamp_s"]]:
                tu = int(float(row[cols["timestamp_s"]]) * 1e9)
                t_ns = (t0_perf_ns + (tu - t0_unix_ns)) if (t0_perf_ns is not None and t0_unix_ns is not None and tu > 1e15) else tu
            elif "time_s" in cols and row[cols["time_s"]]:
                rel = int(float(row[cols["time_s"]]) * 1e9)
                t_ns = (t0_perf_ns + rel) if t0_perf_ns is not None else rel

            if t_ns is not None:
                samples.append((t_ns, pw))

    samples.sort(key=lambda x: x[0])
    return samples


def compute_energy_metrics(
    samples: List[Tuple[int, float]],
    n_inferences: int,
    n_useful: Optional[int] = None,
    p_idle_w: float = 0.0,
    t_start_ns: Optional[int] = None,
    t_end_ns: Optional[int] = None,
) -> Dict[str, Any]:
    """Calcule P_avg, P_peak et E_inf = (∫ (P(t) - P_idle) dt) / N."""
    filtered = samples
    if t_start_ns is not None and t_end_ns is not None:
        filtered = [(t, p) for t, p in samples if t_start_ns <= t <= t_end_ns]
    if len(filtered) < 2:
        return {"available": False, "reason": "insufficient_power_samples"}

    powers = [p for _, p in filtered]
    duration_s = max(1e-9, (filtered[-1][0] - filtered[0][0]) / 1e9)

    total_j = 0.0
    dynamic_j_raw = 0.0
    dynamic_j_pos = 0.0
    for i in range(1, len(filtered)):
        dt_s = max(0.0, (filtered[i][0] - filtered[i - 1][0]) / 1e9)
        p0, p1 = filtered[i - 1][1], filtered[i][1]
        total_j += 0.5 * (p0 + p1) * dt_s
        d0, d1 = p0 - p_idle_w, p1 - p_idle_w
        dynamic_j_raw += 0.5 * (d0 + d1) * dt_s
        dynamic_j_pos += 0.5 * (max(0.0, d0) + max(0.0, d1)) * dt_s

    e_inf_mj = (dynamic_j_raw * 1000.0 / n_inferences) if n_inferences > 0 else None
    e_inf_total_mj = (total_j * 1000.0 / n_inferences) if n_inferences > 0 else None
    e_useful_mj = (dynamic_j_raw * 1000.0 / n_useful) if (n_useful and n_useful > 0) else None

    return {
        "available": True,
        "samples": len(filtered),
        "duration_s": round(duration_s, 3),
        "p_idle_w": round(p_idle_w, 4),
        "p_avg_w": round(sum(powers) / len(powers), 4),
        "p_peak_w": round(max(powers), 4),
        "total_energy_j": round(total_j, 4),
        "dynamic_energy_j": round(dynamic_j_raw, 4),
        "dynamic_energy_clamped_j": round(dynamic_j_pos, 4),
        "e_inf_mj": round(e_inf_mj, 3) if e_inf_mj is not None else None,
        "e_inf_total_mj": round(e_inf_total_mj, 3) if e_inf_total_mj is not None else None,
        "e_useful_mj": round(e_useful_mj, 3) if e_useful_mj is not None else None,
    }


def measure_idle(duration_s: float, period_s: float, out_csv: str) -> Dict[str, Any]:
    rec = PowerRecorder(out_csv=out_csv, period_s=period_s)
    if not rec.start():
        raise SystemExit(
            "Aucun capteur sysfs INA3221/hwmon détecté sur cette machine. "
            "Branchez un wattmètre externe et utilisez `power_logger.py integrate`."
        )
    print(f"[P_idle] Mesure à vide pendant {duration_s:.0f} s ({len(rec.rail_names)} rails)...")
    try:
        time.sleep(duration_s)
    except KeyboardInterrupt:
        pass
    summary = rec.stop()
    meta_out = os.path.splitext(out_csv)[0] + ".json"
    with open(meta_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_idle = sub.add_parser("idle", help="Mesurer la puissance à vide P_idle (>= 60 s)")
    p_idle.add_argument("--duration", type=float, default=60.0)
    p_idle.add_argument("--period", type=float, default=0.05)
    p_idle.add_argument("--out", default="p_idle.csv")

    p_int = sub.add_parser("integrate", help="Calculer E_inf à partir d'un CSV puissance et d'un .meta.json")
    p_int.add_argument("--power", required=True)
    p_int.add_argument("--meta", required=True)
    p_int.add_argument("--idle", type=float, default=0.0, help="P_idle en Watts")
    p_int.add_argument("--idle-json", default=None, help="Fichier JSON généré par `idle`")

    args = p.parse_args()
    if args.cmd == "idle":
        measure_idle(args.duration, args.period, args.out)
    elif args.cmd == "integrate":
        with open(args.meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        p_idle = args.idle
        if args.idle_json:
            with open(args.idle_json, "r", encoding="utf-8") as f:
                p_idle = float(json.load(f).get("p_avg_w", p_idle))
        clk = meta.get("clock", {})
        summ = meta.get("summary", {})
        samples = load_power_csv(
            args.power,
            t0_perf_ns=clk.get("t0_perf_counter_ns"),
            t0_unix_ns=clk.get("t0_unix_ns"),
        )
        res = compute_energy_metrics(
            samples,
            n_inferences=int(summ.get("frames", 0)),
            n_useful=summ.get("useful_frames"),
            p_idle_w=p_idle,
            t_start_ns=clk.get("run_start_perf_ns"),
            t_end_ns=clk.get("run_end_perf_ns"),
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
