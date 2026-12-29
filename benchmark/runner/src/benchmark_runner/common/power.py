"""Échantillonnage de puissance locale (rails sysfs INA3221 / INA2xx)."""

from __future__ import annotations

import csv
import glob
import os
import threading
import time
from typing import Any


def _read_text(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except OSError:
        return None


def _read_float(path: str) -> float | None:
    s = _read_text(path)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


class SysfsPowerReader:
    def __init__(self) -> None:
        self.channels: list[dict[str, Any]] = []
        self._discover()

    def _discover(self) -> None:
        hwmon_dirs = sorted(
            set(
                glob.glob("/sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon*")
                + glob.glob("/sys/bus/i2c/drivers/ina2xx/*/hwmon/hwmon*")
                + glob.glob("/sys/class/hwmon/hwmon*")
            )
        )
        seen = set()
        for hdir in hwmon_dirs:
            real = os.path.realpath(hdir)
            if real in seen:
                continue
            seen.add(real)
            name = (_read_text(os.path.join(real, "name")) or "").lower()
            if not any(k in name for k in ("ina3221", "ina219", "ina226", "ina238", "power")):
                continue
            for idx in range(1, 9):
                p_path = os.path.join(real, f"power{idx}_input")
                v_path = os.path.join(real, f"in{idx}_input")
                c_path = os.path.join(real, f"curr{idx}_input")
                label = (
                    _read_text(os.path.join(real, f"curr{idx}_label"))
                    or _read_text(os.path.join(real, f"in{idx}_label"))
                    or f"{name}_ch{idx}"
                )
                if os.path.exists(p_path):
                    self.channels.append(
                        {"label": label, "mode": "power_uw", "p_path": p_path}
                    )
                elif os.path.exists(v_path) and os.path.exists(c_path):
                    self.channels.append(
                        {"label": label, "mode": "vi_mv_ma", "v_path": v_path, "c_path": c_path}
                    )

    @property
    def available(self) -> bool:
        return len(self.channels) > 0

    def read(self) -> dict[str, Any]:
        if not self.channels:
            return {"power_w": None, "rails": {}}
        rails: dict[str, float] = {}
        total_vdd_in: float | None = None
        sum_w = 0.0
        for ch in self.channels:
            w: float | None = None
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
    def __init__(self, out_csv: str, period_s: float = 0.05) -> None:
        self.out_csv = out_csv
        self.period_s = max(0.01, period_s)
        self.reader = SysfsPowerReader()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._f = None
        self._w = None

    def start(self) -> bool:
        if not self.reader.available:
            return False
        self._f = open(self.out_csv, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(["t_ns", "power_w", "rails"])
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return True

    def _run(self) -> None:
        while not self._stop.is_set():
            t_ns = time.perf_counter_ns()
            sample = self.reader.read()
            if self._w is not None:
                self._w.writerow([t_ns, sample["power_w"], sample["rails"]])
            self._stop.wait(self.period_s)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._f is not None:
            self._f.close()
        return {"available": True, "csv": self.out_csv}
