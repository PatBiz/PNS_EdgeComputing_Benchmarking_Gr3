#!/usr/bin/env python3
"""
hardware_monitor.py - Détection de plateforme et télémétrie bas-coût pour :
  - Raspberry Pi 4 (BCM2711)
  - Raspberry Pi 5 (BCM2712) et Pi 5 + Hailo-8L / Hailo-8
  - NVIDIA Jetson Orin (Nano / NX)

Aucune dépendance externe requise (utilise sysfs, /proc et utilitaires système optionnels).
"""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from typing import Any, Dict, Optional


def _read_str(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip("\x00 \t\r\n")
    except OSError:
        return None


def _read_int(path: str) -> Optional[int]:
    s = _read_str(path)
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _run_cmd(cmd: list[str], timeout: float = 1.5) -> Optional[str]:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        res = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        return res.stdout.strip() if res.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def detect_platform() -> Dict[str, Any]:
    """Identifie la cible matérielle (rpi4, rpi5, rpi5_hailo, jetson_orin, generic)."""
    dt_model = (
        _read_str("/proc/device-tree/model")
        or _read_str("/sys/firmware/devicetree/base/model")
        or ""
    )
    dt_low = dt_model.lower()
    has_hailo = os.path.exists("/dev/hailo0") or shutil.which("hailortcli") is not None
    is_jetson = (
        "jetson" in dt_low
        or "orin" in dt_low
        or os.path.exists("/etc/nv_tegra_release")
    )

    if is_jetson:
        target = "jetson_orin"
    elif "raspberry pi 5" in dt_low:
        target = "rpi5_hailo" if has_hailo else "rpi5"
    elif "raspberry pi 4" in dt_low:
        target = "rpi4"
    elif "raspberry pi" in dt_low:
        target = "rpi_other"
    else:
        target = f"generic_{platform.system().lower()}"

    info: Dict[str, Any] = {
        "target": target,
        "device_tree_model": dt_model or None,
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "node": platform.node(),
        "cpu_count": os.cpu_count(),
        "cpu_governor": _read_str("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "has_hailo": has_hailo,
        "has_vcgencmd": shutil.which("vcgencmd") is not None,
        "nvpmodel": None,
        "tegra_release": _read_str("/etc/nv_tegra_release"),
    }

    if target == "jetson_orin":
        nvp = _run_cmd(["nvpmodel", "-q"])
        if nvp:
            info["nvpmodel"] = " | ".join(line.strip() for line in nvp.splitlines() if line.strip())

    return info


def _discover_thermal_zones() -> Dict[str, str]:
    zones: Dict[str, str] = {}
    for zdir in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        ztype = (_read_str(os.path.join(zdir, "type")) or os.path.basename(zdir)).lower()
        tpath = os.path.join(zdir, "temp")
        if os.path.exists(tpath):
            zones[ztype] = tpath
    return zones


def _discover_jetson_gpu_freq_path() -> Optional[str]:
    candidates = (
        glob.glob("/sys/class/devfreq/*ga10b*/cur_freq")
        + glob.glob("/sys/class/devfreq/*gv11b*/cur_freq")
        + glob.glob("/sys/devices/platform/*.ga10b/devfreq/*/cur_freq")
        + glob.glob("/sys/devices/gpu.0/devfreq/*/cur_freq")
    )
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _parse_vcgencmd_throttled(raw: Optional[str]) -> Dict[str, Any]:
    """Décode la sortie `throttled=0x...` de Raspberry Pi."""
    if not raw or "=" not in raw:
        return {"raw": None, "throttled_now": None, "undervoltage_now": None}
    try:
        val = int(raw.split("=", 1)[1].strip(), 16)
    except ValueError:
        return {"raw": raw, "throttled_now": None, "undervoltage_now": None}
    return {
        "raw": hex(val),
        "undervoltage_now": bool(val & (1 << 0)),
        "arm_freq_capped_now": bool(val & (1 << 1)),
        "throttled_now": bool(val & (1 << 2)),
        "soft_temp_limit_now": bool(val & (1 << 3)),
        "undervoltage_occurred": bool(val & (1 << 16)),
        "throttled_occurred": bool(val & (1 << 18)),
    }


def read_meminfo_mb() -> Dict[str, Optional[float]]:
    """Lit la RAM totale et utilisée depuis /proc/meminfo (Linux)."""
    content = _read_str("/proc/meminfo")
    if not content:
        return {"mem_total_mb": None, "mem_used_mb": None}
    vals: Dict[str, int] = {}
    for line in content.splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            m = re.search(r"(\d+)", parts[1])
            if m:
                vals[parts[0].strip()] = int(m.group(1))  # kB
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable", vals.get("MemFree"))
    if total is None or avail is None:
        return {"mem_total_mb": None, "mem_used_mb": None}
    return {
        "mem_total_mb": round(total / 1024.0, 2),
        "mem_used_mb": round((total - avail) / 1024.0, 2),
    }


def max_rss_mb() -> Optional[float]:
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux retourne des KiB ; macOS des octets
        if platform.system() == "Darwin":
            return round(rss / (1024.0 * 1024.0), 3)
        return round(rss / 1024.0, 3)
    except ImportError:
        return None


class HardwareMonitor:
    """Lecteur de télémétrie matérielle adapté à RPi 4, RPi 5 (+ Hailo) et Jetson Orin."""

    def __init__(self) -> None:
        self.platform_info = detect_platform()
        self.target = self.platform_info["target"]
        self.thermal_zones = _discover_thermal_zones()
        self.gpu_freq_path = _discover_jetson_gpu_freq_path()
        self.cpu_freq_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"
        self.cpu_max_freq_path = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"
        self.has_vcgencmd = bool(self.platform_info["has_vcgencmd"])

        # Identifier les zones thermiques principales
        self._cpu_zone = self._pick_zone(["cpu-thermal", "cpu", "x86_pkg_temp", "soc0"])
        self._gpu_zone = self._pick_zone(["gpu-thermal", "gpu"])
        self._soc_zone = self._pick_zone(["soc0-thermal", "soc-thermal", "tj-thermal"])
        self._hailo_temp_paths = glob.glob("/sys/class/hailo_chardev/hailo*/temp")

    def _pick_zone(self, preferred: list[str]) -> Optional[str]:
        for key in preferred:
            for ztype, path in self.thermal_zones.items():
                if key in ztype:
                    return path
        if self.thermal_zones:
            return next(iter(self.thermal_zones.values()))
        return None

    def _read_temp_c(self, path: Optional[str]) -> Optional[float]:
        if not path:
            return None
        val = _read_int(path)
        if val is None:
            return None
        return round(val / 1000.0 if val > 200 else float(val), 2)

    def sample(self, include_subprocess: bool = True) -> Dict[str, Any]:
        """Retourne un instantané télémétrique léger."""
        cpu_temp = self._read_temp_c(self._cpu_zone)
        gpu_temp = self._read_temp_c(self._gpu_zone) if self._gpu_zone != self._cpu_zone else None
        soc_temp = self._read_temp_c(self._soc_zone)

        hailo_temp = None
        for hp in self._hailo_temp_paths:
            hailo_temp = self._read_temp_c(hp)
            if hailo_temp is not None:
                break

        cpu_freq_khz = _read_int(self.cpu_freq_path)
        cpu_max_khz = _read_int(self.cpu_max_freq_path)
        gpu_freq_hz = _read_int(self.gpu_freq_path) if self.gpu_freq_path else None

        cpu_freq_mhz = round(cpu_freq_khz / 1000.0, 1) if cpu_freq_khz is not None else None
        gpu_freq_mhz = round(gpu_freq_hz / 1e6, 1) if gpu_freq_hz is not None else None

        throttled_flag = 0
        throttled_hex = None
        if include_subprocess and self.has_vcgencmd:
            th = _parse_vcgencmd_throttled(_run_cmd(["vcgencmd", "get_throttled"], timeout=0.5))
            throttled_hex = th.get("raw")
            if th.get("throttled_now") or th.get("undervoltage_now") or th.get("arm_freq_capped_now"):
                throttled_flag = 1
        elif cpu_freq_khz is not None and cpu_max_khz is not None and cpu_max_khz > 0:
            # Heuristique générique (ex. Orin si fréquence < 80% du max sous charge thermique >= 85°C)
            if (cpu_temp or 0.0) >= 85.0 and cpu_freq_khz < 0.85 * cpu_max_khz:
                throttled_flag = 1

        mem = read_meminfo_mb()
        return {
            "cpu_temp_c": cpu_temp,
            "gpu_temp_c": gpu_temp,
            "soc_temp_c": soc_temp,
            "hailo_temp_c": hailo_temp,
            "cpu_freq_mhz": cpu_freq_mhz,
            "gpu_freq_mhz": gpu_freq_mhz,
            "throttled": throttled_flag,
            "throttled_hex": throttled_hex,
            "mem_used_mb": mem["mem_used_mb"],
            "rss_mb": max_rss_mb(),
        }


if __name__ == "__main__":
    import json

    mon = HardwareMonitor()
    print(json.dumps({"platform": mon.platform_info, "sample": mon.sample()}, indent=2))
