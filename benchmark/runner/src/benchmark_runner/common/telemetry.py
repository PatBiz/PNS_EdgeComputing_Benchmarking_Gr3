"""Télémétrie matérielle bas-coût (sysfs, /proc, vcgencmd)."""

from __future__ import annotations

import glob
import os
import platform
import re
import shutil
import subprocess
from typing import Any


def _read_str(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return f.read().strip("\x00 \t\r\n")
    except OSError:
        return None


def _read_int(path: str) -> int | None:
    s = _read_str(path)
    if s is None:
        return None
    try:
        return int(s)
    except ValueError:
        return None


def _read_float(path: str) -> float | None:
    s = _read_str(path)
    if s is None:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _run_cmd(cmd: list[str], timeout: float = 1.5) -> str | None:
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


def detect_platform() -> dict[str, Any]:
    """Identifie la cible matérielle (sans Hailo : hors périmètre)."""
    dt_model = (
        _read_str("/proc/device-tree/model")
        or _read_str("/sys/firmware/devicetree/base/model")
        or ""
    )
    low = dt_model.lower()
    is_jetson = (
        "jetson" in low
        or "orin" in low
        or os.path.exists("/etc/nv_tegra_release")
    )
    if is_jetson:
        target = "jetson_orin"
    elif "raspberry pi 5" in low:
        target = "rpi5"
    elif "raspberry pi 4" in low:
        target = "rpi4"
    elif "raspberry pi" in low:
        target = "rpi_other"
    else:
        target = f"generic_{platform.system().lower()}"

    info: dict[str, Any] = {
        "target": target,
        "device_tree_model": dt_model or None,
        "machine": platform.machine(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "node": platform.node(),
        "cpu_count": os.cpu_count(),
        "cpu_governor": _read_str("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        "has_vcgencmd": shutil.which("vcgencmd") is not None,
        "nvpmodel": None,
        "tegra_release": _read_str("/etc/nv_tegra_release"),
    }
    if target == "jetson_orin":
        nvp = _run_cmd(["nvpmodel", "-q"])
        if nvp:
            info["nvpmodel"] = " | ".join(
                line.strip() for line in nvp.splitlines() if line.strip()
            )
    return info


def read_meminfo_mb() -> dict[str, float | None]:
    content = _read_str("/proc/meminfo")
    if not content:
        return {"mem_total_mb": None, "mem_used_mb": None}
    vals: dict[str, int] = {}
    for line in content.splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            m = re.search(r"(\d+)", parts[1])
            if m:
                vals[parts[0].strip()] = int(m.group(1))
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable", vals.get("MemFree"))
    if total is None or avail is None:
        return {"mem_total_mb": None, "mem_used_mb": None}
    return {
        "mem_total_mb": round(total / 1024.0, 2),
        "mem_used_mb": round((total - avail) / 1024.0, 2),
    }


def max_rss_mb() -> float | None:
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return round(rss / (1024.0 * 1024.0), 3)
        return round(rss / 1024.0, 3)
    except ImportError:
        return None


class HardwareMonitor:
    """Échantillonne température, fréquence, throttling et RAM."""

    def __init__(self) -> None:
        self.platform_info = detect_platform()
        self.thermal_path, self.thermal_type = self._discover_thermal()
        self.cpu_freq_path = self._discover_cpu_freq()
        self.gpu_freq_path = self._discover_gpu_freq()

    @staticmethod
    def _discover_thermal() -> tuple[str | None, str | None]:
        for zdir in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
            typ = (_read_str(os.path.join(zdir, "type")) or "").lower()
            temp = os.path.join(zdir, "temp")
            if os.path.exists(temp) and any(
                k in typ for k in ("cpu", "soc", "thermal", "bcrm", "x86")
            ):
                return temp, typ
        for zdir in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
            temp = os.path.join(zdir, "temp")
            if os.path.exists(temp):
                return temp, (_read_str(os.path.join(zdir, "type")) or "unknown").lower()
        return None, None

    @staticmethod
    def _discover_cpu_freq() -> str | None:
        for p in (
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq",
            "/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_cur_freq",
        ):
            if os.path.exists(p):
                return p
        return None

    @staticmethod
    def _discover_gpu_freq() -> str | None:
        cands = (
            glob.glob("/sys/class/devfreq/*ga10b*/cur_freq")
            + glob.glob("/sys/class/devfreq/*gv11b*/cur_freq")
            + glob.glob("/sys/devices/platform/*.ga10b/devfreq/*/cur_freq")
            + glob.glob("/sys/devices/gpu.0/devfreq/*/cur_freq")
        )
        for p in cands:
            if os.path.exists(p):
                return p
        return None

    def _throttled_info(self) -> dict[str, Any]:
        raw = _run_cmd(["vcgencmd", "get_throttled"])
        if not raw or "=" not in raw:
            return {"throttled": 0, "soft_temp_limit_now": 0, "throttled_raw": None}
        try:
            val = int(raw.split("=", 1)[1].strip(), 16)
        except ValueError:
            return {"throttled": 0, "soft_temp_limit_now": 0, "throttled_raw": raw}
        return {
            "throttled": val,
            "soft_temp_limit_now": 1 if (val & (1 << 3)) else 0,
            "throttled_raw": hex(val),
        }

    def sample(self) -> dict[str, Any]:
        temp_c = None
        if self.thermal_path:
            raw = _read_int(self.thermal_path)
            if raw is not None:
                temp_c = raw / 1000.0
        cpu_mhz = None
        if self.cpu_freq_path:
            raw = _read_int(self.cpu_freq_path)
            if raw is not None:
                cpu_mhz = raw / 1000.0
        gpu_mhz = None
        if self.gpu_freq_path:
            raw = _read_int(self.gpu_freq_path)
            if raw is not None:
                gpu_mhz = raw / 1000.0
        thr = self._throttled_info()
        mem = read_meminfo_mb()
        return {
            "cpu_temp_c": temp_c,
            "gpu_freq_mhz": gpu_mhz,
            "cpu_freq_mhz": cpu_mhz,
            "throttled": thr["throttled"],
            "soft_temp_limit_now": thr["soft_temp_limit_now"],
            "throttled_raw": thr["throttled_raw"],
            "mem_used_mb": mem["mem_used_mb"],
            "mem_total_mb": mem["mem_total_mb"],
        }


# Conservé pour compatibilité avec d'éventuels imports directs.
def _read_float_compat(path: str) -> float | None:
    return _read_float(path)
