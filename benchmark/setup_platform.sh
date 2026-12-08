#!/usr/bin/env bash
# setup_platform.sh - Prépare la plateforme avant benchmark pour garantir la reproductibilité :
#   - Raspberry Pi 4 / Pi 5 : fixe le gouverneur CPU, vérifie vcgencmd get_throttled & Hailo
#   - NVIDIA Jetson Orin    : configure nvpmodel, jetson_clocks et vérifie les rails INA3221
#
# Usage :
#   sudo bash setup_platform.sh performance         # RPi gouverneur performance (ou ondemand)
#   sudo bash setup_platform.sh 0 --jetson-clocks   # Orin nvpmodel -m 0 + jetson_clocks

set -euo pipefail

MODE="${1:-performance}"
EXTRA="${2:-}"

MODEL_STR=""
if [ -r /proc/device-tree/model ]; then
  MODEL_STR="$(tr -d '\0' < /proc/device-tree/model)"
fi

echo "=== Plateforme détectée : ${MODEL_STR:-Inconnue} ==="

# Arrêt optionnel de services bruyants (ne pas échouer s'ils sont absents)
for svc in bluetooth cups avahi-daemon triggerhappy; do
  if systemctl is-active --quiet "$svc" 2>/dev/null; then
    echo "[SETUP] Arrêt service $svc"
    systemctl stop "$svc" || true
  fi
done

if [ -f /etc/nv_tegra_release ] || echo "$MODEL_STR" | grep -qi "jetson\|orin"; then
  echo ">>> Configuration NVIDIA Jetson Orin"
  if command -v nvpmodel >/dev/null 2>&1; then
    if [[ "$MODE" =~ ^[0-9]+$ ]]; then
      nvpmodel -m "$MODE"
    fi
    nvpmodel -q
  fi
  if [ "$EXTRA" = "--jetson-clocks" ] && command -v jetson_clocks >/dev/null 2>&1; then
    jetson_clocks
    echo "[OK] jetson_clocks activé"
  fi
  echo "[INFO] Rails INA3221 détectés :"
  ls -d /sys/bus/i2c/drivers/ina3221/*/hwmon/hwmon* 2>/dev/null || echo "  (aucun)"
else
  echo ">>> Configuration Raspberry Pi (CPU governor = $MODE)"
  for gov in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    if [ -w "$gov" ]; then
      echo "$MODE" > "$gov"
    fi
  done
  echo "[OK] Gouverneur actif : $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo N/A)"

  if command -v vcgencmd >/dev/null 2>&1; then
    echo "[INFO] État alimentation/throttling : $(vcgencmd get_throttled)"
    echo "[INFO] Température SoC : $(vcgencmd measure_temp)"
  fi
  if [ -e /dev/hailo0 ] || command -v hailortcli >/dev/null 2>&1; then
    echo "[INFO] Hailo détecté :"
    hailortcli fw-control identify 2>/dev/null || ls -l /dev/hailo* || true
  fi
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Vérification Python ==="
python3 "$SCRIPT_DIR/hardware_monitor.py"
