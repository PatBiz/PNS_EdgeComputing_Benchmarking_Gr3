#!/usr/bin/env python3
"""
run_benchmark.py - Orchestrateur du protocole de benchmark en 8 étapes.

Exécute automatiquement sur la cible courante (RPi 4, RPi 5, RPi 5 + Hailo, Jetson Orin) :
  1. Détection matérielle & vérification pré-vol
  2. Mesure P_idle (>= 60 s) si capteur sysfs disponible (ou valeur --p-idle externe)
  3. Évaluation de précision (mAP / Recall par distance) sur le jeu de test annoté
  4. Campagne randomisée (R répétitions) couvrant modèles, résolutions, précisions,
     modes séquentiel vs parallélisé (--pipelined), et scènes (0_ball, 1_ball, 100_balls)
  5. Génération d'un manifeste JSON pour `analyze_benchmark.py`

Exemple :
  python run_benchmark.py --config configs/benchmark_matrix.json --out-dir results/orin_run1
  python run_benchmark.py --config configs/benchmark_matrix.json --reps 2 --duration 15 --idle-duration 5  # test rapide
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

_BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

from eval_accuracy import evaluate
from hardware_monitor import HardwareMonitor, detect_platform
from power_logger import PowerRecorder


def wait_cooldown(hw: HardwareMonitor, target_temp_c: Optional[float], max_wait_s: float) -> None:
    if target_temp_c is None or max_wait_s <= 0:
        return
    t0 = time.monotonic()
    while time.monotonic() - t0 < max_wait_s:
        cur = hw.sample(include_subprocess=False).get("cpu_temp_c")
        if cur is None or cur <= target_temp_c:
            return
        time.sleep(2.0)


def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None) -> int:
    print(f"[CMD] {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, check=False)
    return proc.returncode


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=os.path.join(_BENCH_DIR, "configs", "benchmark_matrix.json"))
    p.add_argument(
        "--target",
        default="auto",
        help="Cible (auto, rpi4, rpi5, rpi5_hailo, jetson_orin)",
    )
    p.add_argument("--out-dir", default=None, help="Dossier de sortie (défaut: results/<target>_<ts>)")
    p.add_argument("--reps", type=int, default=5, help="Nombre de répétitions par config (défaut: 5)")
    p.add_argument("--duration", type=float, default=60.0, help="Durée par run en s (défaut: 60 s, 600 s pour endurance)")
    p.add_argument("--idle-duration", type=float, default=60.0, help="Durée mesure P_idle en s (défaut: 60 s)")
    p.add_argument("--p-idle", type=float, default=None, help="Forcer P_idle (W) si wattmètre externe")
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cooldown-margin-c", type=float, default=3.0)
    p.add_argument("--max-cooldown-s", type=float, default=45.0)
    p.add_argument("--skip-accuracy", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="Affiche le plan sans exécuter")
    args = p.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    plat = detect_platform()
    target = plat["target"] if args.target == "auto" else args.target
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join("results", f"{target}_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    hw = HardwareMonitor()
    baseline_temp = hw.sample(include_subprocess=False).get("cpu_temp_c")

    # Filtrer les configurations applicables à la cible (et dont le fichier modèle existe)
    entries = []
    for item in cfg.get("models", []):
        targets = item.get("targets", [])
        if target in targets or "all" in targets:
            if not os.path.exists(item["model"]) and not args.dry_run:
                print(f"[WARN] Modèle absent, ignoré : {item['model']} ({item['id']})")
                continue
            entries.append(item)

    if not entries:
        raise SystemExit(
            f"Aucune configuration valide pour target='{target}'. "
            "Vérifiez les chemins de modèles dans configs/benchmark_matrix.json (ou utilisez --dry-run)."
        )

    # 1) Mesure P_idle (>= 60 s)
    p_idle_w = args.p_idle if args.p_idle is not None else 0.0
    idle_info: Dict[str, Any] = {"source": "manual" if args.p_idle is not None else "none", "p_avg_w": p_idle_w}
    if args.p_idle is None and not args.dry_run and args.idle_duration > 0:
        idle_csv = os.path.join(out_dir, "p_idle.power.csv")
        rec = PowerRecorder(idle_csv, period_s=0.05)
        if rec.start():
            print(f"[STEP 1] Mesure P_idle pendant {args.idle_duration:.0f} s...")
            time.sleep(args.idle_duration)
            idle_info = rec.stop()
            idle_info["source"] = "sysfs"
            p_idle_w = float(idle_info.get("p_avg_w") or 0.0)
            with open(os.path.join(out_dir, "p_idle.json"), "w", encoding="utf-8") as pf:
                json.dump(idle_info, pf, indent=2)
        else:
            print("[INFO] Pas de capteur sysfs détecté pour P_idle (utilisez un wattmètre externe + power_logger.py).")

    # 2) Évaluation précision sur jeu de test annoté (test_dist)
    accuracy_results: Dict[str, Dict[str, Any]] = {}
    test_imgs = cfg.get("datasets", {}).get("test_images_dir")
    test_gt = cfg.get("datasets", {}).get("test_gt_json")
    if not args.skip_accuracy and test_imgs and test_gt and os.path.exists(test_imgs) and os.path.exists(test_gt):
        acc_dir = os.path.join(out_dir, "accuracy")
        os.makedirs(acc_dir, exist_ok=True)
        # Trier pour évaluer FP32 en premier afin de calculer delta_vs_fp32
        sorted_entries = sorted(entries, key=lambda x: (0 if x.get("precision") == "fp32" else 1, x["id"]))
        fp32_baselines: Dict[str, str] = {}

        for item in sorted_entries:
            eid = item["id"]
            csv_p = os.path.join(acc_dir, f"{eid}.csv")
            preds_p = os.path.join(acc_dir, f"{eid}.preds.jsonl")
            eval_p = os.path.join(acc_dir, f"{eid}.eval.json")
            cmd = [
                sys.executable, os.path.join(_BENCH_DIR, "detect_ball_bench.py"),
                "--backend", item["backend"],
                "--model", item["model"],
                "--source", test_imgs,
                "--imgsz", str(item["imgsz"]),
                "--warmup", "10",
                "--out", csv_p,
                "--save-preds", preds_p,
                "--check-ops",
            ]
            if item.get("half"):
                cmd.append("--half")
            if item.get("classes"):
                cmd.extend(["--classes"] + [str(c) for c in item["classes"]])
            if item.get("providers"):
                cmd.extend(["--providers", item["providers"]])

            if args.dry_run:
                print(f"[DRY-RUN ACC] {' '.join(cmd)}")
                continue

            rc = run_cmd(cmd)
            if rc == 0 and os.path.exists(preds_p):
                base_key = f"{item.get('family', 'model')}_{item['imgsz']}"
                base_path = fp32_baselines.get(base_key)
                rep = evaluate(preds_p, test_gt, baseline_path=base_path, meta_path=os.path.splitext(csv_p)[0] + ".meta.json")
                with open(eval_p, "w", encoding="utf-8") as ef:
                    json.dump(rep, ef, indent=2)
                accuracy_results[eid] = rep
                if item.get("precision") == "fp32" and base_key not in fp32_baselines:
                    fp32_baselines[base_key] = eval_p

    # 3) Planification randomisée des runs de performance & énergie
    scenes = cfg.get("scenes", {})
    jobs: List[Dict[str, Any]] = []
    for item in entries:
        modes = item.get("exec_modes", ["sequential", "pipelined"])
        scene_keys = item.get("scenes", ["1_ball"])
        for sc_key in scene_keys:
            sc_path = scenes.get(sc_key)
            if not sc_path or (not os.path.exists(sc_path) and not args.dry_run):
                print(f"[WARN] Scène '{sc_key}' introuvable ({sc_path}), ignorée.")
                continue
            for mode in modes:
                for rep_idx in range(1, args.reps + 1):
                    jobs.append(
                        {
                            "config": item,
                            "scene": sc_key,
                            "source": sc_path,
                            "mode": mode,
                            "rep": rep_idx,
                        }
                    )

    rng = random.Random(args.seed)
    rng.shuffle(jobs)

    runs_dir = os.path.join(out_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)
    run_records: List[Dict[str, Any]] = []

    print(f"[STEP 3] Exécution de {len(jobs)} runs (seed={args.seed}, reps={args.reps})...")
    for idx, job in enumerate(jobs, start=1):
        item = job["config"]
        run_name = f"{item['id']}__{job['scene']}__{job['mode']}__rep{job['rep']}"
        out_csv = os.path.join(runs_dir, f"{run_name}.csv")

        cmd = [
            sys.executable, os.path.join(_BENCH_DIR, "detect_ball_bench.py"),
            "--backend", item["backend"],
            "--model", item["model"],
            "--source", job["source"],
            "--imgsz", str(item["imgsz"]),
            "--warmup", str(args.warmup),
            "--duration", str(args.duration),
            "--loop",
            "--realtime",
            "--log-power",
            "--p-idle", str(p_idle_w),
            "--out", out_csv,
        ]
        if job["mode"] == "pipelined":
            cmd.append("--pipelined")
        if item.get("half"):
            cmd.append("--half")
        if item.get("classes"):
            cmd.extend(["--classes"] + [str(c) for c in item["classes"]])
        if item.get("providers"):
            cmd.extend(["--providers", item["providers"]])
        if idx == 1 or job["rep"] == 1:
            cmd.append("--check-ops")

        if args.dry_run:
            print(f"[DRY-RUN {idx}/{len(jobs)}] {' '.join(cmd)}")
            continue

        if baseline_temp is not None and idx > 1:
            wait_cooldown(hw, baseline_temp + args.cooldown_margin_c, args.max_cooldown_s)

        print(f"\n--- Run {idx}/{len(jobs)} : {run_name} ---")
        rc = run_cmd(cmd)
        run_records.append(
            {
                "run_name": run_name,
                "config_id": item["id"],
                "target": target,
                "family": item.get("family", "yolo26n"),
                "backend": item["backend"],
                "precision": item.get("precision", "fp32"),
                "imgsz": item["imgsz"],
                "power_mode": item.get("power_mode", plat.get("nvpmodel") or plat.get("cpu_governor") or "default"),
                "scene": job["scene"],
                "exec_mode": job["mode"],
                "rep": job["rep"],
                "returncode": rc,
                "csv": out_csv,
                "meta": os.path.splitext(out_csv)[0] + ".meta.json",
                "power_csv": os.path.splitext(out_csv)[0] + ".power.csv",
            }
        )

    manifest = {
        "target": target,
        "platform": plat,
        "seed": args.seed,
        "reps": args.reps,
        "duration_s": args.duration,
        "p_idle": idle_info,
        "accuracy": accuracy_results,
        "runs": run_records,
    }
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
    print(f"\n[DONE] Manifeste écrit : {manifest_path}")


if __name__ == "__main__":
    main()
