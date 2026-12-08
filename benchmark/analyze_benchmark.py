#!/usr/bin/env python3
"""
analyze_benchmark.py - Analyse statistique, abaques de décision et front de Pareto.

Peut agréger plusieurs dossiers de résultats (ex. RPi 4 + RPi 5 + Jetson Orin) pour
produire les tableaux médiane/IQR, le filtrage de faisabilité (< 200 ms, Recall >= 90 %),
le front de Pareto (Latence × Énergie × Précision) et les 7 abaques du protocole.

Usage :
  python analyze_benchmark.py --results results/rpi4_* results/rpi5_* results/jetson_orin_* --out-dir report_analysis
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _percentile(arr: np.ndarray, q: float) -> Optional[float]:
    if len(arr) == 0:
        return None
    return float(np.percentile(arr, q))


def _iqr(arr: np.ndarray) -> Optional[float]:
    if len(arr) == 0:
        return None
    return float(np.percentile(arr, 75) - np.percentile(arr, 25))


def _median_iqr(vals: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    clean = np.array([v for v in vals if v is not None], dtype=np.float64)
    if len(clean) == 0:
        return None, None
    return float(np.median(clean)), float(np.percentile(clean, 75) - np.percentile(clean, 25))


def parse_run(run_rec: Dict[str, Any], accuracy_map: Dict[str, Any], p_idle_fallback: float) -> Optional[Dict[str, Any]]:
    csv_path = run_rec.get("csv")
    meta_path = run_rec.get("meta")
    if not csv_path or not os.path.exists(csv_path):
        return None

    meta: Dict[str, Any] = {}
    if meta_path and os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as mf:
            meta = json.load(mf)

    cap_ms, pre_ms, inf_ms, post_ms, pipe_ms, total_ms, temps = [], [], [], [], [], [], []
    with open(csv_path, "r", encoding="utf-8") as cf:
        reader = csv.DictReader(cf)
        for row in reader:
            try:
                cap_ms.append(float(row["cap_ms"]))
                pre_ms.append(float(row["pre_ms"]))
                inf_ms.append(float(row["inf_ms"]))
                post_ms.append(float(row["post_ms"]))
                pipe_ms.append(float(row["pipeline_ms"]))
                total_ms.append(float(row["frame_total_ms"]))
                if row.get("cpu_temp_c"):
                    temps.append(float(row["cpu_temp_c"]))
            except (KeyError, ValueError):
                continue

    arr_pipe = np.asarray(pipe_ms, dtype=np.float64)
    arr_tot = np.asarray(total_ms, dtype=np.float64)
    arr_cap = np.asarray(cap_ms, dtype=np.float64)
    arr_pre = np.asarray(pre_ms, dtype=np.float64)
    arr_inf = np.asarray(inf_ms, dtype=np.float64)
    arr_post = np.asarray(post_ms, dtype=np.float64)

    summ = meta.get("summary", {})
    pwr = meta.get("power", {})
    op_cov = meta.get("op_coverage") or {}
    acc = accuracy_map.get(run_rec.get("config_id", ""), {})

    p_avg = pwr.get("p_avg_w")
    p_peak = pwr.get("p_peak_w")
    p_idle = pwr.get("p_idle_w", p_idle_fallback)
    e_inf = pwr.get("e_inf_mj")
    e_useful = pwr.get("e_useful_mj")

    return {
        "run_name": run_rec.get("run_name"),
        "config_id": run_rec.get("config_id"),
        "target": run_rec.get("target"),
        "family": run_rec.get("family"),
        "backend": run_rec.get("backend"),
        "precision": run_rec.get("precision"),
        "imgsz": run_rec.get("imgsz"),
        "power_mode": run_rec.get("power_mode"),
        "scene": run_rec.get("scene"),
        "exec_mode": run_rec.get("exec_mode"),
        "rep": run_rec.get("rep"),
        "frames": summ.get("frames", len(arr_pipe)),
        "fps": summ.get("fps"),
        "dropped_pct": summ.get("dropped_pct", 0.0),
        "load_compile_ms": meta.get("timing", {}).get("load_compile_ms"),
        "max_rss_mb": summ.get("max_rss_mb") if summ.get("max_rss_mb") != "" else None,
        "cap_p50_ms": _percentile(arr_cap, 50),
        "pre_p50_ms": _percentile(arr_pre, 50),
        "inf_p50_ms": _percentile(arr_inf, 50),
        "post_p50_ms": _percentile(arr_post, 50),
        "pipeline_p50_ms": _percentile(arr_pipe, 50),
        "pipeline_p95_ms": _percentile(arr_pipe, 95),
        "pipeline_p99_ms": _percentile(arr_pipe, 99),
        "pipeline_iqr_ms": _iqr(arr_pipe),
        "frame_total_p95_ms": _percentile(arr_tot, 95),
        "temp_peak_c": max(temps) if temps else None,
        "throttled_hits": summ.get("throttled_telemetry_hits", 0),
        "p_idle_w": p_idle,
        "p_avg_w": p_avg,
        "p_peak_w": p_peak,
        "e_inf_mj": e_inf,
        "e_useful_mj": e_useful,
        "recall": acc.get("recall"),
        "precision_acc": acc.get("precision"),
        "map50": acc.get("map50"),
        "map50_95": acc.get("map50_95"),
        "delta_map50_vs_fp32": acc.get("delta_map50_vs_fp32"),
        "recall_by_distance": acc.get("recall_by_distance", {}),
        "op_coverage_pct": op_cov.get("coverage_pct"),
        "cpu_fallback_nodes": op_cov.get("cpu_fallback_nodes"),
        "_raw_pipe_ms": arr_pipe,
        "_csv_path": csv_path,
    }


def compute_pareto(groups: List[Dict[str, Any]]) -> List[str]:
    """Identifie les configurations non dominées (min pipeline_p95, min e_inf [si dispo], max map50 [si dispo])."""
    pareto_keys: List[str] = []
    candidates = [g for g in groups if g.get("feasible") and g.get("pipeline_p95_med") is not None]
    for a in candidates:
        dominated = False
        for b in candidates:
            if a["group_key"] == b["group_key"]:
                continue
            lat_ok = b["pipeline_p95_med"] <= a["pipeline_p95_med"]
            eng_ok = (
                True
                if (a.get("e_inf_med") is None or b.get("e_inf_med") is None)
                else b["e_inf_med"] <= a["e_inf_med"]
            )
            acc_ok = (
                True
                if (a.get("map50") is None or b.get("map50") is None)
                else b["map50"] >= a["map50"]
            )
            strictly_better = (
                b["pipeline_p95_med"] < a["pipeline_p95_med"]
                or (a.get("e_inf_med") is not None and b.get("e_inf_med") is not None and b["e_inf_med"] < a["e_inf_med"])
                or (a.get("map50") is not None and b.get("map50") is not None and b["map50"] > a["map50"])
            )
            if lat_ok and eng_ok and acc_ok and strictly_better:
                dominated = True
                break
        if not dominated:
            pareto_keys.append(a["group_key"])
    return pareto_keys


def generate_plots(runs: List[Dict[str, Any]], groups: List[Dict[str, Any]], out_dir: str, deadline_ms: float) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib indisponible : graphiques ignorés (tableaux CSV/MD générés).")
        return

    # 1) CDF de latence (scène 1_ball, mode sequential vs pipelined)
    fig, ax = plt.subplots(figsize=(9, 5))
    seen = set()
    for r in runs:
        if r["scene"] != "1_ball" or len(r["_raw_pipe_ms"]) == 0:
            continue
        lbl = f"{r['target']} | {r['config_id']} | {r['exec_mode']}"
        if lbl in seen:
            continue
        seen.add(lbl)
        vals = np.sort(r["_raw_pipe_ms"])
        y = np.arange(1, len(vals) + 1) / len(vals)
        ax.plot(vals, y, label=lbl)
    ax.axvline(deadline_ms, color="red", linestyle="--", linewidth=1.5, label=f"Seuil {deadline_ms:.0f} ms")
    ax.set_xlabel("Latence pipeline (ms)")
    ax.set_ylabel("CDF")
    ax.set_title("Abaque 1 - Distribution (CDF) de la latence pipeline")
    ax.grid(True, alpha=0.3)
    if seen:
        ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "abaque1_latency_cdf.png"), dpi=150)
    plt.close(fig)

    # 2) Latence p95 vs résolution (320 / 640)
    fig, ax = plt.subplots(figsize=(8, 5))
    by_series: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for g in groups:
        if g["scene"] == "1_ball" and g["pipeline_p95_med"] is not None:
            skey = f"{g['target']} | {g['backend']} | {g['precision']} | {g['exec_mode']}"
            by_series[skey].append((int(g["imgsz"]), float(g["pipeline_p95_med"])))
    for skey, pts in sorted(by_series.items()):
        pts.sort(key=lambda x: x[0])
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=skey)
    ax.axhline(deadline_ms, color="red", linestyle="--", linewidth=1.5, label=f"Budget {deadline_ms:.0f} ms")
    ax.set_xlabel("Résolution d'entrée (imgsz)")
    ax.set_ylabel("Latence pipeline p95 (ms)")
    ax.set_title("Abaque 2 - Latence p95 en fonction de la résolution")
    ax.grid(True, alpha=0.3)
    if by_series:
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "abaque2_p95_vs_resolution.png"), dpi=150)
    plt.close(fig)

    # 3) Recall vs Distance (0.5 - 2.0 m)
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted_dist = False
    seen_acc = set()
    for r in runs:
        rbd = r.get("recall_by_distance") or {}
        if not rbd or r["config_id"] in seen_acc:
            continue
        seen_acc.add(r["config_id"])
        pts = sorted((float(k.rstrip("m")), float(v)) for k, v in rbd.items())
        ax.plot([p[0] for p in pts], [p[1] * 100.0 for p in pts], marker="s", label=f"{r['target']} | {r['config_id']}")
        plotted_dist = True
    if plotted_dist:
        ax.axhline(90.0, color="red", linestyle="--", label="Seuil Recall 90 %")
        ax.set_xlabel("Distance balle (m)")
        ax.set_ylabel("Recall (%)")
        ax.set_title("Abaque 3 - Recall en fonction de la distance")
        ax.set_ylim(0, 105)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "abaque3_recall_vs_distance.png"), dpi=150)
    plt.close(fig)

    # 4) Stabilité thermique : FPS & Température au fil du temps (run le plus long)
    if runs:
        longest = max(runs, key=lambda x: x.get("frames", 0))
        t_s, fps_inst, temp_c = [], [], []
        with open(longest["_csv_path"], "r", encoding="utf-8") as cf:
            reader = csv.DictReader(cf)
            t0 = None
            for row in reader:
                try:
                    tp = float(row["t_post_end_ns"])
                    if t0 is None:
                        t0 = tp
                    t_s.append((tp - t0) / 1e9)
                    inter = float(row["inter_det_ms"]) if row.get("inter_det_ms") else float(row["pipeline_ms"])
                    fps_inst.append(1000.0 / max(0.1, inter))
                    temp_c.append(float(row["cpu_temp_c"]) if row.get("cpu_temp_c") else np.nan)
                except (KeyError, ValueError):
                    continue
        if len(t_s) > 5:
            fig, ax1 = plt.subplots(figsize=(9, 4.5))
            ax1.plot(t_s, fps_inst, color="tab:blue", alpha=0.6, label="FPS instantané")
            ax1.set_xlabel("Temps (s)")
            ax1.set_ylabel("FPS", color="tab:blue")
            ax2 = ax1.twinx()
            ax2.plot(t_s, temp_c, color="tab:red", linewidth=1.5, label="Température CPU (°C)")
            ax2.set_ylabel("Température (°C)", color="tab:red")
            ax1.set_title(f"Abaque 4 - Stabilité thermique : {longest['run_name']}")
            ax1.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, "abaque4_thermal_throttling.png"), dpi=150)
            plt.close(fig)

    # 5) Décomposition par étage (cap, pre, inf, post)
    seq_groups = [g for g in groups if g["scene"] == "1_ball"]
    if seq_groups:
        fig, ax = plt.subplots(figsize=(10, 5))
        labels = [f"{g['target']}\n{g['config_id']}\n({g['exec_mode'][:3]})" for g in seq_groups]
        x = np.arange(len(seq_groups))
        cap = np.array([g["cap_p50_med"] or 0.0 for g in seq_groups])
        pre = np.array([g["pre_p50_med"] or 0.0 for g in seq_groups])
        inf = np.array([g["inf_p50_med"] or 0.0 for g in seq_groups])
        post = np.array([g["post_p50_med"] or 0.0 for g in seq_groups])
        ax.bar(x, cap, label="Capture")
        ax.bar(x, pre, bottom=cap, label="Prétraitement")
        ax.bar(x, inf, bottom=cap + pre, label="Inférence")
        ax.bar(x, post, bottom=cap + pre + inf, label="Post-traitement")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7, rotation=25, ha="right")
        ax.set_ylabel("Latence médiane p50 (ms)")
        ax.set_title("Abaque 5 - Décomposition par étage & impact du pipelining")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "abaque5_stage_breakdown.png"), dpi=150)
        plt.close(fig)

    # 6) Comparaison 0 balle vs 100 balles
    pairs: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for g in groups:
        if g["scene"] in ("0_ball", "100_balls"):
            k = f"{g['target']} | {g['config_id']} | {g['exec_mode']}"
            pairs[k][g["scene"]] = g
    complete_pairs = [(k, v) for k, v in pairs.items() if "0_ball" in v and "100_balls" in v]
    if complete_pairs:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(complete_pairs))
        w = 0.35
        v0 = [v["0_ball"]["post_p50_med"] or 0.0 for _, v in complete_pairs]
        v100 = [v["100_balls"]["post_p50_med"] or 0.0 for _, v in complete_pairs]
        ax.bar(x - w / 2, v0, w, label="0 balle (post_ms p50)")
        ax.bar(x + w / 2, v100, w, label="100 balles (post_ms p50)")
        ax.set_xticks(x)
        ax.set_xticklabels([k for k, _ in complete_pairs], fontsize=7, rotation=20, ha="right")
        ax.set_ylabel("Post-traitement / NMS p50 (ms)")
        ax.set_title("Abaque 6 - Impact charge scène : 0 balle vs 100 balles")
        ax.legend()
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "abaque6_0_vs_100_balls.png"), dpi=150)
        plt.close(fig)

    # 7) Front de Pareto Latence p95 x Énergie x Précision
    pts_p = [g for g in groups if g["pipeline_p95_med"] is not None and g["e_inf_med"] is not None]
    if pts_p:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        xs = [g["pipeline_p95_med"] for g in pts_p]
        ys = [g["e_inf_med"] for g in pts_p]
        cs = [(g["map50"] * 100.0) if g.get("map50") is not None else 50.0 for g in pts_p]
        sc = ax.scatter(xs, ys, c=cs, cmap="viridis", s=80, edgecolors="black")
        plt.colorbar(sc, ax=ax, label="mAP@50 (%)")
        for g in pts_p:
            tag = f"{g['target']}:{g['config_id']}" + (" ★" if g.get("pareto_optimal") else "")
            ax.annotate(tag, (g["pipeline_p95_med"], g["e_inf_med"]), fontsize=7, xytext=(4, 4), textcoords="offset points")
        ax.axvline(deadline_ms, color="red", linestyle="--", label=f"Seuil {deadline_ms:.0f} ms")
        ax.set_xlabel("Latence pipeline p95 (ms)")
        ax.set_ylabel("Énergie par inférence E_inf (mJ)")
        ax.set_title("Abaque 7 - Front de Pareto (Latence × Énergie × Précision)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "abaque7_pareto_front.png"), dpi=150)
        plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", nargs="+", required=True, help="Dossiers contenant manifest.json (globs supportés)")
    p.add_argument("--out-dir", default="analysis_out")
    p.add_argument("--deadline-ms", type=float, default=200.0)
    p.add_argument("--min-recall", type=float, default=0.90)
    p.add_argument("--max-drop-pct", type=float, default=5.0)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    dirs: List[str] = []
    for pat in args.results:
        matched = glob.glob(pat)
        dirs.extend(matched if matched else [pat])

    all_runs: List[Dict[str, Any]] = []
    for d in sorted(set(dirs)):
        mpath = os.path.join(d, "manifest.json")
        if not os.path.exists(mpath):
            print(f"[WARN] manifest.json absent dans {d}")
            continue
        with open(mpath, "r", encoding="utf-8") as mf:
            manifest = json.load(mf)
        p_idle = float(manifest.get("p_idle", {}).get("p_avg_w") or 0.0)
        acc_map = manifest.get("accuracy", {})
        for rr in manifest.get("runs", []):
            parsed = parse_run(rr, acc_map, p_idle)
            if parsed is not None:
                all_runs.append(parsed)

    if not all_runs:
        raise SystemExit("Aucun run exploitable trouvé dans les dossiers fournis.")

    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_runs:
        gk = f"{r['target']}__{r['config_id']}__{r['scene']}__{r['exec_mode']}"
        grouped[gk].append(r)

    summary_groups: List[Dict[str, Any]] = []
    for gk, items in sorted(grouped.items()):
        ref = items[0]
        p50_m, p50_iqr = _median_iqr([x["pipeline_p50_ms"] for x in items])
        p95_m, p95_iqr = _median_iqr([x["pipeline_p95_ms"] for x in items])
        p99_m, _ = _median_iqr([x["pipeline_p99_ms"] for x in items])
        fps_m, fps_iqr = _median_iqr([x["fps"] for x in items])
        drop_m, _ = _median_iqr([x["dropped_pct"] for x in items])
        pavg_m, _ = _median_iqr([x["p_avg_w"] for x in items])
        einf_m, einf_iqr = _median_iqr([x["e_inf_mj"] for x in items])
        euse_m, _ = _median_iqr([x["e_useful_mj"] for x in items])
        cap_m, _ = _median_iqr([x["cap_p50_ms"] for x in items])
        pre_m, _ = _median_iqr([x["pre_p50_ms"] for x in items])
        inf_m, _ = _median_iqr([x["inf_p50_ms"] for x in items])
        post_m, _ = _median_iqr([x["post_p50_ms"] for x in items])
        rss_m, _ = _median_iqr([x["max_rss_mb"] for x in items])
        temp_m, _ = _median_iqr([x["temp_peak_c"] for x in items])

        rec = ref.get("recall")
        feasible = (
            (p95_m is not None and p95_m <= args.deadline_ms)
            and (drop_m is None or drop_m <= args.max_drop_pct)
            and (rec is None or rec >= args.min_recall)
        )

        summary_groups.append(
            {
                "group_key": gk,
                "target": ref["target"],
                "config_id": ref["config_id"],
                "backend": ref["backend"],
                "precision": ref["precision"],
                "imgsz": ref["imgsz"],
                "power_mode": ref["power_mode"],
                "scene": ref["scene"],
                "exec_mode": ref["exec_mode"],
                "reps": len(items),
                "cap_p50_med": round(cap_m, 3) if cap_m is not None else None,
                "pre_p50_med": round(pre_m, 3) if pre_m is not None else None,
                "inf_p50_med": round(inf_m, 3) if inf_m is not None else None,
                "post_p50_med": round(post_m, 3) if post_m is not None else None,
                "pipeline_p50_med": round(p50_m, 3) if p50_m is not None else None,
                "pipeline_p50_iqr": round(p50_iqr, 3) if p50_iqr is not None else None,
                "pipeline_p95_med": round(p95_m, 3) if p95_m is not None else None,
                "pipeline_p95_iqr": round(p95_iqr, 3) if p95_iqr is not None else None,
                "pipeline_p99_med": round(p99_m, 3) if p99_m is not None else None,
                "fps_med": round(fps_m, 2) if fps_m is not None else None,
                "fps_iqr": round(fps_iqr, 2) if fps_iqr is not None else None,
                "dropped_pct_med": round(drop_m, 2) if drop_m is not None else None,
                "p_avg_w_med": round(pavg_m, 3) if pavg_m is not None else None,
                "e_inf_med": round(einf_m, 3) if einf_m is not None else None,
                "e_inf_iqr": round(einf_iqr, 3) if einf_iqr is not None else None,
                "e_useful_med": round(euse_m, 3) if euse_m is not None else None,
                "max_rss_mb_med": round(rss_m, 1) if rss_m is not None else None,
                "temp_peak_c_med": round(temp_m, 1) if temp_m is not None else None,
                "recall": rec,
                "map50": ref.get("map50"),
                "delta_map50_vs_fp32": ref.get("delta_map50_vs_fp32"),
                "op_coverage_pct": ref.get("op_coverage_pct"),
                "cpu_fallback_nodes": ref.get("cpu_fallback_nodes"),
                "feasible": feasible,
                "pareto_optimal": False,
            }
        )

    pareto_keys = set(compute_pareto(summary_groups))
    for g in summary_groups:
        g["pareto_optimal"] = g["group_key"] in pareto_keys

    # Export CSV
    csv_out = os.path.join(args.out_dir, "summary.csv")
    if summary_groups:
        cols = list(summary_groups[0].keys())
        with open(csv_out, "w", newline="", encoding="utf-8") as cf:
            w = csv.DictWriter(cf, fieldnames=cols)
            w.writeheader()
            w.writerows(summary_groups)

    # Export JSON
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as jf:
        json.dump(summary_groups, jf, indent=2)

    # Export Markdown prêt pour le rapport
    md_lines = [
        "# Synthèse du Benchmark Edge AI (Médiane / IQR)\n",
        f"Critères de faisabilité : `p95 <= {args.deadline_ms} ms`, `Recall >= {args.min_recall*100:.0f}%`, `Drop <= {args.max_drop_pct}%`\n",
        "| Cible | Config | Scène | Mode | p50 (ms) | p95 (ms) [IQR] | FPS | P_avg (W) | E_inf (mJ) | mAP@50 | Recall | Faisable | Pareto |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ]
    for g in summary_groups:
        md_lines.append(
            f"| {g['target']} | {g['config_id']} | {g['scene']} | {g['exec_mode']} | "
            f"{g['pipeline_p50_med']} | {g['pipeline_p95_med']} [{g['pipeline_p95_iqr']}] | "
            f"{g['fps_med']} | {g['p_avg_w_med']} | {g['e_inf_med']} | "
            f"{g['map50']} | {g['recall']} | "
            f"{'OK' if g['feasible'] else 'NON'} | {'★' if g['pareto_optimal'] else ''} |"
        )
    with open(os.path.join(args.out_dir, "summary.md"), "w", encoding="utf-8") as mf:
        mf.write("\n".join(md_lines) + "\n")

    generate_plots(all_runs, summary_groups, args.out_dir, args.deadline_ms)
    print(f"[DONE] Analyse générée dans {args.out_dir} ({len(summary_groups)} configurations agrégées)")


if __name__ == "__main__":
    main()
