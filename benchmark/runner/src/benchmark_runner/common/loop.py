"""Boucle commune d'exécution d'un job de benchmark sur une cible."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from .job import Job, load_job
from .platform import NotFeasibleError, PlatformAdapter
from .power import PowerRecorder
from .results import RunResults, write_result_and_meta
from .warmup import WarmupStabilizer


def _run(
    job: Job,
    out_dir: str,
    adapter: PlatformAdapter,
    meta: dict[str, Any],
) -> tuple[str, str | None, dict[str, Any]]:
    from to_benchmark.backends import BackendUnavailableError
    from to_benchmark.config import ProgramConfig
    from to_benchmark.pipeline import Pipeline
    from to_benchmark.sources import Source

    repo_root = Path(job.raw.get("repo_root") or Path.cwd()).resolve()
    source_path = Path(job.source_dir)
    if not source_path.is_absolute():
        source_path = repo_root / source_path

    telemetry = None
    power_recorder: PowerRecorder | None = None
    power_info: dict[str, Any] = {"available": False}
    src = None
    pipeline = None
    results = None

    try:
        if not source_path.exists():
            raise NotFeasibleError(f"Source introuvable : {source_path}")

        telemetry = adapter.telemetry()
        meta["platform_info"] = telemetry.platform_info
        meta.setdefault("clock", {})
        meta["clock"]["run_start_perf_ns"] = time.perf_counter_ns()
        meta["clock"]["run_start_unix_ns"] = time.time_ns()

        if job.opt("log_power"):
            power_csv = str(Path(out_dir) / "power.csv")
            power_recorder = PowerRecorder(power_csv, float(job.opt("power_period_s")))
            if power_recorder.start():
                power_info = {"available": True, "csv": power_csv}

        src = Source(str(source_path), preload_ram=True)
        program = ProgramConfig.from_dict(job.raw["program"])
        pipeline = Pipeline(program, repo_root=repo_root)
        meta.update(pipeline.metadata())

        results = RunResults(
            out_dir, save_predictions=bool(job.opt("save_predictions"))
        )
        tel_period = float(job.opt("telemetry_period_s"))
        deadline_ms = float(job.opt("deadline_ms"))
        tel = telemetry.sample()
        tel_written = time.perf_counter()
        results.write_telemetry("start", tel)

        # Pause au repos optionnelle avant le warmup.
        idle_s = float(job.opt("idle_duration_s") or 0.0)
        if idle_s > 0:
            idle_end = time.perf_counter() + idle_s
            while time.perf_counter() < idle_end:
                time.sleep(
                    min(tel_period, max(0.01, idle_end - time.perf_counter()))
                )
                tel = telemetry.sample()
                results.write_telemetry("idle", tel)

        warmup_min_iters = int(job.opt("warmup_min_iters"))
        warmup_max_s = float(job.opt("warmup_max_s"))
        require_stable = bool(job.opt("warmup_require_60s_stable"))
        duration_s = float(job.opt("duration_s"))
        stabilizer = WarmupStabilizer(window_s=60.0)
        execution_mode = str(job.opt("execution_mode") or "sequential")
        if execution_mode not in {"sequential", "pipelined"}:
            raise NotFeasibleError(
                f"execution_mode inconnu : {execution_mode!r} "
                "(attendu : 'sequential' ou 'pipelined')"
            )

        state: dict[str, Any] = {
            "warmup_done": False,
            "warmup_frames": 0,
            "measure_frames": 0,
            "useful_frames": 0,
            "confirmed_measure": 0,
            "idx": 0,
            "tel": tel,
            "tel_written": tel_written,
            "t_warmup_start_ns": time.perf_counter_ns(),
            "t_measure_start_ns": None,
            "dropped": 0,
        }
        meta["clock"]["warmup_start_perf_ns"] = state["t_warmup_start_ns"]

        def handle_result(
            res,
            source_name: str,
            video_ms: float,
            dropped_snapshot: int,
        ) -> bool:
            """Enregistre un résultat ; retourne True si la mesure doit s'arrêter."""
            now_perf = time.perf_counter()
            if now_perf - state["tel_written"] >= tel_period:
                state["tel"] = telemetry.sample()
                state["tel_written"] = now_perf
                phase = "measure" if state["warmup_done"] else "warmup"
                results.write_telemetry(phase, state["tel"])
            tel_snapshot = state["tel"]
            state["idx"] += 1
            if not state["warmup_done"]:
                state["warmup_frames"] += 1
                results.write_frame(
                    frame=state["idx"],
                    phase="warmup",
                    source_name=source_name,
                    video_ms=video_ms,
                    result=res,
                    dropped=dropped_snapshot,
                    tel=tel_snapshot,
                )
                elapsed = now_perf - state["t_warmup_start_ns"] / 1e9
                stable = stabilizer.update(
                    elapsed,
                    tel_snapshot.get("cpu_temp_c"),
                    state["warmup_frames"],
                    int(tel_snapshot.get("soft_temp_limit_now") or 0),
                )
                if state["warmup_frames"] >= warmup_min_iters and (
                    not require_stable or stable or elapsed >= warmup_max_s
                ):
                    state["warmup_done"] = True
                    state["t_measure_start_ns"] = time.perf_counter_ns()
                    meta["clock"]["measure_start_perf_ns"] = state[
                        "t_measure_start_ns"
                    ]
                return False

            state["measure_frames"] += 1
            state["confirmed_measure"] += res.confirmed
            if res.pipeline_ms <= deadline_ms:
                state["useful_frames"] += 1
            results.write_frame(
                frame=state["idx"],
                phase="measure",
                source_name=source_name,
                video_ms=video_ms,
                result=res,
                dropped=dropped_snapshot,
                tel=tel_snapshot,
            )
            if duration_s <= 0:
                return False
            return (time.perf_counter() - state["t_measure_start_ns"] / 1e9) >= duration_s

        if execution_mode == "sequential":
            source_exhausted = False
            while True:
                ok, frame, video_ms = src.read()
                if not ok or frame is None:
                    if not state["warmup_done"]:
                        src.rewind()
                        continue
                    if duration_s > 0:
                        src.rewind()
                        continue
                    source_exhausted = True
                if source_exhausted:
                    break
                if frame is None:
                    continue
                source_name = src.current_name
                t1_ns = time.perf_counter_ns()
                res = pipeline.process_frame(frame, t1_ns)
                should_stop = handle_result(
                    res, source_name, video_ms, state["dropped"]
                )
                if should_stop:
                    break
        else:
            # Mode pipeliné optionnel : pré-processing et inférence dans des
            # threads séparés, post-traitement sur le thread principal.
            source_len = len(src.ram_frames) if src.ram_frames is not None else None
            if source_len is None:
                raise NotFeasibleError(
                    "Le mode pipeliné exige une source préchargée en RAM"
                )
            stop_event = threading.Event()
            q_pre: queue.Queue[Any] = queue.Queue(maxsize=1)
            q_post: queue.Queue[Any] = queue.Queue(maxsize=1)
            dropped_lock = threading.Lock()

            def producer() -> None:
                while not stop_event.is_set():
                    ok_f, fr, vms = src.read()
                    if not ok_f or fr is None:
                        src.rewind()
                        continue
                    sname = src.current_name
                    t1_ns = time.perf_counter_ns()
                    prepared = pipeline.prepare(fr, t1_ns)
                    item = (sname, vms, prepared)
                    while not stop_event.is_set():
                        try:
                            q_pre.put(item, timeout=0.05)
                            break
                        except queue.Full:
                            # Politique « dernière image » : on jette l'ancienne.
                            try:
                                q_pre.get_nowait()
                                with dropped_lock:
                                    state["dropped"] += 1
                            except queue.Empty:
                                pass

            def inferer() -> None:
                while not stop_event.is_set():
                    try:
                        item = q_pre.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    sname, vms, prepared = item
                    raw, t_inf_end_ns = pipeline.infer(prepared)
                    out_item = (sname, vms, prepared, raw, t_inf_end_ns)
                    while not stop_event.is_set():
                        try:
                            q_post.put(out_item, timeout=0.05)
                            break
                        except queue.Full:
                            continue

            th_prod = threading.Thread(target=producer, daemon=True)
            th_inf = threading.Thread(target=inferer, daemon=True)
            th_prod.start()
            th_inf.start()
            try:
                while not stop_event.is_set():
                    try:
                        sname, vms, prepared, raw, t_inf_end_ns = q_post.get(
                            timeout=0.1
                        )
                    except queue.Empty:
                        if (
                            duration_s > 0
                            and state["t_measure_start_ns"] is not None
                            and time.perf_counter()
                            - state["t_measure_start_ns"] / 1e9
                            >= duration_s
                        ):
                            break
                        continue
                    res = pipeline.finalize(prepared, raw, t_inf_end_ns)
                    with dropped_lock:
                        dropped_snapshot = state["dropped"]
                    should_stop = handle_result(
                        res, sname, vms, dropped_snapshot
                    )
                    if should_stop:
                        stop_event.set()
                        break
                    if (
                        state["warmup_done"]
                        and duration_s <= 0
                        and state["measure_frames"] >= source_len
                    ):
                        stop_event.set()
                        break
            finally:
                stop_event.set()
                th_prod.join(timeout=3.0)
                th_inf.join(timeout=3.0)

        t_end_ns = time.perf_counter_ns()
        meta["clock"]["measure_end_perf_ns"] = t_end_ns
        meta["clock"]["run_end_unix_ns"] = time.time_ns()
        measure_start_ns = state["t_measure_start_ns"] or state["t_warmup_start_ns"]
        elapsed_measure = max(1e-9, (t_end_ns - measure_start_ns) / 1e9)
        dropped = int(state["dropped"])
        measure_frames = int(state["measure_frames"])
        summary = {
            "execution_mode": execution_mode,
            "warmup_frames": int(state["warmup_frames"]),
            "measure_frames": measure_frames,
            "dropped": dropped,
            "dropped_pct": round(
                100.0 * dropped / max(1, measure_frames + dropped), 3
            ),
            "useful_frames_within_deadline": int(state["useful_frames"]),
            "deadline_ms": deadline_ms,
            "elapsed_measure_s": round(elapsed_measure, 4),
            "fps": round(measure_frames / elapsed_measure, 3),
            "confirmed_measure": int(state["confirmed_measure"]),
            "source": str(source_path),
            "duration_s": duration_s,
            "warmup_require_60s_stable": require_stable,
        }
        return "ok", None, {"summary": summary, "power": power_info}
    except (NotFeasibleError, BackendUnavailableError) as exc:
        return "not_feasible", str(exc), {"power": power_info}
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        return "error", f"{type(exc).__name__}: {exc}", {"power": power_info}
    finally:
        if results is not None:
            results.close()
        if pipeline is not None:
            pipeline.close()
        if src is not None:
            src.close()
        if power_recorder is not None and power_info.get("available"):
            power_recorder.stop()
        meta["power"] = power_info



def _worker_python(repo_root: Path) -> Path:
    override = os.environ.get("TO_BENCHMARK_PYTHON")
    if override:
        return Path(override)
    return repo_root / "benchmark" / "to_benchmark" / ".venv" / "bin" / "python"


def _result_status(run_dir: Path) -> str | None:
    path = run_dir / "result.json"
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return str(json.load(f).get("status") or "error")
    except (OSError, ValueError):
        return "error"


def run_job(
    job_path: str,
    out_dir: str,
    adapter: PlatformAdapter,
    *,
    execution_mode_override: str | None = None,
) -> int:
    """Préflight dans le venv runner puis exécution du processus benchmarké.

    Le processus benchmarké tourne dans ``benchmark/to_benchmark/.venv``. Seul
    son lancement et le préflight matériel relèvent du runner ; les mesures
    ``t1 → t4`` restent entièrement dans le processus benchmarké.
    """
    out_dir = str(Path(out_dir).resolve())
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"schema_version": 1}
    try:
        job = load_job(job_path)
        if execution_mode_override:
            job.run["execution_mode"] = execution_mode_override
            job.raw.setdefault("run", {})["execution_mode"] = execution_mode_override
    except Exception as exc:  # noqa: BLE001
        write_result_and_meta(
            out_dir,
            status="error",
            job_id="unknown",
            target=getattr(adapter, "target_name", "unknown"),
            meta=meta,
            summary={},
            reason=f"job.json invalide : {exc}",
        )
        return 1

    repo_root = Path(job.raw.get("repo_root") or Path.cwd()).resolve()
    meta["job"] = job.raw
    meta["adapter"] = {
        "target_name": adapter.target_name,
        "platform_kind": adapter.platform_kind,
    }
    status = "error"
    try:
        try:
            preflight = adapter.preflight(job, repo_root)
            meta["adapter"].update(preflight)
            adapter.apply_power_mode(job)
            meta["adapter"]["applied_power_mode"] = adapter.applied_power_mode
        except NotFeasibleError as exc:
            write_result_and_meta(
                out_dir,
                status="not_feasible",
                job_id=job.job_id,
                target=job.target,
                meta=meta,
                summary={},
                reason=str(exc),
            )
            return 2

        worker_python = _worker_python(repo_root)
        if not worker_python.exists():
            write_result_and_meta(
                out_dir,
                status="not_feasible",
                job_id=job.job_id,
                target=job.target,
                meta=meta,
                summary={},
                reason=(
                    "Environnement du programme benchmarké introuvable : "
                    f"{worker_python} (préparer les venvs avec benchmark/run.sh)"
                ),
            )
            return 2

        preflight_path = Path(out_dir) / ".runner_preflight.json"
        with open(preflight_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, default=str)
        env = os.environ.copy()
        runner_src = str(repo_root / "benchmark" / "runner" / "src")
        env["BENCHMARK_RUNNER_SRC"] = runner_src
        cmd = [
            str(worker_python),
            "-m",
            "to_benchmark.worker",
            "--job",
            str(Path(job_path).resolve()),
            "--out-dir",
            out_dir,
            "--preflight",
            str(preflight_path),
        ]
        proc = subprocess.run(cmd, cwd=str(repo_root), env=env, check=False)
        status = _result_status(Path(out_dir))
        if status is None:
            reason = (
                "Le processus benchmarké a échoué avant de produire result.json "
                f"(code {proc.returncode})"
            )
            write_result_and_meta(
                out_dir,
                status="not_feasible" if proc.returncode == 2 else "error",
                job_id=job.job_id,
                target=job.target,
                meta=meta,
                summary={},
                reason=reason,
            )
            status = "not_feasible" if proc.returncode == 2 else "error"
        else:
            try:
                preflight_path.unlink()
            except OSError:
                pass
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        write_result_and_meta(
            out_dir,
            status="error",
            job_id=job.job_id,
            target=job.target,
            meta=meta,
            summary={},
            reason=f"{type(exc).__name__}: {exc}",
        )
        status = "error"
    finally:
        adapter.restore()
    return 0 if status == "ok" else (2 if status == "not_feasible" else 1)


def worker_entry(job_path: str, out_dir: str, preflight_path: str) -> int:
    """Exécute la mesure dans le venv ``to_benchmark`` et écrit les résultats."""
    with open(preflight_path, encoding="utf-8") as f:
        meta = json.load(f)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    job = load_job(job_path)
    # La télémétrie matérielle est générique ; le préflight et la politique
    # d'alimentation ont déjà été appliqués par le runner.
    from .platform import PlatformAdapter

    status, reason, extra = _run(job, out_dir, PlatformAdapter(), meta)
    summary = extra.get("summary", {})
    if extra.get("power"):
        meta["power"] = extra["power"]
    write_result_and_meta(
        out_dir,
        status=status,
        job_id=job.job_id,
        target=job.target,
        meta=meta,
        summary=summary,
        reason=reason,
    )
    return 0 if status == "ok" else (2 if status == "not_feasible" else 1)
