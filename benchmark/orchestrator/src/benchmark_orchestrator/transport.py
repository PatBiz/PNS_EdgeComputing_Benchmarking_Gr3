"""Transport des jobs et résultats : local ou SSH/SCP/rsync."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import TargetProfile


class TransportError(RuntimeError):
    """Erreur d'infrastructure (SSH/SCP/rsync/commande locale)."""


@dataclass
class RunnerResult:
    returncode: int
    timed_out: bool
    log_path: str


def _write_job_json(job: dict[str, Any], out_dir: Path) -> Path:
    job_path = out_dir / "job.json"
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return job_path


def _log_line(log, text: str) -> None:
    log.write(text.rstrip("\n") + "\n")
    log.flush()


def local_command(
    profile: TargetProfile, repo_root: Path, job_path: Path, out_dir: Path
) -> list[str]:
    python = repo_root / "benchmark" / "runner" / ".venv" / "bin" / "python"
    if not python.exists():
        raise TransportError(
            f"Environnement du runner introuvable : {python} "
            "(préparer les venvs avec benchmark/run.sh)"
        )
    return [
        str(python),
        "-m",
        f"benchmark_runner.{profile.name}",
        "--job",
        str(job_path),
        "--out-dir",
        str(out_dir),
    ]


class LocalTransport:
    def __init__(self, profile: TargetProfile, repo_root: Path) -> None:
        self.profile = profile
        self.repo_root = repo_root

    def run_job(
        self,
        job: dict[str, Any],
        out_dir: Path,
        timeout_s: float | None = None,
    ) -> RunnerResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        job_path = _write_job_json(job, out_dir)
        cmd = local_command(self.profile, self.repo_root, job_path, out_dir)
        timeout = float(timeout_s or self.profile.run_timeout_s)
        log_path = out_dir / "runner.log"
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in self.profile.env.items()})
        timed_out = False
        returncode = 1
        with open(log_path, "w", encoding="utf-8") as log:
            _log_line(log, f"$ cd {shlex.quote(str(self.repo_root))}")
            _log_line(log, "$ " + shlex.join(cmd))
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.repo_root),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                returncode = 124
                _log_line(log, f"\n[TIMEOUT] job arrêté après {timeout:.0f} s")
            except OSError as exc:
                raise TransportError(f"Lancement local impossible : {exc}") from exc
        return RunnerResult(returncode=returncode, timed_out=timed_out, log_path=str(log_path))


def ssh_base_command(profile: TargetProfile) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(profile.ssh_connect_timeout_s)}",
        "-p",
        str(profile.port),
        profile.ssh_target,
    ]


def scp_base_command(profile: TargetProfile) -> list[str]:
    return [
        "scp",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={int(profile.ssh_connect_timeout_s)}",
        "-P",
        str(profile.port),
    ]


def ssh_rsh(profile: TargetProfile) -> str:
    return (
        f"ssh -o BatchMode=yes "
        f"-o ConnectTimeout={int(profile.ssh_connect_timeout_s)} "
        f"-p {profile.port}"
    )


def remote_run_dir(profile: TargetProfile, campaign_id: str, job_id: str) -> str:
    assert profile.remote_dir is not None
    return f"{profile.remote_dir.rstrip('/')}/.benchmark_runs/{campaign_id}/{job_id}"


def build_remote_run_command(
    profile: TargetProfile, remote_job: str, remote_out: str, timeout_s: float
) -> str:
    assert profile.remote_dir is not None
    q = shlex.quote
    return (
        f"cd {q(profile.remote_dir)} && "
        f"timeout -k 10 {int(timeout_s)} "
        f"{q('./benchmark/runner/.venv/bin/python')} -m "
        f"{q('benchmark_runner.' + profile.name)} "
        f"--job {q(remote_job)} --out-dir {q(remote_out)}"
    )


class SSHTransport:
    def __init__(self, profile: TargetProfile, repo_root: Path) -> None:
        if profile.transport != "ssh":
            raise ValueError("SSHTransport exige un profil de transport 'ssh'")
        self.profile = profile
        self.repo_root = repo_root

    def _exec(
        self,
        cmd: list[str],
        log,
        *,
        timeout: float,
        append: bool = True,
        allow_nonzero: bool = False,
    ) -> int:
        _log_line(log, "$ " + shlex.join(cmd))
        try:
            mode = "a" if append else "w"
            with open(log.name, mode, encoding="utf-8") as sublog:
                proc = subprocess.run(
                    cmd,
                    stdout=sublog,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            _log_line(log, f"[TIMEOUT] commande après {timeout:.0f} s")
            rc = 124
        except OSError as exc:
            raise TransportError(f"Commande impossible : {exc}") from exc
        if rc != 0 and not allow_nonzero and rc != 124:
            raise TransportError(f"Commande distante échouée (code {rc}) : {cmd[0]}")
        return rc

    def _sync_inputs(self, job: dict[str, Any], log, timeout: float) -> None:
        rsync = shutil.which("rsync")
        if rsync is None:
            raise TransportError(
                "sync_inputs=true exige rsync sur l'hôte (ou désactiver sync_inputs)"
            )
        assert self.profile.remote_dir is not None
        rels: list[str] = [
            "benchmark/runner",
            "benchmark/to_benchmark",
            str(job.get("source_dir") or ""),
        ]
        program = job.get("program") or {}
        rels.append(str((program.get("model") or {}).get("path") or ""))
        seen: set[str] = set()
        dest = f"{self.profile.ssh_target}:{self.profile.remote_dir.rstrip('/')}/"
        for rel in rels:
            if not rel or rel in seen or Path(rel).is_absolute():
                continue
            seen.add(rel)
            src = self.repo_root / rel
            if not src.exists():
                _log_line(log, f"[WARN] entrée à synchroniser introuvable, ignorée : {src}")
                continue
            cmd = [
                rsync,
                "-azR",
                "--exclude=.venv",
                "--exclude=__pycache__",
                "--exclude=*.egg-info",
                "--exclude=.project-stamp",
                "-e",
                ssh_rsh(self.profile),
                rel,
                dest,
            ]
            rc = self._exec(cmd, log, timeout=timeout)
            if rc != 0:
                raise TransportError(f"Échec de synchronisation rsync de {rel!r}")

    def _fetch(self, remote_out: str, out_dir: Path, log, timeout: float) -> None:
        dest = f"{self.profile.ssh_target}:{remote_out}/"
        rsync = shutil.which("rsync")
        if rsync is not None:
            cmd = [
                rsync,
                "-az",
                "-e",
                ssh_rsh(self.profile),
                dest,
                str(out_dir) + "/",
            ]
        else:
            cmd = scp_base_command(self.profile) + ["-r", dest, str(out_dir)]
        rc = self._exec(cmd, log, timeout=timeout)
        if rc != 0:
            raise TransportError("Échec de récupération des résultats distants")

    def run_job(
        self,
        job: dict[str, Any],
        out_dir: Path,
        timeout_s: float | None = None,
    ) -> RunnerResult:
        out_dir.mkdir(parents=True, exist_ok=True)
        job_path = _write_job_json(job, out_dir)
        timeout = float(timeout_s or self.profile.run_timeout_s)
        assert self.profile.remote_dir is not None
        rdir = remote_run_dir(
            self.profile, str(job["campaign_id"]), str(job["job_id"])
        )
        remote_job = f"{rdir}/job.json"
        log_path = out_dir / "runner.log"
        timed_out = False
        returncode = 1
        with open(log_path, "w", encoding="utf-8") as log:
            _log_line(log, f"[SSH] cible={self.profile.ssh_target} job={job['job_id']}")
            # Crée le dépôt distant et le dossier du run.
            mkdir_cmd = ssh_base_command(self.profile) + [
                f"mkdir -p {shlex.quote(rdir)}"
            ]
            rc = self._exec(
                mkdir_cmd, log, timeout=self.profile.ssh_connect_timeout_s + 30.0
            )
            if rc == 124:
                raise TransportError("Timeout SSH lors de la préparation distante")

            # Envoie le job.
            push = scp_base_command(self.profile) + [
                str(job_path),
                f"{self.profile.ssh_target}:{remote_job}",
            ]
            rc = self._exec(
                push, log, timeout=self.profile.ssh_connect_timeout_s + 60.0
            )
            if rc == 124:
                raise TransportError("Timeout lors de l'envoi du job")

            if self.profile.sync_inputs:
                self._sync_inputs(
                    job, log, timeout=max(60.0, self.profile.ssh_connect_timeout_s + 120.0)
                )

            remote_cmd = build_remote_run_command(
                self.profile, remote_job, rdir, timeout
            )
            run_cmd = ssh_base_command(self.profile) + [remote_cmd]
            _log_line(log, "$ " + shlex.join(run_cmd))
            rc = self._exec(run_cmd, log, timeout=timeout + 60.0, allow_nonzero=True)
            returncode = rc
            timed_out = rc == 124

            # Récupère les sorties même en cas d'échec ou de timeout du run.
            try:
                self._fetch(
                    rdir,
                    out_dir,
                    log,
                    timeout=max(120.0, self.profile.ssh_connect_timeout_s + 120.0),
                )
            except TransportError as exc:
                _log_line(log, f"[ERROR] {exc}")
                if returncode == 0:
                    raise

            if self.profile.cleanup_remote:
                cleanup = ssh_base_command(self.profile) + [
                    f"rm -rf {shlex.quote(rdir)}"
                ]
                try:
                    self._exec(
                        cleanup,
                        log,
                        timeout=self.profile.ssh_connect_timeout_s + 30.0,
                        allow_nonzero=True,
                    )
                except TransportError:
                    pass

        return RunnerResult(returncode=returncode, timed_out=timed_out, log_path=str(log_path))


def make_transport(profile: TargetProfile, repo_root: Path):
    if profile.transport == "local":
        return LocalTransport(profile, repo_root)
    if profile.transport == "ssh":
        return SSHTransport(profile, repo_root)
    raise ValueError(f"Transport inconnu : {profile.transport!r}")
