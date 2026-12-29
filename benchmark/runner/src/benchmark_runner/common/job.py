"""Lecture du contrat ``job.json`` envoyé par l'orchestrateur.

Le socle runner ne dépend pas du paquet ``to_benchmark`` : il ne lit ici que les
champs nécessaires au préflight et au transport. Le processus benchmarké
reconstruit ensuite son propre ``ProgramConfig`` dans son environnement dédié.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_RUN_OPTIONS: dict[str, Any] = {
    "duration_s": 120.0,
    "warmup_min_iters": 50,
    "warmup_max_s": 90.0,
    "warmup_require_60s_stable": True,
    "execution_mode": "sequential",
    "deadline_ms": 500.0,
    "telemetry_period_s": 0.5,
    "power_period_s": 0.05,
    "log_power": True,
    "save_predictions": True,
    "configure_power_mode": False,
    "power_mode": None,
    "governor": None,
    "jetson_clocks": False,
    "idle_duration_s": 0.0,
    "p_idle_w": 0.0,
}


@dataclass
class ModelView:
    name: str
    path: str
    backend: str = "onnx"
    precision: str = "fp32"
    device: str | None = None
    imgsz: int = 320
    providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    threads: int = 4
    half: bool = False

    def resolved_path(self, repo_root: Path) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else (repo_root / p)


@dataclass
class ProgramView:
    model: ModelView


@dataclass
class Job:
    schema_version: int
    job_id: str
    target: str
    source_dir: str
    program: ProgramView
    run: dict[str, Any] = field(default_factory=dict)
    campaign_id: str | None = None
    model_id: str | None = None
    rep: int = 1
    raw: dict[str, Any] = field(default_factory=dict)

    def opt(self, key: str) -> Any:
        return self.run.get(key, DEFAULT_RUN_OPTIONS.get(key))


def load_job(path: str | Path) -> Job:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    for key in ("job_id", "target", "source_dir", "program"):
        if key not in data:
            raise ValueError(f"job.json invalide : clé {key!r} manquante")

    raw_program = data["program"]
    if not isinstance(raw_program, dict) or not isinstance(raw_program.get("model"), dict):
        raise ValueError("job.json invalide : 'program.model' manquant")
    raw_model = raw_program["model"]
    if "name" not in raw_model or "path" not in raw_model:
        raise ValueError("job.json invalide : 'program.model.name' ou 'path' manquant")
    model = ModelView(
        name=str(raw_model["name"]),
        path=str(raw_model["path"]),
        backend=str(raw_model.get("backend", "onnx")),
        precision=str(raw_model.get("precision", "fp32")),
        device=raw_model.get("device"),
        imgsz=int(raw_model.get("imgsz", 320)),
        providers=list(
            raw_model.get("providers") or ["CPUExecutionProvider"]
        ),
        threads=int(raw_model.get("threads", 4)),
        half=bool(raw_model.get("half", False)),
    )
    run = dict(DEFAULT_RUN_OPTIONS)
    run.update(data.get("run", {}))
    return Job(
        schema_version=int(data.get("schema_version", 1)),
        job_id=str(data["job_id"]),
        target=str(data["target"]),
        source_dir=str(data["source_dir"]),
        program=ProgramView(model=model),
        run=run,
        campaign_id=data.get("campaign_id"),
        model_id=data.get("model_id"),
        rep=int(data.get("rep", 1)),
        raw=data,
    )
