"""Configuration TOML des campagnes de benchmark (cible, variantes, exécution)."""

from __future__ import annotations

import copy
import re
import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
KNOWN_TARGETS = ("raspberry_pi_4", "raspberry_pi_5", "jetson_orin")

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
class TargetProfile:
    name: str
    transport: str = "ssh"  # "ssh" | "local"
    host: str | None = None
    user: str | None = None
    port: int = 22
    remote_dir: str | None = None
    ssh_connect_timeout_s: int = 10
    run_timeout_s: float = 3600.0
    sync_inputs: bool = True
    cleanup_remote: bool = False
    env: dict[str, str] = field(default_factory=dict)

    def validate(self) -> None:
        if self.name not in KNOWN_TARGETS:
            raise ValueError(
                f"Cible inconnue {self.name!r} (attendu : {', '.join(KNOWN_TARGETS)})"
            )
        if self.transport not in {"ssh", "local"}:
            raise ValueError(
                f"Cible {self.name!r} : transport invalide {self.transport!r}"
            )
        if self.transport == "ssh":
            if not self.host:
                raise ValueError(f"Cible {self.name!r} : host manquant pour SSH")
            if not self.remote_dir:
                raise ValueError(f"Cible {self.name!r} : remote_dir manquant pour SSH")
            if not self.remote_dir.startswith("/"):
                raise ValueError(
                    f"Cible {self.name!r} : remote_dir doit être un chemin absolu"
                )
        if self.run_timeout_s <= 0:
            raise ValueError(f"Cible {self.name!r} : run_timeout_s doit être > 0")

    @property
    def ssh_target(self) -> str:
        if self.user:
            return f"{self.user}@{self.host}"
        return str(self.host)

    @classmethod
    def from_dict(cls, name: str, data: dict[str, Any]) -> "TargetProfile":
        allowed = {f.name for f in fields(cls)} - {"name"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(
                f"Cible {name!r} : champ(s) inconnu(s) : {sorted(unknown)}"
            )
        profile = cls(name=name, **data)
        profile.validate()
        return profile


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _normalize_model_path(path: str) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    if path.startswith("benchmark/"):
        return path
    return f"benchmark/runner/{path}"


def _build_variant_program(
    variant: dict[str, Any],
    defaults: dict[str, Any],
    target_name: str,
) -> dict[str, Any]:
    program = copy.deepcopy(defaults)
    model_fields = {
        "name",
        "path",
        "backend",
        "precision",
        "device",
        "imgsz",
        "providers",
        "threads",
        "half",
    }
    model = {key: variant[key] for key in model_fields if key in variant}
    model.setdefault("name", variant["id"])
    model.setdefault("backend", "onnx")
    model.setdefault("precision", "fp32")
    model.setdefault("imgsz", 320)
    if "path" not in model:
        raise ValueError(f"Variante {variant['id']!r} : champ 'path' manquant")
    model["path"] = _normalize_model_path(str(model["path"]))
    backend = str(model["backend"])
    if backend == "hailo":
        raise ValueError(f"Variante {variant['id']!r} : backend Hailo hors périmètre")
    if backend not in {"onnx", "ultralytics", "tensorrt"}:
        raise ValueError(
            f"Variante {variant['id']!r} : backend invalide {backend!r}"
        )

    providers = list(model.get("providers") or ["CPUExecutionProvider"])
    model["providers"] = providers
    device = model.get("device")
    if target_name.startswith("raspberry_pi"):
        if backend != "onnx":
            raise ValueError(
                f"Variante {variant['id']!r} : seul le backend onnx est autorisé "
                f"sur {target_name}"
            )
        if device not in (None, "cpu"):
            raise ValueError(
                f"Variante {variant['id']!r} : device CPU uniquement sur {target_name}"
            )
        if any(p not in {"CPUExecutionProvider", "XNNPACKExecutionProvider"} for p in providers):
            raise ValueError(
                f"Variante {variant['id']!r} : providers CPU uniquement sur {target_name} "
                f"({providers})"
            )
    else:  # jetson_orin
        if backend == "onnx":
            if device in (None, "cpu"):
                if "CPUExecutionProvider" not in providers:
                    raise ValueError(
                        f"Variante {variant['id']!r} : CPUExecutionProvider requis pour "
                        "ONNX CPU sur Jetson"
                    )
                model["device"] = "cpu"
            else:
                if "CUDAExecutionProvider" not in providers:
                    raise ValueError(
                        f"Variante {variant['id']!r} : CUDAExecutionProvider requis pour "
                        "ONNX GPU sur Jetson"
                    )
                model["device"] = "cuda:0"
        elif backend in {"tensorrt", "ultralytics"} and device == "cpu":
            raise ValueError(
                f"Variante {variant['id']!r} : device GPU requis pour {backend} sur Jetson"
            )
    program["model"] = model

    for section in ("preprocess", "postprocess", "distance", "alert"):
        if section in variant:
            if not isinstance(variant[section], dict):
                raise ValueError(
                    f"Variante {variant['id']!r} : '{section}' doit être une table"
                )
            program[section] = _deep_merge(program.get(section, {}), variant[section])
    return program


@dataclass
class CampaignConfig:
    name: str
    target: TargetProfile
    source_dir: str
    models: list[dict[str, Any]]
    run: dict[str, Any]
    repetitions: int = 1
    seed: int = 42
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_name: str) -> "CampaignConfig":
        allowed_top = {
            "schema_version",
            "name",
            "description",
            "source_dir",
            "repetitions",
            "seed",
            "target",
            "run",
            "platform",
            "program",
            "variants",
        }
        unknown = set(data) - allowed_top
        if unknown:
            raise ValueError(f"Campagne : champ(s) inconnu(s) : {sorted(unknown)}")
        if int(data.get("schema_version", 1)) != 1:
            raise ValueError("Campagne : schema_version non supportée")

        name = str(data.get("name") or default_name)
        if not _ID_RE.match(name):
            raise ValueError(
                f"Nom de campagne invalide {name!r} (caractères autorisés : A-Z a-z 0-9 _ . -)"
            )

        raw_target = data.get("target")
        if not isinstance(raw_target, dict):
            raise ValueError("Campagne : table [target] manquante")
        raw_target = copy.deepcopy(raw_target)
        target_name = raw_target.pop("name", None)
        if not isinstance(target_name, str) or not target_name:
            raise ValueError("Campagne : target.name manquant")
        if "env" in raw_target:
            raw_target["env"] = {
                str(k): str(v) for k, v in dict(raw_target["env"]).items()
            }
        target = TargetProfile.from_dict(target_name, raw_target)

        raw_platform = data.get("platform", {})
        if not isinstance(raw_platform, dict):
            raise ValueError("Campagne : [platform] doit être une table")
        platform_allowed = {"governor", "power_mode", "jetson_clocks"}
        unknown_plat = set(raw_platform) - platform_allowed
        if unknown_plat:
            raise ValueError(
                f"Campagne [platform] : champ(s) inconnu(s) : {sorted(unknown_plat)}"
            )
        if target_name.startswith("raspberry_pi"):
            bad = {"power_mode", "jetson_clocks"} & set(raw_platform)
            if bad:
                raise ValueError(
                    f"Campagne [platform] : champ(s) réservé(s) à la Jetson : {sorted(bad)}"
                )
        elif target_name == "jetson_orin" and "governor" in raw_platform:
            raise ValueError(
                "Campagne [platform] : 'governor' est réservé aux Raspberry Pi"
            )

        raw_run = data.get("run", {})
        if not isinstance(raw_run, dict):
            raise ValueError("Campagne : [run] doit être une table")
        unknown_run = set(raw_run) - set(DEFAULT_RUN_OPTIONS)
        if unknown_run:
            raise ValueError(
                f"Campagne [run] : champ(s) inconnu(s) : {sorted(unknown_run)}"
            )
        run = dict(DEFAULT_RUN_OPTIONS)
        run.update(raw_run)
        if raw_platform:
            if "governor" in raw_platform:
                run["governor"] = raw_platform["governor"]
            if "power_mode" in raw_platform:
                run["power_mode"] = raw_platform["power_mode"]
            if "jetson_clocks" in raw_platform:
                run["jetson_clocks"] = bool(raw_platform["jetson_clocks"])
            if "configure_power_mode" not in raw_run:
                run["configure_power_mode"] = True
        if run.get("execution_mode") not in {"sequential", "pipelined"}:
            raise ValueError("run.execution_mode doit être 'sequential' ou 'pipelined'")

        program_section = data.get("program", {})
        if not isinstance(program_section, dict):
            raise ValueError("Campagne : [program] doit être une table")
        unknown_program = set(program_section) - {"defaults"}
        if unknown_program:
            raise ValueError(
                "Campagne [program] : clé(s) inconnue(s) "
                f"{sorted(unknown_program)} (attendu : program.defaults)"
            )
        defaults = program_section.get("defaults", {})
        if not isinstance(defaults, dict):
            raise ValueError("Campagne : [program.defaults] doit être une table")
        unknown_defaults = set(defaults) - {
            "preprocess",
            "postprocess",
            "distance",
            "alert",
        }
        if unknown_defaults:
            raise ValueError(
                "Campagne [program.defaults] : clé(s) inconnue(s) "
                f"{sorted(unknown_defaults)}"
            )

        variants = data.get("variants")
        if not isinstance(variants, list) or not variants:
            raise ValueError("La campagne doit définir une liste [[variants]] non vide")
        models: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        allowed_variant = {
            "id",
            "name",
            "path",
            "backend",
            "precision",
            "device",
            "imgsz",
            "providers",
            "threads",
            "half",
            "preprocess",
            "postprocess",
            "distance",
            "alert",
        }
        for raw_variant in variants:
            if not isinstance(raw_variant, dict):
                raise ValueError("Chaque [[variants]] doit être une table")
            unknown_variant = set(raw_variant) - allowed_variant
            if unknown_variant:
                raise ValueError(
                    "Variante : champ(s) inconnu(s) "
                    f"{sorted(unknown_variant)}"
                )
            variant_id = raw_variant.get("id")
            if not isinstance(variant_id, str) or not _ID_RE.match(variant_id):
                raise ValueError(f"Identifiant de modèle invalide : {variant_id!r}")
            if variant_id in seen_ids:
                raise ValueError(f"Identifiant de modèle en double : {variant_id!r}")
            seen_ids.add(variant_id)
            program = _build_variant_program(raw_variant, defaults, target_name)
            models.append(
                {
                    "id": variant_id,
                    "targets": "all",
                    "program": program,
                }
            )

        repetitions = int(data.get("repetitions", 1))
        if repetitions < 1:
            raise ValueError("repetitions doit être >= 1")
        return cls(
            name=name,
            target=target,
            source_dir=str(data.get("source_dir", "dataset/images/val")),
            models=models,
            run=run,
            repetitions=repetitions,
            seed=int(data.get("seed", 42)),
            description=str(data.get("description", "")),
        )


def load_campaign(path: str | Path) -> CampaignConfig:
    path = Path(path)
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"TOML invalide ({path}) : {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Campagne illisible ({path}) : {exc}") from exc
    campaign = CampaignConfig.from_dict(data, default_name=path.stem)
    folder = path.parent.name
    if folder in KNOWN_TARGETS and campaign.target.name != folder:
        raise ValueError(
            f"La cible {campaign.target.name!r} ne correspond pas au dossier de "
            f"campagne {folder!r}"
        )
    return campaign


def campaign_python_extras(campaign: CampaignConfig) -> tuple[list[str], list[str]]:
    """Retourne les extras (runner, to_benchmark) requis par la campagne."""
    runner: set[str] = set()
    benchmark: set[str] = set()
    backend_extra = {
        "onnx": "onnx",
        "ultralytics": "ultralytics",
        "tensorrt": "tensorrt",
    }
    for model in campaign.models:
        backend = str(model["program"]["model"].get("backend", "onnx"))
        extra = backend_extra.get(backend)
        if extra:
            runner.add(extra)
            benchmark.add(extra)
        alert = model["program"].get("alert", {})
        if isinstance(alert, dict) and alert.get("mode") == "mqtt":
            benchmark.add("mqtt")
    return sorted(runner), sorted(benchmark)
