"""Génération déterministe et reprenable du plan de campagne."""

from __future__ import annotations

import copy
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .config import CampaignConfig, TargetProfile

SCHEMA_VERSION = 1


@dataclass
class PlannedEntry:
    job_id: str
    target: str
    campaign_id: str
    model_id: str
    model_name: str
    rep: int
    source_dir: str
    program: dict[str, Any]
    run: dict[str, Any]
    applicable: bool
    reason: str = ""

    def to_job(self) -> dict[str, Any]:
        if not self.applicable:
            raise ValueError(f"Entrée non applicable : {self.job_id}")
        return {
            "schema_version": SCHEMA_VERSION,
            "job_id": self.job_id,
            "campaign_id": self.campaign_id,
            "target": self.target,
            "model_id": self.model_id,
            "rep": self.rep,
            "source_dir": self.source_dir,
            "program": copy.deepcopy(self.program),
            "run": copy.deepcopy(self.run),
        }


def build_plan(
    campaign: CampaignConfig,
    target: TargetProfile,
    campaign_id: str,
) -> dict[str, Any]:
    entries: list[PlannedEntry] = []
    for model in campaign.models:
        model_id = str(model["id"])
        model_targets = model.get("targets", "all")
        applicable = model_targets == "all" or target.name in model_targets
        reason = ""
        if not applicable:
            reason = (
                f"Modèle {model_id!r} non prévu pour la cible {target.name!r} "
                f"(cibles déclarées : {', '.join(map(str, model_targets))})"
            )
        program = copy.deepcopy(model["program"])
        model_name = str(program.get("model", {}).get("name") or model_id)
        for rep in range(1, campaign.repetitions + 1):
            entries.append(
                PlannedEntry(
                    job_id=f"{model_id}__rep{rep}",
                    target=target.name,
                    campaign_id=campaign_id,
                    model_id=model_id,
                    model_name=model_name,
                    rep=rep,
                    source_dir=campaign.source_dir,
                    program=program,
                    run=copy.deepcopy(campaign.run),
                    applicable=applicable,
                    reason=reason,
                )
            )

    rng = random.Random(campaign.seed)
    rng.shuffle(entries)
    return {
        "schema_version": SCHEMA_VERSION,
        "target": target.name,
        "campaign_id": campaign_id,
        "seed": campaign.seed,
        "source_dir": campaign.source_dir,
        "description": campaign.description,
        "entries": [asdict(entry) for entry in entries],
    }


def write_plan(path: str | Path, plan: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
        f.write("\n")


def load_plan(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        plan = json.load(f)
    if plan.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Version de plan non supportée : {plan.get('schema_version')!r}"
        )
    if not isinstance(plan.get("entries"), list):
        raise ValueError("Plan invalide : 'entries' manquant")
    return plan


def entry_from_dict(data: dict[str, Any]) -> PlannedEntry:
    known = set(PlannedEntry.__dataclass_fields__.keys())
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"Entrée de plan invalide : champs inconnus {sorted(unknown)}")
    return PlannedEntry(**data)
