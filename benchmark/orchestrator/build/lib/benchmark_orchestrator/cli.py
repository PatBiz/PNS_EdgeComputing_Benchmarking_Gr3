"""Interface en ligne de commande de l'orchestrateur de benchmark."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

from .analysis import summarize_campaign
from .collector import (
    ensure_result,
    load_json_file,
    validate_result,
    write_failure_result,
)
from .config import (
    CampaignConfig,
    TargetProfile,
    load_campaign,
)
from .planner import (
    build_plan,
    entry_from_dict,
    load_plan,
    write_plan,
)
from .power_external import energy_from_wattmeter
from .transport import TransportError, make_transport

_ID_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
TERMINAL_STATUSES = {"ok", "not_feasible"}


def _repo_root() -> Path:
    here = Path(__file__).resolve()
    # benchmark/orchestrator/src/benchmark_orchestrator/cli.py -> racine dépôt
    if len(here.parents) >= 5:
        return here.parents[4]
    return Path.cwd()


def _resolve_config(path: str | Path, repo_root: Path) -> Path:
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    alt = repo_root / p
    if alt.exists():
        return alt
    return p.resolve()


def _resolve_results_root(value: str | None, repo_root: Path) -> Path:
    if not value:
        return repo_root / "benchmark" / "result"
    p = Path(value).expanduser()
    return p if p.is_absolute() else (repo_root / p)


def _print_plan(plan: dict[str, Any], plan_path: Path) -> None:
    print(
        json.dumps(
            {
                "plan": str(plan_path),
                "target": plan.get("target"),
                "campaign_id": plan.get("campaign_id"),
                "seed": plan.get("seed"),
                "entries": [
                    {
                        "job_id": e.get("job_id"),
                        "model_id": e.get("model_id"),
                        "rep": e.get("rep"),
                        "applicable": e.get("applicable"),
                        "reason": e.get("reason", ""),
                    }
                    for e in plan.get("entries", [])
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


def _existing_terminal_status(run_dir: Path) -> str | None:
    result_path = run_dir / "result.json"
    if not result_path.exists():
        return None
    try:
        data = load_json_file(result_path)
    except (OSError, ValueError):
        return None
    status = data.get("status")
    return status if status in TERMINAL_STATUSES else None


def _clean_run_dir(run_dir: Path) -> None:
    if run_dir.exists():
        for child in run_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    run_dir.mkdir(parents=True, exist_ok=True)


def _validate_and_store_result(run_dir: Path, job_id: str, target: str) -> dict[str, Any]:
    try:
        return validate_result(run_dir)
    except ValueError as exc:
        invalid_path = run_dir / "result.invalid.json"
        result_path = run_dir / "result.json"
        if result_path.exists() and not invalid_path.exists():
            shutil.copy2(result_path, invalid_path)
        return write_failure_result(
            run_dir,
            job_id=job_id,
            target=target,
            status="error",
            reason=f"Résultat invalide : {exc}",
        )


def _load_or_create_plan(
    campaign: CampaignConfig,
    profile: TargetProfile,
    campaign_id: str,
    plan_path: Path,
    *,
    replan: bool,
) -> dict[str, Any]:
    if plan_path.exists() and not replan:
        plan = load_plan(plan_path)
        if plan.get("target") != profile.name or plan.get("campaign_id") != campaign_id:
            raise ValueError(
                "Le plan existant ne correspond pas à la cible/campagne demandée "
                f"({plan.get('target')}/{plan.get('campaign_id')}). Utiliser --replan."
            )
        return plan
    plan = build_plan(campaign, profile, campaign_id)
    write_plan(plan_path, plan)
    return plan


def command_run(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    campaign_path = _resolve_config(args.config, repo_root)
    try:
        campaign = load_campaign(campaign_path)
    except ValueError as exc:
        raise SystemExit(f"Campagne invalide : {exc}") from exc
    profile = campaign.target
    if args.local:
        profile = replace(profile, transport="local", sync_inputs=False)
    campaign_id = args.campaign_id or campaign.name
    if not _ID_RE.match(campaign_id):
        raise SystemExit(
            f"Identifiant de campagne invalide : {campaign_id!r} "
            "(caractères autorisés : A-Z a-z 0-9 _ . -)"
        )

    results_root = _resolve_results_root(args.results_root, repo_root)
    results_dir = results_root / profile.name / campaign_id
    plan_path = results_dir / "campaign_plan.json"
    plan = _load_or_create_plan(
        campaign,
        profile,
        campaign_id,
        plan_path,
        replan=bool(args.replan),
    )
    _print_plan(plan, plan_path)
    if args.dry_run:
        return 0

    transport = make_transport(profile, repo_root)
    runs_dir = results_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    errors = 0

    for raw_entry in plan.get("entries", []):
        entry = entry_from_dict(raw_entry)
        run_dir = runs_dir / entry.job_id
        if not args.force:
            status = _existing_terminal_status(run_dir)
            if status is not None:
                print(f"[SKIP] {entry.job_id} (déjà {status})")
                continue

        if not entry.applicable:
            run_dir.mkdir(parents=True, exist_ok=True)
            if args.force or _existing_terminal_status(run_dir) is None:
                write_failure_result(
                    run_dir,
                    job_id=entry.job_id,
                    target=entry.target,
                    status="not_feasible",
                    reason=entry.reason or "Configuration non applicable à la cible",
                )
            print(f"[NOT_FEASIBLE] {entry.job_id} : {entry.reason}")
            continue

        _clean_run_dir(run_dir)
        print(f"[RUN] {entry.job_id} ({entry.model_name})")
        try:
            runner_result = transport.run_job(
                entry.to_job(), run_dir, timeout_s=profile.run_timeout_s
            )
            result = ensure_result(
                run_dir,
                job_id=entry.job_id,
                target=entry.target,
                result=runner_result,
            )
            result = _validate_and_store_result(run_dir, entry.job_id, entry.target)
        except TransportError as exc:
            result = write_failure_result(
                run_dir,
                job_id=entry.job_id,
                target=entry.target,
                status="error",
                reason=f"Transport : {exc}",
            )
        status = result.get("status")
        print(f"  -> {status}" + (f" : {result.get('reason')}" if result.get("reason") else ""))
        if status not in TERMINAL_STATUSES:
            errors += 1

    try:
        summary = summarize_campaign(
            results_dir, repo_root, p_idle_w=args.p_idle
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Analyse impossible : {exc}", file=sys.stderr)
        summary = {}
    if summary:
        print(
            f"[DONE] {summary.get('ok_runs', 0)}/{summary.get('total_runs', 0)} runs ok "
            f"-> {results_dir / 'campaign_summary.json'}"
        )
    return 1 if errors else 0


def command_analyze(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else _repo_root()
    results_dir = Path(args.results_dir).expanduser()
    if not results_dir.is_absolute():
        results_dir = repo_root / results_dir
    summary = summarize_campaign(
        results_dir, repo_root, p_idle_w=args.p_idle
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def command_energy(args: argparse.Namespace) -> int:
    result = energy_from_wattmeter(
        args.power,
        args.meta,
        p_idle_w=args.idle,
        n_frames=args.frames,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0 if result.get("available") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="benchmark-orchestrator",
        description="Orchestrateur hôte des campagnes de benchmark edge.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Planifier puis exécuter une campagne TOML")
    run_p.add_argument("--config", required=True, help="Fichier TOML de campagne")
    run_p.add_argument("--campaign-id", default=None, help="Identifiant de campagne")
    run_p.add_argument(
        "--results-root",
        default=None,
        help="Racine des résultats (défaut : <repo>/benchmark/result)",
    )
    run_p.add_argument(
        "--local",
        action="store_true",
        help="Force le transport local (sans SSH) pour la cible choisie",
    )
    run_p.add_argument(
        "--dry-run",
        action="store_true",
        help="Écrit/affiche seulement le plan déterministe, sans exécuter de run",
    )
    run_p.add_argument(
        "--replan",
        action="store_true",
        help="Régénère campaign_plan.json même si un plan existe",
    )
    run_p.add_argument(
        "--force",
        action="store_true",
        help="Rejoue aussi les runs déjà terminés (ok/not_feasible)",
    )
    run_p.add_argument(
        "--p-idle",
        type=float,
        default=None,
        help="Puissance au repos (W) pour le calcul d'énergie nette à l'analyse",
    )
    run_p.add_argument("--repo-root", default=None, help="Racine du dépôt (défaut auto)")
    run_p.set_defaults(func=command_run)

    analyze_p = sub.add_parser("analyze", help="Agréger les runs d'une campagne")
    analyze_p.add_argument(
        "--results-dir",
        required=True,
        help="Dossier benchmark/result/<cible>/<campagne>",
    )
    analyze_p.add_argument("--p-idle", type=float, default=None)
    analyze_p.add_argument("--repo-root", default=None)
    analyze_p.set_defaults(func=command_analyze)

    energy_p = sub.add_parser(
        "energy", help="Intégrer une trace de wattmètre externe alignée sur meta.json"
    )
    energy_p.add_argument("--power", required=True, help="CSV du wattmètre externe")
    energy_p.add_argument("--meta", required=True, help="meta.json du run")
    energy_p.add_argument("--idle", type=float, default=0.0, help="P_idle en W")
    energy_p.add_argument("--frames", type=int, default=None)
    energy_p.set_defaults(func=command_energy)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
