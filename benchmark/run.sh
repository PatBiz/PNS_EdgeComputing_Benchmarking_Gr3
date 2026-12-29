#!/usr/bin/env bash
# Point d'entrée unique d'une campagne de benchmark.
#
#   benchmark/run.sh --campaign benchmark/campaigns/<plateforme>/config.toml [options]
#
# Le script valide la campagne avant toute création d'environnement ou connexion
# SSH, puis crée/répare les trois venvs (orchestrateur, runner, to_benchmark)
# avec les seuls extras requis par la campagne.

set -euo pipefail

BENCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$BENCH_DIR/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"

die() {
    printf 'Erreur : %s\n' "$*" >&2
    exit 2
}

usage() {
    cat >&2 <<'EOF'
Usage : benchmark/run.sh --campaign <chemin/config.toml> [options orchestrateur]

Options transmises à l'orchestrateur :
    --dry-run               Écrit/affiche seulement le plan déterministe
    --local                 Force le transport local
    --replan                Régénère campaign_plan.json
    --campaign-id <id>      Identifiant de campagne
    --results-root <dir>    Racine des résultats (défaut : benchmark/result)
    --force                 Rejoue aussi les runs terminés
    --p-idle <W>            Puissance au repos pour l'analyse énergétique
    --repo-root <dir>       Racine du dépôt
EOF
}

quote_sh() {
    local value=$1
    printf "'%s'" "${value//\'/\'\\\'\'}"
}

show_help=0
has_campaign=0
campaign=""
extra_args=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            show_help=1
            shift
            ;;
        --campaign)
            [[ $# -ge 2 ]] || die "--campaign exige un chemin de fichier TOML"
            [[ $has_campaign -eq 0 ]] || die "--campaign fourni plusieurs fois"
            has_campaign=1
            campaign=$2
            shift 2
            ;;
        --campaign=*)
            [[ $has_campaign -eq 0 ]] || die "--campaign fourni plusieurs fois"
            has_campaign=1
            campaign=${1#--campaign=}
            shift
            ;;
        *)
            extra_args+=("$1")
            shift
            ;;
    esac
done

if [[ $show_help -eq 1 ]]; then
    usage
    exit 0
fi

if [[ $has_campaign -eq 0 || -z "$campaign" ]]; then
    usage >&2
    die "option --campaign obligatoire (chemin du fichier TOML de campagne)"
fi

if [[ ! -f "$campaign" || ! -r "$campaign" ]]; then
    die "fichier de campagne introuvable ou illisible : $campaign"
fi

case "$campaign" in
    /*) campaign_abs=$campaign ;;
    *) campaign_abs="$(pwd)/$campaign" ;;
esac

# 1. Validation complète du TOML et du schéma avant toute création de venv ou SSH.
if ! "$PYTHON_BIN" - "$REPO_ROOT" "$campaign_abs" <<'PY'
import sys
from pathlib import Path

repo_root = Path(sys.argv[1])
campaign_path = Path(sys.argv[2])
sys.path.insert(0, str(repo_root / "benchmark" / "orchestrator" / "src"))
try:
    from benchmark_orchestrator.config import load_campaign
except Exception as exc:  # noqa: BLE001
    print(f"Erreur : impossible de charger le validateur de campagne : {exc}", file=sys.stderr)
    raise SystemExit(2)
try:
    load_campaign(campaign_path)
except ValueError as exc:
    print(f"Erreur : campagne invalide ({campaign_path}) : {exc}", file=sys.stderr)
    raise SystemExit(2)
PY
then
    die "campagne invalide : $campaign"
fi

dry_run=0
for arg in "${extra_args[@]:-}"; do
    [[ "$arg" == "--dry-run" ]] && dry_run=1
done

python_version() {
    "$1" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'
}

# Crée/répare un venv local à partir d'un composant et d'extras résolus.
ensure_local_venv() {
    local component_rel=$1
    local venv_dir=$2
    local extras=$3
    local python_bin=$4
    local component_abs="$REPO_ROOT/$component_rel"
    local pyproject="$component_abs/pyproject.toml"
    [[ -f "$pyproject" ]] || die "pyproject.toml introuvable : $pyproject"

    local py_ver
    py_ver="$(python_version "$python_bin")"
    local stamp
    stamp="$(
        {
            printf 'python=%s\nextras=%s\n' "$py_ver" "$extras"
            cat "$pyproject"
        } | sha256sum | awk '{print $1}'
    )"

    local venv_python="$venv_dir/bin/python"
    [[ -f "$venv_python" ]] || venv_python="$venv_dir/Scripts/python.exe"

    if [[ -f "$venv_dir/.project-stamp" && -f "$venv_python" ]] &&
        [[ "$(cat "$venv_dir/.project-stamp")" == "$stamp" ]]; then
        return 0
    fi

    printf '[venv] préparation %s (Python %s, extras=%s)\n' \
        "${venv_dir#"$REPO_ROOT"/}" "$py_ver" "${extras:-aucun}" >&2
    rm -rf "$venv_dir"
    "$python_bin" -m venv "$venv_dir"
    venv_python="$venv_dir/bin/python"
    [[ -f "$venv_python" ]] || venv_python="$venv_dir/Scripts/python.exe"
    if [[ ! -f "$venv_python" ]]; then
        echo "ERROR: python exécutable introuvable dans venv $venv_dir" >&2
        return 1
    fi
    local spec="$component_abs"
    if [[ -n "$extras" ]]; then
        spec="${component_abs}[${extras}]"
    fi
    "$venv_python" -m pip install --disable-pip-version-check -q "$spec"
    printf '%s\n' "$stamp" > "$venv_dir/.project-stamp"
}

# 2. Environnement hôte de l'orchestrateur.
require_python_313() {
    local python_bin=$1
    "$python_bin" - <<'PY'
import sys
if sys.version_info < (3, 8):
    raise SystemExit(
        f"python >= 3.9 requis (détecté : {sys.version.split()[0]}). "
        "Définir PYTHON_BIN vers un interpréteur 3.9."
    )
PY
}

[[ -x "$PYTHON_BIN" ]] || command -v "$PYTHON_BIN" >/dev/null 2>&1 ||
    die "interpréteur Python introuvable : $PYTHON_BIN"
require_python_313 "$PYTHON_BIN" 2>/dev/null || {
    "$PYTHON_BIN" - <<'PY' || true
import sys
if sys.version_info < (3, 8):
    print(
        f"Erreur : python >= 3.9 requis (détecté : {sys.version.split()[0]}). "
        "Définir PYTHON_BIN vers un interpréteur 3.9.",
        file=sys.stderr,
    )
PY
    exit 2
}

ORCH_VENV="$REPO_ROOT/benchmark/orchestrator/.venv"
ensure_local_venv "benchmark/orchestrator" "$ORCH_VENV" "" "$PYTHON_BIN"

get_venv_python() {
    local venv_path=$1
    if [[ -f "$venv_path/bin/python" ]]; then
        echo "$venv_path/bin/python"
    elif [[ -f "$venv_path/Scripts/python.exe" ]]; then
        echo "$venv_path/Scripts/python.exe"
    else
        echo "ERROR: python not found in venv $venv_path" >&2
        return 1
    fi
}

# 3. Lecture de la campagne avec le Python de l'orchestrateur : cible et extras.
meta="$(
    PYTHONPATH="$REPO_ROOT/benchmark/orchestrator/src" \
        "$(get_venv_python "$ORCH_VENV")" - "$campaign_abs" <<'PY'
import shlex
import sys

from benchmark_orchestrator.config import (
    campaign_python_extras,
    load_campaign,
)

campaign = load_campaign(sys.argv[1])
runner_extras, bench_extras = campaign_python_extras(campaign)
target = campaign.target
values = {
    "TARGET_NAME": target.name,
    "TRANSPORT": target.transport,
    "HOST": target.host or "",
    "USER": target.user or "",
    "PORT": str(target.port),
    "REMOTE_DIR": target.remote_dir or "",
    "SSH_CONNECT_TIMEOUT_S": str(target.ssh_connect_timeout_s),
    "RUNNER_EXTRAS": ",".join(runner_extras),
    "BENCH_EXTRAS": ",".join(bench_extras),
}
for key, value in values.items():
    print(f"{key}={shlex.quote(value)}")
PY
)"
eval "$meta"

if [[ $dry_run -eq 0 ]]; then
    if [[ "$TRANSPORT" == "local" ]]; then
        # 4a. Cible locale : runner et programme benchmarké dans des venvs distincts.
        ensure_local_venv "benchmark/runner" \
            "$REPO_ROOT/benchmark/runner/.venv" "$RUNNER_EXTRAS" "$PYTHON_BIN"
        ensure_local_venv "benchmark/to_benchmark" \
            "$REPO_ROOT/benchmark/to_benchmark/.venv" "$BENCH_EXTRAS" "$PYTHON_BIN"
    elif [[ "$TRANSPORT" == "ssh" ]]; then
        # 4b. Cible distante : synchroniser les sources puis créer/réparer les venvs.
        ssh_opts=(-o BatchMode=yes -o "ConnectTimeout=$SSH_CONNECT_TIMEOUT_S" -p "$PORT")
        ssh_target="$HOST"
        if [[ -n "$USER" ]]; then
            ssh_target="$USER@$HOST"
        fi

        printf '[ssh] synchronisation des sources vers %s:%s\n' \
            "$ssh_target" "$REMOTE_DIR" >&2
        tar -C "$REPO_ROOT" -cf - \
            --exclude='.venv' \
            --exclude='__pycache__' \
            --exclude='*.egg-info' \
            --exclude='.project-stamp' \
            benchmark/runner benchmark/to_benchmark |
            ssh "${ssh_opts[@]}" "$ssh_target" \
                "mkdir -p $(quote_sh "$REMOTE_DIR") && tar -C $(quote_sh "$REMOTE_DIR") -xf -"

        printf '[ssh] préparation des venvs sur %s (extras runner=%s, to_benchmark=%s)\n' \
            "$ssh_target" "${RUNNER_EXTRAS:-aucun}" "${BENCH_EXTRAS:-aucun}" >&2
        ssh "${ssh_opts[@]}" "$ssh_target" bash -s -- \
            "$REMOTE_DIR" "python3.8" "$RUNNER_EXTRAS" "$BENCH_EXTRAS" <<'REMOTE'
set -euo pipefail
REMOTE_DIR=$1
PYTHON_BIN=$2
RUNNER_EXTRAS=$3
BENCH_EXTRAS=$4

cd "$REMOTE_DIR"
PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
"$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)' || {
    echo "Erreur : python >= 3.9 requis sur la cible (détecté $PY_VER)" >&2
    exit 2
}

install_target_venv() {
    local component=$1
    local venv=$2
    local extras=$3
    local pyproject="$component/pyproject.toml"
    local stamp
    stamp="$(
        {
            printf 'python=%s\nextras=%s\n' "$PY_VER" "$extras"
            cat "$pyproject"
        } | sha256sum | awk '{print $1}'
    )"
    if [[ -f "$venv/.project-stamp" && -x "$venv/bin/python" ]] &&
        [[ "$(cat "$venv/.project-stamp")" == "$stamp" ]]; then
        echo "[venv] à jour : $venv (extras=${extras:-aucun})" >&2
        return 0
    fi
    echo "[venv] préparation : $venv (Python $PY_VER, extras=${extras:-aucun})" >&2
    rm -rf "$venv"
    "$PYTHON_BIN" -m venv --system-site-packages "$venv"
    "$venv/bin/python" -m pip install --disable-pip-version-check -q --upgrade "pip<24.1" "setuptools<75.4" wheel
    local spec="$component"
    if [[ -n "$extras" ]]; then
        spec="${component}[${extras}]"
    fi
    "$venv/bin/python" -m pip install --disable-pip-version-check -q "$spec"
    printf '%s\n' "$stamp" > "$venv/.project-stamp"
}

install_target_venv benchmark/runner benchmark/runner/.venv "$RUNNER_EXTRAS"
install_target_venv benchmark/to_benchmark benchmark/to_benchmark/.venv "$BENCH_EXTRAS"
REMOTE
    else
        die "transport de cible inconnu : $TRANSPORT"
    fi
else
    printf '[dry-run] préparation des venvs cible ignorée (plan uniquement)\n' >&2
fi

# 5. Lancement de l'orchestrateur (il ne fait qu'orchestrer : plan, transport,
# lancement et collecte, sans aucune installation).
exec "$(get_venv_python "$ORCH_VENV")" -m benchmark_orchestrator.cli run \
    --config "$campaign_abs" "${extra_args[@]}"
