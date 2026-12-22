#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$SCRIPT_DIR/benchmarking"
VENV_DIR="$BENCH_DIR/.venv"
PYPROJECT="$BENCH_DIR/pyproject.toml"
STAMP="$VENV_DIR/.project-stamp"

# Python compatible avec requires-python (>=3.13) du pyproject.toml.
PYTHON="${PYTHON:-}"
if [[ -z "$PYTHON" ]]; then
    for candidate in python3.13 python3.14 python3; do
        if command -v "$candidate" >/dev/null 2>&1 \
            && "$candidate" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 13) else 1)'; then
            PYTHON="$candidate"
            break
        fi
    done
fi
if [[ -z "$PYTHON" ]]; then
    echo "Erreur : aucun interpréteur Python trouvé (>=3.13 requis)." >&2
    exit 1
fi

# Empreinte du projet (pyproject.toml + version Python) pour savoir si le venv correspond.
PROJECT_STAMP="$("$PYTHON" - "$PYPROJECT" <<'EOF'
import hashlib
import sys
from pathlib import Path

content = Path(sys.argv[1]).read_bytes()
digest = hashlib.sha256(content).hexdigest()
print(f"{digest} {sys.version_info.major}.{sys.version_info.minor}")
EOF
)"

needs_install=false
if [[ ! -x "$VENV_DIR/bin/python" || ! -f "$STAMP" ]]; then
    needs_install=true
elif [[ "$(cat "$STAMP")" != "$PROJECT_STAMP" ]]; then
    needs_install=true
fi

if [[ "$needs_install" == true ]]; then
    echo "Installation de l'environnement de benchmark dans $VENV_DIR ..."
    rm -rf "$VENV_DIR"
    "$PYTHON" -m venv "$VENV_DIR"
    "$VENV_DIR/bin/python" -m pip install --upgrade pip
    "$VENV_DIR/bin/python" -m pip install -e "$BENCH_DIR"
    printf '%s\n' "$PROJECT_STAMP" > "$STAMP"
fi

exec "$VENV_DIR/bin/python" "$BENCH_DIR/src/main.py" "$@"
