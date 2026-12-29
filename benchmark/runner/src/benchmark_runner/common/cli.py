"""CLI commun des runners de plateforme."""

from __future__ import annotations

import argparse
import sys

from .loop import run_job
from .platform import PlatformAdapter


def adapter_cli(adapter: PlatformAdapter) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="Chemin du job.json")
    parser.add_argument("--out-dir", required=True, help="Dossier de sortie du run")
    parser.add_argument(
        "--pipelined",
        action="store_true",
        help="Force le mode pipeliné (surcharge job.run.execution_mode)",
    )
    args = parser.parse_args()
    sys.exit(
        run_job(
            args.job,
            args.out_dir,
            adapter,
            execution_mode_override="pipelined" if args.pipelined else None,
        )
    )
