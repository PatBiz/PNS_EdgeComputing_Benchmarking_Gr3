"""Worker du programme benchmarké, exécuté dans le venv ``to_benchmark``."""

from __future__ import annotations

import argparse
import os
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--preflight", required=True)
    args = parser.parse_args()

    runner_src = os.environ.get("BENCHMARK_RUNNER_SRC")
    if runner_src and runner_src not in sys.path:
        sys.path.insert(0, runner_src)
    try:
        from benchmark_runner.common.loop import worker_entry
    except ImportError as exc:  # pragma: no cover
        print(f"Impossible de charger le socle runner : {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    raise SystemExit(worker_entry(args.job, args.out_dir, args.preflight))


if __name__ == "__main__":
    main()
