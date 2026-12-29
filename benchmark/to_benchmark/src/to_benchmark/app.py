"""Boucle autonome du programme benchmarké (démonstration / test)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .config import load_program_config
from .pipeline import Pipeline
from .sources import Source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()

    cfg = load_program_config(args.config)
    repo_root = Path(args.repo_root).resolve()
    pipeline = Pipeline(cfg, repo_root=repo_root)
    src = Source(args.source, preload_ram=True)
    frames = 0
    confirmed = 0
    t_start = time.perf_counter()
    try:
        while True:
            ok, frame, _ = src.read()
            if not ok or frame is None:
                if args.loop:
                    src.rewind()
                    continue
                break
            t1 = time.perf_counter_ns()
            res = pipeline.process_frame(frame, t1)
            frames += 1
            confirmed += res.confirmed
            if args.duration and (time.perf_counter() - t_start) >= args.duration:
                break
    finally:
        src.close()
        pipeline.close()

    print(
        json.dumps(
            {"frames": frames, "confirmed": confirmed, "elapsed_s": time.perf_counter() - t_start},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
