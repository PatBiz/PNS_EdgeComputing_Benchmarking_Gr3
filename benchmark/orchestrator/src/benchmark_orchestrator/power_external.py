"""Import et alignement d'une trace de wattmètre externe sur meta.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .collector import integrate_external_power, load_json_file


def energy_from_wattmeter(
    power_csv: str | Path,
    meta_json: str | Path,
    *,
    p_idle_w: float = 0.0,
    n_frames: int | None = None,
) -> dict[str, Any]:
    meta = load_json_file(Path(meta_json))
    if n_frames is None:
        n_frames = int(meta.get("job", {}).get("run", {}).get("frames") or 0)
        if n_frames <= 0:
            result_path = Path(meta_json).with_name("result.json")
            if result_path.exists():
                result = load_json_file(result_path)
                n_frames = int(result.get("summary", {}).get("measure_frames") or 0)
    if n_frames is None or n_frames <= 0:
        return {"available": False, "reason": "nombre d'images mesurées inconnu"}
    return integrate_external_power(
        Path(power_csv), meta, n_frames=n_frames, p_idle_w=p_idle_w
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--power", required=True, help="CSV du wattmètre externe")
    parser.add_argument("--meta", required=True, help="meta.json du run")
    parser.add_argument("--idle", type=float, default=0.0, help="P_idle en W")
    parser.add_argument("--frames", type=int, default=None, help="Nombre d'images")
    args = parser.parse_args()
    print(
        json.dumps(
            energy_from_wattmeter(
                args.power, args.meta, p_idle_w=args.idle, n_frames=args.frames
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
