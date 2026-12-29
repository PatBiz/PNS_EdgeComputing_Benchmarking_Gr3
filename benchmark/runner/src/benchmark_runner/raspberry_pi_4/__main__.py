"""Point d'entrée du runner raspberry pi 4."""

from __future__ import annotations

from benchmark_runner.common.cli import adapter_cli

from .adapter import RaspberryPi4Adapter


def main() -> None:
    adapter_cli(RaspberryPi4Adapter())


if __name__ == "__main__":
    main()
