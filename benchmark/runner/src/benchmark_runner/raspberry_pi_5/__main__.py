"""Point d'entrée du runner raspberry pi 5."""

from __future__ import annotations

from benchmark_runner.common.cli import adapter_cli

from .adapter import RaspberryPi5Adapter


def main() -> None:
    adapter_cli(RaspberryPi5Adapter())


if __name__ == "__main__":
    main()
