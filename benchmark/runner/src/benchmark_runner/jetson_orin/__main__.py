"""Point d'entrée du runner jetson orin."""

from __future__ import annotations

from benchmark_runner.common.cli import adapter_cli

from .adapter import JetsonOrinAdapter


def main() -> None:
    adapter_cli(JetsonOrinAdapter())


if __name__ == "__main__":
    main()
