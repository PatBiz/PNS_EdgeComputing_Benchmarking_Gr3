"""Adaptateur Raspberry Pi 4 : CPU uniquement, pas de NPU ni de Hailo."""

from __future__ import annotations

from benchmark_runner.common.platform import RaspberryPiAdapter


class RaspberryPi4Adapter(RaspberryPiAdapter):
    target_name = "raspberry_pi_4"
    accepted_targets = ("raspberry_pi_4", "rpi4")
    expected_model_substrings = ("raspberry pi 4",)
