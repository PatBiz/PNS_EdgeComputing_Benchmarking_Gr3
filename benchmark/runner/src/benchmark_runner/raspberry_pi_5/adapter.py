"""Adaptateur Raspberry Pi 5 : CPU uniquement, pas de Hailo."""

from __future__ import annotations

from benchmark_runner.common.platform import RaspberryPiAdapter


class RaspberryPi5Adapter(RaspberryPiAdapter):
    target_name = "raspberry_pi_5"
    accepted_targets = ("raspberry_pi_5", "rpi5")
    expected_model_substrings = ("raspberry pi 5",)
