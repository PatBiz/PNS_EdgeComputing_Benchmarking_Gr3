"""Envoi d'alerte UDP/MQTT (ou aucun envoi)."""

from __future__ import annotations

import json
import socket
from typing import Any

from .config import AlertConfig


class AlertSender:
    def __init__(self, cfg: AlertConfig) -> None:
        self.cfg = cfg
        self.mode = cfg.mode
        self._sock: socket.socket | None = None
        self._mqtt: Any = None
        if self.mode == "udp":
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        elif self.mode == "mqtt":
            try:
                import paho.mqtt.client as mqtt
            except ImportError as exc:  # pragma: no cover - dépend optionnelle
                raise RuntimeError(
                    "paho-mqtt est requis pour alert.mode='mqtt'"
                ) from exc
            client = mqtt.Client()
            client.connect(cfg.host, cfg.port, keepalive=60)
            client.loop_start()
            self._mqtt = client

    def send(self, payload: dict[str, Any]) -> None:
        if self.mode == "none":
            return
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if self.mode == "udp" and self._sock is not None:
            self._sock.sendto(raw, (self.cfg.host, self.cfg.port))
        elif self.mode == "mqtt" and self._mqtt is not None:
            self._mqtt.publish(self.cfg.topic, raw, qos=0)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        if self._mqtt is not None:
            self._mqtt.loop_stop()
            self._mqtt.disconnect()
            self._mqtt = None
