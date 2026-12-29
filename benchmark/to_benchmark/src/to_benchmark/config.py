"""Schéma de configuration du programme benchmarké (modèle, pipeline, distance)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any


@dataclass
class ModelConfig:
    name: str
    path: str
    backend: str = "onnx"
    precision: str = "fp32"
    device: str | None = None
    imgsz: int = 320
    providers: list[str] = field(default_factory=lambda: ["CPUExecutionProvider"])
    threads: int = 4
    half: bool = False

    def resolved_path(self, repo_root: Path) -> Path:
        p = Path(self.path)
        return p if p.is_absolute() else (repo_root / p)


@dataclass
class PreprocessConfig:
    grayscale: bool = True
    filter: str = "laplacian"  # "none" | "laplacian"
    kernel_size: int = 3
    replicate_3ch: bool = True
    normalize: str = "div255"  # "div255" | "none"
    layout: str = "nchw_float"  # "nchw_float" | "nchw_float16" | "nhwc_uint8"
    pad_value: int = 114
    color_order: str = "bgr"  # "bgr" | "rgb" (conversion BGR -> RGB avant inférence)


@dataclass
class PostprocessConfig:
    decode: str = "yolo_raw"  # "yolo_raw" | "yolo_e2e"
    conf: float = 0.25
    iou: float = 0.5
    classes: list[int] | None = None
    confirm_n: int = 1


@dataclass
class CameraConfig:
    forward_m: float = 0.0925
    y_m: float = -0.0015
    height_m: float = 0.1425
    pitch_deg: float = 28.0
    width_px: int = 640
    height_px: int = 480
    hfov_deg: float = 66.0
    # Intrinsèques optionnelles (px à la résolution width_px x height_px).
    fx: float | None = None
    fy: float | None = None
    cx: float | None = None
    cy: float | None = None
    calibration_path: str | None = None


@dataclass
class DistanceConfig:
    ball_diameter_m: float = 0.067
    camera: CameraConfig = field(default_factory=CameraConfig)
    diameter_method: str = "mean"  # "mean" | "max" | "min"
    border_px: float = 2.0
    smooth_window: int = 1
    smooth_max_gap: int = 3


@dataclass
class AlertConfig:
    mode: str = "none"  # "none" | "udp" | "mqtt"
    host: str = "127.0.0.1"
    port: int = 5005
    topic: str = "edge/ball/alert"


@dataclass
class ProgramConfig:
    model: ModelConfig
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    postprocess: PostprocessConfig = field(default_factory=PostprocessConfig)
    distance: DistanceConfig = field(default_factory=DistanceConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ProgramConfig":
        if "model" not in data:
            raise ValueError("Configuration invalide : clé 'model' manquante")
        allowed = {f.name for f in fields(cls)}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Champ(s) inconnu(s) dans la configuration : {sorted(unknown)}")
        model = _build_dataclass(ModelConfig, data["model"], "model")
        preprocess = _build_dataclass(PreprocessConfig, data.get("preprocess", {}), "preprocess")
        postprocess = _build_dataclass(PostprocessConfig, data.get("postprocess", {}), "postprocess")
        distance_data = dict(data.get("distance", {}))
        camera_data = distance_data.pop("camera", {})
        distance = _build_dataclass(DistanceConfig, distance_data, "distance")
        distance.camera = _build_dataclass(CameraConfig, camera_data, "distance.camera")
        alert = _build_dataclass(AlertConfig, data.get("alert", {}), "alert")
        cfg = cls(
            model=model,
            preprocess=preprocess,
            postprocess=postprocess,
            distance=distance,
            alert=alert,
        )
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if self.model.backend not in {"onnx", "ultralytics", "tensorrt"}:
            raise ValueError(
                f"Backend non supporté : {self.model.backend!r} "
                "(attendu : onnx, ultralytics, tensorrt)"
            )
        if self.model.imgsz <= 0:
            raise ValueError("model.imgsz doit être > 0")
        if self.preprocess.filter not in {"none", "laplacian"}:
            raise ValueError("preprocess.filter doit être 'none' ou 'laplacian'")
        if self.preprocess.layout not in {"nchw_float", "nchw_float16", "nhwc_uint8"}:
            raise ValueError(f"preprocess.layout invalide : {self.preprocess.layout!r}")
        if self.preprocess.normalize not in {"div255", "none"}:
            raise ValueError("preprocess.normalize doit être 'div255' ou 'none'")
        if self.preprocess.color_order not in {"bgr", "rgb"}:
            raise ValueError("preprocess.color_order doit être 'bgr' ou 'rgb'")
        if self.postprocess.decode not in {"yolo_raw", "yolo_e2e"}:
            raise ValueError("postprocess.decode doit être 'yolo_raw' ou 'yolo_e2e'")
        if not 0.0 <= self.postprocess.conf <= 1.0:
            raise ValueError("postprocess.conf doit être dans [0, 1]")
        if self.postprocess.confirm_n < 1:
            raise ValueError("postprocess.confirm_n doit être >= 1")
        if self.distance.ball_diameter_m <= 0:
            raise ValueError("distance.ball_diameter_m doit être > 0")
        if self.distance.diameter_method not in {"mean", "max", "min"}:
            raise ValueError(
                "distance.diameter_method doit être 'mean', 'max' ou 'min'"
            )
        if self.distance.border_px < 0:
            raise ValueError("distance.border_px doit être >= 0")
        if self.distance.smooth_window < 1:
            raise ValueError("distance.smooth_window doit être >= 1")
        if self.distance.smooth_max_gap < 0:
            raise ValueError("distance.smooth_max_gap doit être >= 0")
        cam = self.distance.camera
        if cam.width_px <= 0 or cam.height_px <= 0 or cam.hfov_deg <= 0:
            raise ValueError("Paramètres caméra invalides")
        for name in ("fx", "fy"):
            value = getattr(cam, name)
            if value is not None and value <= 0:
                raise ValueError(f"distance.camera.{name} doit être > 0")
        if self.alert.mode not in {"none", "udp", "mqtt"}:
            raise ValueError("alert.mode doit être 'none', 'udp' ou 'mqtt'")


def _build_dataclass(cls: type, data: dict[str, Any], label: str) -> Any:
    allowed = {f.name for f in fields(cls)}
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"Champ(s) inconnu(s) dans {label} : {sorted(unknown)}")
    return cls(**data)


def load_program_config(path: str | Path) -> ProgramConfig:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return ProgramConfig.from_dict(data)
