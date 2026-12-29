"""Backends d'inférence interchangeables, sélectionnés par configuration."""


from __future__ import annotations

import numpy as np

from .config import ModelConfig


class BackendUnavailableError(RuntimeError):
    """Runtime/modèle absent ou incompatible (configuration non faisable)."""


class Backend:
    layout = "nchw_float"

    def infer(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class UltralyticsBackend(Backend):
    layout = "nchw_float"

    def __init__(self, cfg: ModelConfig, repo_root) -> None:
        self.cfg = cfg
        try:
            import torch
            from ultralytics.nn.autobackend import AutoBackend
        except ImportError as exc:
            raise BackendUnavailableError(
                "ultralytics/torch indisponible pour ce backend"
            ) from exc
        model_path = cfg.resolved_path(repo_root)
        if not model_path.exists():
            raise BackendUnavailableError(f"Modèle introuvable : {model_path}")
        self.torch = torch
        device = cfg.device
        if device is None:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.m = AutoBackend(str(model_path), device=self.device, fp16=cfg.half, verbose=False)
        self.half = bool(getattr(self.m, "fp16", False))

    def infer(self, x: np.ndarray) -> np.ndarray:
        t = self.torch.from_numpy(x).to(self.device)
        t = t.half() if self.half else t
        with self.torch.inference_mode():
            y = self.m(t)
        y = y[0] if isinstance(y, (list, tuple)) else y
        if self.device.type == "cuda":
            self.torch.cuda.synchronize()
        return y.float().cpu().numpy()


class OnnxBackend(Backend):
    layout = "nchw_float"

    def __init__(self, cfg: ModelConfig, repo_root) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise BackendUnavailableError("onnxruntime indisponible") from exc
        model_path = cfg.resolved_path(repo_root)
        if not model_path.exists():
            raise BackendUnavailableError(f"Modèle introuvable : {model_path}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(cfg.threads))
        avail = ort.get_available_providers()
        requested = cfg.providers or ["CPUExecutionProvider"]
        chosen = [p for p in requested if p in avail]
        if not chosen:
            raise BackendUnavailableError(
                f"Aucun provider ONNX Runtime demandé disponible "
                f"(demandés={requested}, disponibles={avail})"
            )
        self.session = ort.InferenceSession(str(model_path), so, providers=chosen)
        self.active_providers = self.session.get_providers()
        inp_meta = self.session.get_inputs()[0]
        self.input_name = inp_meta.name
        if "float16" in str(inp_meta.type):
            self.layout = "nchw_float16"

    def infer(self, x: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: x})[0]


def make_backend(cfg: ModelConfig, repo_root) -> Backend:
    if cfg.backend == "onnx":
        return OnnxBackend(cfg, repo_root)
    if cfg.backend in {"ultralytics", "tensorrt"}:
        # Les .engine TensorRT sont chargés via AutoBackend Ultralytics.
        return UltralyticsBackend(cfg, repo_root)
    raise BackendUnavailableError(f"Backend non supporté : {cfg.backend}")
