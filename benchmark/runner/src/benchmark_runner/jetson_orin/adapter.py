"""Adaptateur Jetson Orin Nano : GPU et TensorRT.

Les imports CUDA/TensorRT sont volontairement localisés dans ce sous-module et
effectués à l'exécution, afin de ne pas casser l'import du paquet runner sur les
autres plateformes.
"""

from __future__ import annotations

from typing import Any
from pathlib import Path

from benchmark_runner.common.platform import (
    JetsonAdapter,
    NotFeasibleError,
    _allow_mismatch,
)


class JetsonOrinAdapter(JetsonAdapter):
    target_name = "jetson_orin"
    accepted_targets = ("jetson_orin", "jetson")
    expected_model_substrings = ("jetson", "orin")

    def _prepare_model_artifact(
        self, job, repo_root: Path, details: dict[str, Any]
    ) -> None:
        model_cfg = job.program.model
        if model_cfg.backend != "tensorrt":
            return
        from .tensorrt import ensure_tensorrt_engine

        info = ensure_tensorrt_engine(
            model_cfg.resolved_path(repo_root),
            imgsz=int(model_cfg.imgsz),
            precision=str(model_cfg.precision),
            half=bool(model_cfg.half),
        )
        details.update(info)

    def _preflight_platform(
        self, job, repo_root: Path, details: dict[str, Any]
    ) -> None:
        super()._preflight_platform(job, repo_root, details)
        backend = job.program.model.backend
        if backend == "tensorrt":
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
            details["cuda_available"] = cuda_available
            details["torch_version"] = getattr(torch, "__version__", None)
            if not cuda_available and not _allow_mismatch():
                raise NotFeasibleError(
                    "CUDA indisponible sur la Jetson (torch.cuda.is_available() == False)"
                )
            try:
                import tensorrt as trt  # type: ignore

                details["tensorrt_version"] = getattr(trt, "__version__", None)
            except ImportError:  # pragma: no cover
                pass
