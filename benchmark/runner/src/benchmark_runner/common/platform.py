"""Interface d'adaptation matérielle pour les runners cibles."""

import importlib.util
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .telemetry import HardwareMonitor


class NotFeasibleError(RuntimeError):
    """La configuration n'est pas faisable sur cette cible (raison explicite)."""


def _allow_mismatch() -> bool:
    return os.environ.get("BENCHMARK_ALLOW_PLATFORM_MISMATCH") == "1"


class PlatformAdapter:
    target_name = "generic"
    accepted_targets: tuple[str, ...] = ()
    expected_model_substrings: tuple[str, ...] = ()
    platform_kind = "generic"
    supported_backends: tuple[str, ...] = ("onnx", "ultralytics", "tensorrt")
    requires_arm64 = False

    def __init__(self) -> None:
        self._original_governor: str | None = None
        self._governor_path = Path(
            "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
        )
        self.applied_power_mode: str | None = None

    # ------------------------------------------------------------------ preflight
    def detected_model(self) -> str | None:
        for p in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
            try:
                return Path(p).read_text(encoding="utf-8", errors="ignore").strip(
                    "\x00 \n"
                )
            except OSError:
                continue
        return None

    def _accepted_targets(self) -> tuple[str, ...]:
        if self.accepted_targets:
            return self.accepted_targets
        return (self.target_name,)

    def _prepare_model_artifact(
        self, job, repo_root: Path, details: dict[str, Any]
    ) -> None:
        """Surchargé si un artefact modèle doit être généré avant le préflight."""

    def _validate_backend(self, job, repo_root: Path) -> dict[str, Any]:
        model_cfg = job.program.model
        backend = model_cfg.backend
        if backend == "hailo":
            raise NotFeasibleError("Backend Hailo hors périmètre du projet")
        if backend not in self.supported_backends:
            raise NotFeasibleError(
                f"Backend {backend!r} non supporté sur {self.target_name} "
                f"(supportés : {', '.join(self.supported_backends)})"
            )
        model_path = model_cfg.resolved_path(repo_root)
        details: dict[str, Any] = {"model_path": str(model_path)}
        if backend == "onnx":
            if not model_path.exists():
                raise NotFeasibleError(f"Modèle introuvable : {model_path}")
            try:
                import onnxruntime as ort  # type: ignore
            except ImportError as exc:
                raise NotFeasibleError(
                    "onnxruntime indisponible (installer l'extra [onnx])"
                ) from exc
            available = ort.get_available_providers()
            requested = model_cfg.providers or ["CPUExecutionProvider"]
            chosen = [provider for provider in requested if provider in available]
            if not chosen:
                raise NotFeasibleError(
                    "Aucun provider ONNX Runtime demandé disponible "
                    f"(demandés={requested}, disponibles={available})"
                )
            if self.platform_kind == "pi" and not any(
                p in {"CPUExecutionProvider", "XNNPACKExecutionProvider"}
                for p in chosen
            ):
                raise NotFeasibleError(
                    "Les Raspberry Pi sont CPU uniquement : "
                    "provider CPUExecutionProvider ou XNNPACKExecutionProvider requis"
                )
            details["available_providers"] = available
            details["selected_providers"] = chosen
        elif backend in {"ultralytics", "tensorrt"}:
            for module in ("torch", "ultralytics"):
                if importlib.util.find_spec(module) is None:
                    raise NotFeasibleError(
                        f"Module Python {module!r} indisponible "
                        f"(backend {backend})"
                    )
            if backend == "tensorrt" and importlib.util.find_spec("tensorrt") is None:
                raise NotFeasibleError(
                    "Module Python 'tensorrt' indisponible (backend tensorrt)"
                )
            if backend == "tensorrt" and self.platform_kind != "jetson":
                raise NotFeasibleError(
                    "Le backend TensorRT n'est supporté que sur Jetson Orin"
                )
            if backend == "tensorrt":
                details["jetson_runtime_check"] = True
                self._prepare_model_artifact(job, repo_root, details)
            if not model_path.exists():
                raise NotFeasibleError(f"Modèle introuvable : {model_path}")
        return details

    def _preflight_platform(
        self, job, repo_root: Path, details: dict[str, Any]
    ) -> None:
        """Surchargé par les adaptateurs plateforme si nécessaire."""

    def preflight(self, job, repo_root: Path) -> dict[str, Any]:
        mismatch_allowed = _allow_mismatch()
        if job.target not in self._accepted_targets() and not mismatch_allowed:
            raise NotFeasibleError(
                f"Runner {self.target_name!r} incompatible avec la cible "
                f"{job.target!r} (attendu : {', '.join(self._accepted_targets())})"
            )
        if self.requires_arm64 and platform.machine().lower() not in {
            "aarch64",
            "arm64",
        } and not mismatch_allowed:
            raise NotFeasibleError(
                f"Architecture {platform.machine()!r} non supportée "
                f"pour {self.target_name} (ARM64 attendu)"
            )

        detected = self.detected_model()
        if detected and self.expected_model_substrings and not mismatch_allowed:
            low = detected.lower()
            if not any(sub in low for sub in self.expected_model_substrings):
                raise NotFeasibleError(
                    f"Cible {self.target_name!r} attendue, matériel détecté : {detected!r}"
                )

        details = self._validate_backend(job, repo_root)
        self._preflight_platform(job, repo_root, details)
        details.update(
            {
                "adapter": self.target_name,
                "platform_kind": self.platform_kind,
                "detected_model": detected,
                "expected_model_substrings": list(self.expected_model_substrings),
                "supported_backends": list(self.supported_backends),
                "architecture": platform.machine(),
                "python": platform.python_version(),
            }
        )
        return details

    # ------------------------------------------------------------ power settings
    def apply_power_mode(self, job) -> None:
        if not job.opt("configure_power_mode"):
            return
        if self.platform_kind == "pi":
            governor = job.opt("governor") or "performance"
            if not self._governor_path.exists():
                raise NotFeasibleError("Chemin cpufreq scaling_governor indisponible")
            try:
                self._original_governor = self._governor_path.read_text().strip()
                self._governor_path.write_text(governor + "\n")
            except OSError as exc:
                raise NotFeasibleError(
                    f"Impossible de fixer le gouverneur CPU ({governor}) : {exc}"
                ) from exc
            self.applied_power_mode = f"governor={governor}"
        elif self.platform_kind == "jetson":
            mode = job.opt("power_mode")
            if mode is not None:
                if shutil.which("nvpmodel") is None:
                    raise NotFeasibleError("nvpmodel introuvable sur la cible")
                try:
                    subprocess.run(
                        ["nvpmodel", "-m", str(mode)],
                        check=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.PIPE,
                        text=True,
                    )
                except subprocess.CalledProcessError as exc:
                    raise NotFeasibleError(
                        f"Échec de nvpmodel -m {mode} : {exc.stderr.strip()}"
                    ) from exc
                self.applied_power_mode = f"nvpmodel={mode}"
            if job.opt("jetson_clocks"):
                if shutil.which("jetson_clocks") is None:
                    raise NotFeasibleError("jetson_clocks introuvable sur la cible")
                try:
                    subprocess.run(["jetson_clocks"], check=True)
                except subprocess.CalledProcessError as exc:
                    raise NotFeasibleError("Échec de jetson_clocks") from exc
                prefix = f"{self.applied_power_mode};" if self.applied_power_mode else ""
                self.applied_power_mode = f"{prefix}jetson_clocks"

    def restore(self) -> None:
        if (
            self.platform_kind == "pi"
            and self._original_governor
            and self._governor_path.exists()
        ):
            try:
                self._governor_path.write_text(self._original_governor + "\n")
            except OSError:
                pass
        # Le mode nvpmodel de la Jetson est laissé tel quel : sa restauration est
        # documentée comme manuelle dans le README de la plateforme.

    def telemetry(self) -> HardwareMonitor:
        return HardwareMonitor()

    def supported_backends_list(self) -> list[str]:
        return list(self.supported_backends)


class RaspberryPiAdapter(PlatformAdapter):
    """Base commune Raspberry Pi 4 / 5 (CPU uniquement, pas de NPU/Hailo)."""

    platform_kind = "pi"
    requires_arm64 = True
    supported_backends = ("onnx",)

    def _preflight_platform(
        self, job, repo_root: Path, details: dict[str, Any]
    ) -> None:
        # Les providers ont déjà été validés dans _validate_backend.
        details["npu"] = "absent"
        details["backend_target"] = "cpu"


class JetsonAdapter(PlatformAdapter):
    """Base commune Jetson Orin (GPU / TensorRT)."""

    platform_kind = "jetson"
    requires_arm64 = True
    supported_backends = ("tensorrt", "onnx", "ultralytics")

    def _preflight_platform(
        self, job, repo_root: Path, details: dict[str, Any]
    ) -> None:
        details["backend_target"] = "gpu"
        if job.program.model.backend == "onnx":
            try:
                import onnxruntime as ort  # type: ignore

                available = ort.get_available_providers()
            except ImportError as exc:
                raise NotFeasibleError("onnxruntime indisponible") from exc
            choices = set(available)
            if "CUDAExecutionProvider" not in choices and not _allow_mismatch():
                raise NotFeasibleError(
                    "Backend onnx sur Jetson : CUDAExecutionProvider indisponible "
                    f"(providers disponibles : {available})"
                )
