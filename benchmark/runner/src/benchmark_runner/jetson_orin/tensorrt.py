"""Préparation des moteurs TensorRT sur la cible Jetson.

Si le moteur ``.engine`` attendu par un job est absent, le runner le génère
pendant le préflight, avant le warmup et donc hors des mesures ``t1 → t4``.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from benchmark_runner.common.platform import NotFeasibleError

_TRTEXEC_FALLBACK = Path("/usr/src/tensorrt/bin/trtexec")


def _find_trtexec() -> str | None:
    found = shutil.which("trtexec")
    if found:
        return found
    if _TRTEXEC_FALLBACK.is_file() and os.access(_TRTEXEC_FALLBACK, os.X_OK):
        return str(_TRTEXEC_FALLBACK)
    return None


def _find_sources(model_path: Path, imgsz: int) -> tuple[Path | None, Path | None]:
    directory = model_path.parent
    stem = model_path.stem
    onnx_candidates: list[Path] = []
    base = stem
    for suffix in ("_fp16", "_fp32", "_int8"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    for candidate in (
        directory / f"{base}_fp32.onnx",
        directory / f"{stem}.onnx",
        *(sorted(directory.glob(f"*_{imgsz}_fp32.onnx"))),
    ):
        if candidate not in onnx_candidates:
            onnx_candidates.append(candidate)
    onnx_path = next((p for p in onnx_candidates if p.is_file()), None)

    pt_candidates = [directory / "ball_yolo26n.pt", *sorted(directory.glob("*.pt"))]
    pt_path = next((p for p in pt_candidates if p.is_file()), None)
    return onnx_path, pt_path


def _export_with_ultralytics(
    pt_path: Path, out_path: Path, imgsz: int, precision: str
) -> None:
    """Repli d'export via Ultralytics si ``trtexec`` n'est pas disponible."""
    from ultralytics import YOLO  # type: ignore

    model = YOLO(str(pt_path))
    exported = model.export(
        format="engine",
        imgsz=int(imgsz),
        device=0,
        half=(precision == "fp16"),
        int8=False,
    )
    if exported:
        exported_path = Path(str(exported))
        if exported_path.exists() and exported_path.resolve() != out_path.resolve():
            shutil.move(str(exported_path), str(out_path))
    if not out_path.exists() or out_path.stat().st_size <= 0:
        raise RuntimeError("export Ultralytics n'a produit aucun moteur exploitable")


def ensure_tensorrt_engine(
    model_path: str | Path,
    *,
    imgsz: int,
    precision: str,
    half: bool = False,
) -> dict[str, Any]:
    """Vérifie ou génère le moteur TensorRT attendu par le job.

    Retourne des informations de traçabilité à ajouter à ``meta.json``.
    """
    path = Path(model_path)
    precision = str(precision).lower()
    if path.exists() and path.stat().st_size > 0:
        return {
            "engine_generated": False,
            "engine_path": str(path),
            "engine_source": "existing",
            "engine_precision": precision,
            "engine_imgsz": int(imgsz),
        }

    if precision == "int8":
        raise NotFeasibleError(
            f"Moteur TensorRT INT8 introuvable : {path}. "
            "Le support INT8 réel n'est pas encore implémenté (voir TODO.md)."
        )
    if precision not in {"fp32", "fp16"}:
        raise NotFeasibleError(
            f"Précision TensorRT non supportée pour la génération : {precision!r}"
        )
    if int(imgsz) <= 0:
        raise NotFeasibleError(f"imgsz invalide pour la génération TensorRT : {imgsz!r}")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError as exc:
        raise NotFeasibleError(
            f"Impossible de nettoyer le fichier temporaire {tmp_path} : {exc}"
        ) from exc

    onnx_path, pt_path = _find_sources(path, int(imgsz))
    trtexec = _find_trtexec()
    method: str
    source: Path

    try:
        if onnx_path is not None and trtexec is not None:
            method = "trtexec"
            source = onnx_path
            cmd = [
                trtexec,
                f"--onnx={onnx_path}",
                f"--saveEngine={tmp_path}",
                "--useCudaGraph",
                "--useSpinWait",
            ]
            if precision == "fp16" or half:
                cmd.append("--fp16")
            proc = subprocess.run(
                cmd,
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip().splitlines()
                tail = detail[-1] if detail else f"code {proc.returncode}"
                raise NotFeasibleError(f"Échec de trtexec pour {path.name} : {tail}")
        elif pt_path is not None:
            method = "ultralytics"
            source = pt_path
            _export_with_ultralytics(pt_path, tmp_path, int(imgsz), precision)
        else:
            raise NotFeasibleError(
                f"Moteur TensorRT introuvable : {path}, et aucune source "
                f"ONNX/PT exploitable dans {path.parent} pour imgsz={imgsz}"
            )

        if not tmp_path.exists() or tmp_path.stat().st_size <= 0:
            raise NotFeasibleError(
                f"La génération du moteur TensorRT a échoué (sortie absente ou vide) : {path}"
            )
        tmp_path.replace(path)
    except NotFeasibleError:
        tmp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        tmp_path.unlink(missing_ok=True)
        raise NotFeasibleError(
            f"Échec de génération du moteur TensorRT {path.name} : {exc}"
        ) from exc

    return {
        "engine_generated": True,
        "engine_path": str(path),
        "engine_source": str(source),
        "engine_method": method,
        "engine_precision": precision,
        "engine_imgsz": int(imgsz),
    }
