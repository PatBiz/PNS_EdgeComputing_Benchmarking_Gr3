"""Sources d'images : dossier (préchargé en RAM), vidéo, caméra, Picamera2."""

from __future__ import annotations

import glob
import os

import cv2
import numpy as np

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class Source:
    def __init__(
        self,
        spec: str,
        width: int | None = None,
        height: int | None = None,
        preload_ram: bool = True,
    ) -> None:
        self.picam = None
        self.is_file = False
        self.is_dir = False
        self.image_paths: list[str] = []
        self._img_idx = 0
        self.cap = None
        self.current_name = ""
        self.ram_frames: list[tuple[str, np.ndarray, float]] | None = None
        self._ram_idx = 0
        self.fps = 30.0

        if spec == "picam":
            from picamera2 import Picamera2  # type: ignore

            self.picam = Picamera2()
            size = (width or 1280, height or 720)
            cfg = self.picam.create_video_configuration(
                main={"size": size, "format": "RGB888"}
            )
            self.picam.configure(cfg)
            self.picam.start()
        elif os.path.isdir(spec):
            self.is_dir = True
            self.image_paths = sorted(
                p
                for p in glob.glob(os.path.join(spec, "*"))
                if os.path.splitext(p)[1].lower() in IMAGE_EXTS
            )
            if not self.image_paths:
                raise RuntimeError(f"Aucune image trouvée dans {spec}")
            if preload_ram:
                loaded = []
                for idx, p in enumerate(self.image_paths):
                    im = cv2.imread(p)
                    if im is not None:
                        loaded.append((os.path.basename(p), im, float(idx)))
                if not loaded:
                    raise RuntimeError(f"Impossible de lire les images de {spec}")
                self.ram_frames = loaded
        else:
            self.is_file = not spec.isdigit()
            self.cap = cv2.VideoCapture(spec if self.is_file else int(spec))
            if not self.cap.isOpened():
                raise RuntimeError(f"Impossible d'ouvrir la source {spec}")
            if width and not self.is_file:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height and not self.is_file:
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.is_file and preload_ram:
                loaded_v = []
                f_idx = 0
                while True:
                    ok, fr = self.cap.read()
                    if not ok or fr is None:
                        break
                    pos = self.cap.get(cv2.CAP_PROP_POS_MSEC)
                    loaded_v.append(
                        (f"frame_{f_idx}", fr, float(pos if pos >= 0 else f_idx))
                    )
                    f_idx += 1
                self.ram_frames = loaded_v
                self.cap.release()
                self.cap = None

    def rewind(self) -> None:
        if self.ram_frames is not None:
            self._ram_idx = 0
        elif self.is_dir:
            self._img_idx = 0
        elif self.is_file and self.cap is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def read(self) -> tuple[bool, np.ndarray | None, float]:
        if self.picam is not None:
            self.current_name = "picam"
            return True, self.picam.capture_array(), -1.0
        if self.ram_frames is not None:
            if self._ram_idx >= len(self.ram_frames):
                return False, None, -1.0
            name, fr, pos = self.ram_frames[self._ram_idx]
            self._ram_idx += 1
            self.current_name = name
            return True, fr, pos
        if self.is_dir:
            if self._img_idx >= len(self.image_paths):
                return False, None, -1.0
            path = self.image_paths[self._img_idx]
            self.current_name = os.path.basename(path)
            img = cv2.imread(path)
            idx = self._img_idx
            self._img_idx += 1
            return (img is not None), img, float(idx)
        assert self.cap is not None
        ok, frame = self.cap.read()
        pos = self.cap.get(cv2.CAP_PROP_POS_MSEC) if self.is_file else -1.0
        self.current_name = f"frame_{int(pos)}" if self.is_file else "cam"
        return ok, frame, pos

    def close(self) -> None:
        if self.picam is not None:
            self.picam.stop()
        elif self.cap is not None:
            self.cap.release()
