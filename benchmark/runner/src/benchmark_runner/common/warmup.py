"""Critères de stabilisation du warmup (fenêtre glissante de 60 s)."""

from __future__ import annotations

from collections import deque


class WarmupStabilizer:
    """Fenêtre glissante : pente T° < 0,5 °C/min, FPS ±2 %, pas de bit 3 récent."""

    def __init__(self, window_s: float = 60.0) -> None:
        self.window_s = window_s
        self.history: deque[tuple[float, float | None, int, int]] = deque()
        self.prev_window_fps: float | None = None
        self.last_bit3_time_s: float | None = None

    def update(
        self,
        now_s: float,
        temp_c: float | None,
        n_frames: int,
        soft_temp_bit3: int,
    ) -> bool:
        if soft_temp_bit3:
            self.last_bit3_time_s = now_s
        self.history.append((now_s, temp_c, n_frames, soft_temp_bit3))
        while self.history and (now_s - self.history[0][0]) > self.window_s:
            self.history.popleft()

        if len(self.history) < 2:
            return False
        dt_span = self.history[-1][0] - self.history[0][0]
        if dt_span < self.window_s * 0.95:
            return False

        d_frames = self.history[-1][2] - self.history[0][2]
        cur_fps = d_frames / max(1e-6, dt_span)
        fps_ok = True
        if self.prev_window_fps is not None and self.prev_window_fps > 1e-6:
            fps_ok = abs(cur_fps - self.prev_window_fps) / self.prev_window_fps <= 0.02
        self.prev_window_fps = cur_fps

        t0_val, t1_val = self.history[0][1], self.history[-1][1]
        temp_ok = True
        if t0_val is not None and t1_val is not None:
            slope_per_min = ((t1_val - t0_val) / max(1e-6, dt_span)) * 60.0
            temp_ok = abs(slope_per_min) < 0.5

        bit3_ok = (self.last_bit3_time_s is None) or (
            (now_s - self.last_bit3_time_s) >= self.window_s
        )
        return bool(fps_ok and temp_ok and bit3_ok)
