"""Cursor stabilization primitives for AirTouch:
1. OneEuroFilter2D: speed-adaptive low-pass filter using real monotonic timestamps.
2. AdaptiveDeadzone2D: geometric leash deadzone that kills stationary tremor WITHOUT
   swallowing continuous slow fine movements.
3. PositionRingBuffer: ~120 ms trajectory history for optional dynamic click rewind.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass


def _smoothing_factor(dt_sec: float, cutoff_hz: float) -> float:
    r = 2.0 * math.pi * max(cutoff_hz, 1e-4) * dt_sec
    return r / (r + 1.0)


def _exponential_smoothing(alpha: float, x: float, x_prev: float) -> float:
    return alpha * x + (1.0 - alpha) * x_prev


class OneEuroFilter2D:
    """Casiez et al. (CHI 2012) One Euro Filter in 2D pixel space.

    Uses real monotonic timestamps so smoothing behavior stays consistent across
    24 / 30 / 60 FPS cameras.
    """

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.008,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._last_ts_ms: int | None = None
        self._x_prev: float = 0.0
        self._y_prev: float = 0.0
        self._dx_prev: float = 0.0
        self._dy_prev: float = 0.0
        self._initialized: bool = False

    def configure(self, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

    def reset(self, pos: tuple[float, float] | None = None, ts_ms: int | None = None) -> None:
        self._dx_prev = 0.0
        self._dy_prev = 0.0
        if pos is None:
            self._initialized = False
            self._last_ts_ms = None
        else:
            self._x_prev = float(pos[0])
            self._y_prev = float(pos[1])
            self._last_ts_ms = ts_ms
            self._initialized = True

    def filter(self, x: float, y: float, timestamp_ms: int) -> tuple[float, float]:
        fx = float(x)
        fy = float(y)
        if not self._initialized or self._last_ts_ms is None:
            self._x_prev = fx
            self._y_prev = fy
            self._dx_prev = 0.0
            self._dy_prev = 0.0
            self._last_ts_ms = timestamp_ms
            self._initialized = True
            return fx, fy

        dt_ms = timestamp_ms - self._last_ts_ms
        if dt_ms <= 0:
            # Guard against duplicate/non-monotonic timestamp without NaN/div-by-zero
            return self._x_prev, self._y_prev

        dt_sec = min(max(dt_ms / 1000.0, 1e-3), 0.25)
        self._last_ts_ms = timestamp_ms

        # Filtered derivative (velocity in px/sec)
        a_d = _smoothing_factor(dt_sec, self.d_cutoff)
        dx = (fx - self._x_prev) / dt_sec
        dy = (fy - self._y_prev) / dt_sec
        dx_hat = _exponential_smoothing(a_d, dx, self._dx_prev)
        dy_hat = _exponential_smoothing(a_d, dy, self._dy_prev)

        # Speed-adaptive cutoff per axis (coupled via Euclidean speed for isotropic feel)
        speed = math.hypot(dx_hat, dy_hat)
        cutoff = self.min_cutoff + self.beta * speed
        a = _smoothing_factor(dt_sec, cutoff)

        x_hat = _exponential_smoothing(a, fx, self._x_prev)
        y_hat = _exponential_smoothing(a, fy, self._y_prev)

        self._x_prev = x_hat
        self._y_prev = y_hat
        self._dx_prev = dx_hat
        self._dy_prev = dy_hat
        return x_hat, y_hat


class AdaptiveDeadzone2D:
    """Geometric leash deadzone (keeps floating-point committed position).

    - Stationary jitter within radius `deadzone_px` produces ZERO output change.
    - Continuous slow motion smoothly pulls the leash forward once cumulative
      distance from `committed` exceeds `deadzone_px`, so tiny steady movements
      are NEVER swallowed frame-by-frame.
    """

    def __init__(self, deadzone_px: float = 2.0) -> None:
        self.deadzone_px = max(0.0, float(deadzone_px))
        self._cx: float = 0.0
        self._cy: float = 0.0
        self._initialized: bool = False

    def reset(self, pos: tuple[float, float] | None = None) -> None:
        if pos is None:
            self._initialized = False
        else:
            self._cx = float(pos[0])
            self._cy = float(pos[1])
            self._initialized = True

    def apply(self, x: float, y: float) -> tuple[float, float]:
        tx = float(x)
        ty = float(y)
        if not self._initialized:
            self._cx = tx
            self._cy = ty
            self._initialized = True
            return self._cx, self._cy

        if self.deadzone_px <= 1e-6:
            self._cx = tx
            self._cy = ty
            return self._cx, self._cy

        dx = tx - self._cx
        dy = ty - self._cy
        dist = math.hypot(dx, dy)
        if dist <= self.deadzone_px:
            return self._cx, self._cy

        # Pull committed position smoothly along the excess beyond the deadzone circle
        excess = dist - self.deadzone_px
        scale = excess / dist
        self._cx += dx * scale
        self._cy += dy * scale
        return self._cx, self._cy


@dataclass(slots=True)
class CursorSample:
    timestamp_ms: int
    x: float
    y: float
    speed_px_per_sec: float


class PositionRingBuffer:
    """Bounded recent cursor history (~120 ms) for optional dynamic click rewind."""

    def __init__(self, window_ms: int = 120) -> None:
        self.window_ms = max(20, int(window_ms))
        self._buf: deque[CursorSample] = deque()

    def clear(self) -> None:
        self._buf.clear()

    def append(self, timestamp_ms: int, x: float, y: float) -> float:
        fx = float(x)
        fy = float(y)
        speed = 0.0
        if self._buf:
            prev = self._buf[-1]
            dt_ms = timestamp_ms - prev.timestamp_ms
            if dt_ms > 0:
                speed = math.hypot(fx - prev.x, fy - prev.y) / (dt_ms / 1000.0)
        self._buf.append(CursorSample(timestamp_ms=timestamp_ms, x=fx, y=fy, speed_px_per_sec=speed))
        cutoff = timestamp_ms - self.window_ms
        while len(self._buf) > 1 and self._buf[0].timestamp_ms < cutoff:
            self._buf.popleft()
        return speed

    def find_stable_point(
        self,
        now_ms: int,
        fallback_pos: tuple[float, float],
        max_speed_px_per_sec: float = 450.0,
    ) -> tuple[float, float]:
        """Find the calmest stable point inside the recent window.

        If the user was sweeping rapidly (every sample > max_speed_px_per_sec),
        do NOT blindly rewind to an old position — return `fallback_pos` instead.
        """
        cutoff = now_ms - self.window_ms
        candidates = [s for s in self._buf if s.timestamp_ms >= cutoff]
        if not candidates:
            return float(fallback_pos[0]), float(fallback_pos[1])

        calm = [s for s in candidates if s.speed_px_per_sec <= max_speed_px_per_sec]
        if not calm:
            # Fast motion — never blindly rewind!
            return float(fallback_pos[0]), float(fallback_pos[1])

        # Prefer lowest speed; tie-break toward more recent sample so cursor feels faithful
        best = min(calm, key=lambda s: (round(s.speed_px_per_sec, 1), -s.timestamp_ms))
        return best.x, best.y
