"""Coordinate mapping for AirTouch:
- Anchor extraction (P8 index tip / P5 index MCP / hybrid) with X-mirroring.
- RelativeMapper: touchpad-style delta mapping normalized by EMA-smoothed palm scale L,
  real-timestamp non-linear velocity ballistics, floating-point sub-pixel accumulation,
  and zero-jump re-anchoring for clutching.
- AbsoluteBoxMapper: reduced active-box linear mapping into target screen/window bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.config import AirTouchConfig


@dataclass(slots=True)
class ScreenBounds:
    x: float
    y: float
    width: float
    height: float

    def clamp(self, px: float, py: float) -> tuple[float, float]:
        max_x = self.x + max(1.0, self.width) - 1.0
        max_y = self.y + max(1.0, self.height) - 1.0
        cx = min(max(float(px), self.x), max_x)
        cy = min(max(float(py), self.y), max_y)
        return cx, cy

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width * 0.5, self.y + self.height * 0.5)


def extract_anchor(
    landmarks_px: np.ndarray,
    anchor_mode: str,
    mirror_x: bool,
    frame_width: int,
) -> tuple[float, float]:
    """Extract tracking anchor point in camera pixel space (optionally X-mirrored).

    MediaPipe inference stays on unmirrored frames (shared with MenuCall); AirTouch
    mirrors only X here so moving the user's hand right moves the cursor right.
    """
    pts = np.asarray(landmarks_px, dtype=np.float64)
    mode = anchor_mode.strip().lower()
    if mode == "palm4":
        # Rigid 4-point metacarpal palm centroid: ~2x lower landmark variance, 100% immune to finger bending
        raw = 0.25 * (pts[0] + pts[5] + pts[9] + pts[13])
    elif mode == "p5":
        raw = pts[5]
    elif mode == "palm":
        raw = 0.50 * (pts[5] + pts[9])
    elif mode == "hybrid":
        raw = 0.50 * pts[8] + 0.50 * pts[5]
    else:
        raw = pts[8]

    ax = float(raw[0])
    ay = float(raw[1])
    if mirror_x and frame_width > 0:
        ax = float(frame_width - 1) - ax
    return ax, ay


class RelativeMapper:
    """Touchpad-like relative coordinate mapper with smoothed palm scale & sub-pixel state."""

    def __init__(self, cfg: AirTouchConfig) -> None:
        self.cfg = cfg
        self._last_hand: tuple[float, float] | None = None
        self._last_ts_ms: int | None = None
        self._cursor_x: float = 0.0
        self._cursor_y: float = 0.0
        self._scale_smooth: float = 0.0
        self._anchored: bool = False

    @property
    def scale_smooth(self) -> float:
        return self._scale_smooth

    @property
    def cursor_pos(self) -> tuple[float, float]:
        return self._cursor_x, self._cursor_y

    def reset(self) -> None:
        self._last_hand = None
        self._last_ts_ms = None
        self._scale_smooth = 0.0
        self._anchored = False

    def reanchor(
        self,
        hand_xy: tuple[float, float],
        cursor_xy: tuple[float, float],
        timestamp_ms: int,
        raw_scale_l: float,
    ) -> tuple[float, float]:
        """Establish a fresh zero-jump reference between current hand and current cursor."""
        self._last_hand = (float(hand_xy[0]), float(hand_xy[1]))
        self._last_ts_ms = timestamp_ms
        self._cursor_x = float(cursor_xy[0])
        self._cursor_y = float(cursor_xy[1])
        self._update_scale(raw_scale_l)
        self._anchored = True
        return self._cursor_x, self._cursor_y

    def set_cursor_pos(self, cursor_xy: tuple[float, float]) -> None:
        self._cursor_x = float(cursor_xy[0])
        self._cursor_y = float(cursor_xy[1])

    def _update_scale(self, raw_scale_l: float) -> float:
        clamped = min(
            max(float(raw_scale_l), self.cfg.min_palm_scale_px),
            self.cfg.max_palm_scale_px,
        )
        if self._scale_smooth <= 1e-6:
            self._scale_smooth = clamped
        else:
            alpha = min(max(self.cfg.scale_ema_alpha, 0.01), 1.0)
            self._scale_smooth = alpha * clamped + (1.0 - alpha) * self._scale_smooth
        return self._scale_smooth

    def update(
        self,
        hand_xy: tuple[float, float],
        timestamp_ms: int,
        raw_scale_l: float,
        bounds: ScreenBounds,
    ) -> tuple[float, float]:
        hx = float(hand_xy[0])
        hy = float(hand_xy[1])
        scale_l = self._update_scale(raw_scale_l)

        if not self._anchored or self._last_hand is None or self._last_ts_ms is None:
            return self.reanchor((hx, hy), (self._cursor_x, self._cursor_y), timestamp_ms, scale_l)

        dt_ms = timestamp_ms - self._last_ts_ms
        if dt_ms <= 0:
            return self._cursor_x, self._cursor_y

        dt_sec = min(max(dt_ms / 1000.0, 1e-3), 0.25)
        dx_cam = hx - self._last_hand[0]
        dy_cam = hy - self._last_hand[1]
        self._last_hand = (hx, hy)
        self._last_ts_ms = timestamp_ms

        # Normalize camera displacement by EMA-smoothed palm scale L (distance invariant)
        dx_l = dx_cam / max(scale_l, 1e-6)
        dy_l = dy_cam / max(scale_l, 1e-6)
        dist_l = math.hypot(dx_l, dy_l)

        # Biomechanical single-frame outlier clamp (prevents 1-frame MediaPipe glitches flinging cursor)
        max_step = max(0.1, float(self.cfg.rel_max_step_l))
        if dist_l > max_step and dist_l > 1e-6:
            shrink = max_step / dist_l
            dx_l *= shrink
            dy_l *= shrink
            dist_l = max_step

        speed_l_per_sec = dist_l / dt_sec

        # PRISM 3-zone dynamic C/D ratio (Frees et al.):
        # Zone 1 (<= v_min): precision floor kills tremor
        # Zone 2 (v_min..v_cruise): sub-linear magnifying lens for fine aiming
        # Zone 3 (> v_cruise): ballistic acceleration for effortless cross-screen sweeps
        v_min = max(0.0, float(self.cfg.rel_precision_v_min_l_per_sec))
        v_cruise = max(v_min + 0.05, float(self.cfg.rel_precision_v_cruise_l_per_sec))
        min_gain = min(float(self.cfg.rel_precision_min_gain_px_per_l), float(self.cfg.rel_base_gain_px_per_l))
        base_gain = float(self.cfg.rel_base_gain_px_per_l)

        if speed_l_per_sec <= v_min:
            effective_gain = min_gain
        elif speed_l_per_sec < v_cruise:
            u = (speed_l_per_sec - v_min) / (v_cruise - v_min)
            effective_gain = min_gain + (base_gain - min_gain) * (u ** 1.35)
        else:
            ref = max(float(self.cfg.rel_accel_ref_speed_l_per_sec), 1e-3)
            excess = speed_l_per_sec - v_cruise
            accel_term = self.cfg.rel_accel_gain * ((excess / ref) ** self.cfg.rel_accel_power)
            gain_mult = min(self.cfg.rel_max_gain_mult, 1.0 + accel_term)
            effective_gain = base_gain * gain_mult

        # Accumulate full floating-point sub-pixel coordinates (never round per-frame!)
        self._cursor_x += dx_l * effective_gain
        self._cursor_y += dy_l * effective_gain
        self._cursor_x, self._cursor_y = bounds.clamp(self._cursor_x, self._cursor_y)
        return self._cursor_x, self._cursor_y


class AbsoluteBoxMapper:
    """Reduced active-box absolute coordinate mapper with margin clamping."""

    def __init__(self, cfg: AirTouchConfig) -> None:
        self.cfg = cfg

    def active_box_px(self, frame_width: int, frame_height: int) -> tuple[float, float, float, float]:
        w = max(1.0, float(frame_width))
        h = max(1.0, float(frame_height))
        x0 = w * min(max(self.cfg.abs_margin_left, 0.0), 0.45)
        x1 = w * (1.0 - min(max(self.cfg.abs_margin_right, 0.0), 0.45))
        y0 = h * min(max(self.cfg.abs_margin_top, 0.0), 0.45)
        y1 = h * (1.0 - min(max(self.cfg.abs_margin_bottom, 0.0), 0.45))
        if x1 <= x0 + 10.0:
            x0, x1 = 0.0, w
        if y1 <= y0 + 10.0:
            y0, y1 = 0.0, h
        return x0, y0, x1, y1

    def map_point(
        self,
        hand_xy: tuple[float, float],
        frame_width: int,
        frame_height: int,
        bounds: ScreenBounds,
    ) -> tuple[float, float]:
        x0, y0, x1, y1 = self.active_box_px(frame_width, frame_height)
        nx = min(max((float(hand_xy[0]) - x0) / max(x1 - x0, 1e-6), 0.0), 1.0)
        ny = min(max((float(hand_xy[1]) - y0) / max(y1 - y0, 1e-6), 0.0), 1.0)
        sx = bounds.x + nx * max(1.0, bounds.width - 1.0)
        sy = bounds.y + ny * max(1.0, bounds.height - 1.0)
        return bounds.clamp(sx, sy)
