"""Clutching (relative hand repositioning) and Thumb-Index Pinch click state machines.

Design principles (per Xilu review):
- Normalized by stable/smoothed palm scale L_ref (distance invariant).
- Dual-threshold hysteresis + both monotonic duration AND minimum valid frames.
- Clean separation between Clutch (index folded / fist), Pinch (thumb+index), and Hand Loss.
- Supports three incremental pinch anti-drift strategies:
  * "basic" (A): hysteresis + debounce only, click at live cursor pos.
  * "pre_pinch_freeze" (B): freeze visible cursor when pinch approaches, click at exact locked pos.
  * "dynamic_rewind" (C): search recent ~120 ms trajectory for stable low-speed point on pre-pinch
    entry (never blindly rewinding during fast sweeps), lock visible cursor there, click at locked pos.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.config import AirTouchConfig
from src.gesture import joint_angle_deg

from .filters import PositionRingBuffer


class PinchState(str, Enum):
    HOVER = "hover"
    PRE_PINCH = "pre_pinch"
    PINCHED = "pinched"
    DOUBLE_CLICK_WINDOW = "double_click_window"
    PINCHED_2 = "pinched_2"


@dataclass(slots=True)
class PinchStepResult:
    state: PinchState
    clicked: bool
    click_pos: tuple[float, float] | None
    visible_cursor_pos: tuple[float, float]
    pinch_ratio: float
    drift_px: float
    frozen: bool
    just_exited_freeze: bool = False
    stance_reason: str = ""
    pre_freeze_ms: int = 0
    click_index: int = 0          # 0=none, 1=first/single click, 2=second click of double-click
    dclick_gap_ms: int = 0        # click2 - click1 interval in ms when click_index == 2
    dclick_end_reason: str = ""   # success | reopen_insufficient | reclose_insufficient | window_timeout | move_escape | ...


@dataclass(slots=True)
class PinchGeometry:
    d48: float                 # 2D ||P4 - P8|| / L (thumb tip to index tip)
    d45: float                 # 2D ||P4 - P5|| / L (thumb tip to index MCP)
    thumb_lat: float           # 2D Arm A: signed dot(P4 - P5, u_lat) / L
    thumb_perp: float          # 2D Arm B: perpendicular distance of (P4 - P5) from index ray (P5->P8) / L
    aperture_deg: float        # 2D angle between thumb ray (P2->P4) and index ray (P5->P8)
    thumb_straightness: float  # ||P4-P1|| / (||P2-P1|| + ||P3-P2|| + ||P4-P3||) (3D if available else 2D)
    has_3d: bool = False
    d48_3d: float = 0.0
    thumb_local_x: float = 0.0  # 3D palm-local X (+ toward thumb side along P17->P5)
    thumb_local_y: float = 0.0  # 3D palm-local Y (+ along palm axis toward fingers)
    thumb_local_z: float = 0.0  # 3D palm-local Z (normal to palm plane)
    thumb_abduct_3d: float = 0.0  # 3D signed dot(W4 - W5, x_palm) / L_3d


def compute_pinch_ratio(landmarks_px: np.ndarray, scale_l: float) -> float:
    pts = np.asarray(landmarks_px, dtype=np.float64)
    dist = float(np.linalg.norm(pts[8] - pts[4]))
    return dist / max(float(scale_l), 1e-6)


def compute_pinch_geometry(
    landmarks_px: np.ndarray,
    scale_l: float,
    world_landmarks: np.ndarray | None = None,
) -> PinchGeometry:
    """Compute 2D (Arm A t_lat + Arm B thumb_perp) and 3D palm-local thumb diagnostics."""
    pts = np.asarray(landmarks_px, dtype=np.float64)
    safe_l = max(float(scale_l), 1e-6)

    d48 = float(np.linalg.norm(pts[8] - pts[4])) / safe_l
    d45 = float(np.linalg.norm(pts[4] - pts[5])) / safe_l

    # Palm longitudinal unit vector u_palm (wrist 0 -> middle MCP 9)
    v_palm = pts[9] - pts[0]
    palm_norm = float(np.linalg.norm(v_palm))
    u_palm = (v_palm / palm_norm) if palm_norm > 1e-6 else np.array([0.0, -1.0], dtype=np.float64)

    # Arm A lateral unit vector u_lat (pinky MCP 17 -> index MCP 5)
    v_span = pts[5] - pts[17]
    v_lat = v_span - float(np.dot(v_span, u_palm)) * u_palm
    lat_norm = float(np.linalg.norm(v_lat))
    if lat_norm < 0.25 * safe_l:
        v_fb = pts[2] - pts[9]
        v_lat_fb = v_fb - float(np.dot(v_fb, u_palm)) * u_palm
        fb_norm = float(np.linalg.norm(v_lat_fb))
        if fb_norm > 1e-6:
            v_lat = v_lat_fb
            lat_norm = fb_norm
    u_lat = (v_lat / lat_norm) if lat_norm > 1e-6 else np.array([-1.0, 0.0], dtype=np.float64)
    thumb_lat = float(np.dot(pts[4] - pts[5], u_lat)) / safe_l

    # Arm B perpendicular distance of (P4 - P5) from index ray (P5 -> P8)
    v_index = pts[8] - pts[5]
    ni = float(np.linalg.norm(v_index))
    v_p4_p5 = pts[4] - pts[5]
    if ni > 1e-6:
        u_idx = v_index / ni
        v_perp = v_p4_p5 - float(np.dot(v_p4_p5, u_idx)) * u_idx
        thumb_perp = float(np.linalg.norm(v_perp)) / safe_l
    else:
        thumb_perp = d45

    # Angle between thumb ray (P2 -> P4) and index ray (P5 -> P8)
    v_thumb = pts[4] - pts[2]
    nt = float(np.linalg.norm(v_thumb))
    if nt > 1e-6 and ni > 1e-6:
        cos_a = min(max(float(np.dot(v_thumb, v_index)) / (nt * ni), -1.0), 1.0)
        aperture_deg = float(math.degrees(math.acos(cos_a)))
    else:
        aperture_deg = 0.0

    # Thumb straightness helper (prefers 3D world_landmarks when available)
    def _straightness(arr: np.ndarray) -> float:
        denom = (
            float(np.linalg.norm(arr[2] - arr[1]))
            + float(np.linalg.norm(arr[3] - arr[2]))
            + float(np.linalg.norm(arr[4] - arr[3]))
        )
        if denom <= 1e-6:
            return 0.0
        return float(np.linalg.norm(arr[4] - arr[1])) / denom

    has_3d = False
    d48_3d = 0.0
    thumb_local_x = 0.0
    thumb_local_y = 0.0
    thumb_local_z = 0.0
    thumb_abduct_3d = 0.0
    thumb_straightness = _straightness(pts)

    if world_landmarks is not None:
        w = np.asarray(world_landmarks, dtype=np.float64)
        if w.shape == (21, 3):
            l_3d = float(np.linalg.norm(w[9] - w[0]))
            vx = w[5] - w[17]
            nx = float(np.linalg.norm(vx))
            if l_3d > 1e-6 and nx > 1e-6:
                x_axis = vx / nx
                v_up = w[9] - w[0]
                vz = np.cross(x_axis, v_up)
                nz = float(np.linalg.norm(vz))
                if nz > 1e-6:
                    z_axis = vz / nz
                    y_axis = np.cross(z_axis, x_axis)
                    ny = float(np.linalg.norm(y_axis))
                    if ny > 1e-6:
                        y_axis = y_axis / ny
                    palm_c_3d = 0.5 * (w[0] + w[9])
                    rel_thumb = (w[4] - palm_c_3d) / l_3d
                    thumb_local_x = float(np.dot(rel_thumb, x_axis))
                    thumb_local_y = float(np.dot(rel_thumb, y_axis))
                    thumb_local_z = float(np.dot(rel_thumb, z_axis))
                    thumb_abduct_3d = float(np.dot(w[4] - w[5], x_axis)) / l_3d
                    d48_3d = float(np.linalg.norm(w[4] - w[8])) / l_3d
                    thumb_straightness = _straightness(w)
                    has_3d = True

    return PinchGeometry(
        d48=d48,
        d45=d45,
        thumb_lat=thumb_lat,
        thumb_perp=thumb_perp,
        aperture_deg=aperture_deg,
        thumb_straightness=thumb_straightness,
        has_3d=has_3d,
        d48_3d=d48_3d,
        thumb_local_x=thumb_local_x,
        thumb_local_y=thumb_local_y,
        thumb_local_z=thumb_local_z,
        thumb_abduct_3d=thumb_abduct_3d,
    )


class ClutchDetector:
    """Detects deliberate index-curl or fist clutching to pause relative movement.

    Never fires during an active pre-pinch or pinch, and requires both minimum
    duration and minimum frames so 1-frame landmark glitches never pause movement.
    """

    def __init__(self, cfg: AirTouchConfig) -> None:
        self.cfg = cfg
        self._clutched: bool = False
        self._candidate_start_ms: int | None = None
        self._candidate_frames: int = 0

    @property
    def is_clutched(self) -> bool:
        return self._clutched

    @property
    def is_candidate(self) -> bool:
        return self._candidate_start_ms is not None and not self._clutched

    def reset(self) -> None:
        self._clutched = False
        self._candidate_start_ms = None
        self._candidate_frames = 0

    def update(
        self,
        landmarks_px: np.ndarray,
        scale_l: float,
        timestamp_ms: int,
        *,
        pinch_active: bool = False,
    ) -> bool:
        if not self.cfg.clutch_enabled or pinch_active:
            self._candidate_start_ms = None
            self._candidate_frames = 0
            if not self.cfg.clutch_enabled:
                self._clutched = False
            return self._clutched

        pts = np.asarray(landmarks_px, dtype=np.float64)
        palm_center = 0.5 * (pts[0] + pts[9])
        safe_l = max(float(scale_l), 1e-6)

        idx_angle = joint_angle_deg(pts[5], pts[6], pts[7])
        mid_angle = joint_angle_deg(pts[9], pts[10], pts[11])
        ring_angle = joint_angle_deg(pts[13], pts[14], pts[15])
        idx_tip_ratio = float(np.linalg.norm(pts[8] - palm_center)) / safe_l

        # Require an unmistakable full fist (index + middle + ring all curled deeply toward palm)
        # so camera-facing index foreshortening while aiming NEVER false-triggers clutch.
        is_fist = (
            idx_angle <= self.cfg.clutch_index_max_angle_deg
            and mid_angle <= self.cfg.clutch_fist_middle_max_angle_deg
            and ring_angle <= self.cfg.clutch_fist_ring_max_angle_deg
            and idx_tip_ratio <= self.cfg.clutch_index_max_tip_ratio
        )
        clutch_pose = is_fist

        if not self._clutched:
            if clutch_pose:
                if self._candidate_start_ms is None:
                    self._candidate_start_ms = timestamp_ms
                    self._candidate_frames = 1
                else:
                    self._candidate_frames += 1
                elapsed = timestamp_ms - self._candidate_start_ms
                if (
                    elapsed >= self.cfg.clutch_confirm_ms
                    and self._candidate_frames >= self.cfg.clutch_confirm_min_frames
                ):
                    self._clutched = True
            else:
                self._candidate_start_ms = None
                self._candidate_frames = 0
        else:
            # Hysteresis exit: resume only when index clearly re-extends
            if idx_angle >= self.cfg.clutch_resume_index_min_angle_deg and not is_fist:
                self._clutched = False
                self._candidate_start_ms = None
                self._candidate_frames = 0

        return self._clutched


class PinchDetector:
    """Thumb-index single left-click detector with configurable anti-drift strategy & Shadow A/B arm."""

    def __init__(self, cfg: AirTouchConfig, *, arm_override: str | None = None) -> None:
        self.cfg = cfg
        self.arm_override = arm_override
        self.state: PinchState = PinchState.HOVER
        self._locked_pos: tuple[float, float] | None = None
        self._pinch_cand_start_ms: int | None = None
        self._pinch_cand_frames: int = 0
        self._cooldown_until_ms: int = 0
        self._pre_freeze_start_ms: int | None = None

        # Smooth unfreeze blend when PRE_PINCH cancels without clicking
        self._blend_start_ms: int | None = None
        self._blend_from_pos: tuple[float, float] | None = None

        # Pinch closing velocity & open-stance confirm/cancel timers
        self._last_depth = None
        self._tap = None
        self._prev_pinch_ratio: float | None = None
        self._prev_ts_ms: int | None = None
        self._stance_cand_start_ms: int | None = None
        self._stance_cand_frames: int = 0
        self._stance_cancel_start_ms: int | None = None

        # Phase 2 short-range continuous pinch double-click state
        self._os_double_click_ms: int = 500
        self._click1_ts_ms: int | None = None
        self._reopen_frames: int = 0
        self._dclick_release_hand_xy: tuple[float, float] | None = None
        self._prev_dclick_strong = False
        self._dclick_saw_reclose_attempt: bool = False
        self._pinched1_hand_xy: tuple[float, float] | None = None
        self._dclick_tap: tuple[int, tuple[float, float]] | None = None
        self._dclick_last_open_ms: int | None = None

    @property
    def active_arm(self) -> str:
        raw = self.arm_override if self.arm_override is not None else self.cfg.stance_arm
        arm = raw.strip().upper()
        return arm if arm in ("A", "B", "C") else "C"

    def set_os_double_click_time_ms(self, os_ms: int) -> None:
        """Configure queried OS GetDoubleClickTime() (defensively validated)."""
        if 100 <= int(os_ms) <= 5000:
            self._os_double_click_ms = int(os_ms)
        else:
            self._os_double_click_ms = 500

    def effective_dclick_window_ms(self) -> int:
        """Return effective double-click window budget anchored to Click #1 dispatch time."""
        if not self.cfg.double_click_enabled:
            return 0
        cfg_max = max(0, int(self.cfg.dclick_max_window_ms))
        if cfg_max <= 0:
            return 0
        if self.cfg.dclick_respect_os_time and self._os_double_click_ms > 0:
            os_budget = self._os_double_click_ms - 30
            min_feasible = max(140, int(self.cfg.dclick_min_gap_ms) + int(self.cfg.dclick_confirm_ms) + 25)
            if os_budget < min_feasible:
                return 0
            return min(cfg_max, os_budget)
        return cfg_max

    def note_click1_dispatched(self, actual_ts_ms: int) -> None:
        """Align Click #1 anchor to exact post-SendInput dispatch timestamp (Xilu Req #2)."""
        if self.state in (PinchState.PINCHED, PinchState.DOUBLE_CLICK_WINDOW):
            self._click1_ts_ms = int(actual_ts_ms)

    def is_click2_within_window(self, actual_now_ms: int) -> bool:
        """Re-verify pre-dispatch that Click #2 has not expired past OS double-click time."""
        if self._click1_ts_ms is None:
            return False
        win_ms = self.effective_dclick_window_ms()
        if win_ms <= 0:
            return False
        elapsed = int(actual_now_ms) - self._click1_ts_ms
        return int(self.cfg.dclick_min_gap_ms) <= elapsed <= win_ms

    def cancel_double_click(self, now_ms: int | None = None) -> tuple[bool, tuple[float, float] | None]:
        """Cancel an active DOUBLE_CLICK_WINDOW immediately (zero cursor jump, zero Click #2)."""
        if self.state == PinchState.DOUBLE_CLICK_WINDOW:
            prev_lock = self._locked_pos
            self.state = PinchState.HOVER
            self._locked_pos = None
            self._pre_freeze_start_ms = None
            self._pinch_cand_start_ms = None
            self._pinch_cand_frames = 0
            self._click1_ts_ms = None
            self._reopen_frames = 0
            self._dclick_release_hand_xy = None
            self._dclick_saw_reclose_attempt = False
            self._pinched1_hand_xy = None
            self._dclick_tap = None
            self._dclick_last_open_ms = None
            self._prev_dclick_strong = False
            if now_ms is not None:
                self._cooldown_until_ms = max(self._cooldown_until_ms, int(now_ms) + 180)
            return True, prev_lock
        # Also clear pending Click #1 anchor if interrupted while still holding PINCHED
        self._click1_ts_ms = None
        self._reopen_frames = 0
        self._dclick_release_hand_xy = None
        self._dclick_saw_reclose_attempt = False
        self._pinched1_hand_xy = None
        self._dclick_tap = None
        self._dclick_last_open_ms = None
        self._prev_dclick_strong = False
        return False, None

    def reset(self) -> None:
        self.state = PinchState.HOVER
        self._locked_pos = None
        self._pinch_cand_start_ms = None
        self._pinch_cand_frames = 0
        self._pre_freeze_start_ms = None
        self._blend_start_ms = None
        self._blend_from_pos = None
        self._last_depth = self._tap = None
        self._prev_pinch_ratio = None
        self._prev_ts_ms = None
        self._stance_cand_start_ms = None
        self._stance_cand_frames = 0
        self._stance_cancel_start_ms = None
        self._click1_ts_ms = None
        self._reopen_frames = 0
        self._dclick_release_hand_xy = None
        self._dclick_saw_reclose_attempt = False
        self._pinched1_hand_xy = None
        self._dclick_tap = None
        self._dclick_last_open_ms = None
        self._prev_dclick_strong = False

    def suppress_until(self, until_ms: int) -> None:
        """Temporarily suppress pinch-stance arming (e.g., right after hand-loss recovery)."""
        self._cooldown_until_ms = max(self._cooldown_until_ms, int(until_ms))
        self._stance_cand_start_ms = None
        self._stance_cand_frames = 0
        self._tap = None
        self._dclick_tap = None

    @staticmethod
    def _is_strong_rebound_contact(d48: float, d48_3d: float) -> bool:
        """Shared joint 2D+3D strong-contact envelope for single-frame rebound (Click #1 & Click #2)."""
        return 0.0 <= d48 <= 0.22 and 0.0 <= d48_3d <= 0.24 and (d48 + d48_3d) <= 0.38

    def _closing_speed(self, pinch_ratio: float, timestamp_ms: int) -> float:
        if self._prev_pinch_ratio is None or self._prev_ts_ms is None:
            return 0.0
        dt_ms = timestamp_ms - self._prev_ts_ms
        if dt_ms <= 0:
            return 0.0
        dt_sec = min(max(dt_ms / 1000.0, 1e-3), 0.25)
        return (self._prev_pinch_ratio - pinch_ratio) / dt_sec

    def _is_open_stance(self, geom: PinchGeometry) -> bool:
        arm = self.active_arm
        base_2d = (
            geom.d48 >= self.cfg.stance_open_ratio
            and geom.d45 >= self.cfg.stance_min_d45
            and geom.aperture_deg >= self.cfg.stance_min_angle_deg
        )
        if not base_2d:
            return False
        if arm == "C":
            lx_ok = (not self.cfg.stance_use_thumb_lx_gate) or (
                geom.thumb_local_x >= self.cfg.stance_min_thumb_lx
            )
            return (
                geom.thumb_perp >= self.cfg.stance_min_thumb_perp
                and geom.has_3d
                and geom.thumb_abduct_3d >= self.cfg.stance_min_thumb_abd_3d
                and lx_ok
            )
        if arm == "B":
            return geom.thumb_perp >= self.cfg.stance_min_thumb_perp
        return geom.thumb_lat >= self.cfg.stance_min_thumb_lat

    def _is_stance_relaxed(self, geom: PinchGeometry) -> bool:
        arm = self.active_arm
        if arm == "C":
            lateral_relaxed = geom.thumb_perp < (self.cfg.stance_min_thumb_perp * 0.65)
            lx_relaxed = self.cfg.stance_use_thumb_lx_gate and (
                geom.thumb_local_x < self.cfg.stance_cancel_thumb_lx
            )
            abduction_relaxed_3d = geom.has_3d and (
                geom.thumb_abduct_3d < self.cfg.stance_cancel_thumb_abd_3d
                or lx_relaxed
            )
            return (
                geom.d45 < self.cfg.stance_cancel_d45
                or lateral_relaxed
                or geom.d48 < self.cfg.stance_cancel_ratio
                or abduction_relaxed_3d
            )
        lateral_relaxed = (
            geom.thumb_perp < (self.cfg.stance_min_thumb_perp * 0.65)
            if arm == "B"
            else geom.thumb_lat < (self.cfg.stance_min_thumb_lat * 0.65)
        )
        return (
            geom.d45 < self.cfg.stance_cancel_d45
            or lateral_relaxed
            or geom.d48 < self.cfg.stance_cancel_ratio
        )

    def should_pre_freeze(
        self,
        landmarks_px: np.ndarray,
        scale_l: float,
        timestamp_ms: int,
        *,
        geom: PinchGeometry | None = None,
    ) -> bool:
        """Check BEFORE cursor mapping whether movement should freeze for pinch stance."""
        if not self.cfg.pinch_enabled:
            return False
        strategy = self.cfg.pinch_strategy.strip().lower()
        if strategy == "basic":
            return self.state == PinchState.PINCHED
        if self.state in (
            PinchState.PRE_PINCH,
            PinchState.PINCHED,
            PinchState.DOUBLE_CLICK_WINDOW,
            PinchState.PINCHED_2,
        ):
            return True
        if timestamp_ms < self._cooldown_until_ms:
            return False
        g = geom if geom is not None else compute_pinch_geometry(landmarks_px, scale_l)
        if strategy == "open_stance":
            return self._is_open_stance(g)
        pinch_ratio = g.d48
        if pinch_ratio <= self.cfg.pre_pinch_ratio:
            return True
        closing_speed = self._closing_speed(pinch_ratio, timestamp_ms)
        return (
            pinch_ratio <= self.cfg.pinch_approach_max_ratio
            and closing_speed >= self.cfg.pinch_approach_speed_per_sec
        )

    def _apply_unfreeze_blend(
        self,
        live_pos: tuple[float, float],
        now_ms: int,
    ) -> tuple[float, float]:
        if self._blend_start_ms is None or self._blend_from_pos is None:
            return live_pos
        dur = max(1, int(self.cfg.pre_pinch_unfreeze_blend_ms))
        elapsed = now_ms - self._blend_start_ms
        if elapsed >= dur or elapsed < 0:
            self._blend_start_ms = None
            self._blend_from_pos = None
            return live_pos
        t = elapsed / dur
        # Smoothstep ease-out
        alpha = t * t * (3.0 - 2.0 * t)
        bx = self._blend_from_pos[0] + (live_pos[0] - self._blend_from_pos[0]) * alpha
        by = self._blend_from_pos[1] + (live_pos[1] - self._blend_from_pos[1]) * alpha
        return bx, by

    def update(
        self,
        landmarks_px: np.ndarray,
        scale_l: float,
        live_cursor_pos: tuple[float, float],
        timestamp_ms: int,
        history: PositionRingBuffer,
        *,
        geom: PinchGeometry | None = None,
        hand_xy: tuple[float, float] | None = None,
    ) -> PinchStepResult:
        g = geom if geom is not None else compute_pinch_geometry(landmarks_px, scale_l)
        pinch_ratio = g.d48
        closing_speed = self._closing_speed(pinch_ratio, timestamp_ms)
        previous = self._prev_ts_ms, self._prev_pinch_ratio, self._last_depth
        self._last_depth = g.d48_3d if g.has_3d else None
        if self.state != PinchState.PRE_PINCH:
            self._tap = None
        self._prev_pinch_ratio = pinch_ratio
        self._prev_ts_ms = timestamp_ms

        if not self.cfg.pinch_enabled:
            self.reset()
            return PinchStepResult(
                state=PinchState.HOVER,
                clicked=False,
                click_pos=None,
                visible_cursor_pos=live_cursor_pos,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=False,
                just_exited_freeze=False,
            )

        strategy = self.cfg.pinch_strategy.strip().lower()
        clicked = False
        click_pos: tuple[float, float] | None = None
        drift_px = 0.0

        # ---- State: PINCHED_2 (post-double-click explicit release lock -> NEVER triple-click!) ----
        if self.state == PinchState.PINCHED_2:
            if pinch_ratio >= self.cfg.pinch_exit_ratio:
                prev_lock = self._locked_pos
                dur_ms = (timestamp_ms - self._pre_freeze_start_ms) if self._pre_freeze_start_ms is not None else 0
                self.state = PinchState.HOVER
                self._locked_pos = None
                self._pre_freeze_start_ms = None
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0
                self._click1_ts_ms = None
                self._reopen_frames = 0
                self._dclick_release_hand_xy = None
                self._dclick_saw_reclose_attempt = False
                self._pinched1_hand_xy = None
                # Full release lock after double-click prevents bounce triple-click
                self._cooldown_until_ms = max(
                    self._cooldown_until_ms,
                    timestamp_ms + max(self.cfg.pinch_cooldown_ms, self.cfg.pinch_post_release_guard_ms),
                )
                vis = prev_lock if prev_lock is not None else live_cursor_pos
                return PinchStepResult(
                    state=PinchState.HOVER,
                    clicked=False,
                    click_pos=None,
                    visible_cursor_pos=vis,
                    pinch_ratio=pinch_ratio,
                    drift_px=0.0,
                    frozen=False,
                    just_exited_freeze=True,
                    stance_reason="exit:pinched2_released",
                    pre_freeze_ms=max(0, dur_ms),
                )
            vis = self._locked_pos if self._locked_pos is not None else live_cursor_pos
            return PinchStepResult(
                state=PinchState.PINCHED_2,
                clicked=False,
                click_pos=None,
                visible_cursor_pos=vis,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=self._locked_pos is not None,
                just_exited_freeze=False,
                stance_reason="hold:pinched2_lock",
            )

        # ---- State: DOUBLE_CLICK_WINDOW (locked at exact P_lock, short-range 2nd pinch OR early-move escape) ----
        if self.state == PinchState.DOUBLE_CLICK_WINDOW:
            assert self._locked_pos is not None
            prev_lock = self._locked_pos
            win_ms = self.effective_dclick_window_ms()
            elapsed = (
                (timestamp_ms - self._click1_ts_ms)
                if self._click1_ts_ms is not None
                else (win_ms + 1)
            )
            cur_freeze_ms = (
                max(0, timestamp_ms - self._pre_freeze_start_ms)
                if self._pre_freeze_start_ms is not None
                else 0
            )

            # 1. Window expired -> cleanly return to HOVER (zero jump!) so user can continue naturally
            if win_ms <= 0 or elapsed > win_ms:
                end_reason = (
                    "reclose_insufficient"
                    if self._dclick_saw_reclose_attempt
                    else "window_timeout"
                )
                self.state = PinchState.HOVER
                self._locked_pos = None
                self._pre_freeze_start_ms = None
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0
                self._click1_ts_ms = None
                self._reopen_frames = 0
                self._dclick_release_hand_xy = None
                self._dclick_saw_reclose_attempt = False
                self._pinched1_hand_xy = None
                self._dclick_tap = None
                self._dclick_last_open_ms = None
                self._prev_dclick_strong = False
                self._cooldown_until_ms = max(self._cooldown_until_ms, timestamp_ms + 120)
                return PinchStepResult(
                    state=PinchState.HOVER,
                    clicked=False,
                    click_pos=None,
                    visible_cursor_pos=prev_lock,
                    pinch_ratio=pinch_ratio,
                    drift_px=0.0,
                    frozen=False,
                    just_exited_freeze=True,
                    stance_reason=f"dclick_exit:{end_reason}",
                    pre_freeze_ms=cur_freeze_ms,
                    dclick_end_reason=end_reason,
                )

            # 2. Second pinch confirmation (PRIMARY regular 2-frame path: 3D contact guard + >= dclick_confirm_ms)
            was_fresh_contact = self._pinch_cand_start_ms is None
            strict = self.cfg.pinch_enter_3d_ratio
            contact_3d_ok = g.has_3d and strict > 0 and g.d48_3d <= max(strict, self.cfg.dclick_pair_limit)
            in_regular_contact = pinch_ratio <= self.cfg.pinch_enter_ratio and contact_3d_ok
            if in_regular_contact:
                # Only the latest adjacent pair counts, never borrow a previous strict frame.
                strong = g.d48_3d <= strict
                pair_ok = strong or (self._pinch_cand_start_ms is not None and self._prev_dclick_strong)
                self._prev_dclick_strong = strong
                self._dclick_saw_reclose_attempt = True
                if self._pinch_cand_start_ms is None:
                    self._pinch_cand_start_ms = timestamp_ms
                    self._pinch_cand_frames = 1
                else:
                    self._pinch_cand_frames += 1
                cand_elapsed = timestamp_ms - self._pinch_cand_start_ms
                if (
                    elapsed >= self.cfg.dclick_min_gap_ms
                    and elapsed <= win_ms
                    and pair_ok
                    and cand_elapsed >= self.cfg.dclick_confirm_ms
                    and self._pinch_cand_frames >= max(2, int(self.cfg.dclick_confirm_min_frames))
                ):
                    self.state = PinchState.PINCHED_2
                    self._cooldown_until_ms = timestamp_ms + self.cfg.pinch_cooldown_ms
                    self._pinch_cand_start_ms = None
                    self._pinch_cand_frames = 0
                    self._dclick_saw_reclose_attempt = False
                    self._dclick_tap = None
                    self._dclick_last_open_ms = None
                    return PinchStepResult(
                        state=PinchState.PINCHED_2,
                        clicked=True,
                        click_pos=prev_lock,
                        visible_cursor_pos=prev_lock,
                        pinch_ratio=pinch_ratio,
                        drift_px=0.0,
                        frozen=True,
                        just_exited_freeze=False,
                        stance_reason=f"double_click:Arm{self.active_arm}",
                        pre_freeze_ms=cur_freeze_ms,
                        click_index=2,
                        dclick_gap_ms=max(0, elapsed),
                        dclick_end_reason="success",
                    )
            else:
                if pinch_ratio <= self.cfg.pinch_enter_ratio + 0.08:
                    self._dclick_saw_reclose_attempt = True
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0
                self._prev_dclick_strong = False

            # 2b. Opt-in Click #2 single-frame strong-contact rebound (secondary fallback behind 2-frame path).
            #     Requires: verified prior open -> 1-frame strong 2D+3D contact -> observed monotonic release
            #     with palm spatial continuity, strictly within the real OS double-click window.
            if (
                self.cfg.dclick_rebound
                and self.active_arm == "C"
                and g.has_3d
                and hand_xy is not None
            ):
                prev_t, prev_xy, prev_z = previous
                tap, self._dclick_tap = self._dclick_tap, None
                if (
                    tap is not None
                    and prev_t is not None
                    and 0 < (timestamp_ms - prev_t) <= 110
                    and 0 < (timestamp_ms - tap[0]) <= 130
                    and math.dist(tap[1], hand_xy) <= 0.20 * scale_l
                    and prev_xy is not None
                    and prev_z is not None
                    and pinch_ratio > prev_xy
                    and g.d48_3d > prev_z
                ):
                    if (
                        pinch_ratio >= self.cfg.dclick_reopen_ratio
                        and g.d48_3d >= self.cfg.dclick_reopen_3d_ratio
                    ):
                        if self.cfg.dclick_min_gap_ms <= elapsed <= win_ms:
                            # Fingers are already open -> exit directly to HOVER with full anti-triple-click guard.
                            # Keep _click1_ts_ms for this frame's post-step can_dispatch_click2() OS-window check
                            # (cleared automatically on the next frame in HOVER).
                            self.state = PinchState.HOVER
                            self._locked_pos = None
                            self._pre_freeze_start_ms = None
                            self._pinch_cand_start_ms = None
                            self._pinch_cand_frames = 0
                            self._reopen_frames = 0
                            self._dclick_release_hand_xy = None
                            self._dclick_saw_reclose_attempt = False
                            self._pinched1_hand_xy = None
                            self._dclick_tap = None
                            self._dclick_last_open_ms = None
                            self._prev_dclick_strong = False
                            self._cooldown_until_ms = max(
                                self._cooldown_until_ms,
                                timestamp_ms
                                + max(self.cfg.pinch_cooldown_ms, self.cfg.pinch_post_release_guard_ms),
                            )
                            return PinchStepResult(
                                state=PinchState.HOVER,
                                clicked=True,
                                click_pos=prev_lock,
                                visible_cursor_pos=prev_lock,
                                pinch_ratio=pinch_ratio,
                                drift_px=0.0,
                                frozen=False,
                                just_exited_freeze=True,
                                stance_reason="double_click:rebound",
                                pre_freeze_ms=cur_freeze_ms,
                                click_index=2,
                                dclick_gap_ms=max(0, elapsed),
                                dclick_end_reason="success",
                            )
                    elif (
                        prev_t == tap[0]
                        and pinch_ratio > self.cfg.pinch_enter_ratio
                        and g.d48_3d >= prev_z + 0.06
                    ):
                        self._dclick_tap = tap
                if (
                    was_fresh_contact
                    and prev_t is not None
                    and 0 < (timestamp_ms - prev_t) <= 110
                    and self._dclick_last_open_ms is not None
                    and 0 < (timestamp_ms - self._dclick_last_open_ms) <= 160
                    and prev_xy is not None
                    and prev_z is not None
                    and pinch_ratio < prev_xy
                    and g.d48_3d < prev_z
                    and self._is_strong_rebound_contact(pinch_ratio, g.d48_3d)
                ):
                    self._dclick_tap = (timestamp_ms, hand_xy)
                    self._dclick_saw_reclose_attempt = True
                if (
                    pinch_ratio >= self.cfg.dclick_reopen_ratio
                    and g.d48_3d >= self.cfg.dclick_reopen_3d_ratio
                ):
                    self._dclick_last_open_ms = timestamp_ms
            else:
                self._dclick_tap = None

            if not in_regular_contact and self._dclick_tap is None:
                # 3. Early-Move Escape: if user finished a normal single click and immediately moves hand away,
                #    immediately unfreeze at P_lock with ZERO teleport / ZERO accumulated displacement!
                if (
                    self.cfg.dclick_move_escape_enabled
                    and hand_xy is not None
                    and self._dclick_release_hand_xy is not None
                ):
                    palm_disp_l = math.hypot(
                        hand_xy[0] - self._dclick_release_hand_xy[0],
                        hand_xy[1] - self._dclick_release_hand_xy[1],
                    ) / max(float(scale_l), 30.0)
                    not_closing = (
                        closing_speed < self.cfg.stance_closing_speed_min
                        and pinch_ratio > self.cfg.pinch_enter_ratio + 0.08
                    )
                    if palm_disp_l >= self.cfg.dclick_move_escape_palm_l and not_closing:
                        self.state = PinchState.HOVER
                        self._locked_pos = None
                        self._pre_freeze_start_ms = None
                        self._click1_ts_ms = None
                        self._reopen_frames = 0
                        self._dclick_release_hand_xy = None
                        self._dclick_saw_reclose_attempt = False
                        self._pinched1_hand_xy = None
                        self._dclick_tap = None
                        self._dclick_last_open_ms = None
                        self._prev_dclick_strong = False
                        self._cooldown_until_ms = max(self._cooldown_until_ms, timestamp_ms + 160)
                        return PinchStepResult(
                            state=PinchState.HOVER,
                            clicked=False,
                            click_pos=None,
                            visible_cursor_pos=prev_lock,
                            pinch_ratio=pinch_ratio,
                            drift_px=0.0,
                            frozen=False,
                            just_exited_freeze=True,
                            stance_reason="dclick_exit:move_escape",
                            pre_freeze_ms=cur_freeze_ms,
                            dclick_end_reason="move_escape",
                        )

            return PinchStepResult(
                state=PinchState.DOUBLE_CLICK_WINDOW,
                clicked=False,
                click_pos=None,
                visible_cursor_pos=prev_lock,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=True,
                just_exited_freeze=False,
                stance_reason="dclick:window_open",
                pre_freeze_ms=cur_freeze_ms,
            )

        # ---- State: PINCHED (Click #1: wait for release -> DOUBLE_CLICK_WINDOW or Phase 1 HOVER) ----
        if self.state == PinchState.PINCHED:
            win_ms = self.effective_dclick_window_ms() if strategy == "open_stance" else 0
            dclick_active = (
                self.cfg.double_click_enabled
                and strategy == "open_stance"
                and win_ms > 0
                and self._click1_ts_ms is not None
            )
            if dclick_active:
                assert self._click1_ts_ms is not None
                elapsed_c1 = timestamp_ms - self._click1_ts_ms
                remaining_ms = win_ms - elapsed_c1
                reopen_2d = pinch_ratio >= self.cfg.dclick_reopen_ratio
                entry_reopen_3d = (
                    self.cfg.dclick_entry_reopen_3d_ratio
                    if self.cfg.dclick_entry_reopen_3d_ratio > 0.0
                    else self.cfg.dclick_reopen_3d_ratio
                )
                reopen_3d = g.has_3d and g.d48_3d >= entry_reopen_3d
                min_needed_ms = int(self.cfg.dclick_confirm_ms) + 45

                # Early move escape if user already opened past normal pinch_exit_ratio (0.45) and moves away
                if (
                    self.cfg.dclick_move_escape_enabled
                    and pinch_ratio >= self.cfg.pinch_exit_ratio
                    and hand_xy is not None
                    and self._pinched1_hand_xy is not None
                ):
                    palm_disp_l = math.hypot(
                        hand_xy[0] - self._pinched1_hand_xy[0],
                        hand_xy[1] - self._pinched1_hand_xy[1],
                    ) / max(float(scale_l), 30.0)
                    if palm_disp_l >= self.cfg.dclick_move_escape_palm_l:
                        prev_lock = self._locked_pos
                        dur_ms = (timestamp_ms - self._pre_freeze_start_ms) if self._pre_freeze_start_ms is not None else 0
                        self.state = PinchState.HOVER
                        self._locked_pos = None
                        self._pre_freeze_start_ms = None
                        self._pinch_cand_start_ms = None
                        self._pinch_cand_frames = 0
                        self._click1_ts_ms = None
                        self._reopen_frames = 0
                        self._pinched1_hand_xy = None
                        self._cooldown_until_ms = max(self._cooldown_until_ms, timestamp_ms + 160)
                        vis = prev_lock if prev_lock is not None else live_cursor_pos
                        return PinchStepResult(
                            state=PinchState.HOVER,
                            clicked=False,
                            click_pos=None,
                            visible_cursor_pos=vis,
                            pinch_ratio=pinch_ratio,
                            drift_px=0.0,
                            frozen=False,
                            just_exited_freeze=True,
                            stance_reason="dclick_exit:move_escape",
                            pre_freeze_ms=max(0, dur_ms),
                            dclick_end_reason="move_escape",
                        )

                # Clear physical separation -> enter DOUBLE_CLICK_WINDOW if enough OS window remains
                if reopen_2d and reopen_3d and remaining_ms >= min_needed_ms:
                    self._reopen_frames += 1
                    if self._reopen_frames >= max(1, int(self.cfg.dclick_reopen_min_frames)):
                        self.state = PinchState.DOUBLE_CLICK_WINDOW
                        self._pinch_cand_start_ms = None
                        self._pinch_cand_frames = 0
                        self._dclick_release_hand_xy = hand_xy
                        self._dclick_saw_reclose_attempt = False
                        self._dclick_tap = None
                        self._dclick_last_open_ms = timestamp_ms
                        self._prev_dclick_strong = False
                        vis = self._locked_pos if self._locked_pos is not None else live_cursor_pos
                        return PinchStepResult(
                            state=PinchState.DOUBLE_CLICK_WINDOW,
                            clicked=False,
                            click_pos=None,
                            visible_cursor_pos=vis,
                            pinch_ratio=pinch_ratio,
                            drift_px=0.0,
                            frozen=True,
                            just_exited_freeze=False,
                            stance_reason="dclick:window_open",
                        )
                else:
                    self._reopen_frames = 0

                # Held past remaining budget and released past pinch_exit_ratio -> normal HOVER exit
                if pinch_ratio >= self.cfg.pinch_exit_ratio and remaining_ms < min_needed_ms:
                    prev_lock = self._locked_pos
                    dur_ms = (timestamp_ms - self._pre_freeze_start_ms) if self._pre_freeze_start_ms is not None else 0
                    self.state = PinchState.HOVER
                    self._locked_pos = None
                    self._pre_freeze_start_ms = None
                    self._pinch_cand_start_ms = None
                    self._pinch_cand_frames = 0
                    self._click1_ts_ms = None
                    self._reopen_frames = 0
                    self._pinched1_hand_xy = None
                    self._cooldown_until_ms = max(
                        self._cooldown_until_ms,
                        timestamp_ms + self.cfg.pinch_post_release_guard_ms,
                    )
                    vis = prev_lock if prev_lock is not None else live_cursor_pos
                    return PinchStepResult(
                        state=PinchState.HOVER,
                        clicked=False,
                        click_pos=None,
                        visible_cursor_pos=vis,
                        pinch_ratio=pinch_ratio,
                        drift_px=0.0,
                        frozen=False,
                        just_exited_freeze=True,
                        stance_reason="dclick_exit:reopen_insufficient",
                        pre_freeze_ms=max(0, dur_ms),
                        dclick_end_reason="reopen_insufficient",
                    )

                # Still holding Pinch #1 (or waiting for clear reopen) -> keep cursor frozen at P_lock
                vis = self._locked_pos if self._locked_pos is not None else live_cursor_pos
                return PinchStepResult(
                    state=PinchState.PINCHED,
                    clicked=False,
                    click_pos=None,
                    visible_cursor_pos=vis,
                    pinch_ratio=pinch_ratio,
                    drift_px=0.0,
                    frozen=self._locked_pos is not None,
                    just_exited_freeze=False,
                )

            # Phase 1 rollback / non-open_stance release path (100% identical to Phase 1)
            if pinch_ratio >= self.cfg.pinch_exit_ratio:
                prev_lock = self._locked_pos
                dur_ms = (timestamp_ms - self._pre_freeze_start_ms) if self._pre_freeze_start_ms is not None else 0
                self.state = PinchState.HOVER
                self._locked_pos = None
                self._pre_freeze_start_ms = None
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0
                self._click1_ts_ms = None
                self._reopen_frames = 0
                self._pinched1_hand_xy = None
                # Brief post-release guard so releasing fingers wide doesn't instantly re-arm PRE_PINCH
                self._cooldown_until_ms = max(
                    self._cooldown_until_ms,
                    timestamp_ms + self.cfg.pinch_post_release_guard_ms,
                )
                vis = prev_lock if prev_lock is not None else live_cursor_pos
                return PinchStepResult(
                    state=PinchState.HOVER,
                    clicked=False,
                    click_pos=None,
                    visible_cursor_pos=vis,
                    pinch_ratio=pinch_ratio,
                    drift_px=0.0,
                    frozen=False,
                    just_exited_freeze=True,
                    stance_reason="exit:pinch_released",
                    pre_freeze_ms=max(0, dur_ms),
                )

            # Still holding pinch -> keep cursor frozen at click pos (no drag in Phase 1/2)
            vis = self._locked_pos if self._locked_pos is not None else live_cursor_pos
            return PinchStepResult(
                state=PinchState.PINCHED,
                clicked=False,
                click_pos=None,
                visible_cursor_pos=vis,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=self._locked_pos is not None,
                just_exited_freeze=False,
            )

        # ---- Strategy A: basic (hysteresis + confirm, no pre-pinch freeze) ----
        if strategy == "basic":
            if pinch_ratio <= self.cfg.pinch_enter_ratio and timestamp_ms >= self._cooldown_until_ms:
                if self._pinch_cand_start_ms is None:
                    self._pinch_cand_start_ms = timestamp_ms
                    self._pinch_cand_frames = 1
                else:
                    self._pinch_cand_frames += 1
                elapsed = timestamp_ms - self._pinch_cand_start_ms
                if (
                    elapsed >= self.cfg.pinch_confirm_ms
                    and self._pinch_cand_frames >= self.cfg.pinch_confirm_min_frames
                ):
                    self.state = PinchState.PINCHED
                    self._locked_pos = live_cursor_pos
                    self._cooldown_until_ms = timestamp_ms + self.cfg.pinch_cooldown_ms
                    clicked = True
                    click_pos = live_cursor_pos
            else:
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0

            return PinchStepResult(
                state=self.state,
                clicked=clicked,
                click_pos=click_pos,
                visible_cursor_pos=live_cursor_pos,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=self.state == PinchState.PINCHED,
                just_exited_freeze=False,
                click_index=1 if clicked else 0,
            )

        # ---- Strategy O: "open_stance" (Arm C 3D palm-local / Arm A t_lat / Arm B thumb_perp -> lock ⊙ -> snap closed) ----
        if strategy == "open_stance":
            arm_desc = {"A": "t_lat", "B": "thumb_perp", "C": "3d_abd"}[self.active_arm]
            arm_label = f"Arm{self.active_arm}({arm_desc})"
            if self.state == PinchState.HOVER:
                self._click1_ts_ms = None
                if timestamp_ms >= self._cooldown_until_ms and self._is_open_stance(g):
                    if self._stance_cand_start_ms is None:
                        self._stance_cand_start_ms = timestamp_ms
                        self._stance_cand_frames = 1
                    else:
                        self._stance_cand_frames += 1
                    elapsed_s = timestamp_ms - self._stance_cand_start_ms
                    if (
                        elapsed_s >= self.cfg.stance_confirm_ms
                        and self._stance_cand_frames >= self.cfg.stance_confirm_min_frames
                    ):
                        self.state = PinchState.PRE_PINCH
                        self._locked_pos = live_cursor_pos
                        self._pre_freeze_start_ms = self._stance_cand_start_ms
                        self._pinch_cand_start_ms = None
                        self._pinch_cand_frames = 0
                        self._stance_cand_start_ms = None
                        self._stance_cand_frames = 0
                        self._stance_cancel_start_ms = None
                        return PinchStepResult(
                            state=PinchState.PRE_PINCH,
                            clicked=False,
                            click_pos=None,
                            visible_cursor_pos=self._locked_pos,
                            pinch_ratio=pinch_ratio,
                            drift_px=0.0,
                            frozen=True,
                            just_exited_freeze=False,
                            stance_reason=f"enter:{arm_label}",
                            pre_freeze_ms=max(0, elapsed_s),
                        )
                    # Frame 1 candidate: stay frozen so cursor doesn't drift while confirming 2nd frame
                    return PinchStepResult(
                        state=PinchState.HOVER,
                        clicked=False,
                        click_pos=None,
                        visible_cursor_pos=live_cursor_pos,
                        pinch_ratio=pinch_ratio,
                        drift_px=0.0,
                        frozen=True,
                        just_exited_freeze=False,
                        stance_reason=f"cand:{arm_label}",
                        pre_freeze_ms=max(0, elapsed_s),
                    )
                else:
                    self._stance_cand_start_ms = None
                    self._stance_cand_frames = 0
                return PinchStepResult(
                    state=PinchState.HOVER,
                    clicked=False,
                    click_pos=None,
                    visible_cursor_pos=live_cursor_pos,
                    pinch_ratio=pinch_ratio,
                    drift_px=0.0,
                    frozen=False,
                    just_exited_freeze=False,
                    stance_reason="",
                    pre_freeze_ms=0,
                )

            # State: PRE_PINCH (armed ⊙ at _locked_pos, waiting for snap-close click OR relaxed-hand cancel)
            assert self._locked_pos is not None
            cur_freeze_ms = max(0, timestamp_ms - self._pre_freeze_start_ms) if self._pre_freeze_start_ms is not None else 0
            # A short C1 tap can fall between samples. Require an open approach,
            # a strong 2D+3D contact, then a separate observed release, in order.
            if (self.cfg.quick_rebound and self.active_arm == "C" and g.has_3d
                    and hand_xy is not None and timestamp_ms >= self._cooldown_until_ms):
                prev_t, prev_xy, prev_z = previous
                tap, self._tap = self._tap, None
                if (tap and prev_t is not None and 0 < timestamp_ms-prev_t <= 90
                        and 0 < timestamp_ms-tap[0] <= 110
                        and math.dist(tap[1], hand_xy) <= .20 * scale_l
                        and pinch_ratio > prev_xy and g.d48_3d > prev_z):
                    if (pinch_ratio >= self.cfg.dclick_reopen_ratio
                            and g.d48_3d >= self.cfg.dclick_reopen_3d_ratio):
                        prev_lock = self._locked_pos
                        if self.effective_dclick_window_ms() > 0:
                            self.state = PinchState.DOUBLE_CLICK_WINDOW
                            self._cooldown_until_ms = timestamp_ms + self.cfg.pinch_cooldown_ms
                            self._click1_ts_ms = timestamp_ms
                            self._reopen_frames = self._pinch_cand_frames = 0
                            self._pinch_cand_start_ms = self._stance_cancel_start_ms = None
                            self._dclick_release_hand_xy = hand_xy
                            self._pinched1_hand_xy = tap[1]
                            self._dclick_saw_reclose_attempt = False
                            self._dclick_tap = None
                            self._dclick_last_open_ms = timestamp_ms
                            self._prev_dclick_strong = False
                            return PinchStepResult(
                                state=self.state, clicked=True, click_index=1,
                                click_pos=prev_lock, visible_cursor_pos=prev_lock,
                                pinch_ratio=pinch_ratio, drift_px=0., frozen=True,
                                just_exited_freeze=False, stance_reason="click:rebound",
                                pre_freeze_ms=cur_freeze_ms)
                        # Single-click / MenuNav mode (double_click_enabled=False): fingers already opened,
                        # so return cleanly to HOVER with post-release guard (never enters DOUBLE_CLICK_WINDOW).
                        self.state = PinchState.HOVER
                        self._locked_pos = None
                        self._pre_freeze_start_ms = None
                        self._pinch_cand_start_ms = self._stance_cancel_start_ms = None
                        self._pinch_cand_frames = self._reopen_frames = 0
                        self._click1_ts_ms = None
                        self._pinched1_hand_xy = None
                        self._dclick_release_hand_xy = None
                        self._dclick_saw_reclose_attempt = False
                        self._dclick_tap = None
                        self._dclick_last_open_ms = None
                        self._prev_dclick_strong = False
                        self._cooldown_until_ms = max(
                            self._cooldown_until_ms,
                            timestamp_ms + max(self.cfg.pinch_cooldown_ms, self.cfg.pinch_post_release_guard_ms),
                        )
                        return PinchStepResult(
                            state=PinchState.HOVER, clicked=True, click_index=1,
                            click_pos=prev_lock, visible_cursor_pos=prev_lock,
                            pinch_ratio=pinch_ratio, drift_px=0., frozen=False,
                            just_exited_freeze=True, stance_reason="click:rebound",
                            pre_freeze_ms=cur_freeze_ms)
                    if (prev_t == tap[0] and pinch_ratio > self.cfg.pinch_enter_ratio
                            and g.d48_3d >= prev_z + .06):
                        self._tap = tap
                if (prev_t is not None and 0 < timestamp_ms-prev_t <= 90
                        and prev_z is not None and prev_z >= .42 and prev_xy >= .50
                        and self._is_strong_rebound_contact(pinch_ratio, g.d48_3d)
                        and self._pinch_cand_start_ms is None):
                    self._tap = (timestamp_ms,hand_xy)
            else:
                self._tap = None
            contact_3d_ok = (
                not g.has_3d
                or self.cfg.pinch_enter_3d_ratio <= 0.0
                or g.d48_3d <= self.cfg.pinch_enter_3d_ratio
            )
            if pinch_ratio <= self.cfg.pinch_enter_ratio and contact_3d_ok and timestamp_ms >= self._cooldown_until_ms:
                self._stance_cancel_start_ms = None
                if self._pinch_cand_start_ms is None:
                    self._pinch_cand_start_ms = timestamp_ms
                    self._pinch_cand_frames = 1
                else:
                    self._pinch_cand_frames += 1
                elapsed = timestamp_ms - self._pinch_cand_start_ms
                if (
                    elapsed >= self.cfg.pinch_confirm_ms
                    and self._pinch_cand_frames >= self.cfg.pinch_confirm_min_frames
                ):
                    self.state = PinchState.PINCHED
                    self._cooldown_until_ms = timestamp_ms + self.cfg.pinch_cooldown_ms
                    self._click1_ts_ms = timestamp_ms
                    self._reopen_frames = 0
                    self._dclick_release_hand_xy = None
                    self._dclick_saw_reclose_attempt = False
                    self._pinched1_hand_xy = hand_xy
                    return PinchStepResult(
                        state=PinchState.PINCHED,
                        clicked=True,
                        click_pos=self._locked_pos,
                        visible_cursor_pos=self._locked_pos,
                        pinch_ratio=pinch_ratio,
                        drift_px=0.0,
                        frozen=True,
                        just_exited_freeze=False,
                        stance_reason=f"click:{arm_label}",
                        pre_freeze_ms=cur_freeze_ms,
                        click_index=1,
                    )
            else:
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0
                # CLOSING protection (per Xilu review §2): while thumb & index are actively closing
                # toward a real pinch, thumb_abd_3d and thumb_lx naturally drop below cancel thresholds.
                # Pause cancel timer during active closing so real clicks are NEVER prematurely aborted!
                actively_closing = (
                    closing_speed >= self.cfg.stance_closing_speed_min
                    and pinch_ratio <= 1.25
                )
                if actively_closing:
                    self._stance_cancel_start_ms = None
                    return PinchStepResult(
                        state=PinchState.PRE_PINCH,
                        clicked=False,
                        click_pos=None,
                        visible_cursor_pos=self._locked_pos,
                        pinch_ratio=pinch_ratio,
                        drift_px=0.0,
                        frozen=True,
                        just_exited_freeze=False,
                        stance_reason=f"closing:{arm_label}",
                        pre_freeze_ms=cur_freeze_ms,
                    )
                if self._is_stance_relaxed(g):
                    if self._stance_cancel_start_ms is None:
                        self._stance_cancel_start_ms = timestamp_ms
                    elif (timestamp_ms - self._stance_cancel_start_ms) >= self.cfg.stance_cancel_hold_ms:
                        prev_lock = self._locked_pos
                        self.state = PinchState.HOVER
                        self._locked_pos = None
                        self._pre_freeze_start_ms = None
                        self._stance_cancel_start_ms = None
                        return PinchStepResult(
                            state=PinchState.HOVER,
                            clicked=False,
                            click_pos=None,
                            visible_cursor_pos=prev_lock,
                            pinch_ratio=pinch_ratio,
                            drift_px=0.0,
                            frozen=False,
                            just_exited_freeze=True,
                            stance_reason=f"cancel_relaxed:{arm_label}",
                            pre_freeze_ms=cur_freeze_ms,
                        )
                else:
                    self._stance_cancel_start_ms = None

            return PinchStepResult(
                state=PinchState.PRE_PINCH,
                clicked=False,
                click_pos=None,
                visible_cursor_pos=self._locked_pos,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=True,
                just_exited_freeze=False,
                stance_reason=f"hold:{arm_label}",
                pre_freeze_ms=cur_freeze_ms,
            )

        # ---- Strategies B ("pre_pinch_freeze") & C ("dynamic_rewind") ----
        if self.state == PinchState.HOVER:
            entering_pre_pinch = timestamp_ms >= self._cooldown_until_ms and (
                pinch_ratio <= self.cfg.pre_pinch_ratio
                or (
                    pinch_ratio <= self.cfg.pinch_approach_max_ratio
                    and closing_speed >= self.cfg.pinch_approach_speed_per_sec
                )
            )
            if entering_pre_pinch:
                self.state = PinchState.PRE_PINCH
                self._blend_start_ms = None
                self._blend_from_pos = None
                if strategy == "dynamic_rewind":
                    self._locked_pos = history.find_stable_point(
                        now_ms=timestamp_ms,
                        fallback_pos=live_cursor_pos,
                        max_speed_px_per_sec=self.cfg.rewind_max_speed_px_per_sec,
                    )
                else:
                    self._locked_pos = live_cursor_pos
                self._pinch_cand_start_ms = None
                self._pinch_cand_frames = 0
                # Fall through into PRE_PINCH evaluation on the same frame in case pinch closed rapidly
            else:
                vis = self._apply_unfreeze_blend(live_cursor_pos, timestamp_ms)
                return PinchStepResult(
                    state=PinchState.HOVER,
                    clicked=False,
                    click_pos=None,
                    visible_cursor_pos=vis,
                    pinch_ratio=pinch_ratio,
                    drift_px=0.0,
                    frozen=False,
                    just_exited_freeze=False,
                )

        # ---- State: PRE_PINCH ----
        assert self._locked_pos is not None
        if pinch_ratio >= self.cfg.pre_pinch_exit_ratio and closing_speed <= 0.2:
            # User aborted pinch -> return to locked pos and let controller re-anchor with ZERO jump!
            prev_lock = self._locked_pos
            self.state = PinchState.HOVER
            self._locked_pos = None
            self._pinch_cand_start_ms = None
            self._pinch_cand_frames = 0
            return PinchStepResult(
                state=PinchState.HOVER,
                clicked=False,
                click_pos=None,
                visible_cursor_pos=prev_lock,
                pinch_ratio=pinch_ratio,
                drift_px=0.0,
                frozen=False,
                just_exited_freeze=True,
            )

        if pinch_ratio <= self.cfg.pinch_enter_ratio and timestamp_ms >= self._cooldown_until_ms:
            if self._pinch_cand_start_ms is None:
                self._pinch_cand_start_ms = timestamp_ms
                self._pinch_cand_frames = 1
            else:
                self._pinch_cand_frames += 1
            elapsed = timestamp_ms - self._pinch_cand_start_ms
            if (
                elapsed >= self.cfg.pinch_confirm_ms
                and self._pinch_cand_frames >= self.cfg.pinch_confirm_min_frames
            ):
                self.state = PinchState.PINCHED
                self._cooldown_until_ms = timestamp_ms + self.cfg.pinch_cooldown_ms
                clicked = True
                click_pos = self._locked_pos
                # Measure how far the raw live cursor drifted during pinch closing
                drift_px = math.hypot(
                    live_cursor_pos[0] - self._locked_pos[0],
                    live_cursor_pos[1] - self._locked_pos[1],
                )
        else:
            self._pinch_cand_start_ms = None
            self._pinch_cand_frames = 0

        return PinchStepResult(
            state=self.state,
            clicked=clicked,
            click_pos=click_pos,
            visible_cursor_pos=self._locked_pos,
            pinch_ratio=pinch_ratio,
            drift_px=drift_px,
            frozen=True,
            click_index=1 if clicked else 0,
        )
