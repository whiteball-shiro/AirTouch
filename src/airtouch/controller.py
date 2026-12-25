"""AirTouch top-level state machine & telemetry controller.

Coordinates:
- Anchor extraction (P8 / P5 / hybrid)
- Relative (with clutching + smoothed L + sub-pixel state) & Absolute box mapping
- One Euro Filter + continuous-safe leash deadzone
- Pinch-to-click strategies A (basic) / B (pre_pinch_freeze) / C (dynamic_rewind)
- Strict safety gates:
  * Inactive state NEVER moves or clicks cursor
  * Physical mouse takeover immediately ends the active session (must re-activate)
  * Hand loss / swap freezes immediately with ZERO clicks
  * Visible Photon indicator (◯ / ⊙) always matches exact click coordinate
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.config import AirTouchConfig

from .filters import AdaptiveDeadzone2D, OneEuroFilter2D, PositionRingBuffer
from .mapper import AbsoluteBoxMapper, RelativeMapper, ScreenBounds, extract_anchor
from .pinch import ClutchDetector, PinchDetector, PinchGeometry, PinchState, compute_pinch_geometry


class AirTouchState(str, Enum):
    IDLE = "待机"
    ACTIVE_MOVE = "移动中"
    CLUTCH_PAUSED = "离合悬停"
    PRE_PINCH = "预捏合锁定"
    PINCHED = "捏合单击"
    DOUBLE_CLICK_WINDOW = "双击等待窗"
    PINCHED_2 = "捏合双击"
    FROZEN_HAND_LOSS = "丢手冻结"
    YIELDED_BY_MOUSE = "实体鼠标接管"


@dataclass(slots=True)
class AirTouchObservation:
    timestamp_ms: int
    landmarks_px: np.ndarray | None
    frame_width: int
    frame_height: int
    world_landmarks: np.ndarray | None = None
    track_id: int = 0
    handedness: str = ""
    hand_swapped: bool = False
    identity_uncertain: bool = False
    handedness_debouncing: bool = False


@dataclass(slots=True)
class AirTouchStepResult:
    state: AirTouchState
    cursor_pos: tuple[float, float]
    should_move: bool
    clicked: bool
    click_pos: tuple[float, float] | None
    photon_visible: bool
    photon_active: bool
    pinch_ratio: float
    drift_px: float
    scale_smooth: float
    note: str = ""
    geom: PinchGeometry | None = None
    thumb_palm_motion_3d: float = 0.0
    arm_a_state: PinchState = PinchState.HOVER
    arm_b_state: PinchState = PinchState.HOVER
    arm_c_state: PinchState = PinchState.HOVER
    arm_a_clicked: bool = False
    arm_b_clicked: bool = False
    arm_c_clicked: bool = False
    stance_reason: str = ""
    pre_freeze_ms: int = 0
    click_index: int = 0          # 0=none, 1=first/single click, 2=second click of double-click
    dclick_gap_ms: int = 0        # click2 - click1 interval in ms
    dclick_end_reason: str = ""   # classified double-click window exit/failure reason


class AirTouchController:
    """Pure, testable AirTouch pointer & click controller (decoupled from OS I/O)."""

    def __init__(self, cfg: AirTouchConfig) -> None:
        self.cfg = cfg
        self.state: AirTouchState = AirTouchState.IDLE
        self.last_note: str = "未激活"

        self.rel_mapper = RelativeMapper(cfg)
        self.abs_mapper = AbsoluteBoxMapper(cfg)
        # Camera-space anti-tremor pre-filter (runs BEFORE non-linear gain multiplication!)
        self.cam_one_euro = OneEuroFilter2D(
            min_cutoff=cfg.cam_one_euro_min_cutoff,
            beta=cfg.cam_one_euro_beta,
            d_cutoff=cfg.one_euro_d_cutoff,
        )
        self.cam_deadzone = AdaptiveDeadzone2D(deadzone_px=cfg.cam_deadzone_px)
        self.one_euro = OneEuroFilter2D(
            min_cutoff=cfg.one_euro_min_cutoff,
            beta=cfg.one_euro_beta,
            d_cutoff=cfg.one_euro_d_cutoff,
        )
        self.deadzone = AdaptiveDeadzone2D(deadzone_px=cfg.deadzone_px)
        self.history = PositionRingBuffer(window_ms=cfg.rewind_window_ms)
        self.clutch = ClutchDetector(cfg)
        # Shadow Mode A (t_lat baseline), B (2D thumb_perp ref), & C (3D palm-local abduction primary)
        self.pinch_arm_a = PinchDetector(cfg, arm_override="A")
        self.pinch_arm_b = PinchDetector(cfg, arm_override="B")
        self.pinch_arm_c = PinchDetector(cfg, arm_override="C")

        self._cursor_pos: tuple[float, float] = (0.0, 0.0)
        self._active_track_id: int = 0
        self._active_handedness: str = ""
        self._needs_reanchor: bool = True
        self._hand_loss_start_ms: int | None = None
        self._recovery_wait_release: bool = False
        self._freeze_start_hand_xy: tuple[float, float] | None = None
        self._prev_thumb_3d: tuple[float, float, float] | None = None
        self._prev_thumb_3d_ts_ms: int | None = None

        # P0 safe track_id rebind state (spatial/scale continuity & confirmation counter)
        self._last_valid_palm_xy: tuple[float, float] | None = None
        self._last_valid_scale_l: float = 0.0
        self._last_valid_ts_ms: int | None = None
        self._rebind_cand_track_id: int = 0
        self._rebind_cand_frames: int = 0
        # Skin-overlap / bare-arm single-frame landmark glitch guard state
        self._glitch_cand_palm_xy: tuple[float, float] | None = None
        self._glitch_cand_scale_l: float = 0.0

        # Session telemetry
        self.clutch_count: int = 0
        self.click_count: int = 0
        self.double_click_count: int = 0
        self.yield_count: int = 0
        self.hand_loss_freeze_count: int = 0
        self.rebind_count: int = 0
        self.glitch_hold_count: int = 0
        # Phase 2 double-click & single-click-resume telemetry
        self.dclick_gaps_ms: list[int] = []
        self.dclick_end_reasons: dict[str, int] = {}
        self.single_click_resume_ms: list[int] = []
        self._pending_single_resume_from_ms: int | None = None

    def set_os_double_click_time_ms(self, os_ms: int) -> None:
        self.pinch_arm_a.set_os_double_click_time_ms(os_ms)
        self.pinch_arm_b.set_os_double_click_time_ms(os_ms)
        self.pinch_arm_c.set_os_double_click_time_ms(os_ms)

    def note_click1_dispatched(self, actual_ts_ms: int) -> None:
        """Anchor Click #1 timestamp to exact actual OS dispatch time (Xilu Req #2)."""
        self.pinch_arm_a.note_click1_dispatched(actual_ts_ms)
        self.pinch_arm_b.note_click1_dispatched(actual_ts_ms)
        self.pinch_arm_c.note_click1_dispatched(actual_ts_ms)

    def can_dispatch_click2(self, actual_now_ms: int) -> bool:
        """Pre-dispatch safety check ensuring Click #2 hasn't expired due to inference/OS lag."""
        return self.pinch.is_click2_within_window(actual_now_ms)

    def abort_expired_click2(self, now_ms: int | None = None, reason: str = "window_timeout_predispatch") -> None:
        """Rollback telemetry & cancel click #2 if pre-dispatch OS-window check failed."""
        if self.click_count > 0:
            self.click_count -= 1
        if self.double_click_count > 0:
            self.double_click_count -= 1
        if self.dclick_gaps_ms:
            self.dclick_gaps_ms.pop()
        if self.dclick_end_reasons.get("success", 0) > 0:
            self.dclick_end_reasons["success"] -= 1
            if self.dclick_end_reasons["success"] <= 0:
                self.dclick_end_reasons.pop("success", None)
        self._reject_live_click(reason)

    def abort_click1(self, reason: str = "click1_send_failed") -> None:
        self.click_count = max(0, self.click_count - 1)
        self._reject_live_click(reason)

    def _reject_live_click(self, reason: str) -> None:
        self.record_dclick_end_reason(reason)
        self._pending_single_resume_from_ms = None
        for det in (self.pinch_arm_a, self.pinch_arm_b, self.pinch_arm_c):
            det.reset()
        self._prepare_seamless_reanchor()
        self._recovery_wait_release = True
        if self.is_active:
            self.state = AirTouchState.ACTIVE_MOVE

    def record_dclick_end_reason(self, reason: str) -> None:
        if reason:
            self.dclick_end_reasons[reason] = self.dclick_end_reasons.get(reason, 0) + 1

    def cancel_double_click_window(self, reason: str, now_ms: int | None = None) -> bool:
        """Explicitly cancel any pending double-click intent (both PINCHED and DOUBLE_CLICK_WINDOW)."""
        was_primary = self.pinch.state == PinchState.DOUBLE_CLICK_WINDOW
        was_pinched_c1 = (
            self.pinch.state == PinchState.PINCHED
            and self.pinch._click1_ts_ms is not None
        )
        for det in (self.pinch_arm_a, self.pinch_arm_b, self.pinch_arm_c):
            det.cancel_double_click(now_ms)
        if was_primary:
            self.record_dclick_end_reason(reason)
            self._needs_reanchor = True
            self.cam_one_euro.reset()
            self.cam_deadzone.reset()
            self.one_euro.reset(self._cursor_pos, None)
            self.deadzone.reset(self._cursor_pos)
            self.history.clear()
            if self.state == AirTouchState.DOUBLE_CLICK_WINDOW:
                self.state = AirTouchState.ACTIVE_MOVE
                self.last_note = f"双击窗取消({reason})"
        elif was_pinched_c1:
            self.record_dclick_end_reason(reason)
        return was_primary or was_pinched_c1

    @property
    def active_arm(self) -> str:
        raw = self.cfg.stance_arm.strip().upper()
        return raw if raw in ("A", "B", "C") else "C"

    @property
    def pinch(self) -> PinchDetector:
        arm = self.active_arm
        if arm == "A":
            return self.pinch_arm_a
        if arm == "B":
            return self.pinch_arm_b
        return self.pinch_arm_c

    @property
    def shadow_pinch(self) -> PinchDetector:
        return self.pinch_arm_a if self.active_arm == "C" else self.pinch_arm_c

    @property
    def is_active(self) -> bool:
        return self.state not in (AirTouchState.IDLE, AirTouchState.YIELDED_BY_MOUSE)

    @property
    def cursor_pos(self) -> tuple[float, float]:
        return self._cursor_pos

    def apply_config(self, cfg: AirTouchConfig) -> None:
        old_mode = self.cfg.mapping_mode
        old_anchor = self.cfg.anchor_mode
        self.cfg = cfg
        self.rel_mapper.cfg = cfg
        self.abs_mapper.cfg = cfg
        self.clutch.cfg = cfg
        self.pinch_arm_a.cfg = cfg
        self.pinch_arm_b.cfg = cfg
        self.pinch_arm_c.cfg = cfg
        self.cam_one_euro.configure(cfg.cam_one_euro_min_cutoff, cfg.cam_one_euro_beta, cfg.one_euro_d_cutoff)
        self.cam_deadzone.deadzone_px = max(0.0, float(cfg.cam_deadzone_px))
        self.one_euro.configure(cfg.one_euro_min_cutoff, cfg.one_euro_beta, cfg.one_euro_d_cutoff)
        self.deadzone.deadzone_px = max(0.0, float(cfg.deadzone_px))
        self.history.window_ms = max(20, int(cfg.rewind_window_ms))
        if old_mode != cfg.mapping_mode or old_anchor != cfg.anchor_mode:
            self._prepare_seamless_reanchor()

    def _prepare_seamless_reanchor(self) -> None:
        """Reset velocity/filter history while preserving current cursor_pos (zero jump)."""
        self._needs_reanchor = True
        self._freeze_start_hand_xy = None
        self._prev_thumb_3d = None
        self._prev_thumb_3d_ts_ms = None
        self.cam_one_euro.reset()
        self.cam_deadzone.reset()
        self.one_euro.reset(self._cursor_pos, None)
        self.deadzone.reset(self._cursor_pos)
        self.history.clear()
        self.pinch_arm_a.reset()
        self.pinch_arm_b.reset()
        self.pinch_arm_c.reset()

    def activate(self, initial_cursor_pos: tuple[float, float], note: str = "手动激活") -> None:
        self._cursor_pos = (float(initial_cursor_pos[0]), float(initial_cursor_pos[1]))
        self.state = AirTouchState.ACTIVE_MOVE
        self.last_note = note
        self._active_track_id = 0
        self._active_handedness = ""
        self._hand_loss_start_ms = None
        self._recovery_wait_release = False
        self._last_valid_palm_xy = None
        self._last_valid_scale_l = 0.0
        self._last_valid_ts_ms = None
        self._rebind_cand_track_id = 0
        self._rebind_cand_frames = 0
        self._glitch_cand_palm_xy = None
        self._glitch_cand_scale_l = 0.0
        self._pending_single_resume_from_ms = None
        self.rel_mapper.reset()
        self.rel_mapper.set_cursor_pos(self._cursor_pos)
        self.clutch.reset()
        self._glitch_cand_palm_xy = None
        self._glitch_cand_scale_l = 0.0
        self._prepare_seamless_reanchor()

    def deactivate(self, reason: str = "手动退出") -> None:
        self.state = AirTouchState.IDLE
        self.last_note = reason
        self._active_track_id = 0
        self._active_handedness = ""
        self._hand_loss_start_ms = None
        self._recovery_wait_release = False
        self._last_valid_palm_xy = None
        self._last_valid_scale_l = 0.0
        self._last_valid_ts_ms = None
        self._rebind_cand_track_id = 0
        self._rebind_cand_frames = 0
        if self.pinch.state == PinchState.DOUBLE_CLICK_WINDOW:
            self.record_dclick_end_reason("takeover_or_mode_switch")
        self._glitch_cand_palm_xy = None
        self._glitch_cand_scale_l = 0.0
        self._pending_single_resume_from_ms = None
        self.clutch.reset()
        self.pinch_arm_a.reset()
        self.pinch_arm_b.reset()
        self.pinch_arm_c.reset()
        self.history.clear()
        self.cam_one_euro.reset()
        self.cam_deadzone.reset()
        self.one_euro.reset()
        self.deadzone.reset()
        self.rel_mapper.reset()

    def on_physical_mouse_takeover(self, reason: str = "实体鼠标接管") -> None:
        """Immediately end the current AirTouch session; never auto-reclaim."""
        if not self.is_active:
            return
        self.yield_count += 1
        self.deactivate(reason)
        self.state = AirTouchState.YIELDED_BY_MOUSE
        self.last_note = f"{reason}（需重新激活）"

    def _idle_result(self, note: str = "") -> AirTouchStepResult:
        return AirTouchStepResult(
            state=self.state,
            cursor_pos=self._cursor_pos,
            should_move=False,
            clicked=False,
            click_pos=None,
            photon_visible=False,
            photon_active=False,
            pinch_ratio=float("inf"),
            drift_px=0.0,
            scale_smooth=self.rel_mapper.scale_smooth,
            note=note or self.last_note,
        )

    def _freeze_on_loss(self, now: int, reason_code: str, note: str = "丢手冻结（禁止点击）") -> AirTouchStepResult:
        if self.pinch.state == PinchState.DOUBLE_CLICK_WINDOW:
            d_reason = "hand_loss" if reason_code == "freeze:hand_loss" else "identity_or_glitch"
            self.record_dclick_end_reason(d_reason)
        self._pending_single_resume_from_ms = None
        if self._hand_loss_start_ms is None:
            self._hand_loss_start_ms = now
            self.hand_loss_freeze_count += 1
        self._recovery_wait_release = True
        self.pinch_arm_a.reset()
        self.pinch_arm_b.reset()
        self.pinch_arm_c.reset()
        self.clutch.reset()
        self._glitch_cand_palm_xy = None
        self._glitch_cand_scale_l = 0.0
        self._prepare_seamless_reanchor()
        loss_elapsed = now - self._hand_loss_start_ms
        if self.cfg.hand_loss_auto_exit_enabled and loss_elapsed >= self.cfg.hand_loss_cancel_ms:
            self.deactivate("丢手超时自动待机")
            return self._idle_result("丢手超时自动待机")
        self.state = AirTouchState.FROZEN_HAND_LOSS
        self.last_note = note
        show_photon = loss_elapsed <= self.cfg.hand_loss_freeze_ms
        return AirTouchStepResult(
            state=self.state,
            cursor_pos=self._cursor_pos,
            should_move=False,
            clicked=False,
            click_pos=None,
            photon_visible=show_photon,
            photon_active=False,
            pinch_ratio=float("inf"),
            drift_px=0.0,
            scale_smooth=self.rel_mapper.scale_smooth,
            note=self.last_note,
            stance_reason=reason_code,
        )

    def _hold_on_glitch(
        self,
        now: int,
        reason_code: str,
        note: str,
        pts: np.ndarray,
        world_landmarks: np.ndarray | None,
        raw_scale_l: float,
    ) -> AirTouchStepResult:
        """Hold cursor rock-steady on a single-frame skin-overlap / debounced landmark glitch.

        Keeps track_id & active session alive (ZERO hand-loss freeze!) while preventing
        corrupted MediaPipe landmarks from entering RelativeMapper / PRISM ballistics.
        """
        self.glitch_hold_count += 1
        # Any debounced/glitched frame MUST cancel pending DOUBLE_CLICK_WINDOW (Xilu Req #5)
        self.cancel_double_click_window("identity_or_glitch", now)
        self._needs_reanchor = True
        self.cam_one_euro.reset()
        self.cam_deadzone.reset()
        self.one_euro.reset(self._cursor_pos, None)
        self.deadzone.reset(self._cursor_pos)
        self.history.clear()
        self.pinch_arm_a.suppress_until(now + 100)
        self.pinch_arm_b.suppress_until(now + 100)
        self.pinch_arm_c.suppress_until(now + 100)
        scale_cur = self.rel_mapper.scale_smooth if self.rel_mapper.scale_smooth > 1e-6 else max(raw_scale_l, 1.0)
        geom_hold = compute_pinch_geometry(pts, scale_cur, world_landmarks)
        pinch_active = self.pinch.state in (
            PinchState.PRE_PINCH,
            PinchState.PINCHED,
            PinchState.DOUBLE_CLICK_WINDOW,
            PinchState.PINCHED_2,
        )
        self.last_note = note
        return AirTouchStepResult(
            state=self.state if self.state != AirTouchState.FROZEN_HAND_LOSS else AirTouchState.ACTIVE_MOVE,
            cursor_pos=self._cursor_pos,
            should_move=False,
            clicked=False,
            click_pos=None,
            photon_visible=True,
            photon_active=pinch_active,
            pinch_ratio=geom_hold.d48,
            drift_px=0.0,
            scale_smooth=scale_cur,
            note=note,
            geom=geom_hold,
            stance_reason=reason_code,
        )

    def _is_spatially_continuous_for_rebind(
        self,
        palm_xy: tuple[float, float],
        scale_l: float,
        now_ms: int,
    ) -> bool:
        if (
            self._last_valid_palm_xy is None
            or self._last_valid_scale_l <= 1e-6
            or self._last_valid_ts_ms is None
        ):
            return True
        dt_s = max(0.0, (now_ms - self._last_valid_ts_ms) / 1000.0)
        max_dist_l = min(
            4.5,
            self.cfg.rebind_max_jump_l_base + self.cfg.rebind_max_speed_l_per_sec * dt_s,
        )
        ref_scale = max(self._last_valid_scale_l, 30.0)
        dist_l = math.hypot(
            palm_xy[0] - self._last_valid_palm_xy[0],
            palm_xy[1] - self._last_valid_palm_xy[1],
        ) / ref_scale
        scale_r = scale_l / self._last_valid_scale_l
        return (
            dist_l <= max_dist_l
            and self.cfg.rebind_min_scale_ratio <= scale_r <= self.cfg.rebind_max_scale_ratio
        )

    def step(self, obs: AirTouchObservation, bounds: ScreenBounds) -> AirTouchStepResult:
        now = obs.timestamp_ms

        # Hard safety rule #1: inactive / yielded state NEVER moves, rebinds, or clicks
        if not self.is_active:
            return self._idle_result()

        # Hard safety rule #2a: missing hand, uncertain identity, or wrong handedness -> freeze, reset rebind candidate
        hard_invalid = (
            obs.landmarks_px is None
            or obs.identity_uncertain
            or (
                self._active_handedness
                and obs.handedness
                and obs.handedness != self._active_handedness
            )
        )
        if hard_invalid:
            self._rebind_cand_track_id = 0
            self._rebind_cand_frames = 0
            return self._freeze_on_loss(now, "freeze:hand_loss")

        assert obs.landmarks_px is not None
        pts = np.asarray(obs.landmarks_px, dtype=np.float64)
        raw_scale_l = float(np.linalg.norm(pts[9] - pts[0]))
        if raw_scale_l < 1e-6:
            self._rebind_cand_track_id = 0
            self._rebind_cand_frames = 0
            return self._freeze_on_loss(now, "freeze:scale_invalid", "手掌尺度无效")

        palm_center = np.mean(pts[[0, 5, 9, 13, 17]], axis=0)
        palm_xy = (float(palm_center[0]), float(palm_center[1]))
        just_rebound = False

        # Hard safety rule #2b: track_id changed or hand_swapped -> P0 controlled rebind within recovery window
        track_changed = (
            self._active_track_id != 0
            and (obs.hand_swapped or (obs.track_id != 0 and obs.track_id != self._active_track_id))
        )
        if track_changed:
            if not self.cfg.rebind_enabled or obs.hand_swapped or obs.handedness_debouncing or obs.track_id == 0:
                # Never count a hand_swapped or handedness-debouncing frame toward rebind confirmation!
                self._rebind_cand_track_id = 0
                self._rebind_cand_frames = 0
                code = "freeze:hand_swapped" if obs.hand_swapped else "freeze:track_mismatch"
                return self._freeze_on_loss(now, code)

            spatially_ok = self._is_spatially_continuous_for_rebind(palm_xy, raw_scale_l, now)
            req_frames = (
                max(1, int(self.cfg.rebind_confirm_frames))
                if spatially_ok
                else max(2, int(self.cfg.rebind_strict_confirm_frames))
            )
            if obs.track_id == self._rebind_cand_track_id:
                self._rebind_cand_frames += 1
            else:
                self._rebind_cand_track_id = obs.track_id
                self._rebind_cand_frames = 1

            if self._rebind_cand_frames < req_frames:
                return self._freeze_on_loss(
                    now,
                    f"rebind_cand:{self._rebind_cand_frames}/{req_frames}",
                    "重绑定确认中（冻结禁点）",
                )

            # Candidate track_id confirmed stable -> safely rebind to new track_id!
            self._active_track_id = obs.track_id
            self._rebind_cand_track_id = 0
            self._rebind_cand_frames = 0
            self.rebind_count += 1
            just_rebound = True
        else:
            self._rebind_cand_track_id = 0
            self._rebind_cand_frames = 0

        if self._active_track_id == 0 and obs.track_id != 0:
            self._active_track_id = obs.track_id
        if not self._active_handedness and obs.handedness:
            self._active_handedness = obs.handedness

        hand_xy = extract_anchor(pts, self.cfg.anchor_mode, self.cfg.mirror_x, obs.frame_width)

        # Unified Recovery Frame 1 Guard (per Xilu P0 review):
        # Clear old trajectory/pinch/closing/filter history, preserve exact screen cursor pos,
        # forbid movement & clicking on recovery frame 1, and require finger release before next click!
        if self._hand_loss_start_ms is not None or just_rebound:
            self._hand_loss_start_ms = None
            self._recovery_wait_release = True
            self._prepare_seamless_reanchor()
            self.pinch_arm_a.suppress_until(now + 200)
            self.pinch_arm_b.suppress_until(now + 200)
            self.pinch_arm_c.suppress_until(now + 200)
            self.cam_one_euro.reset(hand_xy, now)
            self.cam_deadzone.reset(hand_xy)
            if self.cfg.mapping_mode.strip().lower() == "relative":
                self.rel_mapper.reanchor(hand_xy, self._cursor_pos, now, raw_scale_l)
            else:
                self.rel_mapper._update_scale(raw_scale_l)
            self.one_euro.reset(self._cursor_pos, now)
            self.deadzone.reset(self._cursor_pos)
            self._needs_reanchor = False
            self._last_valid_palm_xy = palm_xy
            self._last_valid_scale_l = raw_scale_l
            self._last_valid_ts_ms = now
            self._glitch_cand_palm_xy = None
            self._glitch_cand_scale_l = 0.0
            self.state = AirTouchState.ACTIVE_MOVE
            self.last_note = "重绑定恢复（首帧冻结）" if just_rebound else "丢手恢复（首帧冻结）"
            scale_cur = self.rel_mapper.scale_smooth if self.rel_mapper.scale_smooth > 1e-6 else raw_scale_l
            geom_rec = compute_pinch_geometry(pts, scale_cur, obs.world_landmarks)
            return AirTouchStepResult(
                state=self.state,
                cursor_pos=self._cursor_pos,
                should_move=False,
                clicked=False,
                click_pos=None,
                photon_visible=True,
                photon_active=False,
                pinch_ratio=geom_rec.d48,
                drift_px=0.0,
                scale_smooth=scale_cur,
                note=self.last_note,
                geom=geom_rec,
                stance_reason="rebind:recovered" if just_rebound else "recover:first_frame",
            )

        # ---- Skin-overlap / bare-arm brief landmark glitch guard ----
        # Blocks 1..N corrupted frames (handedness-debounced frames, collapsed micro-skeletons,
        # sudden scale collapse/explosion, or physically impossible single-frame palm teleports)
        # from entering RelativeMapper / PRISM ballistics and flinging the cursor back and forth!
        if self.cfg.glitch_guard_enabled:
            if obs.handedness_debouncing and self.cfg.glitch_hold_on_debounce:
                return self._hold_on_glitch(
                    now,
                    "glitch:handedness_debounce",
                    "手别防抖稳住光标（禁跳变）",
                    pts,
                    obs.world_landmarks,
                    raw_scale_l,
                )
            if raw_scale_l < self.cfg.glitch_min_palm_scale_px:
                return self._hold_on_glitch(
                    now,
                    "glitch:collapsed_scale",
                    "掌尺坍缩稳住光标（禁跳变）",
                    pts,
                    obs.world_landmarks,
                    raw_scale_l,
                )
            if (
                self._last_valid_palm_xy is not None
                and self._last_valid_scale_l > 1e-6
                and self._last_valid_ts_ms is not None
            ):
                dt_g_ms = max(1, now - self._last_valid_ts_ms)
                scale_r = raw_scale_l / self._last_valid_scale_l
                ref_l = max(self._last_valid_scale_l, 30.0)
                palm_jump_l = (
                    math.hypot(
                        palm_xy[0] - self._last_valid_palm_xy[0],
                        palm_xy[1] - self._last_valid_palm_xy[1],
                    )
                    / ref_l
                )
                scale_glitch = dt_g_ms <= 350 and (
                    scale_r < self.cfg.glitch_min_scale_ratio
                    or scale_r > self.cfg.glitch_max_scale_ratio
                )
                jump_glitch = dt_g_ms <= 350 and (
                    palm_jump_l > self.cfg.glitch_max_single_frame_jump_l * min(2.5, max(1.0, dt_g_ms / 50.0))
                )
                if scale_glitch or jump_glitch:
                    # Anti-deadlock 2-frame consistency confirmation: if 2 consecutive frames
                    # agree with each other, accept the genuine fast move/scale & re-anchor smoothly!
                    if self._glitch_cand_palm_xy is not None and self._glitch_cand_scale_l > 1e-6:
                        cand_sr = raw_scale_l / self._glitch_cand_scale_l
                        cand_jl = (
                            math.hypot(
                                palm_xy[0] - self._glitch_cand_palm_xy[0],
                                palm_xy[1] - self._glitch_cand_palm_xy[1],
                            )
                            / max(self._glitch_cand_scale_l, 30.0)
                        )
                        consistent = (
                            self.cfg.glitch_min_scale_ratio <= cand_sr <= self.cfg.glitch_max_scale_ratio
                            and cand_jl <= self.cfg.glitch_max_single_frame_jump_l
                        )
                        if consistent:
                            # Confirmed real new pose/position -> zero-jump re-anchor!
                            self._glitch_cand_palm_xy = None
                            self._glitch_cand_scale_l = 0.0
                            self._needs_reanchor = True
                            self.cam_one_euro.reset()
                            self.cam_deadzone.reset()
                            self.one_euro.reset(self._cursor_pos, None)
                            self.deadzone.reset(self._cursor_pos)
                            self.history.clear()
                        else:
                            # Still thrashing wildly -> keep holding steady!
                            self._glitch_cand_palm_xy = palm_xy
                            self._glitch_cand_scale_l = raw_scale_l
                            code = "glitch:scale_thrash" if scale_glitch else "glitch:jump_thrash"
                            return self._hold_on_glitch(
                                now, code, "异常骨架抖动稳住光标", pts, obs.world_landmarks, raw_scale_l
                            )
                    else:
                        self._glitch_cand_palm_xy = palm_xy
                        self._glitch_cand_scale_l = raw_scale_l
                        code = "glitch:scale_spike" if scale_glitch else "glitch:jump_spike"
                        return self._hold_on_glitch(
                            now, code, "异常骨架稳住光标（防乱抖）", pts, obs.world_landmarks, raw_scale_l
                        )
                else:
                    self._glitch_cand_palm_xy = None
                    self._glitch_cand_scale_l = 0.0

        # Record valid hand spatial context for future P0 spatial-continuity evaluation
        self._last_valid_palm_xy = palm_xy
        self._last_valid_scale_l = raw_scale_l
        self._last_valid_ts_ms = now

        scale_for_gestures = (
            self.rel_mapper.scale_smooth if self.rel_mapper.scale_smooth > 1e-6 else raw_scale_l
        )

        # ---- Relative Clutching check (pause movement so user can reposition hand) ----
        was_clutched = self.clutch.is_clutched
        pinch_active_now = self.pinch.state in (
            PinchState.PRE_PINCH,
            PinchState.PINCHED,
            PinchState.DOUBLE_CLICK_WINDOW,
            PinchState.PINCHED_2,
        )
        is_relative = self.cfg.mapping_mode.strip().lower() == "relative"
        if is_relative:
            is_clutched = self.clutch.update(
                pts,
                scale_for_gestures,
                now,
                pinch_active=pinch_active_now,
            )
        else:
            self.clutch.reset()
            is_clutched = False

        if is_clutched:
            if not was_clutched:
                self.clutch_count += 1
                self.pinch.reset()
                self._prepare_seamless_reanchor()
            self.state = AirTouchState.CLUTCH_PAUSED
            self.last_note = "离合暂停（可自由调整手位）"
            return AirTouchStepResult(
                state=self.state,
                cursor_pos=self._cursor_pos,
                should_move=False,
                clicked=False,
                click_pos=None,
                photon_visible=True,
                photon_active=False,
                pinch_ratio=float(np.linalg.norm(pts[8] - pts[4])) / max(scale_for_gestures, 1e-6),
                drift_px=0.0,
                scale_smooth=self.rel_mapper.scale_smooth,
                note=self.last_note,
            )

        # Freeze cursor during 1-frame clutch onset so curling P8 into a fist NEVER flings cursor!
        if is_relative and self.clutch.is_candidate:
            return AirTouchStepResult(
                state=self.state,
                cursor_pos=self._cursor_pos,
                should_move=False,
                clicked=False,
                click_pos=None,
                photon_visible=True,
                photon_active=False,
                pinch_ratio=float(np.linalg.norm(pts[8] - pts[4])) / max(scale_for_gestures, 1e-6),
                drift_px=0.0,
                scale_smooth=self.rel_mapper.scale_smooth,
                note="离合确认中（已冻结防跳变）",
            )

        if was_clutched and not is_clutched:
            # Resuming from clutch -> zero-jump re-anchor to current hand & existing cursor!
            self._prepare_seamless_reanchor()

        # Compute 2D (Arm A/B) & 3D palm-local thumb geometry ONCE per frame
        pinch_scale_pre = self.rel_mapper.scale_smooth if self.rel_mapper.scale_smooth > 1e-6 else raw_scale_l
        geom = compute_pinch_geometry(pts, pinch_scale_pre, obs.world_landmarks)
        thumb_palm_motion_3d = 0.0
        if geom.has_3d:
            cur_t3 = (geom.thumb_local_x, geom.thumb_local_y, geom.thumb_local_z)
            if self._prev_thumb_3d is not None and self._prev_thumb_3d_ts_ms is not None:
                dt_ms = now - self._prev_thumb_3d_ts_ms
                if dt_ms > 0:
                    dt_s = min(max(dt_ms / 1000.0, 1e-3), 0.25)
                    thumb_palm_motion_3d = (
                        math.sqrt(
                            (cur_t3[0] - self._prev_thumb_3d[0]) ** 2
                            + (cur_t3[1] - self._prev_thumb_3d[1]) ** 2
                            + (cur_t3[2] - self._prev_thumb_3d[2]) ** 2
                        )
                        / dt_s
                    )
            self._prev_thumb_3d = cur_t3
            self._prev_thumb_3d_ts_ms = now

        # Recovery release gate (Requirement #6): after hand-loss recovery, require fingers to be
        # clearly released (neither pinched nor in open stance) before re-enabling pinch/clicks.
        if self._recovery_wait_release:
            fingers_released = (
                geom.d48 >= self.cfg.pinch_exit_ratio
                and not self.pinch_arm_a._is_open_stance(geom)
                and not self.pinch_arm_b._is_open_stance(geom)
                and not self.pinch_arm_c._is_open_stance(geom)
            )
            if fingers_released:
                self._recovery_wait_release = False
            else:
                self.pinch_arm_a.suppress_until(now + 100)
                self.pinch_arm_b.suppress_until(now + 100)
                self.pinch_arm_c.suppress_until(now + 100)

        # P1 safety rule: while handedness is debouncing (uncertain), allow smooth hover tracking
        # but STRICTLY forbid arming pinch stance or dispatching any click!
        if obs.handedness_debouncing:
            self.pinch_arm_a.suppress_until(now + 100)
            self.pinch_arm_b.suppress_until(now + 100)
            self.pinch_arm_c.suppress_until(now + 100)

        # ---- Pre-check pinch stance BEFORE updating cursor mapper (prevents frame-1 & post-release fly-away!) ----
        pinch_scale = pinch_scale_pre
        pre_freeze = self.pinch.should_pre_freeze(pts, pinch_scale, now, geom=geom)

        if pre_freeze:
            if self._freeze_start_hand_xy is None:
                self._freeze_start_hand_xy = hand_xy
            # Keep mapper completely frozen while pinching so cursor NEVER drifts or flies away on release!
            stabilized = self._cursor_pos
        else:
            self._freeze_start_hand_xy = None
            # ---- 0. Camera-space anti-tremor pre-filter (blocks 1-2px sensor noise BEFORE gain/accel!) ----
            eff_hand_xy = hand_xy
            if self.cfg.one_euro_enabled:
                eff_hand_xy = self.cam_one_euro.filter(eff_hand_xy[0], eff_hand_xy[1], now)
            if self.cfg.deadzone_enabled:
                eff_hand_xy = self.cam_deadzone.apply(eff_hand_xy[0], eff_hand_xy[1])

            # ---- 1. Coordinate Mapping ----
            if is_relative:
                if self._needs_reanchor:
                    mapped = self.rel_mapper.reanchor(eff_hand_xy, self._cursor_pos, now, raw_scale_l)
                    self._needs_reanchor = False
                else:
                    mapped = self.rel_mapper.update(eff_hand_xy, now, raw_scale_l, bounds)
            else:
                # Keep smoothed L updated for pinch normalization even in Absolute mode
                self.rel_mapper._update_scale(raw_scale_l)
                mapped = self.abs_mapper.map_point(eff_hand_xy, obs.frame_width, obs.frame_height, bounds)
                if self._needs_reanchor:
                    self._needs_reanchor = False
                    self.one_euro.reset(mapped, now)
                    self.deadzone.reset(mapped)

            # ---- 2. One Euro Filter (independently toggleable) ----
            if self.cfg.one_euro_enabled:
                filtered = self.one_euro.filter(mapped[0], mapped[1], now)
            else:
                filtered = mapped

            # ---- 3. Adaptive Leash Deadzone (independently toggleable) ----
            if self.cfg.deadzone_enabled:
                stabilized = self.deadzone.apply(filtered[0], filtered[1])
            else:
                stabilized = filtered
            stabilized = bounds.clamp(stabilized[0], stabilized[1])

            # Record calm trajectory history ONLY while freely hovering (before pre-pinch deformation)
            if self.pinch.state == PinchState.HOVER:
                self.history.append(now, stabilized[0], stabilized[1])

        # ---- 4. Pinch-to-Click & Shadow Mode A / B / C Evaluation ----
        pinch_scale = self.rel_mapper.scale_smooth if self.rel_mapper.scale_smooth > 1e-6 else raw_scale_l
        geom_post = compute_pinch_geometry(pts, pinch_scale, obs.world_landmarks)
        res_a = self.pinch_arm_a.update(pts, pinch_scale, stabilized, now, self.history, geom=geom_post, hand_xy=hand_xy)
        res_b = self.pinch_arm_b.update(pts, pinch_scale, stabilized, now, self.history, geom=geom_post, hand_xy=hand_xy)
        res_c = self.pinch_arm_c.update(pts, pinch_scale, stabilized, now, self.history, geom=geom_post, hand_xy=hand_xy)
        if self.active_arm == "A":
            pinch_res = res_a
        elif self.active_arm == "B":
            pinch_res = res_b
        else:
            pinch_res = res_c

        # Measure compensated drift (how far raw anchor moved while cursor stayed frozen during pinch)
        compensated_drift = pinch_res.drift_px
        if pinch_res.clicked and self._freeze_start_hand_xy is not None:
            raw_anchor_shift = math.hypot(
                hand_xy[0] - self._freeze_start_hand_xy[0],
                hand_xy[1] - self._freeze_start_hand_xy[1],
            )
            est_screen_shift = (raw_anchor_shift / max(pinch_scale, 1e-6)) * self.cfg.rel_base_gain_px_per_l
            compensated_drift = max(compensated_drift, est_screen_shift)

        # Keep visible cursor & click pos strictly identical!
        vis_pos = bounds.clamp(pinch_res.visible_cursor_pos[0], pinch_res.visible_cursor_pos[1])
        prev_pos = self._cursor_pos
        self._cursor_pos = vis_pos

        # When exiting PRE_PINCH / PINCHED back to HOVER, seamlessly re-anchor to exact frozen pos!
        if pinch_res.just_exited_freeze:
            self._freeze_start_hand_xy = None
            self.cam_one_euro.reset(hand_xy, now)
            self.cam_deadzone.reset(hand_xy)
            if is_relative:
                self.rel_mapper.reanchor(hand_xy, self._cursor_pos, now, raw_scale_l)
            self.one_euro.reset(self._cursor_pos, now)
            self.deadzone.reset(self._cursor_pos)
            self.history.clear()

        if pinch_res.dclick_end_reason:
            self.record_dclick_end_reason(pinch_res.dclick_end_reason)

        if pinch_res.clicked and not obs.handedness_debouncing:
            self.click_count += 1
            click_pos = vis_pos
            final_clicked = True
            final_click_index = pinch_res.click_index if pinch_res.click_index > 0 else 1
            if final_click_index == 2:
                self.double_click_count += 1
                if pinch_res.dclick_gap_ms > 0:
                    self.dclick_gaps_ms.append(int(pinch_res.dclick_gap_ms))
                # Double-click completed -> not a single-click move resume measurement
                self._pending_single_resume_from_ms = None
            else:
                self._pending_single_resume_from_ms = now
        else:
            click_pos = None
            final_clicked = False
            final_click_index = 0

        if pinch_res.state == PinchState.PINCHED_2:
            self.state = AirTouchState.PINCHED_2
            self.last_note = "捏合双击触发" if final_clicked else "双击保持（等待松开防三击）"
        elif pinch_res.state == PinchState.DOUBLE_CLICK_WINDOW:
            self.state = AirTouchState.DOUBLE_CLICK_WINDOW
            self.last_note = "双击窗口（再捏即双击 / 移手即走）"
        elif pinch_res.state == PinchState.PINCHED:
            self.state = AirTouchState.PINCHED
            self.last_note = "捏合单击触发" if final_clicked else "捏合保持（等待松开）"
        elif pinch_res.state == PinchState.PRE_PINCH:
            self.state = AirTouchState.PRE_PINCH
            self.last_note = "预捏合锁定光标"
        else:
            self.state = AirTouchState.ACTIVE_MOVE
            self.last_note = "正常移动"

        moved = math.hypot(vis_pos[0] - prev_pos[0], vis_pos[1] - prev_pos[1]) >= 0.25
        should_move_out = moved and not pinch_res.frozen and not pinch_res.just_exited_freeze
        if (
            self._pending_single_resume_from_ms is not None
            and self.state == AirTouchState.ACTIVE_MOVE
            and should_move_out
        ):
            resume_dt = now - self._pending_single_resume_from_ms
            if 0 <= resume_dt <= 5000:
                self.single_click_resume_ms.append(int(resume_dt))
            self._pending_single_resume_from_ms = None

        return AirTouchStepResult(
            state=self.state,
            cursor_pos=vis_pos,
            should_move=should_move_out,
            clicked=final_clicked,
            click_pos=click_pos,
            photon_visible=True,
            photon_active=(
                pinch_res.state
                in (
                    PinchState.PRE_PINCH,
                    PinchState.PINCHED,
                    PinchState.DOUBLE_CLICK_WINDOW,
                    PinchState.PINCHED_2,
                )
            ),
            pinch_ratio=pinch_res.pinch_ratio,
            drift_px=compensated_drift,
            scale_smooth=pinch_scale,
            note=self.last_note,
            geom=geom_post,
            thumb_palm_motion_3d=thumb_palm_motion_3d,
            arm_a_state=res_a.state,
            arm_b_state=res_b.state,
            arm_c_state=res_c.state,
            arm_a_clicked=res_a.clicked,
            arm_b_clicked=res_b.clicked,
            arm_c_clicked=res_c.clicked,
            stance_reason=pinch_res.stance_reason,
            pre_freeze_ms=pinch_res.pre_freeze_ms,
            click_index=final_click_index,
            dclick_gap_ms=pinch_res.dclick_gap_ms if final_click_index == 2 else 0,
            dclick_end_reason=pinch_res.dclick_end_reason,
        )
