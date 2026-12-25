"""Finite State Machine for MenuCall v1.1 two-finger downward swipe recognition.

States:
  IDLE -> PREPARING -> READY -> TRACKING -> TRIGGERED (locks immediately into WAIT_RELEASE)

Key guarantees (recognition core):
- Hysteresis latch (Ultraleap Pinch Detector style): enter & exit use separate thresholds;
  latch is strictly cleared on cancel, hand swap, timeout, trigger, or re-initialization.
- Input Buffer (~150 ms): retains same-hand valid-pose trajectory across PREPARING/READY so
  fast natural swipes recover full initial displacement without pausing. Strictly cleared on
  hand swap, invalid pose, cancel, timeout, or previous trigger (never crosses barriers).
- Fixes L = median(palm_scale_px during preparing) for the entire round.
- Brief hand loss <= 120 ms freezes state; verifies same hand upon recovery.
- Tracking guards: fist cancel, V-sign, open-palm, severe scale distortion, single-frame jump,
  reversal, lateral overflow, and timeout (60-700 ms).
- Locks state and assigns unique action_id BEFORE returning TriggerEvent.
- Requires BOTH cooldown >= 1200 ms AND pose broken/hand absent >= 250 ms before IDLE.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import uuid
import numpy as np

from .config import GestureConfig, StateMachineConfig
from .gesture import PoseMetrics, evaluate_pose


class SwipeState(str, Enum):
    IDLE = "待机"
    PREPARING = "预备"
    READY = "就绪"
    TRACKING = "跟踪下划"
    TRIGGERED = "触发一次"
    WAIT_RELEASE = "等待释放"


@dataclass
class FrameObservation:
    """Single-frame input to the state machine (decoupled from camera & MediaPipe for tests)."""

    timestamp_ms: int
    landmarks_px: np.ndarray | None = None
    world_landmarks: np.ndarray | None = None
    handedness: str = ""
    handedness_score: float = 0.0
    track_id: int = 0
    hand_swapped: bool = False
    identity_uncertain: bool = False
    tracker_note: str = ""
    capture_ns: int = 0
    frame_height: int = 480


@dataclass
class MotionTelemetry:
    """Observation-only multi-anchor & boundary metrics (never used to veto)."""

    dy_tip_px: float = 0.0
    dy_tip_ratio: float = 0.0
    dy_mcp_px: float = 0.0
    dy_mcp_ratio: float = 0.0
    dy_wrist_px: float = 0.0
    dy_wrist_ratio: float = 0.0
    tip_vs_mcp_dy_px: float = 0.0
    start_bottom_margin_px: float = 0.0
    last_bottom_margin_px: float = 0.0
    near_edge_clip: bool = False
    anomaly_frames_frozen: int = 0


@dataclass
class TriggerEvent:
    action_id: str
    timestamp_ms: int
    capture_ns: int
    duration_ms: int
    net_dy_px: float
    net_dy_ratio: float
    max_abs_dx_px: float
    lateral_ratio: float
    fixed_scale_l: float
    algorithm: str = "dynamic"
    tracking_mode: str = "standard"
    telemetry: MotionTelemetry = field(default_factory=MotionTelemetry)


@dataclass
class StepResult:
    state: SwipeState
    metrics: PoseMetrics | None
    trigger: TriggerEvent | None = None
    fixed_scale_l: float = 0.0
    dy_px: float = 0.0
    dy_ratio: float = 0.0
    max_abs_dx_px: float = 0.0
    lateral_ratio: float = 0.0
    p0: np.ndarray | None = None
    trajectory: list[tuple[float, float]] = field(default_factory=list)
    last_rejection_reason: str = ""
    frozen: bool = False
    hysteresis_latched: bool = False
    input_buffer_len: int = 0
    telemetry: MotionTelemetry = field(default_factory=MotionTelemetry)


@dataclass
class _PreSample:
    timestamp_ms: int
    point_p: np.ndarray
    point_mcp: np.ndarray
    point_wrist: np.ndarray
    palm_center: np.ndarray
    scale_px: float


class SwipeStateMachine:
    """Stateful recognizer for right-hand two-finger downward swipe."""

    pose_evaluator = staticmethod(evaluate_pose)

    def __init__(
        self,
        gesture_cfg: GestureConfig,
        sm_cfg: StateMachineConfig,
        *,
        same_hand_max_jump_scale: float = 1.8,
        algorithm: str | None = None,
        ring_policy: str | None = None,
        tracking_mode: str | None = None,
    ) -> None:
        self.gesture_cfg = gesture_cfg
        self.sm_cfg = sm_cfg
        self.same_hand_max_jump_scale = same_hand_max_jump_scale
        self.algorithm = algorithm  # None -> follows gesture_cfg.pose_algorithm
        self.ring_policy = ring_policy  # None -> follows gesture_cfg.ring_policy
        self.tracking_mode = tracking_mode  # None -> follows gesture_cfg.tracking_mode

        self.state: SwipeState = SwipeState.IDLE
        self.last_rejection_reason: str = ""
        self.trigger_count: int = 0

        # Active round tracking
        self._action_seq: int = 0
        self._round_track_id: int = 0
        self._round_handedness: str = ""
        self._last_valid_palm_center: np.ndarray | None = None
        self._last_point_p: np.ndarray | None = None
        self._last_valid_ts_ms: int = 0
        self._fixed_l: float = 0.0

        # Multi-anchor observation telemetry (never vetoes)
        self._mcp0: np.ndarray | None = None
        self._wrist0: np.ndarray | None = None
        self._last_mcp: np.ndarray | None = None
        self._last_wrist: np.ndarray | None = None
        self._frame_height: int = 480
        self._anomaly_frames_frozen: int = 0

        # Hysteresis latch (strictly cleared on cancel / swap / timeout / trigger / reset)
        self._pose_latched: bool = False

        # Input Buffer (last pre_buffer_ms valid same-hand points, never crosses barriers)
        self._prepare_start_ms: int = 0
        self._right_frames = 0
        self._input_buffer: deque[_PreSample] = deque()

        # Ready / Tracking variables
        self._ready_start_ms: int = 0
        self._motion_start_ms: int = 0
        self._p0: np.ndarray | None = None
        self._dy_px: float = 0.0
        self._max_dy_seen: float = 0.0
        self._max_abs_dx_seen: float = 0.0
        self._trajectory: deque[tuple[float, float]] = deque(maxlen=60)

        # Brief loss freeze & READY coyote grace
        self._loss_start_ms: int | None = None
        self._ready_pose_break_ms: int | None = None

        # Cooldown & release gating
        self._cooldown_until_ms: int = 0
        self._release_start_ms: int | None = None

    @property
    def active_algorithm(self) -> str:
        return (self.algorithm or self.gesture_cfg.pose_algorithm).strip().lower()

    @property
    def active_ring_policy(self) -> str:
        return (self.ring_policy or self.gesture_cfg.ring_policy).strip().lower()

    @property
    def active_tracking_mode(self) -> str:
        return (self.tracking_mode or self.gesture_cfg.tracking_mode).strip().lower()

    @property
    def pose_latched(self) -> bool:
        return self._pose_latched

    def _clear_round(self) -> None:
        self._input_buffer.clear()
        self._trajectory.clear()
        self._p0 = None
        self._mcp0 = None
        self._wrist0 = None
        self._last_point_p = None
        self._last_mcp = None
        self._last_wrist = None
        self._last_valid_ts_ms = 0
        self._fixed_l = 0.0
        self._dy_px = 0.0
        self._max_dy_seen = 0.0
        self._max_abs_dx_seen = 0.0
        self._loss_start_ms = None
        self._ready_pose_break_ms = None
        self._pose_latched = False
        self._anomaly_frames_frozen = 0

    def _build_telemetry(self, *, near_edge_clip: bool = False) -> MotionTelemetry:
        l_ref = self._fixed_l if self._fixed_l > 1e-6 else 0.0
        dy_tip = self._dy_px
        dy_mcp = (
            float(self._last_mcp[1] - self._mcp0[1])
            if (self._mcp0 is not None and self._last_mcp is not None)
            else 0.0
        )
        dy_wrist = (
            float(self._last_wrist[1] - self._wrist0[1])
            if (self._wrist0 is not None and self._last_wrist is not None)
            else 0.0
        )
        start_margin = (
            max(0.0, float(self._frame_height) - float(self._p0[1]))
            if self._p0 is not None
            else 0.0
        )
        last_margin = (
            max(0.0, float(self._frame_height) - float(self._last_point_p[1]))
            if self._last_point_p is not None
            else 0.0
        )
        return MotionTelemetry(
            dy_tip_px=dy_tip,
            dy_tip_ratio=(dy_tip / l_ref) if l_ref > 0 else 0.0,
            dy_mcp_px=dy_mcp,
            dy_mcp_ratio=(dy_mcp / l_ref) if l_ref > 0 else 0.0,
            dy_wrist_px=dy_wrist,
            dy_wrist_ratio=(dy_wrist / l_ref) if l_ref > 0 else 0.0,
            tip_vs_mcp_dy_px=(dy_tip - dy_mcp),
            start_bottom_margin_px=start_margin,
            last_bottom_margin_px=last_margin,
            near_edge_clip=near_edge_clip,
            anomaly_frames_frozen=self._anomaly_frames_frozen,
        )

    def _append_input_buffer(self, now: int, metrics: PoseMetrics) -> None:
        self._input_buffer.append(
            _PreSample(
                timestamp_ms=now,
                point_p=metrics.point_p.copy(),
                point_mcp=metrics.point_mcp.copy(),
                point_wrist=metrics.point_wrist.copy(),
                palm_center=metrics.palm_center.copy(),
                scale_px=metrics.palm_scale_px,
            )
        )
        cutoff = now - self.sm_cfg.pre_buffer_ms
        while len(self._input_buffer) > 1 and self._input_buffer[0].timestamp_ms < cutoff:
            self._input_buffer.popleft()

    def _enter_wait_release(
        self,
        now_ms: int,
        reason: str = "",
        *,
        with_cooldown: bool = False,
        already_released_since_ms: int | None = None,
    ) -> None:
        if reason:
            self.last_rejection_reason = reason
        self._clear_round()
        self.state = SwipeState.WAIT_RELEASE
        if with_cooldown:
            self._cooldown_until_ms = max(self._cooldown_until_ms, now_ms + self.sm_cfg.cooldown_ms)
        self._release_start_ms = already_released_since_ms

    def reset_and_wait_release(self, reason: str = "", now_ms: int = 0) -> None:
        """Phase 2 protection: clear trajectory, buffer & hysteresis latch; wait for release."""
        self._enter_wait_release(
            now_ms=now_ms,
            reason=reason,
            with_cooldown=False,
            already_released_since_ms=None,
        )

    def _next_action_id(self) -> str:
        self._action_seq += 1
        return f"mc-{self._action_seq:05d}-{uuid.uuid4().hex[:6]}"

    def _is_same_hand_on_recovery(
        self,
        obs: FrameObservation,
        metrics: PoseMetrics,
    ) -> bool:
        if obs.hand_swapped or obs.identity_uncertain:
            return False
        if self._round_track_id and obs.track_id and obs.track_id != self._round_track_id:
            return False
        if self._round_handedness and obs.handedness and obs.handedness != self._round_handedness:
            return False
        if self._last_valid_palm_center is not None:
            ref_l = max(self._fixed_l, metrics.palm_scale_px, 30.0)
            jump = float(np.linalg.norm(metrics.palm_center - self._last_valid_palm_center))
            if jump > self.same_hand_max_jump_scale * ref_l:
                return False
        return True

    def _make_result(
        self,
        metrics: PoseMetrics | None,
        *,
        trigger: TriggerEvent | None = None,
        display_state: SwipeState | None = None,
        telemetry: MotionTelemetry | None = None,
    ) -> StepResult:
        dy_ratio = (self._dy_px / self._fixed_l) if self._fixed_l > 1e-6 else 0.0
        lat_ratio = (self._max_abs_dx_seen / self._dy_px) if self._dy_px > 1e-6 else 0.0
        return StepResult(
            state=display_state or self.state,
            metrics=metrics,
            trigger=trigger,
            fixed_scale_l=self._fixed_l,
            dy_px=self._dy_px,
            dy_ratio=dy_ratio,
            max_abs_dx_px=self._max_abs_dx_seen,
            lateral_ratio=lat_ratio,
            p0=None if self._p0 is None else self._p0.copy(),
            trajectory=list(self._trajectory),
            last_rejection_reason=self.last_rejection_reason,
            frozen=self._loss_start_ms is not None,
            hysteresis_latched=self._pose_latched,
            input_buffer_len=len(self._input_buffer),
            telemetry=telemetry if telemetry is not None else self._build_telemetry(),
        )

    def step(self, obs: FrameObservation, *, require_right_open: bool = False) -> StepResult:
        now = obs.timestamp_ms
        if obs.frame_height > 0:
            self._frame_height = obs.frame_height
        in_tracking = self.state == SwipeState.TRACKING
        metrics: PoseMetrics | None = None

        if obs.landmarks_px is not None:
            metrics = self.pose_evaluator(
                obs.landmarks_px,
                self.gesture_cfg,
                world_landmarks=obs.world_landmarks,
                algorithm=self.active_algorithm,
                ring_policy=self.active_ring_policy,
                tracking_mode=self.active_tracking_mode,
                pose_latched=self._pose_latched,
                in_tracking=in_tracking,
                fixed_scale_l=self._fixed_l,
            )

        # Only gate two-finger menu opening. Keep tracking and release unchanged.
        if self.state == SwipeState.IDLE:
            self._right_frames = 0
        if self.state in (SwipeState.IDLE, SwipeState.PREPARING) and require_right_open:
            if (metrics is not None and metrics.pose_valid and obs.handedness == "Right"
                    and obs.handedness_score >= .80 and not obs.hand_swapped and not obs.identity_uncertain):
                if not self._right_frames:
                    self._input_buffer.clear()
                self._right_frames += 1
            else:
                self._right_frames = 0
                self._input_buffer.clear()

        # ---- State: WAIT_RELEASE ----
        if self.state == SwipeState.WAIT_RELEASE:
            self._pose_latched = False
            self._input_buffer.clear()
            released_now = (
                obs.landmarks_px is None
                or obs.identity_uncertain
                or metrics is None
                or not metrics.pose_valid
            )
            if released_now:
                if self._release_start_ms is None:
                    self._release_start_ms = now
                release_elapsed = now - self._release_start_ms
                if now >= self._cooldown_until_ms and release_elapsed >= self.sm_cfg.release_stable_ms:
                    self.state = SwipeState.IDLE
                    self._release_start_ms = None
                    self._cooldown_until_ms = 0
            else:
                # User is still holding the two-finger pose; reset continuous release timer
                self._release_start_ms = None
            return self._make_result(metrics)

        # ---- Handle missing hand / identity uncertainty in active states ----
        if obs.landmarks_px is None or obs.identity_uncertain or metrics is None:
            if self.state == SwipeState.IDLE:
                self._pose_latched = False
                self._input_buffer.clear()
                if obs.identity_uncertain and obs.tracker_note:
                    self.last_rejection_reason = obs.tracker_note
                return self._make_result(metrics)

            # Identity uncertain is an immediate cancel (no stitching, clears buffer & latch)
            if obs.identity_uncertain:
                self._enter_wait_release(
                    now,
                    obs.tracker_note or "手部身份不确定",
                    with_cooldown=False,
                    already_released_since_ms=now,
                )
                return self._make_result(metrics)

            # Brief loss freeze <= brief_loss_freeze_ms
            if self._loss_start_ms is None:
                self._loss_start_ms = now
            if (now - self._loss_start_ms) <= self.sm_cfg.brief_loss_freeze_ms:
                return self._make_result(metrics)

            # Exceeded freeze window -> cancel without stitching (capture near-edge clip telemetry first!)
            loss_since = self._loss_start_ms
            edge_thresh = max(35.0, 0.35 * self._fixed_l) if self._fixed_l > 0 else 35.0
            last_margin = (
                max(0.0, float(self._frame_height) - float(self._last_point_p[1]))
                if self._last_point_p is not None
                else 999.0
            )
            near_clip = self.state == SwipeState.TRACKING and last_margin < edge_thresh
            telem_snap = self._build_telemetry(near_edge_clip=near_clip)
            reason = "目标丢失超时（疑触底边截断）" if near_clip else "目标丢失超时"
            if self.state == SwipeState.PREPARING:
                self.last_rejection_reason = reason
                self._clear_round()
                self.state = SwipeState.IDLE
            else:
                self._enter_wait_release(
                    now,
                    reason,
                    with_cooldown=False,
                    already_released_since_ms=loss_since,
                )
            return self._make_result(metrics, telemetry=telem_snap)

        # Hand is present in this frame!
        # In free_exit TRACKING mode, check distortion BEFORE updating _last_valid_palm_center
        # so an anomalous frame freezes instead of immediately killing the round.
        if (
            self.state == SwipeState.TRACKING
            and self.active_tracking_mode == "free_exit"
            and metrics.distortion_detected
        ):
            self._anomaly_frames_frozen += 1
            if self._loss_start_ms is None:
                self._loss_start_ms = now
            if (now - self._loss_start_ms) <= self.sm_cfg.brief_loss_freeze_ms:
                return self._make_result(metrics)
            telem_snap = self._build_telemetry()
            self._enter_wait_release(now, "关键点连续异常超时", with_cooldown=False)
            return self._make_result(metrics, telemetry=telem_snap)

        # Check recovery / same-hand continuity if in PREPARING, READY, or TRACKING
        if self.state in (SwipeState.PREPARING, SwipeState.READY, SwipeState.TRACKING):
            hard_swap = (
                obs.hand_swapped
                or obs.identity_uncertain
                or bool(self._round_track_id and obs.track_id and obs.track_id != self._round_track_id)
                or bool(self._round_handedness and obs.handedness and obs.handedness != self._round_handedness)
            )
            if hard_swap:
                telem_snap = self._build_telemetry()
                self._enter_wait_release(now, "检测到换手或大幅跳变", with_cooldown=False)
                return self._make_result(metrics, telemetry=telem_snap)

            if not self._is_same_hand_on_recovery(obs, metrics):
                # In free_exit TRACKING with identical track_id/handedness, treat a 1-frame palm
                # jump as an anomalous observation (freeze <= 120ms) instead of immediate cancel.
                if self.state == SwipeState.TRACKING and self.active_tracking_mode == "free_exit":
                    self._anomaly_frames_frozen += 1
                    if self._loss_start_ms is None:
                        self._loss_start_ms = now
                    if (now - self._loss_start_ms) <= self.sm_cfg.brief_loss_freeze_ms:
                        return self._make_result(metrics)
                    telem_snap = self._build_telemetry()
                    self._enter_wait_release(now, "关键点连续跳变超时", with_cooldown=False)
                    return self._make_result(metrics, telemetry=telem_snap)
                telem_snap = self._build_telemetry()
                self._enter_wait_release(now, "检测到换手或大幅跳变", with_cooldown=False)
                return self._make_result(metrics, telemetry=telem_snap)
            # Recovered same hand cleanly
            self._loss_start_ms = None
            self._last_valid_palm_center = metrics.palm_center.copy()

        # ---- State: IDLE ----
        if self.state == SwipeState.IDLE:
            if not metrics.pose_valid:
                self._pose_latched = False
                self._input_buffer.clear()
                if metrics.rejection_reason:
                    self.last_rejection_reason = metrics.rejection_reason
                return self._make_result(metrics)

            # Strict entry passed -> engage Hysteresis latch and start PREPARING + Input Buffer
            self.state = SwipeState.PREPARING
            self._pose_latched = True
            self._prepare_start_ms = now
            self._round_track_id = obs.track_id
            self._round_handedness = obs.handedness
            self._last_valid_palm_center = metrics.palm_center.copy()
            self._last_point_p = metrics.point_p.copy()
            self._last_mcp = metrics.point_mcp.copy()
            self._last_wrist = metrics.point_wrist.copy()
            self._last_valid_ts_ms = now
            self._input_buffer.clear()
            self._append_input_buffer(now, metrics)
            self._trajectory.clear()
            self._trajectory.append((float(metrics.point_p[0]), float(metrics.point_p[1])))
            return self._make_result(metrics)

        # ---- Pose broken during PREPARING / READY / TRACKING ----
        if not metrics.pose_valid:
            # In free_exit READY mode, a natural downward flick often bends/pitches fingers forward
            # on the very first frame before or as dy crosses ready_start_move_ratio.
            # Check downward onset first, and allow a brief Coyote grace (ready_pose_grace_ms)
            # so downward intent seamlessly transitions into TRACKING instead of aborting.
            if (
                self.state == SwipeState.READY
                and self.active_tracking_mode == "free_exit"
                and self._p0 is not None
                and not metrics.distortion_detected
                and metrics.palm_scale_px <= self.gesture_cfg.max_palm_scale_px
            ):
                dy_ready = float(metrics.point_p[1] - self._p0[1])
                if dy_ready > self.sm_cfg.ready_start_move_ratio * self._fixed_l:
                    self._ready_pose_break_ms = None
                    anchor = (
                        min(self._input_buffer, key=lambda s: float(s.point_p[1]))
                        if self._input_buffer
                        else None
                    )
                    if anchor is not None and anchor.point_p[1] <= self._p0[1]:
                        self._p0 = anchor.point_p.copy()
                        self._mcp0 = anchor.point_mcp.copy()
                        self._wrist0 = anchor.point_wrist.copy()
                        self._motion_start_ms = anchor.timestamp_ms
                    else:
                        self._motion_start_ms = now
                    self.state = SwipeState.TRACKING
                    self._last_point_p = metrics.point_p.copy()
                    self._last_mcp = metrics.point_mcp.copy()
                    self._last_wrist = metrics.point_wrist.copy()
                    self._last_valid_ts_ms = now
                    self._trajectory.append((float(metrics.point_p[0]), float(metrics.point_p[1])))
                    self._dy_px = float(metrics.point_p[1] - self._p0[1])
                    self._max_dy_seen = self._dy_px
                    self._max_abs_dx_seen = max(
                        abs(float(metrics.point_p[0] - self._p0[0])),
                        max(
                            (
                                abs(float(s.point_p[0] - self._p0[0]))
                                for s in self._input_buffer
                                if anchor is None or s.timestamp_ms >= anchor.timestamp_ms
                            ),
                            default=0.0,
                        ),
                    )
                    return self._evaluate_tracking_progress(now, obs, metrics)

                if self.sm_cfg.ready_pose_grace_ms > 0 and dy_ready > 0.0:
                    if self._ready_pose_break_ms is None:
                        self._ready_pose_break_ms = now
                    if (now - self._ready_pose_break_ms) <= self.sm_cfg.ready_pose_grace_ms:
                        self._dy_px = dy_ready
                        self._last_point_p = metrics.point_p.copy()
                        self._last_mcp = metrics.point_mcp.copy()
                        self._last_wrist = metrics.point_wrist.copy()
                        self._last_valid_ts_ms = now
                        return self._make_result(metrics)

            reason = metrics.rejection_reason or "手型中断"
            if self.state == SwipeState.PREPARING:
                self.last_rejection_reason = reason
                self._clear_round()
                self.state = SwipeState.IDLE
            else:
                self._enter_wait_release(
                    now,
                    reason,
                    with_cooldown=False,
                    already_released_since_ms=now,
                )
            return self._make_result(metrics)
        else:
            self._ready_pose_break_ms = None

        # ---- State: PREPARING ----
        if self.state == SwipeState.PREPARING:
            self._append_input_buffer(now, metrics)
            self._last_point_p = metrics.point_p.copy()
            self._last_mcp = metrics.point_mcp.copy()
            self._last_wrist = metrics.point_wrist.copy()
            self._last_valid_ts_ms = now
            self._trajectory.append((float(metrics.point_p[0]), float(metrics.point_p[1])))

            if require_right_open and self._right_frames < 3:
                return self._make_result(metrics)
            if (now - self._prepare_start_ms) >= self.sm_cfg.prepare_stable_ms:
                scales = [s.scale_px for s in self._input_buffer]
                self._fixed_l = float(np.median(scales))
                if self._fixed_l < self.gesture_cfg.min_palm_scale_px:
                    self.last_rejection_reason = "手掌过小（请调整机位）"
                    self._clear_round()
                    self.state = SwipeState.IDLE
                    return self._make_result(metrics)

                # Input Buffer backtrack: pick highest valid point (min y) in the same-hand
                # valid-pose buffer so fast natural downward swipes keep their full initial stroke.
                anchor = min(self._input_buffer, key=lambda s: float(s.point_p[1]))
                self._p0 = anchor.point_p.copy()
                self._mcp0 = anchor.point_mcp.copy()
                self._wrist0 = anchor.point_wrist.copy()
                self._ready_start_ms = now
                self.state = SwipeState.READY

                # Reconstruct trajectory from anchor onward
                self._trajectory.clear()
                for s in self._input_buffer:
                    if s.timestamp_ms >= anchor.timestamp_ms:
                        self._trajectory.append((float(s.point_p[0]), float(s.point_p[1])))

                # If fast start already moved > 0.12 L downward during PREPARING, enter TRACKING now
                dy_now = float(metrics.point_p[1] - self._p0[1])
                if dy_now > self.sm_cfg.ready_start_move_ratio * self._fixed_l:
                    self.state = SwipeState.TRACKING
                    self._motion_start_ms = anchor.timestamp_ms
                    self._dy_px = dy_now
                    self._max_dy_seen = dy_now
                    self._max_abs_dx_seen = max(
                        abs(float(s.point_p[0] - self._p0[0]))
                        for s in self._input_buffer
                        if s.timestamp_ms >= anchor.timestamp_ms
                    )
                    return self._evaluate_tracking_progress(now, obs, metrics)

            return self._make_result(metrics)

        # ---- State: READY ----
        if self.state == SwipeState.READY:
            assert self._p0 is not None
            self._append_input_buffer(now, metrics)
            self._last_point_p = metrics.point_p.copy()
            self._last_mcp = metrics.point_mcp.copy()
            self._last_wrist = metrics.point_wrist.copy()
            self._last_valid_ts_ms = now

            # Keep updating anchor upward if hand gently lifts before starting downward swipe
            if metrics.point_p[1] < self._p0[1]:
                self._p0 = metrics.point_p.copy()
                self._mcp0 = metrics.point_mcp.copy()
                self._wrist0 = metrics.point_wrist.copy()
                self._trajectory.clear()
                self._trajectory.append((float(self._p0[0]), float(self._p0[1])))

            dy = float(metrics.point_p[1] - self._p0[1])
            dx = float(metrics.point_p[0] - self._p0[0])
            self._dy_px = dy
            self._max_abs_dx_seen = abs(dx)
            self._trajectory.append((float(metrics.point_p[0]), float(metrics.point_p[1])))

            if dy > self.sm_cfg.ready_start_move_ratio * self._fixed_l:
                # Backtrack onset within recent 150ms Input Buffer for accurate motion start
                anchor = min(self._input_buffer, key=lambda s: float(s.point_p[1]))
                if anchor.point_p[1] <= self._p0[1]:
                    self._p0 = anchor.point_p.copy()
                    self._mcp0 = anchor.point_mcp.copy()
                    self._wrist0 = anchor.point_wrist.copy()
                self._motion_start_ms = anchor.timestamp_ms
                self.state = SwipeState.TRACKING
                self._dy_px = float(metrics.point_p[1] - self._p0[1])
                self._max_dy_seen = self._dy_px
                self._max_abs_dx_seen = max(
                    abs(float(s.point_p[0] - self._p0[0]))
                    for s in self._input_buffer
                    if s.timestamp_ms >= anchor.timestamp_ms
                )
                return self._evaluate_tracking_progress(now, obs, metrics)

            if self.sm_cfg.ready_timeout_ms > 0 and (now - self._ready_start_ms) > self.sm_cfg.ready_timeout_ms:
                telem_snap = self._build_telemetry()
                self._enter_wait_release(now, "就绪超时（静止过久）", with_cooldown=False)
                return self._make_result(metrics, telemetry=telem_snap)
            return self._make_result(metrics)

        # ---- State: TRACKING ----
        if self.state == SwipeState.TRACKING:
            assert self._p0 is not None
            # Single-frame landmark jump guard (time-aware in free_exit mode: freeze first!)
            if self._last_point_p is not None and self._fixed_l > 1e-6:
                step_jump = float(np.linalg.norm(metrics.point_p - self._last_point_p))
                if self.active_tracking_mode == "free_exit":
                    dt_sec = max(0.015, (now - self._last_valid_ts_ms) / 1000.0) if self._last_valid_ts_ms > 0 else 0.042
                    max_allowed_jump = max(
                        self.gesture_cfg.tracking_max_single_frame_jump_ratio,
                        self.gesture_cfg.tracking_anomaly_max_speed_l_per_sec * dt_sec,
                    ) * self._fixed_l
                    if step_jump > max_allowed_jump:
                        self._anomaly_frames_frozen += 1
                        if self._loss_start_ms is None:
                            self._loss_start_ms = now
                        if (now - self._loss_start_ms) <= self.sm_cfg.brief_loss_freeze_ms:
                            return self._make_result(metrics)
                        telem_snap = self._build_telemetry()
                        self._enter_wait_release(now, "关键点连续跳变超时", with_cooldown=False)
                        return self._make_result(metrics, telemetry=telem_snap)
                else:
                    if step_jump > self.gesture_cfg.tracking_max_single_frame_jump_ratio * self._fixed_l:
                        telem_snap = self._build_telemetry()
                        self._enter_wait_release(now, "关键点严重失真（单帧跳变）", with_cooldown=False)
                        return self._make_result(metrics, telemetry=telem_snap)

            self._loss_start_ms = None
            self._last_point_p = metrics.point_p.copy()
            self._last_mcp = metrics.point_mcp.copy()
            self._last_wrist = metrics.point_wrist.copy()
            self._last_valid_ts_ms = now
            self._trajectory.append((float(metrics.point_p[0]), float(metrics.point_p[1])))
            return self._evaluate_tracking_progress(now, obs, metrics)

        return self._make_result(metrics)

    def _evaluate_tracking_progress(
        self,
        now: int,
        obs: FrameObservation,
        metrics: PoseMetrics,
    ) -> StepResult:
        assert self._p0 is not None
        dy = float(metrics.point_p[1] - self._p0[1])
        abs_dx = abs(float(metrics.point_p[0] - self._p0[0]))
        self._dy_px = dy
        self._max_abs_dx_seen = max(self._max_abs_dx_seen, abs_dx)
        elapsed = now - self._motion_start_ms

        # 1. Reversal check (clearly moving upward)
        if dy < -0.15 * self._fixed_l or (self._max_dy_seen - dy) > (
            self.sm_cfg.track_max_upward_reversal_ratio * self._fixed_l
        ):
            self._enter_wait_release(now, "方向不符（明显反向）", with_cooldown=False)
            return self._make_result(metrics)

        self._max_dy_seen = max(self._max_dy_seen, dy)

        # 2. Early rejection for large horizontal-only swipe
        if self._max_abs_dx_seen > 0.85 * self._fixed_l and dy < 0.5 * self._fixed_l:
            self._enter_wait_release(now, "方向不符（横向偏移过大）", with_cooldown=False)
            return self._make_result(metrics)

        # 3. Timeout check (> track_max_ms, disabled when track_max_ms <= 0)
        if self.sm_cfg.track_max_ms > 0 and elapsed > self.sm_cfg.track_max_ms:
            self._enter_wait_release(now, "下划超时（速度过慢）", with_cooldown=False)
            return self._make_result(metrics)

        # 4. Trigger criteria check
        if elapsed >= self.sm_cfg.track_min_ms and dy >= self.sm_cfg.track_min_down_ratio * self._fixed_l:
            lateral_ratio = self._max_abs_dx_seen / max(dy, 1e-6)
            if lateral_ratio > self.sm_cfg.track_max_lateral_to_down_ratio:
                self._enter_wait_release(now, "方向不符（横向偏移过大）", with_cooldown=False)
                return self._make_result(metrics)

            # TRIGGER! Lock state & clear latch/buffer BEFORE returning TriggerEvent (Phase 2 rule)
            action_id = self._next_action_id()
            self.trigger_count += 1
            fixed_l = self._fixed_l
            max_dx = self._max_abs_dx_seen
            traj_snapshot = list(self._trajectory)
            p0_snapshot = self._p0.copy()
            telem_snapshot = self._build_telemetry()

            event = TriggerEvent(
                action_id=action_id,
                timestamp_ms=now,
                capture_ns=obs.capture_ns,
                duration_ms=elapsed,
                net_dy_px=dy,
                net_dy_ratio=dy / fixed_l,
                max_abs_dx_px=max_dx,
                lateral_ratio=lateral_ratio,
                fixed_scale_l=fixed_l,
                algorithm=self.active_algorithm,
                tracking_mode=self.active_tracking_mode,
                telemetry=telem_snapshot,
            )

            # Immediately lock into WAIT_RELEASE with cooldown (clears latch & buffer)
            self._enter_wait_release(now, reason="", with_cooldown=True)
            self.last_rejection_reason = ""

            return StepResult(
                state=SwipeState.TRIGGERED,
                metrics=metrics,
                trigger=event,
                fixed_scale_l=fixed_l,
                dy_px=dy,
                dy_ratio=dy / fixed_l,
                max_abs_dx_px=max_dx,
                lateral_ratio=lateral_ratio,
                p0=p0_snapshot,
                trajectory=traj_snapshot,
                last_rejection_reason="",
                frozen=False,
                hysteresis_latched=False,
                input_buffer_len=0,
                telemetry=telem_snapshot,
            )

        return self._make_result(metrics)
