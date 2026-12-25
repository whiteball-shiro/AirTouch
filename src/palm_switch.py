"""PalmSwitch — Menu-Gated Horizontal Palm-Wave / Wrist-Flip Control Switch (Stage 1 Shadow Mode).

Completely decoupled from AirTouch Phase 2 double-click logic and MenuCall SwipeStateMachine:
- Active ONLY when SAO Utils 2 Launcher window (`Qt5QWindowOwnDCIcon`, `SAO Utils - Launcher`)
  is actually visible and non-iconic (never inferred from Alt+S counts).
- Explicit directional assignment (never Toggle):
    * User's real RIGHT  -> PalmSwitchEvent.ENABLE_CONTROL
    * User's real LEFT   -> PalmSwitchEvent.DISABLE_CONTROL
- Dual candidate paths validated on real 4.47s gesture demo video:
    * Path A: Whole-palm horizontal translation (`palm4` delta_x / L_fixed) with vertical guard.
    * Path B: Wrist-relative palm swing (`mcp_ang`, `tip_ang`, `tip_dx / L_fixed`) — primary
      high-SNR signal for natural horizontal-to-vertical wrist flip / palm wave.
    * Feature C: 3D palm normal (`nx, ny, nz`) recorded in Shadow Mode as auxiliary diagnostic
      (never sole trigger due to edge-on normal sign flips).
- Anti-return-swipe lock (`FIRED -> WAIT_RELEASE -> IDLE`): requires BOTH cooldown expiry AND
  explicit gesture termination (hand settled stationary or pose relaxed) so natural hand return
  never reverse-triggers.
"""

from __future__ import annotations

import ctypes
from collections import deque
from ctypes import wintypes
from dataclasses import dataclass
from enum import Enum
import math
import sys
import time
from typing import Callable

import numpy as np

from src.gesture import joint_angle_deg


class PalmSwitchEvent(str, Enum):
    NONE = "NONE"
    ENABLE_CONTROL = "ENABLE_CONTROL"
    DISABLE_CONTROL = "DISABLE_CONTROL"


class PalmSwitchState(str, Enum):
    DISABLED = "禁用(菜单未显示)"
    IDLE = "待机"
    ARMED = "起手就绪"
    TRACKING = "横拨跟踪中"
    FIRED = "已触发"
    WAIT_RELEASE = "等待复位释放"


@dataclass
class PalmSwitchConfig:
    enabled: bool = True
    shadow_only: bool = True  # Stage 1 default: compute & log Shadow events, emit event=NONE
    mirror_x: bool = True     # True for user-facing webcam (raw -X == user's real right)
    invert_direction: bool = False  # User-facing direction inversion switch

    # Window visibility gate (SAO Utils 2 Launcher)
    sao_window_class: str = "Qt5QWindowOwnDCIcon"
    sao_window_title: str = "SAO Utils - Launcher"
    window_poll_interval_ms: int = 60

    # Loose open-palm entry stance (strict entry vs fist/2-finger/pinch/pointing, allows natural relaxed curve!)
    min_palm_scale_px: float = 35.0
    max_palm_scale_px: float = 480.0
    entry_finger_min_angle_deg: float = 105.0
    entry_finger_min_tip_ratio: float = 0.68
    entry_min_extended_fingers: int = 3  # Allows slight side occlusion on 1 finger while rejecting 1-finger point & 2-finger MenuCall
    entry_min_d48_ratio: float = 0.36    # Rejects active pinch at start
    entry_stable_ms: int = 65
    entry_min_frames: int = 2
    armed_pose_grace_ms: int = 120       # Coyote grace in ARMED so 1-2f mid-flip finger dip never wipes anchor!
    pre_buffer_ms: int = 160

    # Action completion window
    action_min_ms: int = 80
    action_max_ms: int = 600
    max_frame_gap_ms: int = 180
    brief_loss_freeze_ms: int = 120

    # Tracking start thresholds (distinguish intentional horizontal sweep from stationary open palm)
    track_start_palm_dx_l: float = 0.16
    track_start_mcp_ang_deg: float = 10.0
    track_start_tip_dx_l: float = 0.30

    # Path A: Whole-palm horizontal translation
    path_a_min_dx_l: float = 0.50
    path_a_max_vert_to_horiz_ratio: float = 0.70

    # Path B: Wrist-relative palm swing / flip (calibrated to real side-mounted webcam + POV video)
    path_b_min_mcp_ang_deg: float = 22.0
    path_b_min_tip_dx_l: float = 0.62
    path_b_min_tip_ang_deg: float = 24.0
    path_b_max_vert_to_horiz_ratio: float = 0.85  # Rejects vertical palm scroll / nod

    # Path AB synergy: natural tilted-palm half-translate + half-wrist-flip
    path_ab_min_dx_l: float = 0.30
    path_ab_min_mcp_ang_deg: float = 18.0

    # Feature C (3D normal rotation) — observed in Shadow Mode (auxiliary diagnostic)
    path_c_obs_min_rot_deg: float = 30.0

    # Anti-return-swipe lock (cooldown + explicit release/settle over window, immune to 30fps jitter)
    cooldown_ms: int = 650
    release_stable_ms: int = 180
    settle_window_max_mcp_ang_deg: float = 12.0
    settle_window_max_palm_disp_l: float = 0.22
    track_stall_reset_ms: int = 260

    # Anomaly protection (generous enough for foreshortened tilted palm flipping to flat vertical!)
    min_scale_ratio: float = 0.30
    max_scale_ratio: float = 3.30


@dataclass(slots=True)
class PalmSwitchObservation:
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
    menu_visible: bool = False


@dataclass(slots=True)
class PalmSwitchFeatures:
    valid: bool = False
    scale_l: float = 0.0
    # User-space coordinates (+X == user's physical RIGHT)
    palm_x_u: float = 0.0
    palm_y_u: float = 0.0
    wrist_x_u: float = 0.0
    wrist_y_u: float = 0.0
    # Feature B (wrist-relative in user space)
    mcp_dx_l: float = 0.0
    mcp_dy_l: float = 0.0
    mcp_ang_deg: float = 0.0  # 0=up, +right, -left in user space
    tip_dx_l: float = 0.0
    tip_dy_l: float = 0.0
    tip_ang_deg: float = 0.0
    # Feature C (3D palm normal & transverse axis)
    has_3d: bool = False
    nx: float = 0.0
    ny: float = 0.0
    nz: float = 0.0
    # Open-palm pose diagnostics
    extended_fingers: int = 0
    idx_ang: float = 0.0
    mid_ang: float = 0.0
    ring_ang: float = 0.0
    pinky_ang: float = 0.0
    d48_l: float = 0.0
    is_open_palm: bool = False
    is_two_finger_menucall: bool = False
    is_fist: bool = False
    is_pinch: bool = False
    pose_reject_reason: str = ""


@dataclass(slots=True)
class PalmSwitchStepResult:
    state: PalmSwitchState
    event: PalmSwitchEvent
    shadow_event: PalmSwitchEvent
    candidate_direction: int  # +1=right(ENABLE), -1=left(DISABLE), 0=none
    matched_path: str         # "", "A_translate", "B_wrist_swing", "AB_both"
    is_claiming_control: bool  # True during active TRACKING so AirTouch freezes cursor & suppresses clicks
    # Deltas from locked start anchor
    delta_palm_dx_l: float = 0.0
    delta_palm_dy_l: float = 0.0
    delta_mcp_ang_deg: float = 0.0
    delta_tip_dx_l: float = 0.0
    delta_tip_ang_deg: float = 0.0
    delta_3d_rot_deg: float = 0.0
    delta_3d_nx: float = 0.0
    duration_ms: int = 0
    reject_reason: str = ""
    features: PalmSwitchFeatures | None = None


class SAOMenuVisibilityMonitor:
    """Polls actual Win32 visibility of `SAO Utils - Launcher` (`Qt5QWindowOwnDCIcon`).

    Handles minimize, hide, process exit, and window recreate cleanly by re-querying
    FindWindowW rather than caching a stale HWND.
    """

    def __init__(
        self,
        window_class: str = "Qt5QWindowOwnDCIcon",
        window_title: str = "SAO Utils - Launcher",
        poll_interval_ms: int = 60,
        custom_checker: Callable[[], bool] | None = None,
    ) -> None:
        self.window_class = window_class
        self.window_title = window_title
        self.poll_interval_sec = max(0.01, poll_interval_ms / 1000.0)
        self._custom_checker = custom_checker
        self._next_poll_mono: float = 0.0
        self._cached_visible: bool = False
        self._last_hwnd: int = 0

        self._user32 = None
        if sys.platform == "win32" and custom_checker is None:
            u = ctypes.WinDLL("user32", use_last_error=True)
            u.FindWindowW.restype = wintypes.HWND
            u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
            u.IsWindow.restype = wintypes.BOOL
            u.IsWindow.argtypes = [wintypes.HWND]
            u.IsWindowVisible.restype = wintypes.BOOL
            u.IsWindowVisible.argtypes = [wintypes.HWND]
            u.IsIconic.restype = wintypes.BOOL
            u.IsIconic.argtypes = [wintypes.HWND]
            u.GetWindowRect.restype = wintypes.BOOL
            u.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
            self._user32 = u

    @property
    def last_hwnd(self) -> int:
        return self._last_hwnd

    def is_visible(self, *, force_refresh: bool = False) -> bool:
        if self._custom_checker is not None:
            self._cached_visible = bool(self._custom_checker())
            return self._cached_visible
        now = time.monotonic()
        if not force_refresh and now < self._next_poll_mono:
            return self._cached_visible
        self._next_poll_mono = now + self.poll_interval_sec
        if self._user32 is None:
            self._cached_visible = False
            self._last_hwnd = 0
            return False
        hwnd = int(self._user32.FindWindowW(self.window_class, self.window_title) or 0)
        self._last_hwnd = hwnd
        if not hwnd or not self._user32.IsWindow(hwnd):
            self._cached_visible = False
            return False
        if not self._user32.IsWindowVisible(hwnd) or self._user32.IsIconic(hwnd):
            self._cached_visible = False
            return False
        rect = wintypes.RECT()
        if not self._user32.GetWindowRect(hwnd, ctypes.byref(rect)):
            self._cached_visible = False
            return False
        self._cached_visible = (rect.right - rect.left) > 8 and (rect.bottom - rect.top) > 8
        return self._cached_visible


def _angle_diff_deg(cur_deg: float, ref_deg: float) -> float:
    """Signed shortest angular difference (cur - ref) wrapped into [-180, 180]."""
    d = (cur_deg - ref_deg + 180.0) % 360.0 - 180.0
    return d


def extract_palm_switch_features(
    landmarks_px: np.ndarray,
    frame_width: int,
    cfg: PalmSwitchConfig,
    world_landmarks: np.ndarray | None = None,
) -> PalmSwitchFeatures:
    """Extract user-space Feature A (palm), Feature B (wrist swing), Feature C (3D normal), & pose."""
    pts = np.asarray(landmarks_px, dtype=np.float64)
    scale_l = float(np.linalg.norm(pts[9] - pts[0]))
    if scale_l < 1e-6:
        return PalmSwitchFeatures(valid=False, pose_reject_reason="掌尺无效")

    # Convert X into user's physical left->right axis (+X == user's real right)
    w = float(max(1, frame_width))
    pts_u = pts.copy()
    if cfg.mirror_x and frame_width > 0:
        pts_u[:, 0] = (w - 1.0) - pts_u[:, 0]
    if cfg.invert_direction:
        pts_u[:, 0] = (w - 1.0) - pts_u[:, 0]

    palm4_u = 0.25 * (pts_u[0] + pts_u[5] + pts_u[9] + pts_u[13])
    wrist_u = pts_u[0]
    mcp_c_u = 0.25 * (pts_u[5] + pts_u[9] + pts_u[13] + pts_u[17])
    tip_c_u = 0.25 * (pts_u[8] + pts_u[12] + pts_u[16] + pts_u[20])

    v_mcp = mcp_c_u - wrist_u
    v_tip = tip_c_u - wrist_u
    mcp_dx_l = float(v_mcp[0]) / scale_l
    mcp_dy_l = float(v_mcp[1]) / scale_l
    tip_dx_l = float(v_tip[0]) / scale_l
    tip_dy_l = float(v_tip[1]) / scale_l
    # Angle where 0 deg = straight UP, +90 deg = pointing RIGHT, -90 deg = pointing LEFT
    mcp_ang = math.degrees(math.atan2(float(v_mcp[0]), -float(v_mcp[1])))
    tip_ang = math.degrees(math.atan2(float(v_tip[0]), -float(v_tip[1])))

    # Finger extension & mutual-exclusion pose checks:
    # Prefer 3D metric world_landmarks whenever available so tilted/oblique palms (斜掌) facing
    # the side-mounted webcam NEVER suffer 2D foreshortening false rejections or false fist_cancel!
    pose_pts = pts
    pose_scale = scale_l
    if world_landmarks is not None:
        wl_chk = np.asarray(world_landmarks, dtype=np.float64)
        if wl_chk.shape == (21, 3):
            wl_l = float(np.linalg.norm(wl_chk[9] - wl_chk[0]))
            if wl_l > 1e-6:
                pose_pts = wl_chk
                pose_scale = wl_l

    palm_c = 0.5 * (pose_pts[0] + pose_pts[9])
    idx_a = joint_angle_deg(pose_pts[5], pose_pts[6], pose_pts[7])
    mid_a = joint_angle_deg(pose_pts[9], pose_pts[10], pose_pts[11])
    ring_a = joint_angle_deg(pose_pts[13], pose_pts[14], pose_pts[15])
    pinky_a = joint_angle_deg(pose_pts[17], pose_pts[18], pose_pts[19])
    idx_r = float(np.linalg.norm(pose_pts[8] - palm_c)) / pose_scale
    mid_r = float(np.linalg.norm(pose_pts[12] - palm_c)) / pose_scale
    ring_r = float(np.linalg.norm(pose_pts[16] - palm_c)) / pose_scale
    pinky_r = float(np.linalg.norm(pose_pts[20] - palm_c)) / pose_scale
    d48_l = float(np.linalg.norm(pose_pts[8] - pose_pts[4])) / pose_scale

    ext_flags = [
        idx_a >= cfg.entry_finger_min_angle_deg and idx_r >= cfg.entry_finger_min_tip_ratio,
        mid_a >= cfg.entry_finger_min_angle_deg and mid_r >= cfg.entry_finger_min_tip_ratio,
        ring_a >= cfg.entry_finger_min_angle_deg and ring_r >= cfg.entry_finger_min_tip_ratio,
        pinky_a >= cfg.entry_finger_min_angle_deg and pinky_r >= cfg.entry_finger_min_tip_ratio,
    ]
    extended_fingers = sum(1 for ok in ext_flags if ok)

    # Require BOTH deeply curled joint angles AND folded tips near palm for is_fist
    # (prevents tilted open palms from ever triggering false fist_cancel!)
    is_fist = (
        idx_a < 95.0
        and mid_a < 95.0
        and ring_a < 105.0
        and idx_r < 0.72
        and mid_r < 0.72
    )
    is_two_finger = ext_flags[0] and ext_flags[1] and (not ext_flags[2]) and (not ext_flags[3])
    # A flat vertical karate-chop palm (3-4 straight fingers) naturally has thumb tucked beside index
    # (d48 ~ 0.20..0.35), which is NOT an AirTouch pinch! Only treat as pinch when <= 2 fingers extended.
    is_pinch = (d48_l < cfg.entry_min_d48_ratio) and (extended_fingers <= 2)

    # Feature C: 3D palm normal from world_landmarks (auxiliary diagnostic)
    has_3d = False
    nx = ny = nz = 0.0
    if world_landmarks is not None:
        wl = np.asarray(world_landmarks, dtype=np.float64)
        if wl.shape == (21, 3):
            vx = wl[5] - wl[17]
            vx_n = float(np.linalg.norm(vx))
            vu = wl[9] - wl[0]
            if vx_n > 1e-6:
                vz = np.cross(vx / vx_n, vu)
                vz_n = float(np.linalg.norm(vz))
                if vz_n > 1e-6:
                    vz = vz / vz_n
                    nx, ny, nz = float(vz[0]), float(vz[1]), float(vz[2])
                    if cfg.mirror_x != cfg.invert_direction:
                        nx = -nx
                    has_3d = True

    reject = ""
    if not (cfg.min_palm_scale_px <= scale_l <= cfg.max_palm_scale_px):
        reject = "手掌尺度越界"
    elif is_fist:
        reject = "握拳排除"
    elif is_two_finger:
        reject = "双指架势(MenuCall)排除"
    elif is_pinch:
        reject = "捏合手型排除"
    elif extended_fingers < cfg.entry_min_extended_fingers:
        reject = f"伸展手指数不足({extended_fingers}/{cfg.entry_min_extended_fingers})"

    return PalmSwitchFeatures(
        valid=True,
        scale_l=scale_l,
        palm_x_u=float(palm4_u[0]),
        palm_y_u=float(palm4_u[1]),
        wrist_x_u=float(wrist_u[0]),
        wrist_y_u=float(wrist_u[1]),
        mcp_dx_l=mcp_dx_l,
        mcp_dy_l=mcp_dy_l,
        mcp_ang_deg=mcp_ang,
        tip_dx_l=tip_dx_l,
        tip_dy_l=tip_dy_l,
        tip_ang_deg=tip_ang,
        has_3d=has_3d,
        nx=nx,
        ny=ny,
        nz=nz,
        extended_fingers=extended_fingers,
        idx_ang=idx_a,
        mid_ang=mid_a,
        ring_ang=ring_a,
        pinky_ang=pinky_a,
        d48_l=d48_l,
        is_open_palm=(reject == ""),
        is_two_finger_menucall=is_two_finger,
        is_fist=is_fist,
        is_pinch=is_pinch,
        pose_reject_reason=reject,
    )


@dataclass(slots=True)
class _BufSample:
    ts_ms: int
    track_id: int
    feat: PalmSwitchFeatures


class PalmSwitchStateMachine:
    """State machine: DISABLED -> IDLE -> ARMED -> TRACKING -> FIRED -> WAIT_RELEASE."""

    def __init__(self, cfg: PalmSwitchConfig | None = None) -> None:
        self.cfg = cfg or PalmSwitchConfig()
        self.state: PalmSwitchState = PalmSwitchState.DISABLED
        self._pre_buffer: deque[_BufSample] = deque()

        # Entry confirmation
        self._arm_cand_start_ms: int | None = None
        self._arm_cand_frames: int = 0
        self._last_frame_ms: int | None = None
        self._active_track_id: int = 0

        # Locked anchor for ARMED / TRACKING
        self._anchor_ts_ms: int = 0
        self._anchor_scale_l: float = 0.0
        self._anchor_feat: PalmSwitchFeatures | None = None
        self._armed_grace_start_ms: int | None = None
        self._track_start_ts_ms: int = 0
        self._track_dir: int = 0  # +1 right, -1 left
        self._track_peak_progress: float = 0.0
        self._track_last_progress_ts_ms: int = 0
        self._track_extremum_ts_ms: int = 0
        self._track_extremum_feat: PalmSwitchFeatures | None = None
        self._track_fist_streak: int = 0
        self._loss_start_ms: int | None = None

        # Post-fire cooldown & release/settle lock (anti-return-swipe!)
        self._fired_ts_ms: int = 0
        self._last_fired_dir: int = 0
        self._release_ok_start_ms: int | None = None
        self._wait_window: deque[tuple[int, PalmSwitchFeatures]] = deque()

        # Session telemetry
        self.enable_count: int = 0
        self.disable_count: int = 0
        self.shadow_enable_count: int = 0
        self.shadow_disable_count: int = 0
        self.reject_counts: dict[str, int] = {}

    def _record_reject(self, reason: str) -> None:
        if reason:
            self.reject_counts[reason] = self.reject_counts.get(reason, 0) + 1

    def reset(self, *, disabled: bool = False) -> None:
        """Clear all trajectory, pre-buffer, and candidate state (e.g. menu hidden)."""
        self.state = PalmSwitchState.DISABLED if disabled else PalmSwitchState.IDLE
        self._pre_buffer.clear()
        self._arm_cand_start_ms = None
        self._arm_cand_frames = 0
        self._active_track_id = 0
        self._anchor_ts_ms = 0
        self._anchor_scale_l = 0.0
        self._anchor_feat = None
        self._armed_grace_start_ms = None
        self._track_start_ts_ms = 0
        self._track_dir = 0
        self._track_peak_progress = 0.0
        self._track_last_progress_ts_ms = 0
        self._track_extremum_ts_ms = 0
        self._track_extremum_feat = None
        self._track_fist_streak = 0
        self._loss_start_ms = None
        self._release_ok_start_ms = None
        self._wait_window.clear()

    def _compute_deltas(self, feat: PalmSwitchFeatures) -> tuple[float, float, float, float, float, float, float]:
        assert self._anchor_feat is not None
        ref = self._anchor_feat
        safe_l = max(self._anchor_scale_l, 30.0)
        dx_l = (feat.palm_x_u - ref.palm_x_u) / safe_l
        dy_l = (feat.palm_y_u - ref.palm_y_u) / safe_l
        d_mcp_ang = _angle_diff_deg(feat.mcp_ang_deg, ref.mcp_ang_deg)
        d_tip_dx = feat.tip_dx_l - ref.tip_dx_l
        d_tip_ang = _angle_diff_deg(feat.tip_ang_deg, ref.tip_ang_deg)
        d_3d_rot = 0.0
        d_3d_nx = 0.0
        if feat.has_3d and ref.has_3d:
            dot = min(max(feat.nx * ref.nx + feat.ny * ref.ny + feat.nz * ref.nz, -1.0), 1.0)
            d_3d_rot = math.degrees(math.acos(dot))
            d_3d_nx = feat.nx - ref.nx
        return dx_l, dy_l, d_mcp_ang, d_tip_dx, d_tip_ang, d_3d_rot, d_3d_nx

    def _prune_pre_buffer(self, now_ms: int) -> None:
        cutoff = now_ms - max(0, int(self.cfg.pre_buffer_ms))
        while self._pre_buffer and self._pre_buffer[0].ts_ms < cutoff:
            self._pre_buffer.popleft()

    def _earliest_buffer_anchor(self, track_id: int) -> _BufSample | None:
        for s in self._pre_buffer:
            if s.track_id == track_id and s.feat.is_open_palm:
                return s
        return None

    def _make_res(
        self,
        *,
        event: PalmSwitchEvent = PalmSwitchEvent.NONE,
        shadow_event: PalmSwitchEvent = PalmSwitchEvent.NONE,
        cand_dir: int = 0,
        matched_path: str = "",
        deltas: tuple[float, float, float, float, float, float, float] = (0.0,) * 7,
        dur_ms: int = 0,
        reject_reason: str = "",
        feat: PalmSwitchFeatures | None = None,
    ) -> PalmSwitchStepResult:
        return PalmSwitchStepResult(
            state=self.state,
            event=event,
            shadow_event=shadow_event,
            candidate_direction=cand_dir,
            matched_path=matched_path,
            is_claiming_control=(self.state == PalmSwitchState.TRACKING),
            delta_palm_dx_l=deltas[0],
            delta_palm_dy_l=deltas[1],
            delta_mcp_ang_deg=deltas[2],
            delta_tip_dx_l=deltas[3],
            delta_tip_ang_deg=deltas[4],
            delta_3d_rot_deg=deltas[5],
            delta_3d_nx=deltas[6],
            duration_ms=dur_ms,
            reject_reason=reject_reason,
            features=feat,
        )

    def step(self, obs: PalmSwitchObservation) -> PalmSwitchStepResult:
        now = int(obs.timestamp_ms)
        previous, self._last_frame_ms = self._last_frame_ms, now

        # Hard gate #1: disabled or SAO menu not visible -> clear everything immediately!
        if not self.cfg.enabled or not obs.menu_visible:
            if self.state != PalmSwitchState.DISABLED:
                self.reset(disabled=True)
            return self._make_res(reject_reason="menu_hidden")

        # Missing camera packets bypass the ordinary per-frame hand-loss logic.
        # Break unfinished strokes, but never bypass an existing return-stroke lock.
        if previous is not None and not 0 < now-previous <= self.cfg.max_frame_gap_ms:
            if self.state in (PalmSwitchState.FIRED, PalmSwitchState.WAIT_RELEASE):
                self._wait_window.clear()
                self._release_ok_start_ms = None
            else:
                self.reset(disabled=False)
                return self._make_res(reject_reason="frame_gap")

        # Menu just appeared -> transition cleanly from DISABLED to IDLE (no inherited history!)
        if self.state == PalmSwitchState.DISABLED:
            self.reset(disabled=False)

        # Transition transient FIRED state into WAIT_RELEASE on next tick
        if self.state == PalmSwitchState.FIRED:
            self.state = PalmSwitchState.WAIT_RELEASE

        # Extract features when landmarks present
        feat: PalmSwitchFeatures | None = None
        if obs.landmarks_px is not None:
            feat = extract_palm_switch_features(
                obs.landmarks_px,
                obs.frame_width,
                self.cfg,
                obs.world_landmarks,
            )

        # ---- State: WAIT_RELEASE (anti-return-swipe lock: cooldown AND explicit settle/release) ----
        if self.state == PalmSwitchState.WAIT_RELEASE:
            elapsed_cd = now - self._fired_ts_ms
            if obs.landmarks_px is None or feat is None or not feat.valid:
                # Hand left camera -> counts toward release!
                if self._release_ok_start_ms is None:
                    self._release_ok_start_ms = now
                self._wait_window.clear()
            elif not feat.is_open_palm:
                # User relaxed hand / folded fingers / switched pose -> explicit end of gesture!
                if self._release_ok_start_ms is None:
                    self._release_ok_start_ms = now
                self._wait_window.clear()
            else:
                # Sliding window net-displacement settle check (immune to 30fps single-frame jitter!)
                self._wait_window.append((now, feat))
                win_cutoff = now - max(60, int(self.cfg.release_stable_ms))
                while len(self._wait_window) > 2 and self._wait_window[0][0] < win_cutoff:
                    self._wait_window.popleft()
                span_ms = now - self._wait_window[0][0]
                if span_ms >= int(self.cfg.release_stable_ms * 0.75):
                    ref_f = self._wait_window[0][1]
                    safe_l = max(ref_f.scale_l, 30.0)
                    max_ang = max(
                        abs(_angle_diff_deg(f.mcp_ang_deg, ref_f.mcp_ang_deg))
                        for _, f in self._wait_window
                    )
                    max_disp = max(
                        math.hypot(f.palm_x_u - ref_f.palm_x_u, f.palm_y_u - ref_f.palm_y_u) / safe_l
                        for _, f in self._wait_window
                    )
                    if (
                        max_ang <= self.cfg.settle_window_max_mcp_ang_deg
                        and max_disp <= self.cfg.settle_window_max_palm_disp_l
                    ):
                        if self._release_ok_start_ms is None:
                            self._release_ok_start_ms = self._wait_window[0][0]
                    else:
                        # Still swinging (e.g. return swipe!) -> keep release locked!
                        self._release_ok_start_ms = None
                else:
                    self._release_ok_start_ms = None

            release_held_ms = (now - self._release_ok_start_ms) if self._release_ok_start_ms is not None else 0
            if elapsed_cd >= self.cfg.cooldown_ms and release_held_ms >= self.cfg.release_stable_ms:
                self.reset(disabled=False)
                return self._make_res(feat=feat)
            return self._make_res(reject_reason="wait_release_lock", feat=feat)

        # ---- Check hand loss / identity safety ----
        hard_lost = (
            obs.landmarks_px is None
            or feat is None
            or not feat.valid
            or obs.identity_uncertain
            or obs.hand_swapped
            or (
                self._active_track_id != 0
                and obs.track_id != 0
                and obs.track_id != self._active_track_id
            )
        )
        if hard_lost:
            if self.state == PalmSwitchState.TRACKING:
                # Brief blur-drop freeze (e.g. 1-frame f=112 blur in real demo video!)
                if obs.identity_uncertain or obs.hand_swapped:
                    self._record_reject("identity_or_swap")
                    self.reset(disabled=False)
                    return self._make_res(reject_reason="identity_or_swap", feat=feat)
                if self._loss_start_ms is None:
                    self._loss_start_ms = now
                if (now - self._loss_start_ms) <= self.cfg.brief_loss_freeze_ms:
                    return self._make_res(
                        cand_dir=self._track_dir,
                        dur_ms=now - self._track_start_ts_ms,
                        reject_reason="brief_loss_freeze",
                        feat=feat,
                    )
                self._record_reject("hand_loss_timeout")
                self.reset(disabled=False)
                return self._make_res(reject_reason="hand_loss_timeout", feat=feat)
            self.reset(disabled=False)
            return self._make_res(reject_reason="no_valid_hand", feat=feat)

        assert feat is not None
        self._loss_start_ms = None

        # ---- State: IDLE (wait for clean open-palm entry stance, maintain short pre-buffer) ----
        if self.state == PalmSwitchState.IDLE:
            if obs.handedness_debouncing or not feat.is_open_palm:
                self._arm_cand_start_ms = None
                self._arm_cand_frames = 0
                self._pre_buffer.clear()
                return self._make_res(
                    reject_reason="handedness_debouncing" if obs.handedness_debouncing else feat.pose_reject_reason,
                    feat=feat,
                )

            self._prune_pre_buffer(now)
            self._pre_buffer.append(_BufSample(now, obs.track_id, feat))
            if self._arm_cand_start_ms is None:
                self._arm_cand_start_ms = now
                self._arm_cand_frames = 1
                self._active_track_id = obs.track_id
            else:
                self._arm_cand_frames += 1

            elapsed_arm = now - self._arm_cand_start_ms
            if elapsed_arm >= self.cfg.entry_stable_ms and self._arm_cand_frames >= self.cfg.entry_min_frames:
                self.state = PalmSwitchState.ARMED
                # Anchor at earliest valid sample in short pre-buffer so fast starts aren't clipped
                earliest = self._earliest_buffer_anchor(obs.track_id)
                ref_sample = earliest if earliest is not None else _BufSample(now, obs.track_id, feat)
                self._anchor_ts_ms = ref_sample.ts_ms
                self._anchor_scale_l = ref_sample.feat.scale_l
                self._anchor_feat = ref_sample.feat
                self._track_dir = 0
            return self._make_res(feat=feat)

        # ---- State: ARMED (open palm confirmed; watch for clear horizontal motion onset) ----
        if self.state == PalmSwitchState.ARMED:
            assert self._anchor_feat is not None
            # Scale distortion guard
            scale_r = feat.scale_l / max(self._anchor_scale_l, 1e-6)
            if not (self.cfg.min_scale_ratio <= scale_r <= self.cfg.max_scale_ratio):
                self._record_reject("scale_distortion")
                self.reset(disabled=False)
                return self._make_res(reject_reason="scale_distortion", feat=feat)

            deltas = self._compute_deltas(feat)
            dx_l, dy_l, d_mcp_ang, d_tip_dx, d_tip_ang, _, _ = deltas

            # Check if horizontal onset started (allow permissive pose during onset!)
            dir_a = 1 if dx_l >= self.cfg.track_start_palm_dx_l else (-1 if dx_l <= -self.cfg.track_start_palm_dx_l else 0)
            dir_b = 0
            if d_mcp_ang >= self.cfg.track_start_mcp_ang_deg or d_tip_dx >= self.cfg.track_start_tip_dx_l:
                dir_b = 1
            elif d_mcp_ang <= -self.cfg.track_start_mcp_ang_deg or d_tip_dx <= -self.cfg.track_start_tip_dx_l:
                dir_b = -1

            onset_dir = dir_b if dir_b != 0 else dir_a
            if onset_dir != 0:
                # Reject obvious vertical-only movement (future Phase 3 palm scroll!)
                if abs(dy_l) > max(abs(dx_l), abs(d_tip_dx) * 0.5) * 1.15 and abs(d_mcp_ang) < 15.0:
                    self._record_reject("vertical_dominant")
                    self.reset(disabled=False)
                    return self._make_res(deltas=deltas, reject_reason="vertical_dominant", feat=feat)
                self.state = PalmSwitchState.TRACKING
                self._track_start_ts_ms = self._anchor_ts_ms
                self._track_dir = onset_dir
                self._track_peak_progress = max(abs(dx_l), abs(d_mcp_ang) / 45.0, abs(d_tip_dx) * 0.5)
                self._track_last_progress_ts_ms = now
                self._track_extremum_ts_ms = now
                self._track_extremum_feat = feat
                return self._make_res(
                    cand_dir=onset_dir,
                    deltas=deltas,
                    dur_ms=max(0, now - self._track_start_ts_ms),
                    feat=feat,
                )

            # Still stationary -> use ARMED Coyote grace so a 1-2 frame relaxed finger dip at the start
            # of a right/left flip NEVER wipes the anchor! Immediately cancel only on explicit fist/2-finger/pinch.
            if not feat.is_open_palm:
                hard_other_pose = feat.is_fist or feat.is_two_finger_menucall or feat.is_pinch
                if hard_other_pose:
                    self.reset(disabled=False)
                    return self._make_res(reject_reason=feat.pose_reject_reason, feat=feat)
                if self._armed_grace_start_ms is None:
                    self._armed_grace_start_ms = now
                if (now - self._armed_grace_start_ms) > self.cfg.armed_pose_grace_ms:
                    self.reset(disabled=False)
                    return self._make_res(reject_reason=feat.pose_reject_reason, feat=feat)
                # Keep original anchor intact during brief grace window!
                return self._make_res(deltas=deltas, reject_reason="armed_grace", feat=feat)
            self._armed_grace_start_ms = None

            # Refresh anchor gently while stationary so long hover doesn't accumulate stale drift
            self._prune_pre_buffer(now)
            self._pre_buffer.append(_BufSample(now, obs.track_id, feat))
            earliest = self._earliest_buffer_anchor(obs.track_id)
            if earliest is not None:
                self._anchor_ts_ms = earliest.ts_ms
                self._anchor_scale_l = earliest.feat.scale_l
                self._anchor_feat = earliest.feat
            return self._make_res(deltas=deltas, feat=feat)

        # ---- State: TRACKING (permissive mid-swing pose; evaluate Path A & Path B completion) ----
        assert self.state == PalmSwitchState.TRACKING and self._anchor_feat is not None
        dur_ms = max(0, now - self._track_start_ts_ms)
        deltas = self._compute_deltas(feat)
        dx_l, dy_l, d_mcp_ang, d_tip_dx, d_tip_ang, d_3d_rot, d_3d_nx = deltas

        # Anticipation / wind-up reversal pivot:
        # Humans naturally pull their hand slightly in the opposite direction before whipping!
        # Require coherent opposite-direction motion (avoiding single-frame opposite dx/mcp noise self-zeroing).
        opp_sign = -float(self._track_dir)
        opp_dx = dx_l * opp_sign
        opp_mcp = d_mcp_ang * opp_sign
        opp_tip = d_tip_dx * opp_sign
        coherent_reverse = (
            (opp_mcp >= 12.0 and opp_tip >= 0.30)
            or (opp_dx >= 0.25 and opp_mcp >= -5.0)
        )
        if coherent_reverse:
            pivot_ref = self._track_extremum_feat if self._track_extremum_feat is not None else self._anchor_feat
            pivot_ts = self._track_extremum_ts_ms if self._track_extremum_feat is not None else self._anchor_ts_ms
            self._track_dir = -self._track_dir
            self._anchor_feat = pivot_ref
            self._anchor_scale_l = max(pivot_ref.scale_l, 30.0)
            self._anchor_ts_ms = pivot_ts
            self._track_start_ts_ms = pivot_ts
            self._track_peak_progress = 0.0
            self._track_last_progress_ts_ms = now
            self._track_extremum_feat = pivot_ref
            self._track_extremum_ts_ms = pivot_ts
            dur_ms = max(0, now - self._track_start_ts_ms)
            deltas = self._compute_deltas(feat)
            dx_l, dy_l, d_mcp_ang, d_tip_dx, d_tip_ang, d_3d_rot, d_3d_nx = deltas

        # Timeout guard
        if dur_ms > self.cfg.action_max_ms:
            self._record_reject("action_timeout")
            self.reset(disabled=False)
            return self._make_res(deltas=deltas, dur_ms=dur_ms, reject_reason="action_timeout", feat=feat)

        # Stall guard: if hand settled stationary mid-tracking (e.g. entering frame then pausing),
        # smoothly re-anchor back to ARMED instead of burning out the 600ms action window!
        cur_progress = max(
            dx_l * float(self._track_dir),
            (d_mcp_ang * float(self._track_dir)) / 45.0,
            (d_tip_dx * float(self._track_dir)) * 0.5,
        )
        if cur_progress > self._track_peak_progress + 0.06:
            self._track_peak_progress = cur_progress
            self._track_last_progress_ts_ms = now
            self._track_extremum_feat = feat
            self._track_extremum_ts_ms = now
        elif (now - self._track_last_progress_ts_ms) >= self.cfg.track_stall_reset_ms:
            if feat.is_open_palm:
                self.state = PalmSwitchState.ARMED
                self._anchor_ts_ms = now
                self._anchor_scale_l = feat.scale_l
                self._anchor_feat = feat
                self._track_dir = 0
                self._pre_buffer.clear()
                self._pre_buffer.append(_BufSample(now, obs.track_id, feat))
                return self._make_res(reject_reason="stall_reanchor", feat=feat)
            self._record_reject("track_stalled")
            self.reset(disabled=False)
            return self._make_res(deltas=deltas, dur_ms=dur_ms, reject_reason="track_stalled", feat=feat)

        # Severe scale distortion guard (keep TRACKING permissive on finger curl per "严进宽出";
        # fist is strictly rejected at IDLE/ARMED entry so a fist can never start a swipe!)
        scale_r = feat.scale_l / max(self._anchor_scale_l, 1e-6)
        if not (self.cfg.min_scale_ratio <= scale_r <= self.cfg.max_scale_ratio):
            self._record_reject("scale_distortion")
            self.reset(disabled=False)
            return self._make_res(deltas=deltas, dur_ms=dur_ms, reject_reason="scale_distortion", feat=feat)

        # Never fire an event on an uncertain handedness-debouncing frame (wait for clean frame!)
        if obs.handedness_debouncing:
            return self._make_res(
                cand_dir=self._track_dir,
                deltas=deltas,
                dur_ms=dur_ms,
                reject_reason="debounce_hold",
                feat=feat,
            )

        if dur_ms < self.cfg.action_min_ms:
            return self._make_res(cand_dir=self._track_dir, deltas=deltas, dur_ms=dur_ms, feat=feat)

        d_sign = float(self._track_dir)
        # Path A: Whole-palm horizontal translation + vertical ratio cap
        a_horiz = dx_l * d_sign
        a_ok = (
            a_horiz >= self.cfg.path_a_min_dx_l
            and abs(dy_l) <= abs(dx_l) * self.cfg.path_a_max_vert_to_horiz_ratio
        )

        # Path B: Wrist-relative palm swing (handles flat flip, vertical chop, AND tilted palm!)
        b_mcp = d_mcp_ang * d_sign
        b_tip_dx = d_tip_dx * d_sign
        b_tip_ang = d_tip_ang * d_sign
        b_vert_ok = abs(dy_l) <= max(abs(dx_l), abs(d_tip_dx) * 0.65) * self.cfg.path_b_max_vert_to_horiz_ratio + 0.25
        b_ok = b_vert_ok and (
            (b_mcp >= self.cfg.path_b_min_mcp_ang_deg and (b_tip_dx >= 0.42 or b_tip_ang >= self.cfg.path_b_min_tip_ang_deg))
            or (b_tip_dx >= self.cfg.path_b_min_tip_dx_l and b_tip_ang >= self.cfg.path_b_min_tip_ang_deg)
        )
        # Path AB synergy: natural tilted-palm combining moderate translation + moderate wrist swing
        ab_synergy_ok = (
            a_horiz >= self.cfg.path_ab_min_dx_l
            and b_mcp >= self.cfg.path_ab_min_mcp_ang_deg
            and abs(dy_l) <= abs(dx_l) * 0.90 + 0.15
        )

        if a_ok or b_ok or ab_synergy_ok:
            if a_ok and b_ok:
                matched = "AB_both"
            elif a_ok:
                matched = "A_translate"
            elif b_ok:
                matched = "B_wrist_swing"
            else:
                matched = "AB_synergy"
            fired_evt = (
                PalmSwitchEvent.ENABLE_CONTROL
                if self._track_dir > 0
                else PalmSwitchEvent.DISABLE_CONTROL
            )
            self.state = PalmSwitchState.FIRED
            self._fired_ts_ms = now
            self._last_fired_dir = self._track_dir
            self._release_ok_start_ms = None
            self._wait_window.clear()
            self._wait_window.append((now, feat))
            self._pre_buffer.clear()

            if self.cfg.shadow_only:
                if fired_evt == PalmSwitchEvent.ENABLE_CONTROL:
                    self.shadow_enable_count += 1
                else:
                    self.shadow_disable_count += 1
                return self._make_res(
                    event=PalmSwitchEvent.NONE,
                    shadow_event=fired_evt,
                    cand_dir=self._track_dir,
                    matched_path=matched,
                    deltas=deltas,
                    dur_ms=dur_ms,
                    feat=feat,
                )

            if fired_evt == PalmSwitchEvent.ENABLE_CONTROL:
                self.enable_count += 1
            else:
                self.disable_count += 1
            return self._make_res(
                event=fired_evt,
                shadow_event=fired_evt,
                cand_dir=self._track_dir,
                matched_path=matched,
                deltas=deltas,
                dur_ms=dur_ms,
                feat=feat,
            )

        return self._make_res(cand_dir=self._track_dir, deltas=deltas, dur_ms=dur_ms, feat=feat)
