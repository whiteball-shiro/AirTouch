"""Discrete upright-palm scrolling. No OS side effects. Positive ticks = wheel up."""
from dataclasses import dataclass
from math import hypot
from src.palm_switch import PalmSwitchConfig, extract_palm_switch_features


@dataclass(frozen=True)
class ScrollConfig:
    arm_ms: int = 85
    stroke_min_ms: int = 60
    stroke_max_ms: int = 480
    cooldown_ms: int = 650
    max_gap_ms: int = 135
    min_scale: float = 28.0
    travel: float = .68
    horizontal_ratio: float = .55
    ticks: int = 3
    invert: bool = False


class PalmScroll:
    def __init__(self, cfg=ScrollConfig()):
        self.cfg = cfg
        self.pose = PalmSwitchConfig(min_palm_scale_px=cfg.min_scale)
        self.until = -1
        self.last = None
        self.reset()

    def reset(self):
        # Never erase the return-stroke lock on hand loss or mode changes.
        self.state = "IDLE"
        self.track = None
        self.prev = None
        self.dy = self.max_dx = self.peak = 0.
        self.reason = ""

    def cancel(self, reason):
        self.reset()
        self.reason = reason
        return 0

    def anchor(self, now, x, y, scale):
        self.x, self.y, self.scale, self.since = x, y, scale, now
        self.max_dx = self.peak = self.dy = 0.

    @property
    def claiming(self):
        return self.state in ("STROKE", "COOLDOWN")

    def step(self, obs, *, blocked=False):
        now, cfg = obs.timestamp_ms, self.cfg
        old, self.last = self.last, now
        if blocked:
            return self.cancel("other control")
        if old is not None and not 0 < now-old <= cfg.max_gap_ms:
            self.cancel("frame gap")
        if now < self.until:
            self.state = "COOLDOWN"
            return 0
        if self.state == "COOLDOWN":
            self.reset()
        if (obs.landmarks_px is None or obs.hand_swapped or obs.identity_uncertain
                or obs.handedness_debouncing or obs.handedness != "Right"):
            return self.cancel("hand unavailable")
        if self.track is not None and self.track != obs.track_id:
            return self.cancel("new hand")
        f = extract_palm_switch_features(obs.landmarks_px, obs.frame_width,
                                         self.pose, obs.world_landmarks)
        if not f.is_open_palm or f.extended_fingers < 4:
            return self.cancel("open four fingers")
        if abs(f.mcp_ang_deg) > 40 or not f.has_3d or abs(f.nz) < .43:
            return self.cancel("upright palm or back")
        x, y, scale = f.palm_x_u, f.palm_y_u, f.scale_l
        if self.prev is not None:
            if not .65 <= scale/self.scale <= 1.55 or hypot(x-self.prev[0], y-self.prev[1]) > .85*self.scale:
                return self.cancel("jump")
        self.prev = x, y
        if self.state == "IDLE":
            self.track = obs.track_id
            self.state = "ARMING"
            self.reason = ""
            self.anchor(now,x,y,scale)
            return 0
        dx, dy = (x-self.x)/self.scale, (y-self.y)/self.scale
        elapsed = now-self.since
        if self.state == "ARMING":
            if hypot(dx,dy) > .20:
                self.anchor(now,x,y,scale)
            elif elapsed >= cfg.arm_ms:
                self.state = "READY"
                self.anchor(now,x,y,scale)
            return 0
        if self.state == "READY":
            if abs(dx) > .23 and abs(dx) >= abs(dy):
                return self.cancel("horizontal")
            if abs(dy) < .15:
                self.since = now
                return 0
            self.state = "STROKE"
            self.direction = 1 if dy > 0 else -1
        self.dy = dy
        self.max_dx = max(self.max_dx,abs(dx))
        progress = self.direction*dy
        if elapsed > cfg.stroke_max_ms or self.peak-progress > .20:
            return self.cancel("timeout or reversal")
        self.peak = max(self.peak,progress)
        if self.max_dx > cfg.horizontal_ratio*max(.35,progress):
            return self.cancel("diagonal")
        if progress >= cfg.travel and elapsed >= cfg.stroke_min_ms:
            ticks = self.direction*cfg.ticks*(1 if cfg.invert else -1)
            self.reset()
            self.until = now+cfg.cooldown_ms
            self.state = "COOLDOWN"
            return ticks
        return 0


# ---- Phase 3.1 Full Upright-Palm Scroll Detector (Shadow Mode + A/B Recenter + Loose Tracking) ----

from collections import deque
from enum import Enum
import math

from src.palm_switch import PalmSwitchFeatures


class ScrollState(str, Enum):
    IDLE = "IDLE"
    PREPARING = "PREPARING"
    READY = "READY"
    TRACKING = "TRACKING"
    FIRED = "FIRED"
    COOLDOWN_RECENTER = "COOLDOWN_RECENTER"


@dataclass
class ScrollDetectorConfig:
    enabled: bool = True
    shadow_only: bool = True          # Phase 3.1 default: emit shadow_ticks only, wheel_ticks=0
    mirror_x: bool = True
    invert_direction: bool = False    # False = Huawei natural (hand UP -> browse DOWN -> wheel -ticks)

    # Per-context discrete wheel detents (Windows WHEEL_DELTA=120 per tick; never pre-multiply by SPI lines!)
    desktop_ticks: int = 3
    sao_menu_ticks: int = 1

    # Strict upright open-palm entry (palm OR back; side & front webcam compatible; no ring-finger strain)
    min_palm_scale_px: float = 28.0
    max_palm_scale_px: float = 480.0
    entry_finger_min_angle_deg: float = 105.0
    entry_finger_min_tip_ratio: float = 0.65
    entry_min_extended_fingers: int = 3  # Relaxed against side-view ring/pinky occlusion; rejects 1f/2f/fist/pinch
    entry_min_d48_ratio: float = 0.36
    max_upright_tilt_deg: float = 45.0   # Four-finger palm axis upright tolerance around 0 deg
    min_3d_normal_z: float = 0.35        # Sign-agnostic |nz| allows both palm & back, rejects knife-edge hand
    require_3d: bool = True

    # Entry confirmation + input buffer (avoids swallowing fast upward/downward starts)
    prepare_stable_ms: int = 90
    prepare_min_frames: int = 2
    pre_buffer_ms: int = 140
    ready_pose_grace_ms: int = 110       # Brief pose grace in READY for 1-2f blur

    # Loose tracking ("严进宽出") thresholds normalized by L_fixed
    start_deadzone_l: float = 0.15       # 0.12-0.18 L
    trigger_travel_l: float = 0.68       # 0.60-0.80 L
    max_horiz_to_vert_ratio: float = 0.68  # 60%-75%
    stroke_min_ms: int = 60
    stroke_max_ms: int = 600
    max_reversal_l: float = 0.20
    max_frame_gap_ms: int = 150
    max_single_frame_jump_l: float = 0.90
    min_scale_ratio: float = 0.50
    max_scale_ratio: float = 2.00
    tracking_fist_cancel_frames: int = 2

    # Cooldown & recenter strategies: "A" (fixed CD + reanchor) vs "B" (CD + velocity/settle + reanchor)
    recenter_strategy: str = "B"         # "A" | "B"
    cooldown_ms: int = 420               # 350-500 ms
    settle_stable_ms: int = 100
    settle_max_disp_l: float = 0.15
    settle_max_speed_l_per_sec: float = 1.10
    settle_min_frames: int = 2


@dataclass(slots=True)
class ScrollStepResult:
    state: ScrollState
    wheel_ticks: int = 0          # Real dispatch ticks (0 in shadow_only); + = wheel UP, - = wheel DOWN
    shadow_ticks: int = 0         # Candidate ticks regardless of shadow_only
    direction: int = 0            # -1 = hand UP (browse DOWN), +1 = hand DOWN (browse UP), 0 = none
    freeze_cursor: bool = False   # True in READY/TRACKING/FIRED/COOLDOWN_RECENTER so cursor stays anchored
    photon_active: bool = False   # Show unified ⊙ when armed/scrolling
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    l_fixed: float = 0.0
    dx_l: float = 0.0
    dy_l: float = 0.0
    speed_l_per_sec: float = 0.0
    duration_ms: int = 0
    cooldown_remaining_ms: int = 0
    rearm_reason: str = ""
    reject_reason: str = ""
    context_ticks: int = 3
    features: PalmSwitchFeatures | None = None


@dataclass(slots=True)
class _ScrollSample:
    ts_ms: int
    track_id: int
    x: float
    y: float
    scale_l: float
    upright_ok: bool


class ScrollDetector:
    """Phase 3.1 upright-palm discrete scroll detector with Shadow Mode & A/B recenter strategies."""

    def __init__(self, cfg: ScrollDetectorConfig | None = None) -> None:
        self.cfg = cfg if cfg is not None else ScrollDetectorConfig()
        self._pose_cfg = PalmSwitchConfig(
            mirror_x=self.cfg.mirror_x,
            min_palm_scale_px=self.cfg.min_palm_scale_px,
            max_palm_scale_px=self.cfg.max_palm_scale_px,
            entry_finger_min_angle_deg=self.cfg.entry_finger_min_angle_deg,
            entry_finger_min_tip_ratio=self.cfg.entry_finger_min_tip_ratio,
            entry_min_extended_fingers=self.cfg.entry_min_extended_fingers,
            entry_min_d48_ratio=self.cfg.entry_min_d48_ratio,
        )
        self.state: ScrollState = ScrollState.IDLE
        self._last_ts_ms: int | None = None
        self._track_id: int = 0
        self._prep_start_ms: int | None = None
        self._prep_frames: int = 0
        self._pre_buf: deque[_ScrollSample] = deque()

        # Anchors & tracking state
        self._anchor_x: float = 0.0
        self._anchor_y: float = 0.0
        self._l_fixed: float = 0.0
        self._track_start_ms: int = 0
        self._track_dir: int = 0  # -1 hand UP, +1 hand DOWN
        self._peak_progress: float = 0.0
        self._max_abs_dx: float = 0.0
        self._ready_grace_start_ms: int | None = None
        self._fist_streak: int = 0

        # Velocity & cooldown/recenter state
        self._prev_x: float | None = None
        self._prev_y: float | None = None
        self._prev_vel_ts_ms: int | None = None
        self._cooldown_until_ms: int = 0
        self._settle_window: deque[tuple[int, float, float, float]] = deque()
        self._settle_low_speed_frames: int = 0

        # Session telemetry
        self.fire_count: int = 0
        self.shadow_fire_count: int = 0
        self.reject_counts: dict[str, int] = {}

    def _rec_reject(self, reason: str) -> None:
        if reason:
            self.reject_counts[reason] = self.reject_counts.get(reason, 0) + 1

    def reset(self, *, keep_cooldown: bool = False) -> None:
        self.state = ScrollState.IDLE
        self._track_id = 0
        self._prep_start_ms = None
        self._prep_frames = 0
        self._pre_buf.clear()
        self._anchor_x = 0.0
        self._anchor_y = 0.0
        self._l_fixed = 0.0
        self._track_start_ms = 0
        self._track_dir = 0
        self._peak_progress = 0.0
        self._max_abs_dx = 0.0
        self._ready_grace_start_ms = None
        self._fist_streak = 0
        self._prev_x = None
        self._prev_y = None
        self._prev_vel_ts_ms = None
        self._settle_window.clear()
        self._settle_low_speed_frames = 0
        if not keep_cooldown:
            self._cooldown_until_ms = 0

    def enter_external_cooldown(self, now_ms: int, duration_ms: int) -> None:
        """Used by shared arbiter to impose post-fire recenter lock after PalmSwitch fires."""
        self.reset(keep_cooldown=False)
        self._cooldown_until_ms = max(self._cooldown_until_ms, int(now_ms) + max(0, int(duration_ms)))
        self.state = ScrollState.COOLDOWN_RECENTER

    def _is_upright_open_palm(self, f: PalmSwitchFeatures) -> tuple[bool, str]:
        if not f.valid:
            return False, f.pose_reject_reason or "invalid_landmarks"
        if not f.is_open_palm:
            return False, f.pose_reject_reason or "not_open_palm"
        if abs(f.mcp_ang_deg) > self.cfg.max_upright_tilt_deg:
            return False, "palm_not_upright"
        if self.cfg.require_3d:
            if not f.has_3d:
                return False, "missing_3d"
            if abs(f.nz) < self.cfg.min_3d_normal_z:
                return False, "edge_on_palm"
        return True, ""

    def _set_anchor(self, now_ms: int, x: float, y: float, scale_l: float) -> None:
        self._anchor_x = float(x)
        self._anchor_y = float(y)
        self._l_fixed = max(float(scale_l), 28.0)
        self._track_start_ms = int(now_ms)
        self._track_dir = 0
        self._peak_progress = 0.0
        self._max_abs_dx = 0.0
        self._fist_streak = 0

    def _compute_speed(self, now_ms: int, x: float, y: float, scale_l: float) -> float:
        if self._prev_x is None or self._prev_y is None or self._prev_vel_ts_ms is None:
            return 0.0
        dt_ms = now_ms - self._prev_vel_ts_ms
        if dt_ms <= 0:
            return 0.0
        dt_s = min(max(dt_ms / 1000.0, 1e-3), 0.25)
        ref_l = max(self._l_fixed if self._l_fixed > 1e-6 else scale_l, 28.0)
        return (math.hypot(x - self._prev_x, y - self._prev_y) / ref_l) / dt_s

    def _make_res(
        self,
        *,
        wheel_ticks: int = 0,
        shadow_ticks: int = 0,
        direction: int = 0,
        dx_l: float = 0.0,
        dy_l: float = 0.0,
        speed: float = 0.0,
        duration_ms: int = 0,
        cd_rem: int = 0,
        rearm_reason: str = "",
        reject_reason: str = "",
        ctx_ticks: int = 3,
        feat: PalmSwitchFeatures | None = None,
    ) -> ScrollStepResult:
        active_states = (
            ScrollState.READY,
            ScrollState.TRACKING,
            ScrollState.FIRED,
            ScrollState.COOLDOWN_RECENTER,
        )
        return ScrollStepResult(
            state=self.state,
            wheel_ticks=wheel_ticks,
            shadow_ticks=shadow_ticks,
            direction=direction,
            freeze_cursor=self.state in active_states,
            photon_active=self.state in (ScrollState.READY, ScrollState.TRACKING, ScrollState.FIRED, ScrollState.COOLDOWN_RECENTER),
            anchor_x=self._anchor_x,
            anchor_y=self._anchor_y,
            l_fixed=self._l_fixed,
            dx_l=dx_l,
            dy_l=dy_l,
            speed_l_per_sec=speed,
            duration_ms=duration_ms,
            cooldown_remaining_ms=max(0, cd_rem),
            rearm_reason=rearm_reason,
            reject_reason=reject_reason,
            context_ticks=ctx_ticks,
            features=feat,
        )

    def step(
        self,
        obs,
        *,
        in_sao_menu: bool = False,
        blocked: bool = False,
        modifiers_pressed: bool = False,
        features: PalmSwitchFeatures | None = None,
    ) -> ScrollStepResult:
        now = int(obs.timestamp_ms)
        prev_ts, self._last_ts_ms = self._last_ts_ms, now
        ctx_ticks = max(1, int(self.cfg.sao_menu_ticks if in_sao_menu else self.cfg.desktop_ticks))

        if not self.cfg.enabled or blocked:
            if self.state != ScrollState.IDLE:
                self.reset(keep_cooldown=True)
            reason = "disabled" if not self.cfg.enabled else "blocked"
            return self._make_res(reject_reason=reason, ctx_ticks=ctx_ticks)

        # Transient FIRED -> COOLDOWN_RECENTER on next frame
        if self.state == ScrollState.FIRED:
            self.state = ScrollState.COOLDOWN_RECENTER

        # Frame gap breaks active stroke/preparing, but preserves cooldown lock
        if prev_ts is not None and not (0 < now - prev_ts <= self.cfg.max_frame_gap_ms):
            if self.state == ScrollState.COOLDOWN_RECENTER:
                self._settle_window.clear()
                self._settle_low_speed_frames = 0
                self._prev_x = self._prev_y = None
                self._prev_vel_ts_ms = None
            else:
                self.reset(keep_cooldown=True)
                self._rec_reject("frame_gap")
                return self._make_res(reject_reason="frame_gap", ctx_ticks=ctx_ticks)

        # Hard hand / identity safety (never predict or backfill on hand loss!)
        hand_bad = (
            obs.landmarks_px is None
            or obs.hand_swapped
            or obs.identity_uncertain
            or obs.handedness_debouncing
            or (obs.handedness and obs.handedness != "Right")
        )
        if hand_bad:
            if self.state == ScrollState.COOLDOWN_RECENTER:
                # Hand left during cooldown -> clean exit to IDLE once cooldown expires (or immediately keep cooldown)
                self.reset(keep_cooldown=True)
            else:
                self.reset(keep_cooldown=True)
            self._rec_reject("hand_unavailable")
            return self._make_res(reject_reason="hand_unavailable", ctx_ticks=ctx_ticks)

        if self._track_id != 0 and obs.track_id != 0 and obs.track_id != self._track_id:
            self.reset(keep_cooldown=True)
            self._rec_reject("track_changed")
            return self._make_res(reject_reason="track_changed", ctx_ticks=ctx_ticks)

        feat = (
            features
            if features is not None
            else extract_palm_switch_features(
                obs.landmarks_px, obs.frame_width, self._pose_cfg, obs.world_landmarks
            )
        )
        if not feat.valid:
            self.reset(keep_cooldown=True)
            self._rec_reject(feat.pose_reject_reason or "invalid_pose")
            return self._make_res(reject_reason=feat.pose_reject_reason or "invalid_pose", ctx_ticks=ctx_ticks, feat=feat)

        x, y, scale_l = feat.palm_x_u, feat.palm_y_u, feat.scale_l
        speed = self._compute_speed(now, x, y, scale_l)

        # Single-frame spatial/scale jump anomaly protection
        if self._prev_x is not None and self._prev_y is not None and self._l_fixed > 1e-6:
            step_l = math.hypot(x - self._prev_x, y - self._prev_y) / self._l_fixed
            scale_r = scale_l / self._l_fixed
            if step_l > self.cfg.max_single_frame_jump_l or not (
                self.cfg.min_scale_ratio <= scale_r <= self.cfg.max_scale_ratio
            ):
                if self.state != ScrollState.COOLDOWN_RECENTER:
                    self.reset(keep_cooldown=True)
                    self._rec_reject("anomaly_jump")
                    return self._make_res(reject_reason="anomaly_jump", speed=speed, ctx_ticks=ctx_ticks, feat=feat)

        self._prev_x, self._prev_y, self._prev_vel_ts_ms = x, y, now

        upright_ok, pose_reject = self._is_upright_open_palm(feat)

        # Maintain short pre-buffer of upright open-palm samples (never crosses invalid poses/tracks)
        if upright_ok:
            if self._pre_buf and self._pre_buf[-1].track_id != obs.track_id:
                self._pre_buf.clear()
            self._pre_buf.append(_ScrollSample(now, obs.track_id, x, y, scale_l, True))
            cutoff = now - max(0, int(self.cfg.pre_buffer_ms))
            while self._pre_buf and self._pre_buf[0].ts_ms < cutoff:
                self._pre_buf.popleft()
        elif self.state in (ScrollState.IDLE, ScrollState.PREPARING):
            self._pre_buf.clear()

        # ---- State: COOLDOWN_RECENTER (Strategy A: fixed CD + reanchor; Strategy B: CD + settle + reanchor) ----
        if self.state == ScrollState.COOLDOWN_RECENTER:
            cd_rem = max(0, self._cooldown_until_ms - now)
            if not upright_ok:
                # User closed palm / switched back to pointing -> cleanly exit scroll back to IDLE!
                if feat.is_fist or feat.is_pinch or feat.extended_fingers <= 2:
                    self.reset(keep_cooldown=True)
                    return self._make_res(rearm_reason="pose_exit", speed=speed, cd_rem=cd_rem, ctx_ticks=ctx_ticks, feat=feat)

            # Strategy B: observe velocity/displacement continuously during cooldown
            self._settle_window.append((now, x, y, scale_l))
            w_cut = now - max(50, int(self.cfg.settle_stable_ms))
            while len(self._settle_window) > 2 and self._settle_window[0][0] < w_cut:
                self._settle_window.popleft()
            if speed <= self.cfg.settle_max_speed_l_per_sec:
                self._settle_low_speed_frames += 1
            else:
                self._settle_low_speed_frames = 0

            if cd_rem > 0:
                return self._make_res(speed=speed, cd_rem=cd_rem, reject_reason="cooldown", ctx_ticks=ctx_ticks, feat=feat)

            if not upright_ok:
                self.reset(keep_cooldown=False)
                return self._make_res(rearm_reason="pose_exit_after_cd", speed=speed, ctx_ticks=ctx_ticks, feat=feat)

            strat = self.cfg.recenter_strategy.strip().upper()
            if strat == "A":
                # Strategy A: fixed cooldown expired -> fresh re-anchor straight to READY!
                self._track_id = obs.track_id
                self._set_anchor(now, x, y, scale_l)
                self.state = ScrollState.READY
                self._pre_buf.clear()
                self._settle_window.clear()
                return self._make_res(rearm_reason="strategy_a_cd_done", speed=speed, ctx_ticks=ctx_ticks, feat=feat)

            # Strategy B: require slowed/settled hand after return stroke before re-arming READY
            settled = False
            if self._settle_low_speed_frames >= max(1, int(self.cfg.settle_min_frames)):
                span_ms = now - self._settle_window[0][0]
                if span_ms >= int(self.cfg.settle_stable_ms * 0.70):
                    rx, ry, rl = self._settle_window[0][1], self._settle_window[0][2], max(self._settle_window[0][3], 28.0)
                    max_d = max(math.hypot(px - rx, py - ry) / rl for _, px, py, _ in self._settle_window)
                    if max_d <= self.cfg.settle_max_disp_l:
                        settled = True
            if settled:
                self._track_id = obs.track_id
                self._set_anchor(now, x, y, scale_l)
                self.state = ScrollState.READY
                self._pre_buf.clear()
                self._settle_window.clear()
                self._settle_low_speed_frames = 0
                return self._make_res(rearm_reason="strategy_b_settled", speed=speed, ctx_ticks=ctx_ticks, feat=feat)

            return self._make_res(speed=speed, reject_reason="wait_recenter_settle", ctx_ticks=ctx_ticks, feat=feat)

        # If cooldown still active while in IDLE, stay in IDLE until expired
        if self.state == ScrollState.IDLE and now < self._cooldown_until_ms:
            return self._make_res(cd_rem=self._cooldown_until_ms - now, reject_reason="cooldown", speed=speed, ctx_ticks=ctx_ticks, feat=feat)

        # ---- State: IDLE / PREPARING (Strict upright open-palm confirmation + input buffer) ----
        if self.state in (ScrollState.IDLE, ScrollState.PREPARING):
            if not upright_ok:
                self.reset(keep_cooldown=True)
                self._rec_reject(pose_reject)
                return self._make_res(reject_reason=pose_reject, speed=speed, ctx_ticks=ctx_ticks, feat=feat)

            if self.state == ScrollState.IDLE:
                self.state = ScrollState.PREPARING
                self._track_id = obs.track_id
                self._prep_start_ms = now
                self._prep_frames = 1
                self._set_anchor(now, x, y, scale_l)
                return self._make_res(speed=speed, ctx_ticks=ctx_ticks, feat=feat)

            self._prep_frames += 1
            prep_elapsed = now - (self._prep_start_ms if self._prep_start_ms is not None else now)
            if prep_elapsed >= self.cfg.prepare_stable_ms and self._prep_frames >= max(2, int(self.cfg.prepare_min_frames)):
                # Anchor at earliest buffered upright sample if user already started moving vertically!
                ref_sample = self._pre_buf[0] if self._pre_buf else _ScrollSample(now, obs.track_id, x, y, scale_l, True)
                buf_dy = (y - ref_sample.y) / max(ref_sample.scale_l, 28.0)
                buf_dx = (x - ref_sample.x) / max(ref_sample.scale_l, 28.0)
                self.state = ScrollState.READY
                self._ready_grace_start_ms = None
                if abs(buf_dy) >= self.cfg.start_deadzone_l and abs(buf_dy) >= 1.2 * abs(buf_dx):
                    self._set_anchor(ref_sample.ts_ms, ref_sample.x, ref_sample.y, ref_sample.scale_l)
                else:
                    self._set_anchor(now, x, y, scale_l)
                # Fall through into READY evaluation on this same frame so fast buffered starts don't lose a frame!
            else:
                return self._make_res(speed=speed, ctx_ticks=ctx_ticks, feat=feat)

        # ---- State: READY (Frozen cursor, unified ⊙, NO forced timeout while holding upright palm) ----
        if self.state == ScrollState.READY:
            if not upright_ok:
                # Explicit exit gesture (fist / pinch / 1-2 finger pointing) exits immediately
                if feat.is_fist or feat.is_pinch or feat.extended_fingers <= 2:
                    self.reset(keep_cooldown=True)
                    return self._make_res(reject_reason="pose_exit", speed=speed, ctx_ticks=ctx_ticks, feat=feat)
                # Brief pose grace for 1-2f side-camera blur
                if self._ready_grace_start_ms is None:
                    self._ready_grace_start_ms = now
                elif (now - self._ready_grace_start_ms) > self.cfg.ready_pose_grace_ms:
                    self.reset(keep_cooldown=True)
                    self._rec_reject(pose_reject)
                    return self._make_res(reject_reason=pose_reject, speed=speed, ctx_ticks=ctx_ticks, feat=feat)
            else:
                self._ready_grace_start_ms = None

            dx_l = (x - self._anchor_x) / self._l_fixed
            dy_l = (y - self._anchor_y) / self._l_fixed

            # Reject purely horizontal movement from READY
            if abs(dx_l) >= max(0.22, self.cfg.start_deadzone_l * 1.4) and abs(dx_l) > abs(dy_l) * 1.2:
                self._set_anchor(now, x, y, scale_l)
                self._rec_reject("horizontal_in_ready")
                return self._make_res(dx_l=dx_l, dy_l=dy_l, speed=speed, reject_reason="horizontal_in_ready", ctx_ticks=ctx_ticks, feat=feat)

            if abs(dy_l) < self.cfg.start_deadzone_l:
                # Slowly refresh anchor timestamp while stationary in deadzone so stroke duration starts at real motion!
                self._track_start_ms = now
                return self._make_res(dx_l=dx_l, dy_l=dy_l, speed=speed, ctx_ticks=ctx_ticks, feat=feat)

            # Vertical movement past deadzone -> lock direction and enter TRACKING!
            if abs(dx_l) > self.cfg.max_horiz_to_vert_ratio * max(abs(dy_l), 0.18):
                # Diagonal/ambiguous start -> keep waiting without locking
                return self._make_res(dx_l=dx_l, dy_l=dy_l, speed=speed, reject_reason="diagonal_wait", ctx_ticks=ctx_ticks, feat=feat)

            self.state = ScrollState.TRACKING
            self._track_dir = 1 if dy_l > 0.0 else -1
            self._peak_progress = abs(dy_l)
            self._max_abs_dx = abs(dx_l)

        # ---- State: TRACKING (Loose tracking "严进宽出": tolerate blur/tilt, enforce direction & bounds) ----
        if self.state == ScrollState.TRACKING:
            if feat.is_fist or feat.is_pinch:
                self._fist_streak += 1
                if self._fist_streak >= max(1, int(self.cfg.tracking_fist_cancel_frames)):
                    self.reset(keep_cooldown=True)
                    self._rec_reject("fist_cancel")
                    return self._make_res(reject_reason="fist_cancel", speed=speed, ctx_ticks=ctx_ticks, feat=feat)
            else:
                self._fist_streak = 0

            dx_l = (x - self._anchor_x) / self._l_fixed
            dy_l = (y - self._anchor_y) / self._l_fixed
            elapsed = now - self._track_start_ms
            progress = self._track_dir * dy_l
            self._max_abs_dx = max(self._max_abs_dx, abs(dx_l))

            if elapsed > self.cfg.stroke_max_ms:
                # Slow drop / stalled stroke -> cleanly re-anchor in READY if still upright, else IDLE
                if upright_ok:
                    self._set_anchor(now, x, y, scale_l)
                    self.state = ScrollState.READY
                else:
                    self.reset(keep_cooldown=True)
                self._rec_reject("stroke_timeout")
                return self._make_res(
                    direction=self._track_dir,
                    dx_l=dx_l,
                    dy_l=dy_l,
                    speed=speed,
                    duration_ms=elapsed,
                    reject_reason="stroke_timeout",
                    ctx_ticks=ctx_ticks,
                    feat=feat,
                )

            if self._peak_progress - progress > self.cfg.max_reversal_l:
                if upright_ok:
                    self._set_anchor(now, x, y, scale_l)
                    self.state = ScrollState.READY
                else:
                    self.reset(keep_cooldown=True)
                self._rec_reject("reversal_cancel")
                return self._make_res(
                    dx_l=dx_l,
                    dy_l=dy_l,
                    speed=speed,
                    duration_ms=elapsed,
                    reject_reason="reversal_cancel",
                    ctx_ticks=ctx_ticks,
                    feat=feat,
                )

            self._peak_progress = max(self._peak_progress, progress)

            if self._max_abs_dx > self.cfg.max_horiz_to_vert_ratio * max(0.32, progress):
                if upright_ok:
                    self._set_anchor(now, x, y, scale_l)
                    self.state = ScrollState.READY
                else:
                    self.reset(keep_cooldown=True)
                self._rec_reject("lateral_exceeded")
                return self._make_res(
                    dx_l=dx_l,
                    dy_l=dy_l,
                    speed=speed,
                    duration_ms=elapsed,
                    reject_reason="lateral_exceeded",
                    ctx_ticks=ctx_ticks,
                    feat=feat,
                )

            if progress >= self.cfg.trigger_travel_l and elapsed >= self.cfg.stroke_min_ms:
                # Huawei natural scroll:
                #   hand UP   (dy < 0, dir=-1) -> browse DOWN -> wheel negative (-ctx_ticks)
                #   hand DOWN (dy > 0, dir=+1) -> browse UP   -> wheel positive (+ctx_ticks)
                sign = -self._track_dir if self.cfg.invert_direction else self._track_dir
                cand_ticks = sign * ctx_ticks
                self.shadow_fire_count += 1

                if modifiers_pressed:
                    self._rec_reject("modifier_pressed")
                    self._cooldown_until_ms = now + self.cfg.cooldown_ms
                    self.state = ScrollState.COOLDOWN_RECENTER
                    self._settle_window.clear()
                    self._settle_low_speed_frames = 0
                    return self._make_res(
                        wheel_ticks=0,
                        shadow_ticks=cand_ticks,
                        direction=self._track_dir,
                        dx_l=dx_l,
                        dy_l=dy_l,
                        speed=speed,
                        duration_ms=elapsed,
                        cd_rem=self.cfg.cooldown_ms,
                        reject_reason="modifier_pressed",
                        ctx_ticks=ctx_ticks,
                        feat=feat,
                    )

                real_ticks = 0 if self.cfg.shadow_only else cand_ticks
                if real_ticks != 0:
                    self.fire_count += 1
                fired_dir = self._track_dir
                self._cooldown_until_ms = now + self.cfg.cooldown_ms
                self.state = ScrollState.FIRED
                self._settle_window.clear()
                self._settle_low_speed_frames = 0
                return self._make_res(
                    wheel_ticks=real_ticks,
                    shadow_ticks=cand_ticks,
                    direction=fired_dir,
                    dx_l=dx_l,
                    dy_l=dy_l,
                    speed=speed,
                    duration_ms=elapsed,
                    cd_rem=self.cfg.cooldown_ms,
                    ctx_ticks=ctx_ticks,
                    feat=feat,
                )

            return self._make_res(
                direction=self._track_dir,
                dx_l=dx_l,
                dy_l=dy_l,
                speed=speed,
                duration_ms=elapsed,
                ctx_ticks=ctx_ticks,
                feat=feat,
            )

        return self._make_res(speed=speed, ctx_ticks=ctx_ticks, feat=feat)

