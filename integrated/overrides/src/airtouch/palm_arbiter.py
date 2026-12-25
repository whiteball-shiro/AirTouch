"""Shared Open-Palm Directional Arbiter for PalmSwitch (horizontal) & ScrollDetector (vertical).

Implements the revised Phase 3 permission matrix & strict mutual exclusion:

  | menu_visible | airtouch_active | PalmSwitch (L/R) | Scroll (U/D) |
  |--------------|-----------------|------------------|--------------|
  | False        | False           | Disabled         | Disabled     |
  | True         | False           | Enabled          | Disabled     |
  | True         | True            | Enabled          | Enabled (1t) |
  | False        | True            | Disabled         | Enabled (3t) |

Key guarantees:
1. When BOTH PalmSwitch and Scroll are eligible (`menu_visible=True` & `airtouch_active=True`),
   a single continuous open-palm stroke can belong to AT MOST ONE winner (`PALM_SWITCH` or `SCROLL`).
2. Directional lock uses ratio >= 1.5x after >= arbiter_start_disp_l (default 0.18 L), keeping
   a ~45-deg ambiguous zone that observes without firing either gesture.
3. Initial pre-decision trajectory frames are buffered and replayed into the winning detector
   so directional arbitration adds ZERO extra trigger travel distance.
4. After EITHER gesture fires, a shared post-fire recenter lock blocks BOTH gestures until cooldown
   + hand settle/release completes — eliminating diagonal/return-stroke cross-triggers (including
   right-swipe ENABLE_CONTROL -> natural return accidentally scrolling, or vertical scroll ->
   natural diagonal return accidentally disabling AirTouch!).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math

from src.airtouch.palm_scroll import (
    ScrollDetector,
    ScrollDetectorConfig,
    ScrollState,
    ScrollStepResult,
)
from src.palm_switch import (
    PalmSwitchConfig,
    PalmSwitchEvent,
    PalmSwitchFeatures,
    PalmSwitchObservation,
    PalmSwitchState,
    PalmSwitchStateMachine,
    PalmSwitchStepResult,
    _angle_diff_deg,
    extract_palm_switch_features,
)


class ArbiterWinner(str, Enum):
    NONE = "NONE"
    PALM_SWITCH = "PALM_SWITCH"
    SCROLL = "SCROLL"
    AMBIGUOUS = "AMBIGUOUS"
    SHARED_RECENTER = "SHARED_RECENTER"


@dataclass
class PalmArbiterConfig:
    start_disp_l: float = 0.18             # 0.15-0.25 L before locking axis
    axis_dominance_ratio: float = 1.50     # |dx| >= 1.5*|dy| -> PalmSwitch; |dy| >= 1.5*|dx| -> Scroll
    confirm_frames: int = 2                # Multi-frame trend prevents single-frame noise deciding axis
    strong_single_frame_disp_l: float = 0.34
    ambiguous_max_disp_l: float = 0.58     # Reject sustained 45-deg diagonal stroke cleanly
    ambiguous_timeout_ms: int = 380
    buffer_max_ms: int = 220
    # Wrist-swing proxy weights so Path B stationary-wrist flips win PalmSwitch cleanly
    tip_dx_weight: float = 0.70
    mcp_ang_per_l_deg: float = 48.0
    # Shared post-fire recenter lock protecting BOTH gestures against return strokes
    shared_cooldown_after_palm_ms: int = 650
    shared_cooldown_after_scroll_ms: int = 420
    recenter_strategy: str = "B"           # "A" (fixed CD) | "B" (CD + settle)
    settle_stable_ms: int = 110
    settle_max_disp_l: float = 0.16
    settle_max_mcp_ang_deg: float = 12.0


@dataclass(slots=True)
class ArbiterStepResult:
    winner: ArbiterWinner
    allow_palm_switch: bool
    allow_scroll: bool
    palm_event: PalmSwitchEvent = PalmSwitchEvent.NONE
    palm_shadow_event: PalmSwitchEvent = PalmSwitchEvent.NONE
    wheel_ticks: int = 0
    shadow_wheel_ticks: int = 0
    freeze_cursor: bool = False
    photon_active: bool = False
    dx_l: float = 0.0
    dy_l: float = 0.0
    horiz_proxy: float = 0.0
    cooldown_remaining_ms: int = 0
    reject_reason: str = ""
    palm_result: PalmSwitchStepResult | None = None
    scroll_result: ScrollStepResult | None = None


@dataclass(slots=True)
class _ArbBufEntry:
    obs: object
    palm_obs: PalmSwitchObservation
    feat: PalmSwitchFeatures
    in_sao_menu: bool
    modifiers_pressed: bool


class PalmDirectionalArbiter:
    """Unified directional arbiter coordinating PalmSwitch and ScrollDetector."""

    def __init__(
        self,
        *,
        palm_cfg: PalmSwitchConfig | None = None,
        scroll_cfg: ScrollDetectorConfig | None = None,
        arbiter_cfg: PalmArbiterConfig | None = None,
    ) -> None:
        self.cfg = arbiter_cfg if arbiter_cfg is not None else PalmArbiterConfig()
        self.palm = PalmSwitchStateMachine(palm_cfg if palm_cfg is not None else PalmSwitchConfig())
        self.scroll = ScrollDetector(scroll_cfg if scroll_cfg is not None else ScrollDetectorConfig())

        self._winner: ArbiterWinner = ArbiterWinner.NONE
        self._last_perm: tuple[bool, bool] | None = None
        self._anchor_ts_ms: int = 0
        self._anchor_feat: PalmSwitchFeatures | None = None
        self._anchor_track_id: int = 0
        self._buf: deque[_ArbBufEntry] = deque()
        self._horiz_votes: int = 0
        self._vert_votes: int = 0
        self._ambig_start_ms: int | None = None

        # Shared post-fire recenter lock
        self._shared_cd_until_ms: int = 0
        self._shared_lock_active: bool = False
        self._settle_win: deque[tuple[int, PalmSwitchFeatures]] = deque()
        self._last_fired_source: str = ""

        # Diagnostic counters
        self.palm_wins: int = 0
        self.scroll_wins: int = 0
        self.ambiguous_rejects: int = 0
        self.cross_blocked_events: int = 0

    def reset_candidates(self, *, keep_shared_lock: bool = True) -> None:
        self._winner = ArbiterWinner.SHARED_RECENTER if (keep_shared_lock and self._shared_lock_active) else ArbiterWinner.NONE
        self._anchor_feat = None
        self._anchor_ts_ms = 0
        self._anchor_track_id = 0
        self._buf.clear()
        self._horiz_votes = 0
        self._vert_votes = 0
        self._ambig_start_ms = None
        self.palm.reset(disabled=False)
        self.scroll.reset(keep_cooldown=keep_shared_lock)
        if not keep_shared_lock:
            self._shared_lock_active = False
            self._shared_cd_until_ms = 0
            self._settle_win.clear()
            self._last_fired_source = ""

    def _enter_shared_recenter(self, now_ms: int, source: str) -> None:
        cd_ms = (
            self.cfg.shared_cooldown_after_palm_ms
            if source == "palm_switch"
            else self.cfg.shared_cooldown_after_scroll_ms
        )
        self._shared_cd_until_ms = max(self._shared_cd_until_ms, now_ms + max(0, int(cd_ms)))
        self._shared_lock_active = True
        self._last_fired_source = source
        self._winner = ArbiterWinner.SHARED_RECENTER
        self._anchor_feat = None
        self._anchor_track_id = 0
        self._buf.clear()
        self._horiz_votes = 0
        self._vert_votes = 0
        self._ambig_start_ms = None
        self._settle_win.clear()
        # Reset BOTH sub-detectors so neither can double-fire or leak old trajectory!
        self.palm.reset(disabled=False)
        self.scroll.reset(keep_cooldown=False)

    def _step_shared_recenter(
        self,
        now_ms: int,
        feat: PalmSwitchFeatures | None,
        allow_palm: bool,
        allow_scroll: bool,
    ) -> ArbiterStepResult | None:
        """Advance shared post-fire recenter lock; returns result while locked, or None once unlocked."""
        cd_rem = max(0, self._shared_cd_until_ms - now_ms)
        pose_relaxed = feat is None or (not feat.valid) or (not feat.is_open_palm)

        if feat is not None and feat.valid and feat.is_open_palm:
            self._settle_win.append((now_ms, feat))
            cutoff = now_ms - max(60, int(self.cfg.settle_stable_ms))
            while len(self._settle_win) > 2 and self._settle_win[0][0] < cutoff:
                self._settle_win.popleft()
        else:
            self._settle_win.clear()

        if cd_rem > 0:
            keep_freeze = allow_scroll and not pose_relaxed
            return ArbiterStepResult(
                winner=ArbiterWinner.SHARED_RECENTER,
                allow_palm_switch=allow_palm,
                allow_scroll=allow_scroll,
                freeze_cursor=keep_freeze,
                photon_active=keep_freeze,
                cooldown_remaining_ms=cd_rem,
                reject_reason=f"shared_recenter:{self._last_fired_source}",
            )

        # Cooldown elapsed: Strategy A unlocks immediately; Strategy B waits for relaxed hand OR settled palm
        strat = self.cfg.recenter_strategy.strip().upper()
        unlocked = False
        if strat == "A" or pose_relaxed:
            unlocked = True
        elif self._settle_win:
            span = now_ms - self._settle_win[0][0]
            if span >= int(self.cfg.settle_stable_ms * 0.70):
                ref = self._settle_win[0][1]
                safe_l = max(ref.scale_l, 28.0)
                max_disp = max(
                    math.hypot(f.palm_x_u - ref.palm_x_u, f.palm_y_u - ref.palm_y_u) / safe_l
                    for _, f in self._settle_win
                )
                max_ang = max(
                    abs(_angle_diff_deg(f.mcp_ang_deg, ref.mcp_ang_deg))
                    for _, f in self._settle_win
                )
                if max_disp <= self.cfg.settle_max_disp_l and max_ang <= self.cfg.settle_max_mcp_ang_deg:
                    unlocked = True

        if unlocked:
            self._shared_lock_active = False
            self._winner = ArbiterWinner.NONE
            self._settle_win.clear()
            # Re-anchor cleanly for continuous scrolling / next gesture without inheriting old displacement!
            return None

        keep_freeze = allow_scroll and not pose_relaxed
        return ArbiterStepResult(
            winner=ArbiterWinner.SHARED_RECENTER,
            allow_palm_switch=allow_palm,
            allow_scroll=allow_scroll,
            freeze_cursor=keep_freeze,
            photon_active=keep_freeze,
            cooldown_remaining_ms=0,
            reject_reason="shared_wait_settle",
        )

    def _to_palm_obs(self, obs, menu_visible: bool) -> PalmSwitchObservation:
        return PalmSwitchObservation(
            timestamp_ms=int(obs.timestamp_ms),
            landmarks_px=obs.landmarks_px,
            frame_width=int(obs.frame_width),
            frame_height=int(obs.frame_height),
            world_landmarks=obs.world_landmarks,
            track_id=int(obs.track_id),
            handedness=str(obs.handedness),
            hand_swapped=bool(obs.hand_swapped),
            identity_uncertain=bool(obs.identity_uncertain),
            handedness_debouncing=bool(obs.handedness_debouncing),
            menu_visible=bool(menu_visible),
        )

    def step(
        self,
        obs,
        *,
        menu_visible: bool,
        airtouch_active: bool,
        menunav_active: bool = False,
        pinch_or_dclick_busy: bool = False,
        menucall_active: bool = False,
        modifiers_pressed: bool = False,
    ) -> ArbiterStepResult:
        now = int(obs.timestamp_ms)
        allow_palm = bool(menu_visible)
        allow_scroll = bool(airtouch_active) or (bool(menu_visible) and bool(menunav_active))
        perm = (allow_palm, allow_scroll)

        # Permission matrix transition: clear stale unfinished candidates, NEVER inherit across scenes!
        # Keep active shared recenter lock so ENABLE_CONTROL -> return stroke cannot accidentally scroll!
        if self._last_perm is not None and self._last_perm != perm:
            self.reset_candidates(keep_shared_lock=True)
        self._last_perm = perm

        # Cell (False, False): both disabled
        if not allow_palm and not allow_scroll:
            self.reset_candidates(keep_shared_lock=False)
            return ArbiterStepResult(
                winner=ArbiterWinner.NONE,
                allow_palm_switch=False,
                allow_scroll=False,
                reject_reason="both_disabled",
            )

        # MenuCall swipe or active pinch/double-click preemption -> never interrupt an active click/swipe!
        if menucall_active or pinch_or_dclick_busy:
            self.reset_candidates(keep_shared_lock=True)
            reason = "menucall_active" if menucall_active else "pinch_or_dclick_busy"
            return ArbiterStepResult(
                winner=ArbiterWinner.NONE,
                allow_palm_switch=allow_palm,
                allow_scroll=allow_scroll,
                reject_reason=reason,
            )

        # Extract shared open-palm features ONCE per frame
        feat: PalmSwitchFeatures | None = None
        if obs.landmarks_px is not None:
            feat = extract_palm_switch_features(
                obs.landmarks_px, obs.frame_width, self.palm.cfg, obs.world_landmarks
            )

        # Shared post-fire recenter lock protects BOTH gestures across ALL cells!
        if self._shared_lock_active:
            locked_res = self._step_shared_recenter(now, feat, allow_palm, allow_scroll)
            if locked_res is not None:
                return locked_res

        palm_obs = self._to_palm_obs(obs, menu_visible=allow_palm)

        # ---- Single-eligible Cell (True, False): ONLY PalmSwitch ----
        if allow_palm and not allow_scroll:
            pr = self.palm.step(palm_obs)
            fired = pr.event != PalmSwitchEvent.NONE or pr.shadow_event != PalmSwitchEvent.NONE
            if fired:
                self.palm_wins += 1
                self._enter_shared_recenter(now, "palm_switch")
            return ArbiterStepResult(
                winner=ArbiterWinner.PALM_SWITCH if (pr.is_claiming_control or fired) else ArbiterWinner.NONE,
                allow_palm_switch=True,
                allow_scroll=False,
                palm_event=pr.event,
                palm_shadow_event=pr.shadow_event,
                freeze_cursor=pr.is_claiming_control,
                photon_active=pr.is_claiming_control,
                dx_l=pr.delta_palm_dx_l,
                dy_l=pr.delta_palm_dy_l,
                reject_reason=pr.reject_reason,
                palm_result=pr,
            )

        # ---- Single-eligible Cell (False, True): ONLY Scroll (desktop 3 ticks) ----
        if allow_scroll and not allow_palm:
            sr = self.scroll.step(
                obs,
                in_sao_menu=False,
                blocked=False,
                modifiers_pressed=modifiers_pressed,
                features=feat,
            )
            fired = sr.wheel_ticks != 0 or sr.shadow_ticks != 0
            if fired:
                self.scroll_wins += 1
                self._enter_shared_recenter(now, "scroll")
            return ArbiterStepResult(
                winner=ArbiterWinner.SCROLL if (sr.freeze_cursor or fired) else ArbiterWinner.NONE,
                allow_palm_switch=False,
                allow_scroll=True,
                wheel_ticks=sr.wheel_ticks,
                shadow_wheel_ticks=sr.shadow_ticks,
                freeze_cursor=sr.freeze_cursor,
                photon_active=sr.photon_active,
                dx_l=sr.dx_l,
                dy_l=sr.dy_l,
                cooldown_remaining_ms=sr.cooldown_remaining_ms,
                reject_reason=sr.reject_reason,
                scroll_result=sr,
            )

        # ---- Dual-eligible Cell (True, True): SAO menu visible + AirTouch ON -> Shared Directional Arbitration! ----
        # 1. If a winner is ALREADY locked for the current continuous stroke, route EXCLUSIVELY to that winner!
        if self._winner == ArbiterWinner.PALM_SWITCH:
            pr = self.palm.step(palm_obs)
            fired = pr.event != PalmSwitchEvent.NONE or pr.shadow_event != PalmSwitchEvent.NONE
            if fired:
                self.palm_wins += 1
                self._enter_shared_recenter(now, "palm_switch")
                return ArbiterStepResult(
                    winner=ArbiterWinner.PALM_SWITCH,
                    allow_palm_switch=True,
                    allow_scroll=True,
                    palm_event=pr.event,
                    palm_shadow_event=pr.shadow_event,
                    freeze_cursor=True,
                    photon_active=True,
                    dx_l=pr.delta_palm_dx_l,
                    dy_l=pr.delta_palm_dy_l,
                    palm_result=pr,
                )
            if pr.state in (PalmSwitchState.IDLE, PalmSwitchState.DISABLED):
                self._winner = ArbiterWinner.NONE
                self._anchor_feat = None
                self._buf.clear()
            return ArbiterStepResult(
                winner=ArbiterWinner.PALM_SWITCH if pr.is_claiming_control else ArbiterWinner.NONE,
                allow_palm_switch=True,
                allow_scroll=True,
                freeze_cursor=pr.is_claiming_control,
                photon_active=pr.is_claiming_control,
                dx_l=pr.delta_palm_dx_l,
                dy_l=pr.delta_palm_dy_l,
                reject_reason=pr.reject_reason,
                palm_result=pr,
            )

        if self._winner == ArbiterWinner.SCROLL:
            sr = self.scroll.step(
                obs,
                in_sao_menu=True,
                blocked=False,
                modifiers_pressed=modifiers_pressed,
                features=feat,
            )
            fired = sr.wheel_ticks != 0 or sr.shadow_ticks != 0
            if fired:
                self.scroll_wins += 1
                self._enter_shared_recenter(now, "scroll")
                return ArbiterStepResult(
                    winner=ArbiterWinner.SCROLL,
                    allow_palm_switch=True,
                    allow_scroll=True,
                    wheel_ticks=sr.wheel_ticks,
                    shadow_wheel_ticks=sr.shadow_ticks,
                    freeze_cursor=True,
                    photon_active=True,
                    dx_l=sr.dx_l,
                    dy_l=sr.dy_l,
                    scroll_result=sr,
                )
            if sr.state == ScrollState.IDLE:
                self._winner = ArbiterWinner.NONE
                self._anchor_feat = None
                self._buf.clear()
            return ArbiterStepResult(
                winner=ArbiterWinner.SCROLL if sr.freeze_cursor else ArbiterWinner.NONE,
                allow_palm_switch=True,
                allow_scroll=True,
                freeze_cursor=sr.freeze_cursor,
                photon_active=sr.photon_active,
                dx_l=sr.dx_l,
                dy_l=sr.dy_l,
                cooldown_remaining_ms=sr.cooldown_remaining_ms,
                reject_reason=sr.reject_reason,
                scroll_result=sr,
            )

        # 2. Undecided shared open-palm pre-buffer & directional arbitration!
        hand_bad = (
            obs.landmarks_px is None
            or feat is None
            or not feat.valid
            or obs.hand_swapped
            or obs.identity_uncertain
            or obs.handedness_debouncing
            or (obs.handedness and obs.handedness != "Right")
        )
        if hand_bad or not feat.is_open_palm:
            self._anchor_feat = None
            self._anchor_track_id = 0
            self._buf.clear()
            self._horiz_votes = 0
            self._vert_votes = 0
            self._ambig_start_ms = None
            return ArbiterStepResult(
                winner=ArbiterWinner.NONE,
                allow_palm_switch=True,
                allow_scroll=True,
                reject_reason="not_open_palm" if (feat is not None and feat.valid) else "hand_unavailable",
            )

        if self._anchor_feat is None or (self._anchor_track_id != 0 and obs.track_id != self._anchor_track_id):
            self._anchor_feat = feat
            self._anchor_ts_ms = now
            self._anchor_track_id = int(obs.track_id)
            self._buf.clear()
            self._horiz_votes = 0
            self._vert_votes = 0
            self._ambig_start_ms = None

        self._buf.append(_ArbBufEntry(obs, palm_obs, feat, True, modifiers_pressed))
        cutoff = now - max(60, int(self.cfg.buffer_max_ms))
        while len(self._buf) > 2 and int(self._buf[0].obs.timestamp_ms) < cutoff:
            self._buf.popleft()

        ref = self._anchor_feat
        safe_l = max(ref.scale_l, 28.0)
        dx_l = (feat.palm_x_u - ref.palm_x_u) / safe_l
        dy_l = (feat.palm_y_u - ref.palm_y_u) / safe_l
        d_tip_dx = feat.tip_dx_l - ref.tip_dx_l
        d_mcp_ang = _angle_diff_deg(feat.mcp_ang_deg, ref.mcp_ang_deg)

        horiz_proxy = max(
            abs(dx_l),
            abs(d_tip_dx) * self.cfg.tip_dx_weight,
            abs(d_mcp_ang) / max(self.cfg.mcp_ang_per_l_deg, 10.0),
        )
        vert_mag = abs(dy_l)
        lead_mag = max(horiz_proxy, vert_mag)

        # Keep cursor frozen once open-palm is held cleanly >= 80 ms so user stays on target menu column
        held_ms = now - self._anchor_ts_ms
        armed_freeze = held_ms >= self.scroll.cfg.prepare_stable_ms

        if lead_mag < self.cfg.start_disp_l:
            self._horiz_votes = 0
            self._vert_votes = 0
            self._ambig_start_ms = None
            return ArbiterStepResult(
                winner=ArbiterWinner.NONE,
                allow_palm_switch=True,
                allow_scroll=True,
                freeze_cursor=armed_freeze,
                photon_active=armed_freeze,
                dx_l=dx_l,
                dy_l=dy_l,
                horiz_proxy=horiz_proxy,
            )

        ratio = self.cfg.axis_dominance_ratio
        horiz_clear = horiz_proxy >= ratio * max(vert_mag, 1e-4)
        vert_clear = vert_mag >= ratio * max(horiz_proxy, 1e-4) and self.scroll._is_upright_open_palm(ref)[0]

        if horiz_clear:
            self._horiz_votes += 1
            self._vert_votes = 0
            self._ambig_start_ms = None
        elif vert_clear:
            self._vert_votes += 1
            self._horiz_votes = 0
            self._ambig_start_ms = None
        else:
            # Diagonal ~45-deg ambiguous zone: observe without firing!
            self._horiz_votes = 0
            self._vert_votes = 0
            if self._ambig_start_ms is None:
                self._ambig_start_ms = now
            ambig_elapsed = now - self._ambig_start_ms
            if lead_mag >= self.cfg.ambiguous_max_disp_l or ambig_elapsed >= self.cfg.ambiguous_timeout_ms:
                self.ambiguous_rejects += 1
                self._anchor_feat = feat
                self._anchor_ts_ms = now
                self._buf.clear()
                self._ambig_start_ms = None
                return ArbiterStepResult(
                    winner=ArbiterWinner.AMBIGUOUS,
                    allow_palm_switch=True,
                    allow_scroll=True,
                    freeze_cursor=armed_freeze,
                    photon_active=armed_freeze,
                    dx_l=dx_l,
                    dy_l=dy_l,
                    horiz_proxy=horiz_proxy,
                    reject_reason="diagonal_ambiguous",
                )
            return ArbiterStepResult(
                winner=ArbiterWinner.AMBIGUOUS,
                allow_palm_switch=True,
                allow_scroll=True,
                freeze_cursor=armed_freeze,
                photon_active=armed_freeze,
                dx_l=dx_l,
                dy_l=dy_l,
                horiz_proxy=horiz_proxy,
                reject_reason="diagonal_wait",
            )

        need = max(1, int(self.cfg.confirm_frames))
        if self._horiz_votes >= need or (horiz_clear and horiz_proxy >= self.cfg.strong_single_frame_disp_l):
            # Replay buffered stroke exclusively into PalmSwitch (Scroll stays locked out!)
            self._winner = ArbiterWinner.PALM_SWITCH
            self.palm.reset(disabled=False)
            self.scroll.reset(keep_cooldown=True)
            last_pr: PalmSwitchStepResult | None = None
            for item in self._buf:
                last_pr = self.palm.step(item.palm_obs)
                if last_pr.event != PalmSwitchEvent.NONE or last_pr.shadow_event != PalmSwitchEvent.NONE:
                    break
            self._buf.clear()
            assert last_pr is not None
            fired = last_pr.event != PalmSwitchEvent.NONE or last_pr.shadow_event != PalmSwitchEvent.NONE
            if fired:
                self.palm_wins += 1
                self._enter_shared_recenter(now, "palm_switch")
            return ArbiterStepResult(
                winner=ArbiterWinner.PALM_SWITCH,
                allow_palm_switch=True,
                allow_scroll=True,
                palm_event=last_pr.event,
                palm_shadow_event=last_pr.shadow_event,
                freeze_cursor=True,
                photon_active=True,
                dx_l=last_pr.delta_palm_dx_l,
                dy_l=last_pr.delta_palm_dy_l,
                horiz_proxy=horiz_proxy,
                reject_reason=last_pr.reject_reason,
                palm_result=last_pr,
            )

        if self._vert_votes >= need or (vert_clear and vert_mag >= self.cfg.strong_single_frame_disp_l):
            # Replay buffered stroke exclusively into ScrollDetector (PalmSwitch stays locked out!)
            self._winner = ArbiterWinner.SCROLL
            self.scroll.reset(keep_cooldown=False)
            self.palm.reset(disabled=False)
            last_sr: ScrollStepResult | None = None
            for item in self._buf:
                last_sr = self.scroll.step(
                    item.obs,
                    in_sao_menu=item.in_sao_menu,
                    blocked=False,
                    modifiers_pressed=item.modifiers_pressed,
                    features=item.feat,
                )
                if last_sr.wheel_ticks != 0 or last_sr.shadow_ticks != 0:
                    break
            self._buf.clear()
            assert last_sr is not None
            fired = last_sr.wheel_ticks != 0 or last_sr.shadow_ticks != 0
            if fired:
                self.scroll_wins += 1
                self._enter_shared_recenter(now, "scroll")
            return ArbiterStepResult(
                winner=ArbiterWinner.SCROLL,
                allow_palm_switch=True,
                allow_scroll=True,
                wheel_ticks=last_sr.wheel_ticks,
                shadow_wheel_ticks=last_sr.shadow_ticks,
                freeze_cursor=True,
                photon_active=True,
                dx_l=last_sr.dx_l,
                dy_l=last_sr.dy_l,
                horiz_proxy=horiz_proxy,
                cooldown_remaining_ms=last_sr.cooldown_remaining_ms,
                reject_reason=last_sr.reject_reason,
                scroll_result=last_sr,
            )

        return ArbiterStepResult(
            winner=ArbiterWinner.NONE,
            allow_palm_switch=True,
            allow_scroll=True,
            freeze_cursor=armed_freeze,
            photon_active=armed_freeze,
            dx_l=dx_l,
            dy_l=dy_l,
            horiz_proxy=horiz_proxy,
        )
