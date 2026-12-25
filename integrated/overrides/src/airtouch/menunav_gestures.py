"""MenuNav 2 Gesture Coordinator — Unified Mutual-Exclusion Router.

Reuses all verified recognition modules without modifying their core algorithms:
- MenuCall v1.2 `SwipeStateMachine` (2-finger down swipe):
    * Menu hidden  -> `open_menu_requested = True` (Alt+S)
    * Menu visible -> `MenuNavAction.CANCEL`
- `PalmDirectionalArbiter` (`menunav_active=True`, independent of AirTouch ON/OFF):
    * Vertical open-palm wave (`ScrollDetector`) -> `MenuNavAction.UP` / `DOWN`
    * Horizontal open-palm wave (`PalmSwitch`)   -> `MenuNavAction.LEFT` / `RIGHT`
      (NEVER emits desktop `ENABLE_CONTROL` / `DISABLE_CONTROL` inside MenuNav!)
    * Preserves `SHARED_RECENTER` lock against diagonal return cross-triggers.
- Phase 2 C1 `PinchDetector` (`double_click_enabled=False`, `quick_rebound=True`):
    * Single confirmed pinch -> `MenuNavAction.CONFIRM` (never enters desktop double-click,
      never executes PRISM free-cursor mapping, requires explicit release before next confirm).

Strict anti-conflict & anti-leakage protections (Xilu Sections 3.3 & 3.4):
1. Menu open transition arms a post-open guard (`post_open_guard_ms = 450`) & resets open-palm
   / pinch candidates so residual 2-finger downward swipe motion cannot immediately scroll L0.
2. Active 2-finger MenuCall stance (`PREPARING/READY/TRACKING`) suppresses open-palm & pinch.
3. Active pinch stance (`PRE_PINCH/PINCHED`) suppresses open-palm; firing `CONFIRM` resets
   the arbiter & arms `post_confirm_palm_guard_ms = 380` so spreading fingers open after
   pinching cannot falsely trigger `UP/DOWN/LEFT/RIGHT`.
4. Active open-palm tracking/recenter suppresses pinch candidates.
5. Hand loss, handedness swap, identity uncertainty, or non-Right hand cancels active
   candidates cleanly with zero stale triggers.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from src.airtouch.controller import AirTouchObservation
from src.airtouch.menunav import MenuNavAction
from src.airtouch.palm_arbiter import (
    ArbiterStepResult,
    ArbiterWinner,
    PalmArbiterConfig,
    PalmDirectionalArbiter,
)
from src.airtouch.palm_scroll import ScrollDetectorConfig, ScrollState
from src.airtouch.menu_pinch import (
    PinchDetector,
    PinchState,
    PositionRingBuffer,
    compute_pinch_geometry,
)
from src.config import AirTouchConfig, GestureConfig, StateMachineConfig
from src.palm_switch import (
    PalmSwitchConfig,
    PalmSwitchEvent,
    extract_palm_switch_features,
)
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine


@dataclass
class MenuNavGestureConfig:
    mirror_x: bool = True
    scroll_mode: str = "down_only"          # "down_only" (natural downward loop, zero upward return risk) | "both"
    invert_menu_scroll: bool = False        # Independent SAO menu scroll direction toggle
    post_open_guard_ms: int = 450           # Blocks residual MenuCall downward swipe on menu open
    post_confirm_palm_guard_ms: int = 380   # Blocks finger-spread after pinch from firing scroll/L/R
    post_confirm_reconfirm_guard_ms: int = 320  # Extra anti-double-confirm guard after CONFIRM
    recenter_strategy: str = "B"            # "A" (fixed CD) | "B" (CD + settle)
    allow_menucall_toggle: bool = True      # 2-finger down swipe opens (hidden) / closes (visible)


@dataclass(slots=True)
class MenuNavGestureStep:
    action: MenuNavAction | None = None
    open_menu_requested: bool = False
    candidate_source: str = "NONE"          # NONE | MENUCALL | PINCH | SCROLL | PALM_SWITCH | AMBIGUOUS | SHARED_RECENTER
    state_label: str = "IDLE"
    arbiter_winner: ArbiterWinner = ArbiterWinner.NONE
    photon_visible: bool = False
    photon_active: bool = False             # False -> hollow ◯, True -> dot ⊙
    reject_reason: str = ""
    pinch_state: PinchState = PinchState.HOVER
    pinch_ratio: float = 0.0
    menucall_state: SwipeState = SwipeState.IDLE
    arbiter_result: ArbiterStepResult | None = None
    # Detailed kinematics for offline replay & arbiter A/B analysis
    palm_dx_l: float = 0.0
    palm_dy_l: float = 0.0
    tip_dx_l: float = 0.0
    mcp_ang_deg: float = 0.0
    palm_nz: float = 0.0
    horiz_proxy: float = 0.0
    recenter_state: str = ""


def _compute_palm_scale(landmarks_px: np.ndarray) -> float:
    p0 = landmarks_px[0, :2]
    p5 = landmarks_px[5, :2]
    p9 = landmarks_px[9, :2]
    p17 = landmarks_px[17, :2]
    d09 = float(np.linalg.norm(p9 - p0))
    d517 = float(np.linalg.norm(p17 - p5))
    return max(d09, d517 * 1.15)


def _compute_palm_center(landmarks_px: np.ndarray) -> tuple[float, float]:
    pts = landmarks_px[[0, 5, 9, 13, 17], :2]
    return float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))


class MenuNavGestureRouter:
    """Routes single-hand camera observations into mutually exclusive MenuNav actions."""

    def __init__(
        self,
        *,
        gesture_cfg: GestureConfig | None = None,
        sm_cfg: StateMachineConfig | None = None,
        airtouch_cfg: AirTouchConfig | None = None,
        nav_gesture_cfg: MenuNavGestureConfig | None = None,
        palm_cfg: PalmSwitchConfig | None = None,
        scroll_cfg: ScrollDetectorConfig | None = None,
        arbiter_cfg: PalmArbiterConfig | None = None,
    ) -> None:
        self.cfg = nav_gesture_cfg if nav_gesture_cfg is not None else MenuNavGestureConfig()
        self.gesture_cfg = gesture_cfg if gesture_cfg is not None else GestureConfig()
        self.sm_cfg = sm_cfg if sm_cfg is not None else StateMachineConfig()

        # MenuCall v1.2 2-finger downward swipe state machine
        self.menucall = SwipeStateMachine(self.gesture_cfg, self.sm_cfg)

        # Phase 2 C1 pinch detector configured strictly for single CONFIRM (no double-click window!)
        base_at = airtouch_cfg if airtouch_cfg is not None else AirTouchConfig()
        pinch_cfg = AirTouchConfig(**base_at.__dict__)
        pinch_cfg.double_click_enabled = False
        pinch_cfg.dclick_rebound = False
        pinch_cfg.quick_rebound = True
        pinch_cfg.pinch_confirm_ms = 30  # Match sealed Phase 2 Group D responsiveness
        pinch_cfg.pinch_strategy = "open_stance"
        pinch_cfg.stance_arm = "C"
        self.pinch = PinchDetector(pinch_cfg)
        self._pinch_history = PositionRingBuffer()

        # Shared 4-way open-palm directional arbiter (horizontal L/R + vertical U/D)
        # Side-mounted webcam calibration: natural raised open palm tilts 40-65 deg;
        # avoid wrist-angle proxy stealing vertical up/down waves as horizontal PalmSwitch.
        p_cfg = palm_cfg if palm_cfg is not None else PalmSwitchConfig(
            shadow_only=False,
            mirror_x=self.cfg.mirror_x,
        )
        p_cfg.shadow_only = False
        p_cfg.mirror_x = self.cfg.mirror_x

        s_cfg = scroll_cfg if scroll_cfg is not None else ScrollDetectorConfig(
            shadow_only=False,
            mirror_x=self.cfg.mirror_x,
            recenter_strategy=self.cfg.recenter_strategy,
            sao_menu_ticks=1,
            max_upright_tilt_deg=68.0,   # Accommodate natural 40-65 deg side-camera palm tilt
            min_3d_normal_z=0.25,        # Tolerate side-camera 3D perspective foreshortening
            start_deadzone_l=0.12,
            trigger_travel_l=0.50,       # Crisp discrete single-item flick inside SAO menu
            max_horiz_to_vert_ratio=0.78,
            cooldown_ms=340,
        )
        s_cfg.shadow_only = False
        s_cfg.mirror_x = self.cfg.mirror_x

        a_cfg = arbiter_cfg if arbiter_cfg is not None else PalmArbiterConfig(
            start_disp_l=0.15,
            axis_dominance_ratio=1.35,
            tip_dx_weight=0.45,          # Prevent vertical-wave elbow pivot from stealing PalmSwitch
            mcp_ang_per_l_deg=65.0,
            shared_cooldown_after_palm_ms=480,
            shared_cooldown_after_scroll_ms=260 if self.cfg.scroll_mode == "down_only" else 340,
            recenter_strategy=self.cfg.recenter_strategy,
        )
        self.arbiter = PalmDirectionalArbiter(
            palm_cfg=p_cfg,
            scroll_cfg=s_cfg,
            arbiter_cfg=a_cfg,
        )

        self._prev_menu_visible: bool = False
        self._post_open_guard_until_ms: int = 0
        self._suppress_palm_until_ms: int = 0
        self._waiting_pinch_release: bool = False

    def reset_menu_candidates(self, now_ms: int | None = None, *, guard_ms: int = 0) -> None:
        """Clear in-flight menu candidates on mode switch, close, takeover, or interruption."""
        self.pinch.reset()
        self.arbiter.reset_candidates(keep_shared_lock=False)
        self._waiting_pinch_release = False
        if now_ms is not None and guard_ms > 0:
            self._post_open_guard_until_ms = max(self._post_open_guard_until_ms, int(now_ms) + int(guard_ms))

    def step(
        self,
        obs: AirTouchObservation,
        *,
        menu_visible: bool,
        modifiers_pressed: bool = False,
        executor_busy: bool = False,
    ) -> MenuNavGestureStep:
        now = int(obs.timestamp_ms)

        # ---- Menu visibility edge transitions (session isolation at gesture layer) ----
        if menu_visible and not self._prev_menu_visible:
            # Menu just opened -> wipe stale candidates & block residual 2-finger down swipe!
            self.pinch.reset()
            self.arbiter.reset_candidates(keep_shared_lock=False)
            self._waiting_pinch_release = False
            self._post_open_guard_until_ms = now + max(0, int(self.cfg.post_open_guard_ms))
        elif not menu_visible and self._prev_menu_visible:
            # Menu just closed -> clear all menu-internal candidates immediately!
            self.pinch.reset()
            self.arbiter.reset_candidates(keep_shared_lock=False)
            self._waiting_pinch_release = False
        self._prev_menu_visible = bool(menu_visible)

        hand_valid = (
            obs.landmarks_px is not None
            and not obs.hand_swapped
            and not obs.identity_uncertain
            and not obs.handedness_debouncing
            and (not obs.handedness or obs.handedness == "Right")
        )

        # ---- 1. MenuCall 2-finger downward swipe (works both menu hidden & visible) ----
        menucall_triggered = False
        menucall_state = SwipeState.IDLE
        if self.cfg.allow_menucall_toggle:
            lm2 = (
                np.asarray(obs.landmarks_px, dtype=np.float64)[:, :2]
                if (hand_valid and obs.landmarks_px is not None)
                else None
            )
            f_obs = FrameObservation(
                timestamp_ms=now,
                landmarks_px=lm2,
                world_landmarks=obs.world_landmarks if hand_valid else None,
                handedness=obs.handedness if hand_valid else "",
                track_id=int(obs.track_id) if hand_valid else 0,
                hand_swapped=bool(obs.hand_swapped),
                identity_uncertain=bool(obs.identity_uncertain),
                frame_height=int(obs.frame_height),
            )
            sm_res = self.menucall.step(f_obs)
            menucall_triggered = sm_res.trigger is not None
            menucall_state = sm_res.state

        if menucall_triggered:
            self.pinch.reset()
            self.arbiter.reset_candidates(keep_shared_lock=False)
            self._waiting_pinch_release = False
            if menu_visible:
                return MenuNavGestureStep(
                    action=MenuNavAction.CANCEL,
                    candidate_source="MENUCALL",
                    state_label="CANCEL_TRIGGERED",
                    photon_visible=True,
                    photon_active=True,
                    menucall_state=menucall_state,
                )
            return MenuNavGestureStep(
                open_menu_requested=True,
                candidate_source="MENUCALL",
                state_label="OPEN_TRIGGERED",
                photon_visible=True,
                photon_active=True,
                menucall_state=menucall_state,
            )

        # Inside a visible menu, only READY/TRACKING MenuCall preempts (never a 1-frame stray PREPARING
        # that would kill an active open-palm scroll or pinch mid-stroke!).
        menucall_busy = menucall_state in (
            (SwipeState.READY, SwipeState.TRACKING)
            if menu_visible
            else (SwipeState.PREPARING, SwipeState.READY, SwipeState.TRACKING)
        )

        # When SAO menu is hidden, ONLY MenuCall 2-finger swipe is active in MenuNav 2!
        if not menu_visible:
            photon_vis = menucall_state in (SwipeState.PREPARING, SwipeState.READY, SwipeState.TRACKING)
            photon_act = menucall_state in (SwipeState.READY, SwipeState.TRACKING)
            return MenuNavGestureStep(
                candidate_source="MENUCALL" if menucall_busy else "NONE",
                state_label=menucall_state.value,
                photon_visible=photon_vis,
                photon_active=photon_act,
                reject_reason="menu_hidden",
                menucall_state=menucall_state,
            )

        # ---- Menu is visible: guard hand unavailability / loss ----
        if not hand_valid or obs.landmarks_px is None:
            self.pinch.reset()
            self.arbiter.reset_candidates(keep_shared_lock=True)
            self._waiting_pinch_release = False
            reason = (
                "hand_swapped"
                if obs.hand_swapped
                else "identity_uncertain"
                if obs.identity_uncertain
                else "handedness_debouncing"
                if obs.handedness_debouncing
                else "non_right_hand"
                if (obs.handedness and obs.handedness != "Right")
                else "hand_lost"
            )
            return MenuNavGestureStep(
                candidate_source="NONE",
                state_label="HAND_UNAVAILABLE",
                photon_visible=False,
                photon_active=False,
                reject_reason=reason,
                menucall_state=menucall_state,
            )

        # MenuCall 2-finger stance preempts open-palm & pinch inside menu
        if menucall_busy:
            self.pinch.reset()
            self.arbiter.reset_candidates(keep_shared_lock=True)
            return MenuNavGestureStep(
                candidate_source="MENUCALL",
                state_label=menucall_state.value,
                photon_visible=True,
                photon_active=menucall_state in (SwipeState.READY, SwipeState.TRACKING),
                reject_reason="menucall_preempt",
                menucall_state=menucall_state,
            )

        # Post-open residual swipe guard (450ms after menu opens)
        if now < self._post_open_guard_until_ms:
            self.pinch.reset()
            self.arbiter.reset_candidates(keep_shared_lock=False)
            return MenuNavGestureStep(
                candidate_source="NONE",
                state_label="POST_OPEN_GUARD",
                photon_visible=True,
                photon_active=False,
                reject_reason="post_open_guard",
                menucall_state=menucall_state,
            )

        # ---- 2. Extract shared open-palm feature once to cleanly separate 4-finger open palm vs Habit-A pinch ----
        palm_feat = extract_palm_switch_features(
            obs.landmarks_px,
            obs.frame_width,
            self.arbiter.palm.cfg,
            obs.world_landmarks,
        )
        is_open_palm_now = bool(palm_feat.valid and palm_feat.is_open_palm)

        # ---- 3. Compute Pinch C1 state (single CONFIRM, no PRISM, no double-click) ----
        # Guard: Do NOT let a 3-4 finger open palm (Scroll / Left / Right stance) arm PRE_PINCH!
        # Once PinchDetector is already in PRE_PINCH/PINCHED, let it complete or cleanly release.
        scale_l = _compute_palm_scale(obs.landmarks_px)
        palm_xy = _compute_palm_center(obs.landmarks_px)
        pinch_geom = compute_pinch_geometry(
            obs.landmarks_px,
            scale_l,
            world_landmarks=obs.world_landmarks,
        )

        # Check whether an ACTIVE open-palm stroke owns the hand right now.
        # Note: SHARED_RECENTER only guards against open-palm return strokes — it must NOT
        # block the user from curling fingers into Habit-A Pinch to confirm immediately!
        arb_claiming = self.arbiter._winner in (
            ArbiterWinner.PALM_SWITCH,
            ArbiterWinner.SCROLL,
            ArbiterWinner.AMBIGUOUS,
        )
        block_new_pinch_for_open_palm = (
            is_open_palm_now
            and self.pinch.state == PinchState.HOVER
            and not self._waiting_pinch_release
        )

        pinch_res = None
        pinch_busy = False
        if not arb_claiming and not block_new_pinch_for_open_palm:
            pinch_res = self.pinch.update(
                landmarks_px=obs.landmarks_px,
                scale_l=scale_l,
                live_cursor_pos=(0.0, 0.0),
                timestamp_ms=now,
                history=self._pinch_history,
                geom=pinch_geom,
                hand_xy=palm_xy,
            )
            if self._waiting_pinch_release:
                if pinch_res.state == PinchState.HOVER:
                    self._waiting_pinch_release = False

            if pinch_res.clicked:
                if not self._waiting_pinch_release:
                    # Require explicit release if still holding PINCHED; rebound already released!
                    if pinch_res.state == PinchState.PINCHED:
                        self._waiting_pinch_release = True
                    # Extra anti-double-confirm guard & open-palm finger-spread suppression!
                    self.pinch.suppress_until(now + int(self.cfg.post_confirm_reconfirm_guard_ms))
                    self.arbiter.reset_candidates(keep_shared_lock=False)
                    self._suppress_palm_until_ms = max(
                        self._suppress_palm_until_ms,
                        now + int(self.cfg.post_confirm_palm_guard_ms),
                    )
                    return MenuNavGestureStep(
                        action=MenuNavAction.CONFIRM,
                        candidate_source="PINCH",
                        state_label=f"CONFIRM({pinch_res.stance_reason})",
                        photon_visible=True,
                        photon_active=True,
                        pinch_state=pinch_res.state,
                        pinch_ratio=pinch_res.pinch_ratio,
                        menucall_state=menucall_state,
                    )

            pinch_busy = (
                self._waiting_pinch_release
                or pinch_res.state in (PinchState.PRE_PINCH, PinchState.PINCHED)
                or (pinch_res.frozen and pinch_res.stance_reason.startswith("cand:"))
            )
        else:
            # Open-palm stroke owns the hand right now -> clear unconfirmed pinch stance
            if self.pinch.state != PinchState.HOVER or self.pinch._stance_cand_frames > 0:
                self.pinch.reset()

        if pinch_busy:
            self.arbiter.reset_candidates(keep_shared_lock=True)
            return MenuNavGestureStep(
                candidate_source="PINCH",
                state_label=(
                    "PINCH_WAIT_RELEASE"
                    if self._waiting_pinch_release
                    else pinch_res.state.value
                    if pinch_res is not None
                    else "PINCH_BUSY"
                ),
                photon_visible=True,
                photon_active=True,
                reject_reason="pinch_active",
                pinch_state=pinch_res.state if pinch_res is not None else self.pinch.state,
                pinch_ratio=pinch_res.pinch_ratio if pinch_res is not None else pinch_geom.d48,
                menucall_state=menucall_state,
            )

        # Post-confirm finger-spread suppression (blocks open-palm immediately after pinch release)
        if now < self._suppress_palm_until_ms:
            self.arbiter.reset_candidates(keep_shared_lock=False)
            return MenuNavGestureStep(
                candidate_source="PINCH",
                state_label="POST_CONFIRM_PALM_GUARD",
                photon_visible=True,
                photon_active=False,
                reject_reason="post_confirm_palm_guard",
                pinch_state=self.pinch.state,
                pinch_ratio=pinch_geom.d48,
                menucall_state=menucall_state,
            )

        # ---- 3. Shared 4-Way Open-Palm Directional Arbiter (U/D scroll + L/R nav) ----
        arb_res = self.arbiter.step(
            obs,
            menu_visible=True,
            airtouch_active=False,
            menunav_active=True,
            pinch_or_dclick_busy=False,
            menucall_active=False,
            modifiers_pressed=modifiers_pressed,
        )

        nav_action: MenuNavAction | None = None
        cand_src = "NONE"
        state_lbl = "IDLE"

        if arb_res.palm_event == PalmSwitchEvent.ENABLE_CONTROL:
            nav_action = MenuNavAction.RIGHT
            cand_src = "PALM_SWITCH"
            state_lbl = "FIRED:RIGHT"
        elif arb_res.palm_event == PalmSwitchEvent.DISABLE_CONTROL:
            nav_action = MenuNavAction.LEFT
            cand_src = "PALM_SWITCH"
            state_lbl = "FIRED:LEFT"
        elif arb_res.wheel_ticks != 0:
            # ScrollDetector default: hand DOWN -> direction=+1 (wheel_ticks > 0), hand UP -> direction=-1 (wheel_ticks < 0).
            sr_dir = arb_res.scroll_result.direction if arb_res.scroll_result is not None else (1 if arb_res.wheel_ticks > 0 else -1)
            if self.cfg.scroll_mode == "down_only" and sr_dir < 0:
                # Ignore upward return stroke cleanly & unlock recenter so next downward flick fires smoothly!
                self.arbiter.reset_candidates(keep_shared_lock=False)
                cand_src = "SCROLL"
                state_lbl = "UP_IGNORED(DOWN_ONLY)"
            else:
                # In down_only mode, natural hand-down flick cycles DOWN (or UP if invert_menu_scroll=True).
                if self.cfg.scroll_mode == "down_only":
                    is_up_action = bool(self.cfg.invert_menu_scroll)
                else:
                    is_up_action = arb_res.wheel_ticks > 0
                    if self.cfg.invert_menu_scroll:
                        is_up_action = not is_up_action
                nav_action = MenuNavAction.UP if is_up_action else MenuNavAction.DOWN
                cand_src = "SCROLL"
                state_lbl = f"FIRED:{nav_action.value}"
        else:
            if arb_res.winner == ArbiterWinner.SHARED_RECENTER:
                cand_src = "SHARED_RECENTER"
                state_lbl = f"RECENTER({arb_res.cooldown_remaining_ms}ms)"
            elif arb_res.winner == ArbiterWinner.PALM_SWITCH:
                cand_src = "PALM_SWITCH"
                state_lbl = arb_res.palm_result.state.value if arb_res.palm_result else "PALM_TRACKING"
            elif arb_res.winner == ArbiterWinner.SCROLL:
                cand_src = "SCROLL"
                state_lbl = arb_res.scroll_result.state.value if arb_res.scroll_result else "SCROLL_TRACKING"
            elif arb_res.winner == ArbiterWinner.AMBIGUOUS:
                cand_src = "AMBIGUOUS"
                state_lbl = "AMBIGUOUS_45DEG"
            elif arb_res.freeze_cursor:
                cand_src = "OPEN_PALM"
                state_lbl = "PALM_READY"

        # If a navigation action fired from open-palm, reset pinch so palm wave cannot double-trigger confirm
        if nav_action is not None:
            self.pinch.reset()

        photon_act = bool(arb_res.photon_active or nav_action is not None)
        rec_state = (
            f"SHARED_CD({arb_res.cooldown_remaining_ms}ms)"
            if arb_res.winner == ArbiterWinner.SHARED_RECENTER
            else (arb_res.scroll_result.state.value if arb_res.scroll_result is not None else "")
        )
        return MenuNavGestureStep(
            action=nav_action,
            candidate_source=cand_src,
            state_label=state_lbl,
            arbiter_winner=arb_res.winner,
            photon_visible=True,
            photon_active=photon_act,
            reject_reason=arb_res.reject_reason or ("executor_busy" if (executor_busy and nav_action is not None) else ""),
            pinch_state=self.pinch.state,
            pinch_ratio=pinch_geom.d48,
            menucall_state=menucall_state,
            arbiter_result=arb_res,
            palm_dx_l=arb_res.dx_l,
            palm_dy_l=arb_res.dy_l,
            tip_dx_l=palm_feat.tip_dx_l if palm_feat.valid else 0.0,
            mcp_ang_deg=palm_feat.mcp_ang_deg if palm_feat.valid else 0.0,
            palm_nz=palm_feat.nz if (palm_feat.valid and palm_feat.has_3d) else 0.0,
            horiz_proxy=arb_res.horiz_proxy,
            recenter_state=rec_state,
        )
