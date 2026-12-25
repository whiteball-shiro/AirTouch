"""Unit tests for Xilu review upgrades:
1. Per-frame self-normalized dynamic projection + denominator validity (e_ref >= 0.35 L)
   + independent ring (0.65/0.75) & pinky (0.55/0.65) thresholds + auxiliary tip_to_palm guard (1.25 L).
2. Ultraleap-style Hysteresis latch & clean reset on cancel/swap/timeout/re-init.
3. Input Buffer (~150 ms) fast-start recovery & strict barrier clearing.
4. Tracking-stage fist-cancel & severe distortion guards.
5. Shadow Mode dual-algorithm comparison (dynamic vs legacy).
"""

from __future__ import annotations

import numpy as np

from src.config import GestureConfig, StateMachineConfig
from src.gesture import evaluate_pose
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine
from tests.test_state_machine import make_hand


def _obs(ts_ms: int, lm: np.ndarray | None, *, track_id: int = 1, hand_swapped: bool = False) -> FrameObservation:
    return FrameObservation(
        timestamp_ms=ts_ms,
        landmarks_px=lm,
        handedness="Right",
        handedness_score=0.95,
        track_id=track_id,
        hand_swapped=hand_swapped,
    )


def make_custom_hand(
    wrist_xy: tuple[float, float] = (320.0, 280.0),
    scale_l: float = 80.0,
    *,
    ring_proj_frac: float = 0.25,
    pinky_proj_frac: float = 0.20,
    ring_sideways_dx: float = 0.0,
    pinky_sideways_dx: float = 0.0,
    ref_ext_scale: float = 1.0,
    spread_extra_dx: float = 0.0,
) -> np.ndarray:
    """Build a synthetic hand with exact control over ring/pinky axial projection & sideways reach.

    Palm axis u points straight up (0, -1), so upward projection of (tip - mcp) equals -(tip.y - mcp.y).
    """
    pts = make_hand(wrist_xy=wrist_xy, scale_l=scale_l, pose="two_finger")
    L = scale_l

    # Adjust index & middle extension along palm axis (0, -1)
    idx_ext = 0.92 * L * ref_ext_scale
    mid_ext = 1.00 * L * ref_ext_scale
    e_ref = 0.5 * (idx_ext + mid_ext)

    pts[6] = pts[5] + np.array([-spread_extra_dx * 0.35, -idx_ext * 0.38])
    pts[7] = pts[5] + np.array([-spread_extra_dx * 0.70, -idx_ext * 0.72])
    pts[8] = pts[5] + np.array([-spread_extra_dx, -idx_ext])

    pts[10] = pts[9] + np.array([spread_extra_dx * 0.35, -mid_ext * 0.38])
    pts[11] = pts[9] + np.array([spread_extra_dx * 0.70, -mid_ext * 0.72])
    pts[12] = pts[9] + np.array([spread_extra_dx, -mid_ext])

    # Place ring & pinky tips at exact axial projection fraction of e_ref (+ optional sideways reach)
    ring_dy = -ring_proj_frac * e_ref
    pts[14] = pts[13] + np.array([ring_sideways_dx * 0.4, ring_dy * 0.4])
    pts[15] = pts[13] + np.array([ring_sideways_dx * 0.75, ring_dy * 0.75])
    pts[16] = pts[13] + np.array([ring_sideways_dx, ring_dy])

    pinky_dy = -pinky_proj_frac * e_ref
    pts[18] = pts[17] + np.array([pinky_sideways_dx * 0.4, pinky_dy * 0.4])
    pts[19] = pts[17] + np.array([pinky_sideways_dx * 0.75, pinky_dy * 0.75])
    pts[20] = pts[17] + np.array([pinky_sideways_dx, pinky_dy])

    return pts


# ---------- 1. Dynamic projection & denominator validity ----------

def test_dynamic_natural_relaxed_ring_passes_while_3finger_pinky_and_sideways_fail() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic", ring_policy="strict")

    # Natural relaxed two-finger: ring slightly relaxed (0.58 <= 0.65), pinky (0.35 <= 0.55)
    m_relaxed = evaluate_pose(
        make_custom_hand(ring_proj_frac=0.58, pinky_proj_frac=0.35),
        cfg,
        algorithm="dynamic",
    )
    assert m_relaxed.ref_proj_valid is True
    assert m_relaxed.pose_valid is True

    # Three-finger (ring extended ~0.92 > 0.65) -> rejected
    m_3f = evaluate_pose(
        make_custom_hand(ring_proj_frac=0.92, pinky_proj_frac=0.25),
        cfg,
        algorithm="dynamic",
    )
    assert m_3f.pose_valid is False
    assert m_3f.rejection_reason == "无名指未收拢"

    # Pinky-only extended (~0.80 > 0.55) -> rejected
    m_pinky = evaluate_pose(
        make_custom_hand(ring_proj_frac=0.25, pinky_proj_frac=0.80),
        cfg,
        algorithm="dynamic",
    )
    assert m_pinky.pose_valid is False
    assert m_pinky.rejection_reason == "小指未收拢"

    # Sideways-extended ring finger (axial proj ~ 0.05 <= 0.65, BUT tip_to_palm > 1.25 L) -> caught by aux guard!
    m_side = evaluate_pose(
        make_custom_hand(ring_proj_frac=0.05, pinky_proj_frac=0.20, ring_sideways_dx=1.20 * 80.0),
        cfg,
        algorithm="dynamic",
    )
    assert m_side.ring_proj_ratio < 0.20
    assert m_side.ring_tip_to_palm_ratio > 1.25
    assert m_side.pose_valid is False
    assert m_side.rejection_reason == "无名指侧向伸出"


def test_denominator_validity_rejects_tiny_e_ref() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic", min_ref_proj_ratio=0.35)
    # Heavily pitched hand where index/middle axial projection e_ref = 0.25 L < 0.35 L
    lm = make_custom_hand(ref_ext_scale=0.25, ring_proj_frac=0.2, pinky_proj_frac=0.2)
    # Keep index/middle angles straight while shortening their projection along u
    m = evaluate_pose(lm, cfg, algorithm="dynamic")
    assert m.ref_proj_valid is False
    assert m.pose_valid is False


# ---------- 2. Ultraleap-style Hysteresis ----------

def test_hysteresis_enter_exit_and_clean_reset() -> None:
    cfg = GestureConfig(
        pose_algorithm="dynamic",
        ring_policy="strict",
        ring_enter_proj_ratio=0.65,
        ring_exit_proj_ratio=0.75,
        pinky_enter_proj_ratio=0.55,
        pinky_exit_proj_ratio=0.65,
    )
    sm = SwipeStateMachine(cfg, StateMachineConfig(), algorithm="dynamic")

    # Ring at 0.70 (between enter 0.65 and exit 0.75) CANNOT enter from IDLE
    res0 = sm.step(_obs(0, make_custom_hand(ring_proj_frac=0.70, pinky_proj_frac=0.30)))
    assert sm.state == SwipeState.IDLE
    assert sm.pose_latched is False
    assert res0.hysteresis_latched is False

    # Ring at 0.55 (<= 0.65) enters PREPARING and engages Hysteresis latch
    res1 = sm.step(_obs(40, make_custom_hand(ring_proj_frac=0.55, pinky_proj_frac=0.40)))
    assert sm.state == SwipeState.PREPARING
    assert sm.pose_latched is True
    assert res1.hysteresis_latched is True

    # While latched, ring drifting to 0.72 (<= 0.75) & pinky to 0.60 (<= 0.65) STAYS valid without flickering!
    for t in (80, 120, 160):
        res_hold = sm.step(_obs(t, make_custom_hand(ring_proj_frac=0.72, pinky_proj_frac=0.60)))
        assert res_hold.metrics is not None and res_hold.metrics.pose_valid is True
        assert sm.pose_latched is True
    assert sm.state == SwipeState.READY

    # Exceeding exit threshold (ring = 0.80 > 0.75) breaks pose AND clears Hysteresis latch!
    sm.step(_obs(200, make_custom_hand(ring_proj_frac=0.80, pinky_proj_frac=0.40)))
    assert sm.state == SwipeState.WAIT_RELEASE
    assert sm.pose_latched is False

    # Verify reset_and_wait_release also clears latch
    sm2 = SwipeStateMachine(cfg, StateMachineConfig(), algorithm="dynamic")
    sm2.step(_obs(0, make_custom_hand(ring_proj_frac=0.50, pinky_proj_frac=0.30)))
    assert sm2.pose_latched is True
    sm2.reset_and_wait_release("test reset", now_ms=40)
    assert sm2.pose_latched is False


# ---------- 3. Input Buffer barriers ----------

def test_input_buffer_never_crosses_invalid_pose_or_hand_swap() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic")
    sm = SwipeStateMachine(cfg, StateMachineConfig(), algorithm="dynamic")

    # Frame 0: valid pose high up (y=180)
    sm.step(_obs(0, make_custom_hand((320.0, 180.0), ring_proj_frac=0.35), track_id=1))
    assert sm.state == SwipeState.PREPARING

    # Frame 40: explicit invalid pose (V-sign) -> MUST clear Input Buffer!
    sm.step(_obs(40, make_hand((320.0, 210.0), pose="v_sign"), track_id=1))
    assert sm.state == SwipeState.IDLE
    assert len(sm._input_buffer) == 0

    # Frame 80..200: valid pose lower down at y=250 (stationary) -> MUST NOT backtrack to y=180 and trigger!
    for t in (80, 120, 160, 200):
        res = sm.step(_obs(t, make_custom_hand((320.0, 250.0), ring_proj_frac=0.35), track_id=1))
        assert res.trigger is None
    assert sm.state == SwipeState.READY


# ---------- 4. Tracking-stage fist cancel & distortion guards ----------

def test_tracking_cancels_on_intentional_fist_and_severe_distortion() -> None:
    cfg = GestureConfig(
        pose_algorithm="dynamic",
        tracking_mode="standard",
        tracking_fist_cancel_enabled=True,
    )

    # A) Intentional fist mid-tracking
    sm_fist = SwipeStateMachine(cfg, StateMachineConfig(), algorithm="dynamic")
    t = 0
    for _ in range(4):
        sm_fist.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    # Start moving down into TRACKING
    sm_fist.step(_obs(t, make_custom_hand((320.0, 205.0), scale_l=80.0)))
    assert sm_fist.state == SwipeState.TRACKING
    t += 40

    # Clench tight fist (angles < 75 deg and tips tucked < 0.55 L)
    fist_lm = make_hand((320.0, 225.0), scale_l=80.0, pose="fist")
    palm_c = 0.5 * (fist_lm[0] + fist_lm[9])
    for tip in (8, 12):
        fist_lm[tip] = palm_c + np.array([0.0, 10.0])  # tucked deep into palm (< 0.55 L)
    res_fist = sm_fist.step(_obs(t, fist_lm))
    assert res_fist.trigger is None
    assert sm_fist.state == SwipeState.WAIT_RELEASE
    assert "握拳" in sm_fist.last_rejection_reason

    # B) Severe scale expansion distortion mid-tracking (L explodes to 200px > 2.20 * 80)
    sm_dist = SwipeStateMachine(cfg, StateMachineConfig(), algorithm="dynamic")
    t = 0
    for _ in range(4):
        sm_dist.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    sm_dist.step(_obs(t, make_custom_hand((320.0, 205.0), scale_l=80.0)))
    assert sm_dist.state == SwipeState.TRACKING
    t += 40
    res_dist = sm_dist.step(_obs(t, make_custom_hand((320.0, 230.0), scale_l=200.0)))
    assert res_dist.trigger is None
    assert sm_dist.state == SwipeState.WAIT_RELEASE
    assert "失真" in sm_dist.last_rejection_reason


# ---------- 5. Shadow Mode dual-algorithm comparison ----------

def test_shadow_mode_dynamic_succeeds_where_static_legacy_rejects_relaxed_ring() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic", shadow_mode=True)
    sm_cfg = StateMachineConfig()

    primary = SwipeStateMachine(cfg, sm_cfg, algorithm="dynamic")
    shadow = SwipeStateMachine(cfg, sm_cfg, algorithm="legacy")

    # Relaxed ring at proj_frac=0.58 -> tip_to_palm ~ 1.07 L (passes dynamic <=0.65 & aux<=1.25,
    # while legacy static threshold <=1.00 rejects it!)
    t = 0
    for _ in range(4):
        lm = make_custom_hand((320.0, 180.0), scale_l=80.0, ring_proj_frac=0.58, pinky_proj_frac=0.30)
        lm[16] = lm[13] + np.array([15.0, -0.55 * 80.0])  # keep ring_proj ~0.55 while tip_to_palm ~1.06 L
        primary.step(_obs(t, lm))
        shadow.step(_obs(t, lm))
        t += 40

    primary_triggers = 0
    shadow_triggers = 0
    for i in range(1, 6):
        lm = make_custom_hand((320.0, 180.0 + i * 16.0), scale_l=80.0, ring_proj_frac=0.58, pinky_proj_frac=0.30)
        lm[16] = lm[13] + np.array([15.0, -0.55 * 80.0])
        rp = primary.step(_obs(t, lm))
        rs = shadow.step(_obs(t, lm))
        if rp.trigger:
            primary_triggers += 1
        if rs.trigger:
            shadow_triggers += 1
        t += 40

    assert primary_triggers == 1
    assert shadow_triggers == 0
