"""Unit tests for MenuCall v1.2 Sword-Skill 'Strict Entry, Free Exit' (严进随便出).

Verifies:
- Strict entry still rejects V-sign, 3-finger, open palm, single-finger, and fist.
- Free exit completes downward stroke even when fingers open/blur/curl mid-tracking.
- Time-aware single-frame anomaly jump & scale explosion freeze instead of instant-cancel,
  never corrupting dy, while persistent anomalies (> 120ms) cancel cleanly.
- Cumulative 0.20L reversal tolerance ignores tiny 0.10L jitter and cancels on > 0.20L pullback.
- Multi-anchor telemetry (P_tip, P_mcp, P_wrist) and near-bottom-edge clip telemetry record accurately.
"""

from __future__ import annotations

import numpy as np

from src.config import GestureConfig, StateMachineConfig
from src.gesture import evaluate_pose
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine
from tests.test_dynamic_hysteresis_buffer import make_custom_hand
from tests.test_state_machine import make_hand


def _obs(ts_ms: int, lm: np.ndarray | None, *, frame_height: int = 480) -> FrameObservation:
    return FrameObservation(
        timestamp_ms=ts_ms,
        landmarks_px=lm,
        handedness="Right",
        handedness_score=0.96,
        track_id=1,
        frame_height=frame_height,
    )


def test_free_exit_keeps_strict_entry_and_tolerates_mid_tracking_pose_break() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic", ring_policy="veto_straight_3f", tracking_mode="free_exit")
    sm = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")

    # 1. Invalid poses CANNOT enter PREPARING
    for bad_lm in (
        make_hand(pose="v_sign"),
        make_hand(pose="open_palm"),
        make_hand(pose="fist"),
        make_hand(pose="single_finger"),
        make_custom_hand(ring_proj_frac=0.95, pinky_proj_frac=0.25),  # straight 3-finger
    ):
        sm.step(_obs(0, bad_lm))
        assert sm.state == SwipeState.IDLE

    # 2. Valid strict entry -> READY -> TRACKING
    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0, ring_proj_frac=0.35)))
        t += 40
    assert sm.state == SwipeState.READY

    # Cross 0.12L into TRACKING
    sm.step(_obs(t, make_custom_hand((320.0, 200.0), scale_l=80.0, ring_proj_frac=0.35)))
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Mid-tracking: fingers open into an open palm / wide V-sign during fast downward motion ->
    # free_exit STILL completes cleanly!
    triggers = []
    for y in (225.0, 250.0, 275.0):
        res = sm.step(_obs(t, make_hand((320.0, y), scale_l=80.0, pose="open_palm")))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40

    assert len(triggers) == 1
    assert triggers[0].tracking_mode == "free_exit"
    assert triggers[0].telemetry.dy_tip_ratio >= 0.70
    assert triggers[0].telemetry.dy_mcp_ratio > 0.50
    assert triggers[0].telemetry.dy_wrist_ratio > 0.50


def test_free_exit_single_frame_anomaly_freezes_and_recovers_while_persistent_cancels() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic", tracking_mode="free_exit")
    sm = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")

    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    sm.step(_obs(t, make_custom_hand((320.0, 205.0), scale_l=80.0)))
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Inject 1-frame wild jump anomaly (+350px in 40ms -> > 4.3 L!)
    # MUST freeze without corrupting dy or triggering prematurely!
    res_anom = sm.step(_obs(t, make_custom_hand((320.0, 555.0), scale_l=80.0)))
    assert res_anom.trigger is None
    assert sm.state == SwipeState.TRACKING
    assert res_anom.frozen is True
    assert res_anom.telemetry.anomaly_frames_frozen == 1
    t += 40

    # Next clean frame recovers smoothly and completes swipe
    triggers = []
    for y in (235.0, 265.0):
        res = sm.step(_obs(t, make_custom_hand((320.0, y), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40
    assert len(triggers) == 1
    assert triggers[0].telemetry.anomaly_frames_frozen == 1

    # Persistent scale distortion (> 120ms) MUST cancel cleanly
    sm2 = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")
    t = 0
    for _ in range(4):
        sm2.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    sm2.step(_obs(t, make_custom_hand((320.0, 205.0), scale_l=80.0)))
    t += 40
    for _ in range(5):  # 200ms > 120ms
        sm2.step(_obs(t, make_custom_hand((320.0, 220.0), scale_l=210.0)))  # > 2.2 * 80
        t += 40
    assert sm2.state == SwipeState.WAIT_RELEASE
    assert "异常" in sm2.last_rejection_reason


def test_cumulative_reversal_tolerance_and_near_bottom_edge_clip_telemetry() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic", tracking_mode="free_exit")
    sm = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")

    # Small 0.10L upward bounce mid-swipe does NOT cancel; continuing down succeeds!
    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    sm.step(_obs(t, make_custom_hand((320.0, 210.0), scale_l=80.0)))  # dy = 30
    t += 40
    sm.step(_obs(t, make_custom_hand((320.0, 202.0), scale_l=80.0)))  # bounce back 8px (0.10L < 0.20L)
    assert sm.state == SwipeState.TRACKING
    t += 40
    res_fin = sm.step(_obs(t, make_custom_hand((320.0, 255.0), scale_l=80.0)))
    assert res_fin.trigger is not None

    # Near bottom edge loss flags near_edge_clip=True
    sm_edge = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")
    t = 0
    # Position hand so P_tip (wrist.y - ~155px) starts near y=430 on 480p frame
    for _ in range(4):
        sm_edge.step(_obs(t, make_custom_hand((320.0, 585.0), scale_l=80.0), frame_height=480))
        t += 40
    sm_edge.step(_obs(t, make_custom_hand((320.0, 610.0), scale_l=80.0), frame_height=480))  # P_tip ~ 455 (< 35px from 480!)
    assert sm_edge.state == SwipeState.TRACKING
    t += 40
    last_res = None
    for _ in range(5):  # disappear off bottom edge > 120ms
        last_res = sm_edge.step(_obs(t, None, frame_height=480))
        t += 40
    assert sm_edge.state == SwipeState.WAIT_RELEASE
    assert last_res is not None
    assert last_res.telemetry.near_edge_clip is True
    assert "底边截断" in sm_edge.last_rejection_reason


def test_relaxed_bent_index_middle_accepted_while_fist_rejected() -> None:
    cfg = GestureConfig()
    # Slightly bent index & middle (~115 deg at PIP, tip still clearly extended above palm)
    lm = make_hand((320.0, 260.0), scale_l=80.0, pose="two_finger")
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12)):
        lm[pip] = lm[mcp] + np.array([0.0, -28.0])
        lm[dip] = lm[pip] + np.array([18.0, -10.0])  # ~119 deg PIP angle (natural comfortable bend)
        lm[tip] = lm[dip] + np.array([14.0, -6.0])
    m_bent = evaluate_pose(lm, cfg)
    assert 105.0 <= m_bent.index_angle_deg <= 130.0
    assert m_bent.pose_valid is True

    m_fist = evaluate_pose(make_hand((320.0, 260.0), scale_l=80.0, pose="fist"), cfg)
    assert m_fist.pose_valid is False


def test_free_exit_ready_coyote_grace_catches_early_bend_downward_flick() -> None:
    cfg = GestureConfig(tracking_mode="free_exit")
    sm = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")
    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    assert sm.state == SwipeState.READY

    # Frame 1 of downward flick: fingers bend forward so pose breaks while dy is only +5px (< 0.12L)
    bent_onset = make_hand((320.0, 105.0), scale_l=80.0, pose="fist")
    # Place fingertips at P0.y + 5px while e_ref < 0
    p0_y = float(sm._p0[1])
    bent_onset[8] = np.array([315.0, p0_y + 5.0])
    bent_onset[12] = np.array([325.0, p0_y + 5.0])
    sm.step(_obs(t, bent_onset))
    assert sm.state == SwipeState.READY  # Held by 80ms Coyote grace!
    t += 40

    # Frame 2..4: fingertips sweep smoothly downward -> enters TRACKING and triggers!
    triggers = []
    for dy_step in (24.0, 48.0, 72.0):
        frame = bent_onset.copy()
        frame[8] = np.array([315.0, p0_y + dy_step])
        frame[12] = np.array([325.0, p0_y + dy_step])
        res = sm.step(_obs(t, frame))
        if res.trigger is not None:
            triggers.append(res.trigger)
        t += 40
    assert len(triggers) == 1

    # Negative check: staying curled in place > 80ms in READY still cancels cleanly
    sm2 = SwipeStateMachine(cfg, StateMachineConfig(), tracking_mode="free_exit")
    t = 0
    for _ in range(4):
        sm2.step(_obs(t, make_custom_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    assert sm2.state == SwipeState.READY
    for _ in range(4):  # 120ms > 80ms grace with dy=0
        sm2.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0, pose="fist")))
        t += 40
    assert sm2.state == SwipeState.WAIT_RELEASE
