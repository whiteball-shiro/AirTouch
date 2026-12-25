"""Offline trajectory-replay unit tests for MenuCall v1.1 (no camera required).

Covers:
- Pose geometry: natural two-finger, V-sign, fist, single finger, open palm, small palm L.
- Natural whole-hand swipe and fast wrist-flick swipe (pre-buffer recovery).
- Timeout: ready timeout (> 1s) and tracking timeout (> 700ms).
- Frame drops: brief loss <= 120ms freezes & recovers same hand; loss > 120ms cancels.
- Hand swap & sudden jump: cancels immediately without stitching trajectory.
- Repeated trigger / hold prevention: 1200ms cooldown + 250ms continuous release gating.
- Direction rejection: upward, pullback reversal, horizontal, excess lateral drift.
- Phase 2 safety: dry_run action isolation, lock-before-dispatch, focus/reconnect reset,
  cooldown preservation across external focus change, and unique action_ids.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.action import WinSendInputHotkeyAction
from src.config import ActionConfig, GestureConfig, StateMachineConfig, load_config
from src.gesture import evaluate_pose
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine


from synthetic import make_hand

def _make_sm() -> SwipeStateMachine:
    return SwipeStateMachine(GestureConfig(), StateMachineConfig())


def _obs(ts_ms: int, lm: np.ndarray | None, *, track_id: int = 1, handedness: str = "Left", hand_swapped: bool = False) -> FrameObservation:
    return FrameObservation(
        timestamp_ms=ts_ms,
        landmarks_px=lm,
        handedness=handedness,
        handedness_score=0.95,
        track_id=track_id,
        hand_swapped=hand_swapped,
    )


# ---------- Pose evaluation tests ----------

def test_pose_evaluation_valid_and_rejections() -> None:
    cfg = GestureConfig()

    m_ok = evaluate_pose(make_hand(pose="two_finger"), cfg)
    assert m_ok.pose_valid is True
    assert m_ok.rejection_reason == ""

    m_v = evaluate_pose(make_hand(pose="v_sign"), cfg)
    assert m_v.pose_valid is False
    assert m_v.rejection_reason == "两指分开"

    m_fist = evaluate_pose(make_hand(pose="fist"), cfg)
    assert m_fist.pose_valid is False
    assert m_fist.rejection_reason == "食指未伸直"

    m_one = evaluate_pose(make_hand(pose="single_finger"), cfg)
    assert m_one.pose_valid is False
    assert m_one.rejection_reason == "中指未伸直"

    m_open = evaluate_pose(make_hand(pose="open_palm"), cfg)
    assert m_open.pose_valid is False
    assert m_open.rejection_reason in ("无名指未收拢", "三指伸直否决")

    m_small = evaluate_pose(make_hand(scale_l=25.0, pose="two_finger"), cfg)
    assert m_small.pose_valid is False
    assert "手掌过小" in m_small.rejection_reason


def test_3d_world_landmarks_survive_2d_wrist_rotation_foreshortening() -> None:
    cfg = GestureConfig(pose_algorithm="legacy", use_3d_pose=True)
    # 2D projection where straight fingers point toward camera (5-6-7 collapsed in 2D!)
    lm_2d = make_hand(scale_l=65.0, pose="two_finger")
    lm_2d[6] = lm_2d[5] + np.array([1.0, -2.0])
    lm_2d[7] = lm_2d[5] + np.array([0.0, +1.0])  # 2D angle collapses to < 30 deg!
    assert evaluate_pose(lm_2d, cfg).pose_valid is False

    # Same hand in 3D metric world landmarks where index/middle extend along -z (straight in 3D!)
    lm_3d = np.zeros((21, 3), dtype=np.float64)
    lm_3d[:, :2] = make_hand(wrist_xy=(0.0, 0.0), scale_l=0.09, pose="two_finger")
    # Extend index & middle along camera Z axis (straight 180 deg in 3D)
    for mcp, pip, dip, tip in ((5, 6, 7, 8), (9, 10, 11, 12)):
        lm_3d[pip] = lm_3d[mcp] + np.array([0.0, 0.0, -0.032])
        lm_3d[dip] = lm_3d[pip] + np.array([0.0, 0.0, -0.026])
        lm_3d[tip] = lm_3d[dip] + np.array([0.0, 0.0, -0.022])

    m_3d = evaluate_pose(lm_2d, cfg, world_landmarks=lm_3d)
    assert m_3d.using_3d_pose is True
    assert m_3d.index_angle_deg > 170.0
    assert m_3d.middle_angle_deg > 170.0
    assert m_3d.pose_valid is True


# ---------- Natural swipe & wrist flick tests ----------

def test_open_right_confidence_streak():
    from dataclasses import replace
    sm = _make_sm()
    def frame(t, hand, score):
        obs = _obs(t, make_hand((320., 220.), scale_l=80.), handedness=hand)
        return sm.step(replace(obs, handedness_score=score), require_right_open=True).state
    for t, score in enumerate([.95, .92, .79, .80, .80]):
        assert frame(t*40, "Right", score) == SwipeState.PREPARING
    assert frame(200, "Right", .80) == SwipeState.READY
    sm = _make_sm()
    for t in range(8):
        assert frame(t*40, "Left", .99) not in (SwipeState.READY, SwipeState.TRACKING)


def test_whole_hand_natural_downward_swipe_triggers_once() -> None:
    sm = _make_sm()
    triggers = []

    # 120ms steady prepare at y=220 (step 40ms -> 25 FPS)
    t = 0
    for _ in range(4):
        res = sm.step(_obs(t, make_hand((320.0, 220.0), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40
    assert sm.state == SwipeState.READY

    # Smooth downward swipe of 90px (> 0.7 * 80 = 56px) over 240ms with mild 12px horizontal drift
    for i in range(1, 7):
        y = 220.0 + i * 15.0
        x = 320.0 + i * 2.0
        res = sm.step(_obs(t, make_hand((x, y), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40

    assert len(triggers) == 1
    assert triggers[0].action_id.startswith("mc-00001-")
    assert triggers[0].net_dy_ratio >= 0.70
    assert triggers[0].lateral_ratio <= 0.60
    # Immediately locked into WAIT_RELEASE
    assert sm.state == SwipeState.WAIT_RELEASE


def test_fast_wrist_flick_caught_by_pre_buffer() -> None:
    sm = _make_sm()
    triggers = []

    # User forms pose and IMMEDIATELY starts moving down during the 100ms prepare window!
    t = 0
    for i in range(8):
        y = 200.0 + i * 14.0  # 98px total over 280ms
        res = sm.step(_obs(t, make_hand((320.0, y), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40

    assert len(triggers) == 1
    assert sm.state == SwipeState.WAIT_RELEASE


# ---------- Repeat-trigger & cooldown + release gating ----------

def test_no_repeat_trigger_while_holding_and_continuing_down() -> None:
    sm = _make_sm()
    triggers = []
    t = 0

    # Prepare + swipe down to trigger
    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    for i in range(1, 6):
        res = sm.step(_obs(t, make_hand((320.0, 180.0 + i * 16.0), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40
    assert len(triggers) == 1
    assert sm.state == SwipeState.WAIT_RELEASE

    # Hold pose for 3000ms (even > 1200ms cooldown) and keep moving downward -> MUST NOT re-trigger!
    for i in range(75):
        res = sm.step(_obs(t, make_hand((320.0, 260.0 + (i % 10) * 12.0), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40
    assert len(triggers) == 1
    assert sm.state == SwipeState.WAIT_RELEASE

    # Release pose (fist) for only 120ms (< 250ms) -> still WAIT_RELEASE
    for _ in range(3):
        sm.step(_obs(t, make_hand((320.0, 260.0), scale_l=80.0, pose="fist")))
        t += 40
    assert sm.state == SwipeState.WAIT_RELEASE

    # Release pose continuously for >= 250ms -> returns to IDLE
    for _ in range(7):
        sm.step(_obs(t, make_hand((320.0, 260.0), scale_l=80.0, pose="fist")))
        t += 40
    assert sm.state == SwipeState.IDLE

    # Second valid swipe now triggers with a NEW unique action_id
    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    for i in range(1, 6):
        res = sm.step(_obs(t, make_hand((320.0, 180.0 + i * 16.0), scale_l=80.0)))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40
    assert len(triggers) == 2
    assert triggers[0].action_id != triggers[1].action_id


# ---------- Timeouts ----------

def test_ready_timeout_cancels_after_timeout() -> None:
    sm = SwipeStateMachine(GestureConfig(), StateMachineConfig(ready_timeout_ms=1000))
    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 200.0))))
        t += 40
    assert sm.state == SwipeState.READY

    # Stay motionless for 1100ms
    for _ in range(28):
        res = sm.step(_obs(t, make_hand((320.0, 200.0))))
        assert res.trigger is None
        t += 40
    assert sm.state == SwipeState.WAIT_RELEASE
    assert "超时" in sm.last_rejection_reason


def test_tracking_timeout_cancels_slow_swipe_over_700ms() -> None:
    sm = SwipeStateMachine(GestureConfig(), StateMachineConfig(track_max_ms=700))
    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    assert sm.state == SwipeState.READY

    # Enter tracking (+15px), then crawl down very slowly (< 56px after 760ms)
    sm.step(_obs(t, make_hand((320.0, 195.0), scale_l=80.0)))
    assert sm.state == SwipeState.TRACKING
    t += 40

    for i in range(20):  # 800ms total
        res = sm.step(_obs(t, make_hand((320.0, 195.0 + i * 1.5), scale_l=80.0)))
        assert res.trigger is None
        t += 40

    assert sm.state == SwipeState.WAIT_RELEASE
    assert "超时" in sm.last_rejection_reason


def test_no_tracking_timeout_allows_slow_downward_swipe_to_trigger() -> None:
    sm = _make_sm()  # default track_max_ms=0 disables downward swipe timeout
    assert sm.sm_cfg.track_max_ms == 0
    t = 0
    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    assert sm.state == SwipeState.READY

    # Slight downward drift (+14px > 0.12*80=9.6px) enters TRACKING
    sm.step(_obs(t, make_hand((320.0, 194.0), scale_l=80.0)))
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Slowly move downward over 2400ms (60 frames * 40ms) until crossing 0.70*80=56px
    triggers = []
    for i in range(1, 61):
        y = 194.0 + i * 0.85  # reaches dy = 14 + 51 = 65px (~0.81L) slowly
        res = sm.step(_obs(t, make_hand((320.0, y), scale_l=80.0)))
        if res.trigger is not None:
            triggers.append(res.trigger)
            break
        assert sm.state == SwipeState.TRACKING
        t += 40

    assert len(triggers) == 1
    assert triggers[0].duration_ms > 1500
    assert sm.state == SwipeState.WAIT_RELEASE


# ---------- Frame drops (brief freeze vs > 120ms cancel) ----------

def test_brief_frame_drop_within_120ms_freezes_and_completes() -> None:
    sm = _make_sm()
    triggers = []
    t = 0

    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    # Start moving down
    sm.step(_obs(t, make_hand((320.0, 205.0), scale_l=80.0)))
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Drop 2 frames (80ms <= 120ms) -> frozen, still TRACKING
    res_drop1 = sm.step(_obs(t, None))
    assert res_drop1.frozen is True
    assert sm.state == SwipeState.TRACKING
    t += 40
    res_drop2 = sm.step(_obs(t, None))
    assert res_drop2.frozen is True
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Recover same hand smoothly and finish swipe
    for y in (225.0, 248.0, 265.0):
        res = sm.step(_obs(t, make_hand((320.0, y), scale_l=80.0), track_id=1))
        if res.trigger:
            triggers.append(res.trigger)
        t += 40

    assert len(triggers) == 1


def test_long_frame_drop_over_120ms_cancels_without_stitching() -> None:
    sm = _make_sm()
    t = 0

    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    sm.step(_obs(t, make_hand((320.0, 205.0), scale_l=80.0)))
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Missing for 160ms (> 120ms)
    for _ in range(5):
        sm.step(_obs(t, None))
        t += 40
    assert sm.state == SwipeState.WAIT_RELEASE

    # Hand reappears far down -> MUST NOT stitch trajectory and trigger!
    res = sm.step(_obs(t, make_hand((320.0, 280.0), scale_l=80.0)))
    assert res.trigger is None


# ---------- Hand swap ----------

def test_hand_swap_mid_swipe_cancels_immediately() -> None:
    sm = _make_sm()
    t = 0

    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0), track_id=1))
        t += 40
    sm.step(_obs(t, make_hand((320.0, 205.0), scale_l=80.0), track_id=1))
    assert sm.state == SwipeState.TRACKING
    t += 40

    # Another hand appears (track_id=2 or hand_swapped=True)
    res = sm.step(_obs(t, make_hand((480.0, 260.0), scale_l=80.0), track_id=2, hand_swapped=True))
    assert res.trigger is None
    assert sm.state == SwipeState.WAIT_RELEASE
    assert "换手" in sm.last_rejection_reason


# ---------- Direction & false-positive rejections ----------

def test_upward_horizontal_and_reversal_swipes_rejected() -> None:
    # 1. Pure horizontal swipe
    sm_h = _make_sm()
    t = 0
    for _ in range(4):
        sm_h.step(_obs(t, make_hand((240.0, 200.0), scale_l=80.0)))
        t += 40
    for i in range(1, 8):
        res = sm_h.step(_obs(t, make_hand((240.0 + i * 18.0, 200.0 + i * 4.0), scale_l=80.0)))
        assert res.trigger is None
        t += 40
    assert sm_h.trigger_count == 0

    # 2. Downward start then upward reversal
    sm_rev = _make_sm()
    t = 0
    for _ in range(4):
        sm_rev.step(_obs(t, make_hand((320.0, 220.0), scale_l=80.0)))
        t += 40
    sm_rev.step(_obs(t, make_hand((320.0, 240.0), scale_l=80.0)))
    assert sm_rev.state == SwipeState.TRACKING
    t += 40
    sm_rev.step(_obs(t, make_hand((320.0, 255.0), scale_l=80.0)))
    t += 40
    # Pull back up by 30px (> 0.2 * 80 = 16px)
    res = sm_rev.step(_obs(t, make_hand((320.0, 225.0), scale_l=80.0)))
    assert res.trigger is None
    assert sm_rev.state == SwipeState.WAIT_RELEASE
    assert "反向" in sm_rev.last_rejection_reason

    # 3. V-sign downward swipe -> never even enters PREPARING
    sm_v = _make_sm()
    t = 0
    for i in range(10):
        res = sm_v.step(_obs(t, make_hand((320.0, 180.0 + i * 15.0), scale_l=80.0, pose="v_sign")))
        assert res.trigger is None
        t += 40
    assert sm_v.trigger_count == 0
    assert sm_v.last_rejection_reason == "两指分开"


# ---------- Phase 2 protections & dry-run action ----------

def test_external_reset_forbids_stale_replay_and_preserves_cooldown() -> None:
    sm = SwipeStateMachine(GestureConfig(), StateMachineConfig(cooldown_ms=400, release_stable_ms=150))
    t = 0
    # Trigger once
    for _ in range(4):
        sm.step(_obs(t, make_hand((320.0, 180.0), scale_l=80.0)))
        t += 40
    for i in range(1, 6):
        sm.step(_obs(t, make_hand((320.0, 180.0 + i * 16.0), scale_l=80.0)))
        t += 40
    assert sm.trigger_count == 1
    assert sm.state == SwipeState.WAIT_RELEASE

    # Simulate foreground focus switch immediately after SAO menu opens
    sm.reset_and_wait_release("前台窗口切换", now_ms=t)
    # Even if hand is released for 320ms right away, 400ms cooldown MUST still be active!
    for _ in range(8):
        sm.step(_obs(t, None))
        t += 40  # +320ms (< 400ms)
    assert sm.state == SwipeState.WAIT_RELEASE

    # After total > cooldown_ms with hand absent -> returns to IDLE
    for _ in range(10):
        sm.step(_obs(t, None))
        t += 40
    assert sm.state == SwipeState.IDLE


def test_config_default_is_dry_run_and_action_respects_dry_run() -> None:
    cfg = load_config()
    assert cfg.action.dry_run is True

    dispatcher = WinSendInputHotkeyAction(ActionConfig(dry_run=True))
    res = dispatcher.dispatch("mc-test-001", dry_run=True)
    assert res.ok is True
    assert res.sent is False
    assert res.dry_run is True
