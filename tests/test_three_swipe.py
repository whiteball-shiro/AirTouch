"""DSH-012 offline synthetic regression for route_c.three_swipe.ThreeSwipe.

No camera, tracker, host, service, network or desktop input. Landmarks are
built in memory from tests/test_state_machine.py::make_hand with the ring
finger extended, then driven through the same FrameObservation/step API as
the original SwipeStateMachine.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.gesture import evaluate_pose  # noqa: E402
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine  # noqa: E402
from test_state_machine import make_hand  # noqa: E402
from route_c.three_swipe import ThreeSwipe  # noqa: E402


CFG = load_config()
SCALE = 80.0
DT = 40
RIGHT = "Right"


def make_three_finger_hand(
    wrist_xy: tuple[float, float] = (320.0, 220.0),
    scale_l: float = SCALE,
) -> np.ndarray:
    """Right-hand 21x2 landmarks: index+middle+ring straight together, pinky curled.

    Start from the proven two-finger synthetic hand (index/middle extended,
    ring/pinky curled), then extend ring MCP13->14->15->16 along the palm
    direction with the same slight inward tilt as the other two fingers.
    """
    pts = make_hand(wrist_xy=wrist_xy, scale_l=scale_l, pose="two_finger").copy()
    L = scale_l
    mcp = pts[13].copy()
    pts[14] = mcp + np.array([0.030 * L, -0.350 * L])
    pts[15] = pts[14] + np.array([0.030 * L, -0.300 * L])
    pts[16] = pts[15] + np.array([0.030 * L, -0.260 * L])
    return pts


def obs(t_ms: int, landmarks, *, track_id: int = 1, handedness: str = RIGHT) -> FrameObservation:
    return FrameObservation(
        timestamp_ms=t_ms,
        landmarks_px=landmarks,
        handedness=handedness,
        handedness_score=0.95,
        track_id=track_id,
    )


def pose_two(p):
    x, y = p
    return make_hand(wrist_xy=(x, y), scale_l=SCALE, pose="two_finger")


def pose_three(p):
    x, y = p
    return make_three_finger_hand(wrist_xy=(x, y), scale_l=SCALE)


def pose_open(p):
    x, y = p
    return make_hand(wrist_xy=(x, y), scale_l=SCALE, pose="open_palm")


PREPARE = [(320.0, 220.0)] * 4
# Smooth downward path > 0.7*L with mild horizontal drift.
DOWN = [(320.0 + i * 2.0, 220.0 + i * 15.0) for i in range(1, 7)]


def drive(sm, pose_fn, points, *, start_t: int = 0, track_id: int = 1):
    """Feed points at 40 ms cadence; return (triggers, per-step results)."""
    triggers = []
    results = []
    t = start_t
    for p in points:
        res = sm.step(obs(t, pose_fn(p), track_id=track_id))
        results.append((t, res))
        if res.trigger is not None:
            triggers.append((t, res.trigger))
        t += DT
    return triggers, results, t


def test_synthetic_three_finger_geometry_matches_required_pose():
    hand = make_three_finger_hand()
    assert hand.shape == (21, 2)
    assert np.isfinite(hand).all()
    # Three fingers straight; pinky remains folded (same curled points as two_finger).
    two = make_hand(wrist_xy=(320.0, 220.0), scale_l=SCALE, pose="two_finger")
    assert np.allclose(hand[17:21], two[17:21])  # pinky MCP..tip unchanged/curled
    m = evaluate_pose(hand, CFG.gesture, ring_policy="ignore")  # ThreeSwipe forces ignore first
    assert m.pose_valid is True
    assert m.ref_proj_valid is True
    assert m.index_angle_deg >= 150.0
    assert m.middle_angle_deg >= 150.0
    assert m.ring_angle_deg >= CFG.gesture.ring_veto_enter_angle_deg
    assert m.ring_proj_ratio >= CFG.gesture.ring_veto_enter_proj_ratio
    assert m.ring_tip_to_palm_ratio >= 0.85  # tracking threshold in ThreeSwipe
    assert m.pinky_proj_ratio <= CFG.gesture.pinky_enter_proj_ratio
    assert m.pinky_tip_to_palm_ratio <= 0.85
    assert m.spread_ratio <= CFG.gesture.max_finger_spread_ratio

    # The same three-finger stance is explicitly vetoed by the stock evaluator.
    veto = evaluate_pose(hand, CFG.gesture)
    assert veto.pose_valid is False
    assert "三指伸直否决" == veto.rejection_reason


def test_three_finger_downward_swipe_triggers_exactly_once():
    sm = ThreeSwipe(CFG.gesture, CFG.state_machine)
    assert isinstance(sm, SwipeStateMachine)
    # Non-action frames include 120ms prepare, tracking frames, then holding
    # still in the same valid pose longer than cooldown/release thresholds.
    hold = [DOWN[-1]] * 40
    triggers, results, t = drive(sm, pose_three, PREPARE + DOWN + hold)
    assert len(triggers) == 1
    t_hit, evt = triggers[0]
    assert t_hit == 280  # fourth downward frame
    assert evt.action_id.startswith("mc-")
    assert sm.trigger_count == 1
    assert sm.state == SwipeState.WAIT_RELEASE
    # Trigger occurs before/at the downward frame, never on prepare or later hold.
    assert all(t_ms == t_hit for t_ms, _ in triggers)
    assert t == (len(PREPARE + DOWN + hold)) * DT


def test_two_finger_pose_does_not_trigger_three_swipe():
    sm = ThreeSwipe(CFG.gesture, CFG.state_machine)
    triggers, results, _ = drive(sm, pose_two, PREPARE + DOWN)
    assert triggers == []
    assert sm.trigger_count == 0
    assert sm.state == SwipeState.IDLE
    assert sm.last_rejection_reason == "ring_not_extended"
    assert all(r.metrics is not None and not r.metrics.pose_valid for _, r in results)


def test_open_palm_does_not_trigger_three_swipe():
    sm = ThreeSwipe(CFG.gesture, CFG.state_machine)
    triggers, results, _ = drive(sm, pose_open, PREPARE + DOWN)
    assert triggers == []
    assert sm.trigger_count == 0
    assert sm.state == SwipeState.IDLE
    # Open palm has straight ring but the pinky is not curled; stock pose logic
    # (pinky projection/aux guard) still rejects before ThreeSwipe ring override.
    assert sm.last_rejection_reason
    assert all(r.metrics is not None and not r.metrics.pose_valid for _, r in results)


def test_stationary_three_finger_pose_never_triggers():
    sm = ThreeSwipe(CFG.gesture, CFG.state_machine)
    triggers, results, _ = drive(sm, pose_three, [(320.0, 220.0)] * 50)
    assert triggers == []
    assert sm.trigger_count == 0
    assert sm.state == SwipeState.READY
    assert all(r.trigger is None for _, r in results)


def test_hand_loss_resets_tracking_and_fresh_three_finger_swipe_triggers_once():
    sm = ThreeSwipe(CFG.gesture, CFG.state_machine)
    triggers = []
    states = []
    t = 0

    def feed(landmarks, *, track_id=1):
        nonlocal t
        r = sm.step(obs(t, landmarks, track_id=track_id))
        if r.trigger is not None:
            triggers.append((t, r.trigger.action_id))
        states.append((t, sm.state))
        t += DT
        return r

    for x, y in PREPARE:
        feed(make_three_finger_hand((x, y)))
    # Only first three downward frames: still tracking, not yet triggered.
    for x, y in DOWN[:3]:
        feed(make_three_finger_hand((x, y)))
    assert states[-1][1] == SwipeState.TRACKING
    assert triggers == []

    # Hand disappears for 7 frames (280 ms): brief freeze <=120ms then cancel.
    for _ in range(7):
        feed(None)
    assert triggers == []
    assert any(state == SwipeState.WAIT_RELEASE for _, state in states)
    assert sm.state == SwipeState.IDLE
    assert "丢失" in sm.last_rejection_reason

    # Fresh hand (new track id) after reset: fresh full gesture triggers once.
    for x, y in PREPARE:
        feed(make_three_finger_hand((x, y)), track_id=2)
    assert sm.state == SwipeState.READY
    for x, y in DOWN:
        feed(make_three_finger_hand((x, y)), track_id=2)
    assert len(triggers) == 1
    t_hit, action_id = triggers[0]
    assert t_hit == 840  # 0..520 missing/reset, 560..680 prepare, trigger at 840
    assert action_id.startswith("mc-")
    assert sm.state == SwipeState.WAIT_RELEASE
    assert sm.last_rejection_reason == ""


def test_original_two_finger_machine_rejects_three_finger_pose():
    orig = SwipeStateMachine(CFG.gesture, CFG.state_machine)
    triggers, results, _ = drive(orig, pose_three, PREPARE + DOWN)
    assert triggers == []
    assert orig.trigger_count == 0
    assert orig.state == SwipeState.IDLE
    assert "三指" in orig.last_rejection_reason
    # Stock evaluator vetoes from the very first prepare frame onward.
    assert all(r.metrics is not None and not r.metrics.pose_valid for _, r in results)


def test_original_two_finger_machine_still_accepts_two_finger_sanity():
    # Control for the rejection test: identical path/API with the stock pose
    # still fires once for two fingers, so the veto is specific to three.
    orig = SwipeStateMachine(CFG.gesture, CFG.state_machine)
    triggers, _, _ = drive(orig, pose_two, PREPARE + DOWN)
    assert len(triggers) == 1
    assert triggers[0][0] == 280
    assert triggers[0][1].action_id.startswith("mc-")
