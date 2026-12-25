"""Offline unit tests for 4-Arm Ring-Finger Ablation Study (Arms A, B, C, D).

Verifies:
- Relaxed semi-extended ring (proj=0.78, angle=138 deg):
  A(strict) -> FAIL (ring_only_fail=True), B(relaxed) -> PASS, C(ignore) -> PASS, D(veto_straight_3f) -> PASS
- Clearly straight 3-finger swipe (proj=0.95, angle=175 deg, pinky curled):
  A -> FAIL, B -> FAIL, C -> PASS (expected tradeoff of ignoring ring), D -> FAIL (三指伸直否决)
- Open palm swipe (ring + pinky both extended):
  A/B/C/D -> ALL FAIL (pinky still blocks C!)
- V-sign swipe (spread > 0.44):
  A/B/C/D -> ALL FAIL
- Action episode aggregation & Markdown report generation + single-primary trigger gate.
"""

from __future__ import annotations

import numpy as np

from src.ablation import AblationCoordinator
from src.config import GestureConfig, StateMachineConfig
from src.gesture import evaluate_pose
from src.state_machine import FrameObservation
from tests.test_dynamic_hysteresis_buffer import make_custom_hand
from tests.test_state_machine import make_hand


def _obs(ts_ms: int, lm: np.ndarray | None) -> FrameObservation:
    return FrameObservation(
        timestamp_ms=ts_ms,
        landmarks_px=lm,
        handedness="Right",
        handedness_score=0.96,
        track_id=1,
    )


def _make_semi_bent_ring_hand(
    wrist_xy: tuple[float, float] = (320.0, 220.0),
    scale_l: float = 80.0,
) -> np.ndarray:
    """Natural relaxed hand: ring semi-extended (proj ~0.78, PIP angle ~138 deg), pinky curled."""
    pts = make_custom_hand(wrist_xy=wrist_xy, scale_l=scale_l, ring_proj_frac=0.78, pinky_proj_frac=0.25)
    # Introduce natural mild PIP bend (~138 deg) at ring PIP (14) while keeping tip proj ~0.78
    pts[14] = pts[13] + np.array([10.0, -0.35 * scale_l])
    pts[15] = pts[14] + np.array([-8.0, -0.25 * scale_l])
    pts[16] = pts[15] + np.array([-4.0, -0.15 * scale_l])
    return pts


def test_four_arms_pose_separation_across_key_poses() -> None:
    cfg = GestureConfig(pose_algorithm="dynamic")

    # 1. Natural relaxed semi-bent ring (proj ~0.78, angle ~138 deg)
    lm_relaxed = _make_semi_bent_ring_hand()
    m_a = evaluate_pose(lm_relaxed, cfg, ring_policy="strict")
    m_b = evaluate_pose(lm_relaxed, cfg, ring_policy="relaxed")
    m_c = evaluate_pose(lm_relaxed, cfg, ring_policy="ignore")
    m_d = evaluate_pose(lm_relaxed, cfg, ring_policy="veto_straight_3f")
    assert m_a.pose_valid is False and m_a.ring_only_fail is True
    assert m_b.pose_valid is True
    assert m_c.pose_valid is True
    assert m_d.pose_valid is True

    # 2. Straight 3-finger pose (ring proj=0.95, angle=180 deg, pinky curled)
    lm_3f = make_custom_hand(ring_proj_frac=0.95, pinky_proj_frac=0.25)
    assert evaluate_pose(lm_3f, cfg, ring_policy="strict").pose_valid is False
    assert evaluate_pose(lm_3f, cfg, ring_policy="relaxed").pose_valid is False
    assert evaluate_pose(lm_3f, cfg, ring_policy="ignore").pose_valid is True
    m_d_3f = evaluate_pose(lm_3f, cfg, ring_policy="veto_straight_3f")
    assert m_d_3f.pose_valid is False
    assert "三指" in m_d_3f.rejection_reason

    # 3. Open palm (ring & pinky both extended) -> ALL 4 arms reject (pinky protects C!)
    lm_open = make_hand(pose="open_palm")
    for pol in ("strict", "relaxed", "ignore", "veto_straight_3f"):
        assert evaluate_pose(lm_open, cfg, ring_policy=pol).pose_valid is False

    # 4. V-sign -> ALL 4 arms reject
    lm_v = make_hand(pose="v_sign")
    for pol in ("strict", "relaxed", "ignore", "veto_straight_3f"):
        m = evaluate_pose(lm_v, cfg, ring_policy=pol)
        assert m.pose_valid is False
        assert m.rejection_reason == "两指分开"


def test_ablation_coordinator_tracks_episodes_ring_only_fails_and_single_primary() -> None:
    coord = AblationCoordinator(GestureConfig(), StateMachineConfig(), primary_arm="A")
    coord.set_scenario("自然双指下划")

    # Simulate 1 full swipe with semi-bent relaxed ring: A fails (ring_only), B/C/D pass!
    # Because primary_arm='A', primary_trigger MUST remain None even though B/C/D triggered.
    t = 0
    primary_triggers = 0
    episodes = []

    for _ in range(4):
        _, pt, ep = coord.step(_obs(t, _make_semi_bent_ring_hand((320.0, 180.0))))
        if pt:
            primary_triggers += 1
        if ep:
            episodes.append(ep)
        t += 40

    for i in range(1, 8):
        _, pt, ep = coord.step(_obs(t, _make_semi_bent_ring_hand((320.0, 180.0 + i * 14.0))))
        if pt:
            primary_triggers += 1
        if ep:
            episodes.append(ep)
        t += 40

    # Let episode window close
    for _ in range(10):
        _, pt, ep = coord.step(_obs(t, None))
        if ep:
            episodes.append(ep)
        t += 40

    assert primary_triggers == 0
    assert len(episodes) == 1
    ep0 = episodes[0]
    assert ep0.outcomes["A"].triggered is False
    assert ep0.outcomes["A"].ring_only_fail is True
    assert ep0.outcomes["B"].triggered is True
    assert ep0.outcomes["C"].triggered is True
    assert ep0.outcomes["D"].triggered is True

    # Now switch scenario to 三指下划 and swipe straight 3 fingers
    coord.set_scenario("三指下划")
    t += 1500  # clear refractory & cooldown, then give 1 release tick after cooldown
    coord.step(_obs(t, None))
    t += 40
    for _ in range(4):
        coord.step(_obs(t, make_custom_hand((320.0, 180.0), ring_proj_frac=0.95, pinky_proj_frac=0.25)))
        t += 40
    for i in range(1, 8):
        _, _, ep = coord.step(_obs(t, make_custom_hand((320.0, 180.0 + i * 14.0), ring_proj_frac=0.95, pinky_proj_frac=0.25)))
        if ep:
            episodes.append(ep)
        t += 40
    for _ in range(10):
        _, _, ep = coord.step(_obs(t, None))
        if ep:
            episodes.append(ep)
        t += 40

    assert len(episodes) == 2
    ep1 = episodes[1]
    assert ep1.outcomes["A"].triggered is False
    assert ep1.outcomes["B"].triggered is False
    assert ep1.outcomes["C"].triggered is True
    assert ep1.outcomes["D"].triggered is False

    report = coord.build_markdown_report()
    assert "自然双指下划" in report
    assert "三指下划" in report
    assert "三指伸直否决" in report
