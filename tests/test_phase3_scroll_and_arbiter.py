"""Comprehensive Phase 3.1 tests for ScrollDetector, PalmDirectionalArbiter & ScrollPadEventLogger."""

from __future__ import annotations

from dataclasses import replace
import json

import numpy as np
import pytest

from test_palm_switch import _make_palm_hand, _obs
from src.airtouch.native_scroll import ScrollPadEventLogger
from src.airtouch.palm_arbiter import ArbiterWinner, PalmArbiterConfig, PalmDirectionalArbiter
from src.airtouch.palm_scroll import ScrollDetector, ScrollDetectorConfig, ScrollState
from src.palm_switch import PalmSwitchConfig, PalmSwitchEvent


def _make_obs(
    t_ms: int,
    *,
    x_l: float = 0.0,
    y_l: float = 0.0,
    scale_l: float = 70.0,
    tilt_deg: float = 0.0,
    back_of_hand: bool = False,
    curl_mask: tuple[bool, bool, bool, bool] = (False, False, False, False),
    has_3d: bool = True,
    handedness: str = "Right",
    track_id: int = 1,
    hand_swapped: bool = False,
    identity_uncertain: bool = False,
    handedness_debouncing: bool = False,
    missing_hand: bool = False,
):
    """Build synthetic observation in mirrored user space (+x_l == user's RIGHT, +y_l == DOWN)."""
    if missing_hand:
        return replace(
            _obs(t_ms, None),
            world_landmarks=None,
            handedness="",
            track_id=0,
        )
    # mirror_x=True in PalmSwitchConfig maps raw -X to user +X, so raw_x = 320 - x_l * scale_l
    pts = _make_palm_hand(
        wrist_xy=(320.0 - x_l * scale_l, 260.0 + y_l * scale_l),
        scale_l=scale_l,
        tilt_deg=-tilt_deg,  # mirror_x flips sign so user mcp_ang_deg == +tilt_deg
        finger_curl_mask=curl_mask,
    )
    w = None
    if has_3d:
        w = np.column_stack(((pts - pts[0]) / max(scale_l, 1.0), np.zeros(21, dtype=np.float32))).astype(np.float32)
        if back_of_hand:
            # Flip palm x-axis so cross(x, v) yields opposite normal z sign (palm vs back)
            w[:, 0] *= -1.0
    return replace(
        _obs(t_ms, pts, track_id=track_id),
        world_landmarks=w,
        handedness=handedness,
        hand_swapped=hand_swapped,
        identity_uncertain=identity_uncertain,
        handedness_debouncing=handedness_debouncing,
    )


def _run_scroll_seq(det: ScrollDetector, frames, **kwargs):
    return [det.step(o, **kwargs) for o in frames]


@pytest.mark.parametrize("back", [False, True])
@pytest.mark.parametrize("direction,expected_ticks", [(-1, -3), (1, 3)])
def test_scroll_both_faces_huawei_natural_direction_and_sao_ticks(back, direction, expected_ticks):
    """Hand UP (dy<0) -> browse DOWN -> wheel -ticks; Hand DOWN (dy>0) -> browse UP -> wheel +ticks."""
    det = ScrollDetector(ScrollDetectorConfig(shadow_only=False, invert_direction=False))
    # Hold 4 frames to arm (0..126ms), then wave cleanly vertically
    ys = [0.0, 0.0, 0.0, 0.0, 0.20, 0.48, 0.78]
    frames = [_make_obs(i * 42, y_l=y * direction, back_of_hand=back) for i, y in enumerate(ys)]
    res = _run_scroll_seq(det, frames, in_sao_menu=False)
    fired = [r.wheel_ticks for r in res if r.wheel_ticks != 0]
    assert fired == [expected_ticks]

    # SAO menu context uses 1 detent per stroke
    det_sao = ScrollDetector(ScrollDetectorConfig(shadow_only=False, invert_direction=False))
    res_sao = _run_scroll_seq(det_sao, frames, in_sao_menu=True)
    fired_sao = [r.wheel_ticks for r in res_sao if r.wheel_ticks != 0]
    assert fired_sao == [direction * 1]

    # Inverted direction flips sign cleanly
    det_inv = ScrollDetector(ScrollDetectorConfig(shadow_only=False, invert_direction=True))
    res_inv = _run_scroll_seq(det_inv, frames, in_sao_menu=False)
    assert [r.wheel_ticks for r in res_inv if r.wheel_ticks != 0] == [-expected_ticks]


def test_scroll_relaxed_ring_accepted_and_non_palm_rejected():
    """Relaxed ring finger (3 of 4 fingers extended) passes; 1-finger point, 2-finger MenuCall & fist fail."""
    # Relaxed ring finger (curl_mask ring=True, index/middle/pinky extended)
    det = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
    ys = [0.0, 0.0, 0.0, 0.0, -0.22, -0.50, -0.78]
    frames = [_make_obs(i * 42, y_l=y, curl_mask=(False, False, True, False)) for i, y in enumerate(ys)]
    res = _run_scroll_seq(det, frames)
    assert [r.wheel_ticks for r in res if r.wheel_ticks != 0] == [-3]

    # Non-palm poses (1f pointing, 2f MenuCall, fist) must NEVER arm or trigger
    for bad_mask in (
        (False, True, True, True),   # 1-finger point
        (False, False, True, True),  # 2-finger MenuCall
        (True, True, True, True),    # fist
    ):
        det_bad = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
        bad_frames = [_make_obs(i * 42, y_l=y, curl_mask=bad_mask) for i, y in enumerate(ys)]
        bad_res = _run_scroll_seq(det_bad, bad_frames)
        assert all(r.wheel_ticks == 0 and r.shadow_ticks == 0 for r in bad_res)


def test_scroll_no_ready_timeout_and_loose_tracking_and_input_buffer():
    # 1. No forced READY timeout: hold upright palm 3 seconds, then swipe down
    det = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
    frames = [_make_obs(i * 50, y_l=0.0) for i in range(60)]  # 3,000 ms stationary READY
    res_hold = _run_scroll_seq(det, frames)
    assert det.state == ScrollState.READY
    assert all(r.wheel_ticks == 0 for r in res_hold)
    # Now swipe down with 1 mid-stroke blur/curl frame (loose tracking!)
    t0 = 60 * 50
    swipe = [
        _make_obs(t0 + 42, y_l=0.22),
        _make_obs(t0 + 84, y_l=0.48, curl_mask=(False, False, True, True)),  # 1-frame mid-stroke pose dip!
        _make_obs(t0 + 126, y_l=0.78),
    ]
    res_sw = _run_scroll_seq(det, swipe)
    assert [r.wheel_ticks for r in res_sw if r.wheel_ticks != 0] == [3]

    # 2. Input buffer: fast start right during PREPARING doesn't swallow travel
    det_buf = ScrollDetector(ScrollDetectorConfig(shadow_only=False, prepare_stable_ms=90))
    fast = [
        _make_obs(0, y_l=0.0),
        _make_obs(45, y_l=-0.18),
        _make_obs(90, y_l=-0.45),   # READY confirmed at 90ms; pre-buffer recovers anchor at t=0!
        _make_obs(135, y_l=-0.76),  # Triggers immediately using buffered start
    ]
    res_fast = _run_scroll_seq(det_buf, fast)
    assert [r.wheel_ticks for r in res_fast if r.wheel_ticks != 0] == [-3]


def test_scroll_negative_cases_slow_drop_horizontal_jitter_handloss_modifiers():
    # 1. Slow hand drop (> 600 ms) must NOT fire
    det_slow = ScrollDetector(ScrollDetectorConfig(shadow_only=False, stroke_max_ms=600))
    frames = [_make_obs(i * 45, y_l=0.0) for i in range(4)]
    for k in range(1, 20):
        frames.append(_make_obs(180 + k * 45, y_l=min(0.85, 0.16 + k * 0.04)))
    assert all(r.wheel_ticks == 0 for r in _run_scroll_seq(det_slow, frames))

    # 2. Horizontal swipe must NOT fire Scroll
    det_h = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
    h_frames = [_make_obs(i * 42, x_l=x) for i, x in enumerate([0, 0, 0, 0, 0.25, 0.55, 0.90])]
    assert all(r.wheel_ticks == 0 for r in _run_scroll_seq(det_h, h_frames))

    # 3. Back-and-forth jitter / reversal must NOT fire
    det_j = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
    j_frames = [_make_obs(i * 42, y_l=y) for i, y in enumerate([0, 0, 0, 0, -0.35, -0.05, -0.40, -0.05])]
    assert all(r.wheel_ticks == 0 for r in _run_scroll_seq(det_j, j_frames))

    # 4. Hand loss mid-stroke cancels immediately, never predicts or backfills
    det_l = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
    l_frames = [
        _make_obs(0, y_l=0.0),
        _make_obs(45, y_l=0.0),
        _make_obs(90, y_l=0.0),
        _make_obs(135, y_l=-0.25),
        _make_obs(180, y_l=-0.50),
        _make_obs(225, missing_hand=True),
        _make_obs(270, y_l=-0.85),
    ]
    assert all(r.wheel_ticks == 0 for r in _run_scroll_seq(det_l, l_frames))

    # 5. Modifier keys pressed (Ctrl/Shift/Alt/Win) block real wheel dispatch!
    det_m = ScrollDetector(ScrollDetectorConfig(shadow_only=False))
    m_frames = [_make_obs(i * 42, y_l=y) for i, y in enumerate([0, 0, 0, 0, -0.22, -0.50, -0.78])]
    res_m = _run_scroll_seq(det_m, m_frames, modifiers_pressed=True)
    assert all(r.wheel_ticks == 0 for r in res_m)
    assert any(r.reject_reason == "modifier_pressed" for r in res_m)


@pytest.mark.parametrize("strategy", ["A", "B"])
def test_scroll_natural_return_no_reverse_and_continuous_same_and_reverse(strategy):
    """Wave UP -> natural return stroke (0 reverse trigger!) -> settle -> wave UP again -> settle -> wave DOWN."""
    det = ScrollDetector(
        ScrollDetectorConfig(
            shadow_only=False,
            recenter_strategy=strategy,
            cooldown_ms=400,
            settle_stable_ms=100,
        )
    )
    path = (
        [0.0, 0.0, 0.0, 0.0]                        # arm READY
        + [-0.20, -0.48, -0.78]                     # Wave #1 UP -> fires -3 at frame 6 (t=252ms)
        + [-0.60, -0.35, -0.10, 0.0, 0.0, 0.0]      # Natural return stroke during cooldown (t=294..504)
        + [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]            # Settle & re-anchor READY (t=546..756)
        + [-0.22, -0.50, -0.80]                     # Continuous same-dir Wave #2 UP -> fires -3!
        + [-0.55, -0.25, 0.0, 0.0, 0.0, 0.0]        # Return stroke during cooldown
        + [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]            # Settle & re-anchor READY
        + [0.22, 0.50, 0.80]                        # Intentional reverse Wave #3 DOWN -> fires +3!
    )
    frames = [_make_obs(i * 42, y_l=y) for i, y in enumerate(path)]
    res = _run_scroll_seq(det, frames)
    fired = [r.wheel_ticks for r in res if r.wheel_ticks != 0]
    assert fired == [-3, -3, 3]


def test_scroll_strategy_b_blocks_late_return_while_still_moving():
    """If return stroke extends past fixed cooldown_ms, Strategy B keeps waiting until hand slows/settles."""
    det_b = ScrollDetector(
        ScrollDetectorConfig(
            shadow_only=False,
            recenter_strategy="B",
            cooldown_ms=300,
            settle_stable_ms=100,
        )
    )
    # Wave UP fires at t=252ms -> cooldown expires at 552ms; user starts slow continuous return from 450..720ms
    ys = (
        [0.0, 0.0, 0.0, 0.0, -0.20, -0.50, -0.80]  # fires -3 at i=6 (t=252)
        + [-0.80, -0.80, -0.80, -0.78]              # pause at top (t=294..420)
        + [-0.65, -0.50, -0.35, -0.20, -0.05, 0.10, 0.25, 0.40]  # active return crossing CD expiry (t=462..756)
    )
    frames = [_make_obs(i * 42, y_l=y) for i, y in enumerate(ys)]
    res = _run_scroll_seq(det_b, frames)
    assert [r.wheel_ticks for r in res if r.wheel_ticks != 0] == [-3]


# ---- Shared Directional Arbiter & Revised 4-Cell Permission Matrix Tests ----


def _make_arbiter():
    return PalmDirectionalArbiter(
        palm_cfg=PalmSwitchConfig(shadow_only=False, mirror_x=True, cooldown_ms=500),
        scroll_cfg=ScrollDetectorConfig(shadow_only=False, mirror_x=True, cooldown_ms=400, recenter_strategy="B"),
        arbiter_cfg=PalmArbiterConfig(
            shared_cooldown_after_palm_ms=500,
            shared_cooldown_after_scroll_ms=400,
            recenter_strategy="B",
        ),
    )


def test_arbiter_permission_matrix_four_cells():
    # Cell 1: menu=False, air=False -> both disabled
    arb = _make_arbiter()
    for i, x in enumerate([0, 0, 0, 0.3, 0.7, 1.0]):
        r = arb.step(_make_obs(i * 42, x_l=x), menu_visible=False, airtouch_active=False)
        assert r.palm_event == PalmSwitchEvent.NONE and r.wheel_ticks == 0

    # Cell 2: menu=True, air=False -> PalmSwitch ON, Scroll OFF
    arb2 = _make_arbiter()
    # Vertical wave must NOT scroll when AirTouch is OFF
    for i, y in enumerate([0, 0, 0, 0, -0.22, -0.52, -0.82]):
        r = arb2.step(_make_obs(i * 42, y_l=y), menu_visible=True, airtouch_active=False)
        assert r.wheel_ticks == 0
    # Horizontal right wave MUST enable AirTouch even when AirTouch is OFF!
    arb2b = _make_arbiter()
    events = []
    for i, x in enumerate([0, 0, 0, 0.20, 0.48, 0.78]):
        r = arb2b.step(_make_obs(i * 42, x_l=x), menu_visible=True, airtouch_active=False)
        if r.palm_event != PalmSwitchEvent.NONE:
            events.append(r.palm_event)
    assert events == [PalmSwitchEvent.ENABLE_CONTROL]

    # Cell 4: menu=False, air=True -> Scroll ON (3 ticks), PalmSwitch OFF
    arb4 = _make_arbiter()
    h_ev = []
    for i, x in enumerate([0, 0, 0, 0.25, 0.55, 0.85]):
        r = arb4.step(_make_obs(i * 42, x_l=x), menu_visible=False, airtouch_active=True)
        if r.palm_event != PalmSwitchEvent.NONE:
            h_ev.append(r.palm_event)
    assert h_ev == []
    arb4b = _make_arbiter()
    w_ev = []
    for i, y in enumerate([0, 0, 0, 0, -0.22, -0.52, -0.82]):
        r = arb4b.step(_make_obs(i * 42, y_l=y), menu_visible=False, airtouch_active=True)
        if r.wheel_ticks != 0:
            w_ev.append(r.wheel_ticks)
    assert w_ev == [-3]


def test_arbiter_dual_cell_mutual_exclusion_and_diagonal_ambiguity():
    """In (menu=True, air=True): vertical scroll -> ONLY 1 tick (0 PalmSwitch);
    horizontal swipe -> ONLY PalmSwitch (0 Scroll); 45-deg diagonal -> NEITHER fires!"""
    # 1. Vertical scroll UP with slight natural horizontal drift -> ONLY Scroll (-1t), ZERO PalmSwitch!
    arb_v = _make_arbiter()
    v_ticks = []
    v_palm = []
    for i, (x, y) in enumerate([(0, 0), (0, 0), (0, 0), (0, 0), (0.04, -0.22), (0.08, -0.52), (0.12, -0.82)]):
        r = arb_v.step(_make_obs(i * 42, x_l=x, y_l=y), menu_visible=True, airtouch_active=True)
        if r.wheel_ticks:
            v_ticks.append(r.wheel_ticks)
        if r.palm_event != PalmSwitchEvent.NONE:
            v_palm.append(r.palm_event)
    assert v_ticks == [-1]
    assert v_palm == []

    # 2. Horizontal swipe LEFT with slight vertical droop -> ONLY PalmSwitch DISABLE, ZERO Scroll!
    arb_h = _make_arbiter()
    h_ticks = []
    h_palm = []
    for i, (x, y) in enumerate([(0, 0), (0, 0), (0, 0), (-0.22, 0.04), (-0.52, 0.08), (-0.82, 0.12)]):
        r = arb_h.step(_make_obs(i * 42, x_l=x, y_l=y), menu_visible=True, airtouch_active=True)
        if r.wheel_ticks:
            h_ticks.append(r.wheel_ticks)
        if r.palm_event != PalmSwitchEvent.NONE:
            h_palm.append(r.palm_event)
    assert h_palm == [PalmSwitchEvent.DISABLE_CONTROL]
    assert h_ticks == []

    # 3. 45-degree diagonal stroke -> ambiguous, NEITHER fires!
    arb_d = _make_arbiter()
    saw_ambig = False
    for i, d in enumerate([0, 0, 0, 0, 0.22, 0.42, 0.65, 0.85]):
        r = arb_d.step(_make_obs(i * 42, x_l=d, y_l=-d), menu_visible=True, airtouch_active=True)
        if r.winner == ArbiterWinner.AMBIGUOUS:
            saw_ambig = True
        assert r.wheel_ticks == 0
        assert r.palm_event == PalmSwitchEvent.NONE
    assert saw_ambig is True


def test_arbiter_full_sao_menu_loop_and_diagonal_return_protection():
    """End-to-end SAO menu loop:
    1) Right-swipe enables AirTouch (menu=True, air=False -> True), diagonal return blocked by shared recenter!
    2) Vertical scroll UP (-1 tick), diagonal return blocked by shared recenter (0 accidental DISABLE)!
    3) Settle -> Vertical scroll DOWN (+1 tick) -> settle -> Left-swipe disables AirTouch!"""
    arb = _make_arbiter()
    airtouch_on = False
    t = 0
    dt = 42
    palm_events = []
    scroll_events = []

    def step_pt(x, y):
        nonlocal t, airtouch_on
        r = arb.step(_make_obs(t, x_l=x, y_l=y), menu_visible=True, airtouch_active=airtouch_on)
        t += dt
        if r.palm_event == PalmSwitchEvent.ENABLE_CONTROL:
            palm_events.append("ENABLE")
            airtouch_on = True
        elif r.palm_event == PalmSwitchEvent.DISABLE_CONTROL:
            palm_events.append("DISABLE")
            airtouch_on = False
        if r.wheel_ticks != 0:
            scroll_events.append(r.wheel_ticks)
        return r

    # 1. Right swipe to ENABLE AirTouch
    for x in (0.0, 0.0, 0.0, 0.24, 0.54, 0.84):
        step_pt(x, 0.0)
    assert palm_events == ["ENABLE"] and airtouch_on is True

    # Immediate diagonal return stroke right after enabling AirTouch -> MUST NOT scroll or disable!
    for x, y in [(0.60, -0.25), (0.30, -0.55), (0.0, -0.75), (0.0, 0.0)]:
        step_pt(x, y)
    assert scroll_events == [] and palm_events == ["ENABLE"]

    # Settle past shared cooldown (500ms + 110ms settle)
    for _ in range(16):
        step_pt(0.0, 0.0)

    # 2. Vertical scroll UP in SAO menu -> -1 tick
    for y in (0.0, 0.0, -0.22, -0.52, -0.82):
        step_pt(0.0, y)
    assert scroll_events == [-1] and palm_events == ["ENABLE"]

    # Diagonal return downward-left -> MUST NOT trigger PalmSwitch DISABLE or reverse scroll!
    for x, y in [(-0.25, -0.55), (-0.55, -0.25), (-0.75, 0.0), (0.0, 0.0)]:
        step_pt(x, y)
    assert scroll_events == [-1] and palm_events == ["ENABLE"]

    # Settle past shared cooldown (400ms + 110ms settle)
    for _ in range(15):
        step_pt(0.0, 0.0)

    # 3. Vertical scroll DOWN -> +1 tick
    for y in (0.0, 0.0, 0.22, 0.52, 0.82):
        step_pt(0.0, y)
    assert scroll_events == [-1, 1] and palm_events == ["ENABLE"]

    # Settle
    for _ in range(15):
        step_pt(0.0, 0.0)

    # 4. Intentional Left swipe -> DISABLE AirTouch!
    for x in (0.0, 0.0, -0.24, -0.54, -0.84):
        step_pt(x, 0.0)
    assert palm_events == ["ENABLE", "DISABLE"] and airtouch_on is False
    assert scroll_events == [-1, 1]


def test_arbiter_respects_pinch_and_menucall_preemption():
    arb = _make_arbiter()
    for i, y in enumerate([0, 0, 0, 0, -0.25, -0.55, -0.85]):
        r = arb.step(
            _make_obs(i * 42, y_l=y),
            menu_visible=True,
            airtouch_active=True,
            pinch_or_dclick_busy=True,
        )
        assert r.wheel_ticks == 0 and r.palm_event == PalmSwitchEvent.NONE
        assert r.reject_reason == "pinch_or_dclick_busy"


def test_scroll_pad_event_logger(tmp_path):
    logger = ScrollPadEventLogger(tmp_path, trial_tag="phase3_unit", wheel_scroll_lines=3)
    logger.record_wheel(delta=-360, x=400, y=300, top_line=144)
    logger.record_wheel(delta=120, x=400, y=300, top_line=141)
    s1 = logger.finalize()
    # Repeat after a synthetic elapsed-time change to catch rounding-dependent drift.
    logger._start_mono -= 2.0
    s2 = logger.finalize()
    assert s1 == s2
    assert s1["native_wheel_events"] == 2
    assert s1["wheel_down_events"] == 1 and s1["total_ticks_down"] == 3
    assert s1["wheel_up_events"] == 1 and s1["total_ticks_up"] == 1
    lines = [json.loads(line) for line in logger.events_path.read_text(encoding="utf-8").splitlines()]
    assert [l["event"] for l in lines] == ["session_start", "wheel", "wheel", "session_end"]
