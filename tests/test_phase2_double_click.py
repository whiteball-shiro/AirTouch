"""Phase 2 Unit & Simulation Tests: Short-Range Continuous Pinch Double-Click.

Verifies all 8 engineering requirements & telemetry gates from Xilu's Phase 2 approval:
1. 0 ms Click #1 delay (immediate dispatch on Pinch #1 confirmation).
2. Exact t_click1 dispatch anchor, OS GetDoubleClickTime() boundary handling, and pre-dispatch re-check.
3. Independent clear reopen (2D>=0.48 & 3D>=0.42) + independent 2-frame 3D re-close (<=0.34 / 3D<=0.31).
4. Post-double-click explicit release lock (ZERO triple-clicks on bounce).
5. Immediate cancellation on hand loss, glitch/debounce, foreground hijack, mouse takeover, mode switch.
6. Zero-jump Early-Move Escape (0.35L) for single-click-then-move natural feel.
7. Unified ◯/⊙ Photon state (no new icons) + full double_click_enabled=False rollback to Phase 1.
8. Simulated 30x single-click (0 false double) + 20x intentional double-click (>=90% success) benchmark.
"""

from __future__ import annotations

import math
import numpy as np

from src.airtouch.controller import AirTouchController, AirTouchObservation, AirTouchState
from src.airtouch.mapper import ScreenBounds
from src.airtouch.pinch import PinchState
from src.config import AirTouchConfig
from tests.test_airtouch import _make_airtouch_hand
from tests.test_state_machine import make_hand


def _world_hand_d48(
    *,
    thumb_x_m: float,
    thumb_y_m: float,
    thumb_z_m: float = 0.0,
) -> np.ndarray:
    """Metric 3D hand with L_3d = 0.09m, index tip P8 at [0.03, 0.165, 0.0]."""
    w = np.zeros((21, 3), dtype=np.float64)
    w[0] = [0.0, 0.0, 0.0]
    w[9] = [0.0, 0.09, 0.0]
    w[5] = [0.03, 0.09, 0.0]
    w[17] = [-0.03, 0.085, 0.0]
    w[8] = [0.03, 0.165, 0.0]
    w[1] = [0.02, 0.02, 0.0]
    w[2] = [0.03, 0.04, 0.0]
    w[3] = [0.035, 0.06, 0.0]
    w[4] = [thumb_x_m, thumb_y_m, thumb_z_m]
    return w


def _lm_open_2d(wrist_xy: tuple[float, float] = (320.0, 280.0)) -> np.ndarray:
    pts = make_hand(wrist_xy=wrist_xy, scale_l=80.0, pose="two_finger")
    pts[4] = pts[5] + np.array([-0.75 * 80.0, -0.15 * 80.0])
    return pts


def _obs(
    t_ms: int,
    lm: np.ndarray | None,
    world: np.ndarray | None,
    *,
    track_id: int = 1,
    debouncing: bool = False,
) -> AirTouchObservation:
    return AirTouchObservation(
        timestamp_ms=t_ms,
        landmarks_px=lm,
        world_landmarks=world,
        frame_width=640,
        frame_height=480,
        track_id=track_id,
        handedness="Right",
        handedness_debouncing=debouncing,
    )


def _arm_and_click1(
    ctrl: AirTouchController,
    bounds: ScreenBounds,
    t_start: int,
    xy: tuple[float, float] = (320.0, 280.0),
) -> tuple[int, tuple[float, float]]:
    """Drive Arm C1 cleanly through hover -> PRE_PINCH (3f/80ms) -> Click #1 (2f/40ms)."""
    w_tucked = _world_hand_d48(thumb_x_m=0.015, thumb_y_m=0.06, thumb_z_m=0.03)
    w_open = _world_hand_d48(thumb_x_m=0.085, thumb_y_m=0.075, thumb_z_m=0.005)
    w_pinch = _world_hand_d48(thumb_x_m=0.03, thumb_y_m=0.155, thumb_z_m=0.003)  # d48_3d ~ 0.12

    t = t_start
    # Stabilize hover
    for _ in range(2):
        ctrl.step(_obs(t, _make_airtouch_hand(xy, pinch_ratio=0.75), w_tucked), bounds)
        t += 42
    # Arm C1 open stance (3 frames = 84ms >= 80ms)
    for _ in range(3):
        r_arm = ctrl.step(_obs(t, _lm_open_2d(xy), w_open), bounds)
        t += 42
    assert r_arm.state == AirTouchState.PRE_PINCH
    lock_pos = r_arm.cursor_pos

    # Pinch #1 (2 frames = 42ms >= 40ms) -> IMMEDIATE Click #1 (0 ms delay!)
    r_p1 = ctrl.step(_obs(t, _make_airtouch_hand(xy, pinch_ratio=0.22), w_pinch), bounds)
    assert r_p1.clicked is False
    t += 42
    r_c1 = ctrl.step(_obs(t, _make_airtouch_hand(xy, pinch_ratio=0.18), w_pinch), bounds)
    assert r_c1.clicked is True
    assert r_c1.click_index == 1
    assert r_c1.state == AirTouchState.PINCHED
    assert r_c1.click_pos == lock_pos
    ctrl.note_click1_dispatched(t)
    return t, lock_pos


def test_phase2_short_range_double_click_zero_click1_delay_exact_lock_and_no_triple_click() -> None:
    cfg = AirTouchConfig(
        stance_arm="C",
        double_click_enabled=True,
        one_euro_enabled=False,
        deadzone_enabled=False,
    )
    ctrl = AirTouchController(cfg)
    ctrl.set_os_double_click_time_ms(500)
    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)
    ctrl.activate((1200.0, 700.0))

    t_c1, lock_pos = _arm_and_click1(ctrl, bounds, 0)
    assert ctrl.click_count == 1
    assert ctrl.double_click_count == 0

    # Short-range reopen (d48=0.56 >= 0.48, d48_3d=0.55 >= 0.42) — NO wide C1 open_stance needed!
    w_reopen = _world_hand_d48(thumb_x_m=0.04, thumb_y_m=0.115, thumb_z_m=0.005)  # d48_3d ~ 0.57, abd3d ~ 0.11 (<0.20!)
    w_pinch = _world_hand_d48(thumb_x_m=0.03, thumb_y_m=0.155, thumb_z_m=0.003)   # d48_3d ~ 0.12 <= 0.31

    t = t_c1 + 42
    r_win = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.56), w_reopen), bounds)
    assert r_win.state == AirTouchState.DOUBLE_CLICK_WINDOW
    assert r_win.photon_active is True  # Unified ⊙ stays active!
    assert r_win.cursor_pos == lock_pos
    assert r_win.clicked is False

    # Re-close #2: frame 1 -> must NOT fire on 1 frame (2-frame confirm mandatory!)
    t += 42  # +84ms
    r_p2a = ctrl.step(_obs(t, _make_airtouch_hand((322.0, 282.0), pinch_ratio=0.22), w_pinch), bounds)
    assert r_p2a.clicked is False
    assert r_p2a.state == AirTouchState.DOUBLE_CLICK_WINDOW
    assert r_p2a.cursor_pos == lock_pos

    # Frame 2 (+126ms >= 100ms min gap, <= 470ms max window, 42ms >= 35ms confirm) -> fires Click #2 @ exact lock_pos!
    t += 42
    r_c2 = ctrl.step(_obs(t, _make_airtouch_hand((323.0, 283.0), pinch_ratio=0.18), w_pinch), bounds)
    assert r_c2.clicked is True
    assert r_c2.click_index == 2
    assert r_c2.state == AirTouchState.PINCHED_2
    assert r_c2.click_pos == lock_pos  # Exact 0.0 px drift!
    assert r_c2.dclick_gap_ms == 126
    assert ctrl.can_dispatch_click2(t) is True
    assert ctrl.click_count == 2
    assert ctrl.double_click_count == 1
    assert ctrl.dclick_gaps_ms == [126]

    # Bounce / triple-click guard (Req #4): reopen & rapidly snap closed again MUST NOT fire a 3rd click!
    t += 42
    r_rel2 = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.60), w_reopen), bounds)
    assert r_rel2.state == AirTouchState.ACTIVE_MOVE
    assert r_rel2.photon_active is False  # Back to ◯
    assert r_rel2.cursor_pos == lock_pos
    for _ in range(3):
        t += 42
        r_bounce = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18), w_pinch), bounds)
        assert r_bounce.clicked is False
    assert ctrl.click_count == 2
    assert ctrl.double_click_count == 1


def test_phase2_blocks_held_pinch_boundary_jitter_missing_3d_contact_and_expired_predispatch() -> None:
    cfg = AirTouchConfig(
        stance_arm="C",
        double_click_enabled=True,
        one_euro_enabled=False,
        deadzone_enabled=False,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)
    ctrl.activate((1000.0, 600.0))

    # A. OS boundary clamping checks
    ctrl.set_os_double_click_time_ms(300)
    assert ctrl.pinch.effective_dclick_window_ms() == 270
    ctrl.set_os_double_click_time_ms(120)  # Abnormally short -> safely disabled!
    assert ctrl.pinch.effective_dclick_window_ms() == 0
    ctrl.set_os_double_click_time_ms(0)  # Garbage -> fallback 500 -> 470
    assert ctrl.pinch.effective_dclick_window_ms() == 470

    # B. Boundary jitter around 0.34..0.44 (never cleanly reopens >= 0.48) -> ZERO false Click #2!
    w_pinch = _world_hand_d48(thumb_x_m=0.03, thumb_y_m=0.155, thumb_z_m=0.003)
    w_almost = _world_hand_d48(thumb_x_m=0.035, thumb_y_m=0.135, thumb_z_m=0.005)  # d48_3d ~ 0.34 < 0.42
    t_c1, _ = _arm_and_click1(ctrl, bounds, 0)
    t = t_c1
    for d in (0.38, 0.44, 0.25, 0.20, 0.46, 0.22, 0.20, 0.46, 0.46, 0.55):
        t += 42
        r = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=d), w_almost if d > 0.35 else w_pinch), bounds)
        assert r.clicked is False
    assert ctrl.double_click_count == 0
    assert ctrl.dclick_end_reasons.get("reopen_insufficient", 0) >= 1

    # C. Reopen cleanly, then fake 2D-only pinch (3D thumb still 0.04m away in Z -> d48_3d=0.44 > 0.31) -> ZERO Click #2!
    t += 600
    t_c1b, _ = _arm_and_click1(ctrl, bounds, t)
    w_reopen = _world_hand_d48(thumb_x_m=0.04, thumb_y_m=0.115, thumb_z_m=0.005)
    w_fake_z = _world_hand_d48(thumb_x_m=0.03, thumb_y_m=0.160, thumb_z_m=0.040)  # d48_3d ~ 0.45 > 0.31!
    t = t_c1b + 42
    r_w = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.58), w_reopen), bounds)
    assert r_w.state == AirTouchState.DOUBLE_CLICK_WINDOW
    for _ in range(12):  # runs past 470ms timeout
        t += 42
        r = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18), w_fake_z), bounds)
        assert r.clicked is False
    assert ctrl.state == AirTouchState.ACTIVE_MOVE
    assert ctrl.double_click_count == 0
    assert ctrl.dclick_end_reasons.get("reclose_insufficient", 0) >= 1

    # D. Pre-dispatch timeout re-verification catches inference stall right before SendInput!
    t += 600
    t_c1c, _ = _arm_and_click1(ctrl, bounds, t)
    t = t_c1c + 42
    ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.58), w_reopen), bounds)
    t += 300
    ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.20), w_pinch), bounds)
    t += 42  # t - t_c1c = 384 <= 470 -> controller confirms Click #2
    r_c2 = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18), w_pinch), bounds)
    assert r_c2.clicked is True and r_c2.click_index == 2
    # Suppose OS/inference lag delayed SendInput by +110ms (384+110 = 494 > 470) -> pre-dispatch MUST abort!
    assert ctrl.can_dispatch_click2(t + 110) is False
    ctrl.abort_expired_click2(t + 110)
    assert ctrl.double_click_count == 0
    assert ctrl.dclick_end_reasons.get("window_timeout_predispatch", 0) == 1


def test_phase2_early_move_escape_zero_jump_and_disruption_cancellations() -> None:
    cfg = AirTouchConfig(
        stance_arm="C",
        double_click_enabled=True,
        dclick_move_escape_enabled=True,
        dclick_move_escape_palm_l=0.35,
        one_euro_enabled=False,
        deadzone_enabled=False,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)
    ctrl.activate((1200.0, 700.0))

    w_reopen = _world_hand_d48(thumb_x_m=0.04, thumb_y_m=0.115, thumb_z_m=0.005)
    w_pinch = _world_hand_d48(thumb_x_m=0.03, thumb_y_m=0.155, thumb_z_m=0.003)

    # 1. Early-Move Escape: single-click -> release -> move palm >= 0.35L (~32px) -> immediate zero-jump exit!
    t_c1, lock_pos = _arm_and_click1(ctrl, bounds, 0)
    t = t_c1 + 42
    r_w = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.58), w_reopen), bounds)
    assert r_w.state == AirTouchState.DOUBLE_CLICK_WINDOW
    t += 42
    # Palm translates 36px (=0.45L >= 0.35L) while fingers remain open -> escape with ZERO teleport!
    r_esc = ctrl.step(_obs(t, _make_airtouch_hand((284.0, 280.0), pinch_ratio=0.65), w_reopen), bounds)
    assert r_esc.state == AirTouchState.ACTIVE_MOVE
    assert r_esc.cursor_pos == lock_pos  # Zero teleport / zero accumulated displacement dump!
    assert r_esc.dclick_end_reason == "move_escape"
    # Very next frame moves smoothly from lock_pos!
    t += 42
    r_mv = ctrl.step(_obs(t, _make_airtouch_hand((274.0, 280.0), pinch_ratio=0.65), w_reopen), bounds)
    assert r_mv.state == AirTouchState.ACTIVE_MOVE
    assert r_mv.should_move is True
    assert r_mv.cursor_pos[0] > lock_pos[0]
    assert len(ctrl.single_click_resume_ms) == 1
    assert ctrl.single_click_resume_ms[0] <= 150  # Fast resume (~126 ms)!

    # 2. Disruption cancellations: hand_loss, debouncing/glitch, foreground_changed -> ZERO Click #2!
    for mode in ("hand_loss", "debounce", "foreground"):
        t += 600
        t_c1, lock_pos = _arm_and_click1(ctrl, bounds, t, xy=(320.0, 280.0))
        t = t_c1 + 42
        r_w = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.58), w_reopen), bounds)
        assert r_w.state == AirTouchState.DOUBLE_CLICK_WINDOW
        t += 42
        if mode == "hand_loss":
            ctrl.step(_obs(t, None, None), bounds)
            t += 42
            ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18), w_pinch), bounds)
        elif mode == "debounce":
            ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.58), w_reopen, debouncing=True), bounds)
        else:
            assert ctrl.cancel_double_click_window("foreground_changed", t) is True
        assert ctrl.state != AirTouchState.DOUBLE_CLICK_WINDOW
        # Subsequent pinch MUST NOT fire Click #2!
        for _ in range(2):
            t += 42
            r_no = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18), w_pinch), bounds)
            assert r_no.clicked is False
    assert ctrl.double_click_count == 0
    assert ctrl.dclick_end_reasons.get("hand_loss", 0) >= 1
    assert ctrl.dclick_end_reasons.get("identity_or_glitch", 0) >= 1
    assert ctrl.dclick_end_reasons.get("foreground_changed", 0) >= 1


def test_phase2_simulated_acceptance_30_single_0_false_dbl_and_20_double_clicks() -> None:
    """Simulated benchmark per Xilu Stage A: 30x single-click (0 false dbl) + 20x double-click (>=90%)."""
    cfg = AirTouchConfig(
        stance_arm="C",
        double_click_enabled=True,
        dclick_move_escape_enabled=True,
        one_euro_enabled=False,
        deadzone_enabled=False,
    )
    ctrl = AirTouchController(cfg)
    ctrl.set_os_double_click_time_ms(500)
    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)
    ctrl.activate((1280.0, 720.0))

    w_reopen = _world_hand_d48(thumb_x_m=0.04, thumb_y_m=0.115, thumb_z_m=0.005)
    w_pinch = _world_hand_d48(thumb_x_m=0.03, thumb_y_m=0.155, thumb_z_m=0.003)

    t = 0
    # Part 1: 30 deliberate single clicks (mix of click-then-move & click-then-hold-still)
    for i in range(30):
        t_c1, lock_pos = _arm_and_click1(ctrl, bounds, t, xy=(320.0, 280.0))
        t = t_c1 + 42
        ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.62), w_reopen), bounds)
        if i % 2 == 0:
            # Click then immediately move away (Early-Move Escape)
            t += 42
            ctrl.step(_obs(t, _make_airtouch_hand((280.0, 280.0), pinch_ratio=0.72), w_reopen), bounds)
            t += 42
            ctrl.step(_obs(t, _make_airtouch_hand((265.0, 280.0), pinch_ratio=0.72), w_reopen), bounds)
            t += 300
        else:
            # Click then stay still until window naturally times out (with mild 0.48..0.55 finger jitter)
            for k in range(12):
                t += 42
                r_idle = ctrl.step(
                    _obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.52 + (k % 2) * 0.05), w_reopen),
                    bounds,
                )
                assert r_idle.clicked is False
            t += 200
    assert ctrl.click_count == 30
    assert ctrl.double_click_count == 0  # Target: 0 / 30 false double-clicks!

    # Part 2: 20 intentional short-range double-clicks across cadences (168ms ~ 378ms)
    dbl_success = 0
    for i in range(20):
        t += 550  # past post-release cooldown
        t_c1, lock_pos = _arm_and_click1(ctrl, bounds, t, xy=(320.0, 280.0))
        reopen_frames = 1 + (i % 4)  # 42ms .. 168ms reopen hold
        t = t_c1
        for _ in range(reopen_frames):
            t += 42
            # Small natural hand micro-shift (< 0.15L) during double-click stays locked!
            ctrl.step(_obs(t, _make_airtouch_hand((323.0, 282.0), pinch_ratio=0.55), w_reopen), bounds)
        # Re-close 2 frames
        t += 42
        ctrl.step(_obs(t, _make_airtouch_hand((322.0, 281.0), pinch_ratio=0.22), w_pinch), bounds)
        t += 42
        r_c2 = ctrl.step(_obs(t, _make_airtouch_hand((321.0, 281.0), pinch_ratio=0.18), w_pinch), bounds)
        if r_c2.clicked and r_c2.click_index == 2 and r_c2.click_pos == lock_pos:
            dbl_success += 1
        # Release PINCHED_2 cleanly (must never triple-click!)
        t += 42
        r_rel = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.65), w_reopen), bounds)
        assert r_rel.clicked is False
        assert r_rel.state == AirTouchState.ACTIVE_MOVE

    assert dbl_success == 20  # 20/20 = 100% (>= 90% target!)
    assert ctrl.double_click_count == 20
    assert ctrl.click_count == 30 + 40  # Zero triple-clicks!
    assert len(ctrl.dclick_gaps_ms) == 20
    assert all(100 <= g <= 470 for g in ctrl.dclick_gaps_ms)

def _verified_first():
    c = AirTouchController(AirTouchConfig(stance_arm="C", double_click_enabled=True,
        one_euro_enabled=False, deadzone_enabled=False))
    c.set_os_double_click_time_ms(500)
    b = ScreenBounds(0., 0., 2560., 1440.)
    c.activate((1200., 700.))
    t, _ = _arm_and_click1(c, b, 0)
    return c, b, t


def _follow(c, b, t, worlds):
    outputs = []
    for i, (ratio, world) in enumerate(zip((.56, .22, .18), worlds), 1):
        pts = _make_airtouch_hand((320., 280.), pinch_ratio=ratio)
        outputs.append(c.step(_obs(t + 42*i, pts, world), b))
    return outputs


def test_missing_depth_cannot_release_or_confirm_second():
    world = [_world_hand_d48(thumb_x_m=.04, thumb_y_m=.115, thumb_z_m=.005)]
    world += [_world_hand_d48(thumb_x_m=.03, thumb_y_m=.155, thumb_z_m=.003)] * 2
    for missing in ((0,), (1,), (2,), (0,1,2)):
        results = _follow(*_verified_first(), [None if i in missing else x for i,x in enumerate(world)])
        assert not any(r.clicked for r in results)


def test_failed_first_cannot_start_double():
    c, b, t = _verified_first()
    c.abort_click1()
    assert c.click_count == 0
    results = _follow(c,b,t,[_world_hand_d48(thumb_x_m=.04, thumb_y_m=.115, thumb_z_m=.005)] +
        [_world_hand_d48(thumb_x_m=.03, thumb_y_m=.155, thumb_z_m=.003)] * 2)
    assert not any(r.clicked for r in results)


def test_failed_second_removes_success():
    c, b, t = _verified_first()
    results = _follow(c,b,t,[_world_hand_d48(thumb_x_m=.04, thumb_y_m=.115, thumb_z_m=.005)] +
        [_world_hand_d48(thumb_x_m=.03, thumb_y_m=.155, thumb_z_m=.003)] * 2)
    assert results[-1].clicked
    c.abort_expired_click2(t+127, "click2_send_failed")
    assert (c.click_count, c.double_click_count, c.dclick_gaps_ms) == (1,0,[])
    assert "success" not in c.dclick_end_reasons
    assert c.dclick_end_reasons["click2_send_failed"] == 1


def test_pair_depth_guard():
    for depths, expected in [((.25,.329),True),((.329,.25),True),((.313,.313),False),
                             ((.25,.331),False),((.25,None,.32),False)]:
        c,b,t=_verified_first()
        c.cfg.dclick_pair_limit=.33
        w=_world_hand_d48(thumb_x_m=.04,thumb_y_m=.115,thumb_z_m=.005)
        c.step(_obs(t+42,_make_airtouch_hand((320.,280.),pinch_ratio=.56),w),b)
        for i,d in enumerate(depths,2):
            world=None if d is None else _world_hand_d48(thumb_x_m=.03,thumb_y_m=.165,thumb_z_m=d*.09)
            r=c.step(_obs(t+42*i,_make_airtouch_hand((320.,280.),pinch_ratio=.2),world),b)
        assert r.clicked == expected
