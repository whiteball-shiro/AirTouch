"""Offline unit tests for AirTouch Phase 1 (filters, mappers, clutching, pinch A/B/C, safety)."""

from __future__ import annotations

import math

import numpy as np

from src.airtouch import (
    AIRTOUCH_EXTRA_INFO,
    AbsoluteBoxMapper,
    AdaptiveDeadzone2D,
    AirTouchController,
    AirTouchState,
    OneEuroFilter2D,
    PinchState,
    PositionRingBuffer,
    RelativeMapper,
    ScreenBounds,
)
from src.airtouch.controller import AirTouchObservation
from src.airtouch.mouse_action import (
    LLMHF_INJECTED,
    WM_LBUTTONDOWN,
    WM_MOUSEMOVE,
    is_airtouch_injected_event,
    should_yield_on_mouse_event,
)
from src.config import AirTouchConfig
from tests.test_state_machine import make_hand


def _make_airtouch_hand(
    wrist_xy: tuple[float, float] = (320.0, 280.0),
    scale_l: float = 80.0,
    *,
    pinch_ratio: float = 0.75,
    index_curled: bool = False,
    fist: bool = False,
    tip_offset_xy: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Synthesize a 21-point hand with precise control over pinch_ratio & clutch pose."""
    if fist:
        return make_hand(wrist_xy=wrist_xy, scale_l=scale_l, pose="fist")

    pts = make_hand(wrist_xy=wrist_xy, scale_l=scale_l, pose="two_finger")
    L = scale_l

    if index_curled:
        # Curl index finger clearly toward palm center while keeping thumb well separated
        pts[6] = pts[5] + np.array([0.0, -0.25 * L])
        pts[7] = pts[5] + np.array([0.0, +0.08 * L])
        pts[8] = pts[5] + np.array([-0.04 * L, +0.28 * L])
        pts[4] = pts[8] + np.array([-max(0.65, pinch_ratio) * L, 0.0])
        return pts

    # Apply optional fingertip displacement (to simulate Jerk-on-Click drift during pinch)
    if tip_offset_xy != (0.0, 0.0):
        pts[8] = pts[8] + np.array(tip_offset_xy, dtype=np.float64)

    # Place thumb tip (4) at exact pinch_ratio * L from index tip (8)
    pts[4] = pts[8] + np.array([-pinch_ratio * L, 0.0])
    return pts


def _obs(
    ts_ms: int,
    lm: np.ndarray | None,
    *,
    track_id: int = 1,
    handedness: str = "Right",
    hand_swapped: bool = False,
    identity_uncertain: bool = False,
) -> AirTouchObservation:
    return AirTouchObservation(
        timestamp_ms=ts_ms,
        landmarks_px=lm,
        frame_width=640,
        frame_height=480,
        track_id=track_id,
        handedness=handedness,
        hand_swapped=hand_swapped,
        identity_uncertain=identity_uncertain,
    )


# ---------- 1. One Euro Filter & Continuous-Safe Deadzone ----------

def test_one_euro_filter_suppresses_stationary_jitter_and_tracks_fast_sweep() -> None:
    filt = OneEuroFilter2D(min_cutoff=1.0, beta=0.01, d_cutoff=1.0)
    t = 0
    raw_jitters = []
    filtered_jitters = []
    for i in range(40):
        # Alternating ±3px stationary tremor at 24 FPS (~42ms)
        rx = 500.0 + (3.0 if i % 2 == 0 else -3.0)
        ry = 300.0 + (-2.5 if i % 2 == 0 else 2.5)
        fx, fy = filt.filter(rx, ry, t)
        if i >= 10:
            raw_jitters.append(math.hypot(rx - 500.0, ry - 300.0))
            filtered_jitters.append(math.hypot(fx - 500.0, fy - 300.0))
        t += 42

    assert np.mean(filtered_jitters) < np.mean(raw_jitters) * 0.45

    # Fast sweep of +600px over 250ms -> beta raises cutoff so lag stays small
    for step in range(1, 7):
        rx = 500.0 + step * 100.0
        fx, _ = filt.filter(rx, 300.0, t)
        t += 42
    assert fx > 1020.0  # stays tightly behind 1100.0 target


def test_adaptive_deadzone_blocks_jitter_without_swallowing_continuous_slow_motion() -> None:
    dz = AdaptiveDeadzone2D(deadzone_px=2.0)
    cx, cy = dz.apply(100.0, 100.0)
    assert (cx, cy) == (100.0, 100.0)

    # Stationary oscillation within ±1.8px -> ZERO movement
    for i in range(20):
        ox, oy = dz.apply(100.0 + (1.6 if i % 2 == 0 else -1.6), 100.0)
        assert (ox, oy) == (100.0, 100.0)

    # Continuous slow fine move of +0.6px per frame for 30 frames (+18px total) -> MUST NOT be swallowed!
    for i in range(1, 31):
        ox, _ = dz.apply(100.0 + i * 0.6, 100.0)
    # Leash trails by exactly deadzone_px (2.0px): 118.0 - 2.0 = 116.0
    assert abs(ox - 116.0) < 1e-6


# ---------- 2. Relative Mapper (sub-pixel, smoothed L, zero-jump) & Absolute Box ----------

def test_relative_mapper_preserves_subpixel_residuals_smoothed_l_and_zero_jump() -> None:
    cfg = AirTouchConfig(
        rel_precision_min_gain_px_per_l=800.0,
        rel_base_gain_px_per_l=800.0,
        rel_accel_gain=1.0,
        scale_ema_alpha=0.10,
    )
    mapper = RelativeMapper(cfg)
    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)

    x0, y0 = mapper.reanchor((320.0, 240.0), (1000.0, 700.0), timestamp_ms=0, raw_scale_l=80.0)
    assert (x0, y0) == (1000.0, 700.0)

    # Tiny sub-pixel hand drift (+0.04px/frame -> ~0.4px cursor/frame): must accumulate cleanly!
    t = 42
    for i in range(1, 26):
        cx, cy = mapper.update((320.0 + i * 0.04, 240.0), timestamp_ms=t, raw_scale_l=80.0, bounds=bounds)
        t += 42
    assert cx > 1009.5  # +1.0px camera / 80L * 800 = ~10px accumulated without per-frame truncation

    # Sudden 1-frame wrist tilt shrinking raw L from 80 -> 40 must be buffered by smoothed L!
    l_before = mapper.scale_smooth
    mapper.update((321.0, 240.0), timestamp_ms=t, raw_scale_l=40.0, bounds=bounds)
    assert mapper.scale_smooth > 74.0  # EMA prevented sudden 2x gain spike (l_before was 80)
    assert mapper.scale_smooth < l_before

    # Absolute box mapper clamps & maps cleanly
    abs_map = AbsoluteBoxMapper(cfg)
    ax0, ay0 = abs_map.map_point((0.0, 0.0), 640, 480, bounds)
    ax1, ay1 = abs_map.map_point((640.0, 480.0), 640, 480, bounds)
    assert (ax0, ay0) == (0.0, 0.0)
    assert (ax1, ay1) == (2559.0, 1439.0)


# ---------- 3. Relative Clutching (Pause, Reposition, Zero-Jump Resume, Zero Click) ----------

def test_clutching_pauses_allows_hand_reposition_and_resumes_zero_jump_zero_click() -> None:
    cfg = AirTouchConfig(
        mapping_mode="relative",
        one_euro_enabled=False,
        deadzone_enabled=False,
        clutch_enabled=True,
        clutch_confirm_ms=40,
        clutch_confirm_min_frames=2,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((500.0, 400.0))

    # Move right slightly in normal mode
    t = 0
    ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0))), bounds)
    t += 42
    res_move = ctrl.step(_obs(t, _make_airtouch_hand((305.0, 280.0))), bounds)  # mirror_x -> moves right
    assert res_move.state == AirTouchState.ACTIVE_MOVE
    assert res_move.cursor_pos[0] > 580.0
    pos_before_clutch = res_move.cursor_pos

    # Enter clutch (fist for 2 frames >= 40ms) -> pauses cursor!
    t += 42
    ctrl.step(_obs(t, _make_airtouch_hand((305.0, 280.0), fist=True)), bounds)
    t += 42
    res_c1 = ctrl.step(_obs(t, _make_airtouch_hand((305.0, 280.0), fist=True)), bounds)
    assert res_c1.state == AirTouchState.CLUTCH_PAUSED
    assert ctrl.clutch_count == 1
    assert res_c1.clicked is False
    assert res_c1.cursor_pos == pos_before_clutch

    # Reposition hand far across camera frame (+220px) while clutched -> cursor MUST NOT move or click!
    for x in (360.0, 440.0, 525.0):
        t += 42
        res_hold = ctrl.step(_obs(t, _make_airtouch_hand((x, 220.0), fist=True)), bounds)
        assert res_hold.state == AirTouchState.CLUTCH_PAUSED
        assert res_hold.cursor_pos == pos_before_clutch
        assert res_hold.clicked is False

    # Re-extend index finger at new hand position -> ZERO jump, resumes from exact pos_before_clutch!
    t += 42
    res_resume = ctrl.step(_obs(t, _make_airtouch_hand((525.0, 220.0), fist=False)), bounds)
    assert res_resume.state == AirTouchState.ACTIVE_MOVE
    assert res_resume.clicked is False
    assert math.hypot(
        res_resume.cursor_pos[0] - pos_before_clutch[0],
        res_resume.cursor_pos[1] - pos_before_clutch[1],
    ) < 1e-6
    assert ctrl.click_count == 0


# ---------- 4. Pinch Strategies A (basic), B (pre_pinch_freeze), C (dynamic_rewind) ----------

def test_pinch_strategy_b_pre_pinch_freeze_prevents_jerk_on_click() -> None:
    cfg = AirTouchConfig(
        mapping_mode="relative",
        anchor_mode="p8",
        one_euro_enabled=False,
        deadzone_enabled=False,
        pinch_strategy="pre_pinch_freeze",
        pre_pinch_ratio=0.55,
        pinch_enter_ratio=0.28,
        pinch_exit_ratio=0.42,
        pinch_confirm_ms=40,
        pinch_confirm_min_frames=2,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((800.0, 500.0))

    # Hover steadily at (800, 500)
    t = 0
    for _ in range(3):
        res = ctrl.step(_obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.85)), bounds)
        assert res.state == AirTouchState.ACTIVE_MOVE
        t += 42
    aim_pos = res.cursor_pos

    # Frame 1 of rapid pinch closing (ratio jumps 0.85 -> 0.62 while P8 jerks +8px!) -> locks BEFORE mapper runs!
    res_pre = ctrl.step(
        _obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.62, tip_offset_xy=(0.0, 8.0))),
        bounds,
    )
    assert res_pre.state == AirTouchState.PRE_PINCH
    assert res_pre.photon_active is True  # Pinch stance recognized -> ⊙ dot lights up!
    assert res_pre.cursor_pos == aim_pos
    t += 42

    # Fingertip jerks further (+16px) while closing pinch to 0.20 -> cursor stays frozen!
    res_p1 = ctrl.step(
        _obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.20, tip_offset_xy=(0.0, 16.0))),
        bounds,
    )
    assert res_p1.clicked is False  # only 1 frame so far (< 2 frames & < 40ms)
    assert res_p1.cursor_pos == aim_pos
    t += 42

    res_p2 = ctrl.step(
        _obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18, tip_offset_xy=(0.0, 20.0))),
        bounds,
    )
    assert res_p2.state == AirTouchState.PINCHED
    assert res_p2.clicked is True
    assert res_p2.click_pos == aim_pos  # Click pos == visible frozen Photon pos!
    assert res_p2.cursor_pos == aim_pos
    assert res_p2.photon_active is True
    assert res_p2.drift_px > 20.0  # Drift accurately measured and compensated!

    # Holding pinch closed must NOT double-click
    t += 42
    res_hold = ctrl.step(
        _obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18, tip_offset_xy=(0.0, 20.0))),
        bounds,
    )
    assert res_hold.clicked is False
    assert res_hold.state == AirTouchState.PINCHED

    # Opening fingers back up past hysteresis exit (0.85) MUST NOT fly away!
    t += 42
    res_rel = ctrl.step(
        _obs(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.85, tip_offset_xy=(0.0, 0.0))),
        bounds,
    )
    assert res_rel.state == AirTouchState.ACTIVE_MOVE
    assert res_rel.photon_active is False
    assert res_rel.cursor_pos == aim_pos  # ZERO post-pinch release fly-away!


def test_dynamic_rewind_picks_stable_point_on_hover_but_refuses_blind_rewind_on_fast_sweep() -> None:
    buf = PositionRingBuffer(window_ms=120)
    # Case 1: User hovered calmly at (400, 300), then drifted +18px on the last frame
    buf.append(0, 400.0, 300.0)
    buf.append(40, 400.5, 300.2)  # very calm (~13 px/s)
    buf.append(80, 401.0, 300.0)  # very calm (~13 px/s)
    buf.append(120, 418.0, 312.0)  # sudden pre-pinch jerk (~540 px/s)
    rx, ry = buf.find_stable_point(120, fallback_pos=(418.0, 312.0), max_speed_px_per_sec=450.0)
    assert math.hypot(rx - 400.5, ry - 300.1) < 2.0  # Rewound cleanly to stable aim point!

    # Case 2: User is sweeping rapidly (> 1200 px/s on every frame) -> MUST NOT blindly rewind!
    fast = PositionRingBuffer(window_ms=120)
    fast.append(0, 100.0, 100.0)
    fast.append(40, 160.0, 100.0)  # 1500 px/s
    fast.append(80, 220.0, 100.0)  # 1500 px/s
    fast.append(120, 280.0, 100.0)  # 1500 px/s
    # Note: first sample has speed=0 only as buffer seed; advance past 120ms so all samples are fast
    fast.append(160, 340.0, 100.0)
    fx, fy = fast.find_stable_point(160, fallback_pos=(340.0, 100.0), max_speed_px_per_sec=450.0)
    assert (fx, fy) == (340.0, 100.0)


def test_open_stance_pinch_locks_on_wide_spread_and_clicks_on_snap_close() -> None:
    cfg = AirTouchConfig(
        mapping_mode="relative",
        anchor_mode="p5",
        one_euro_enabled=False,
        deadzone_enabled=False,
        pinch_strategy="open_stance",
        stance_arm="A",
        stance_open_ratio=0.85,
        stance_min_d45=0.48,
        stance_min_thumb_lat=0.30,
        stance_min_angle_deg=30.0,
        stance_confirm_ms=40,
        stance_confirm_min_frames=2,
        stance_cancel_ratio=0.80,
        stance_cancel_d45=0.40,
        stance_cancel_hold_ms=300,
        pinch_enter_ratio=0.34,
        pinch_exit_ratio=0.45,
        pinch_confirm_ms=40,
        pinch_confirm_min_frames=2,
        double_click_enabled=False,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((700.0, 400.0))

    def _hand_with_thumb(wrist_xy: tuple[float, float], *, thumb_from_p5_l: tuple[float, float]) -> np.ndarray:
        """Place thumb tip (4) explicitly relative to index MCP (5) in palm-scale L units."""
        pts = make_hand(wrist_xy=wrist_xy, scale_l=80.0, pose="two_finger")
        pts[4] = pts[5] + np.array([thumb_from_p5_l[0] * 80.0, thumb_from_p5_l[1] * 80.0])
        return pts

    # 1. Ordinary resting pointing pose: index straight up, thumb TUCKED right next to P5
    #    (d48 ~ 1.05L, BUT d45 ~ 0.18L & thumb_lat ~ 0.08L!) -> MUST stay ACTIVE_MOVE (◯)!
    t = 0
    for _ in range(4):
        lm_tucked = _hand_with_thumb((320.0, 280.0), thumb_from_p5_l=(-0.08, +0.16))
        res = ctrl.step(_obs(t, lm_tucked), bounds)
        assert res.state == AirTouchState.ACTIVE_MOVE
        assert res.photon_active is False
        t += 42
    aim_pos = res.cursor_pos

    # 2. Abduct thumb outward into open pinch stance (2 frames >= 40ms confirm)
    #    -> locks cursor on frame 1 & lights ⊙ on frame 2!
    lm_open_stance = _hand_with_thumb((310.0, 270.0), thumb_from_p5_l=(-0.75, -0.20))
    res_arm1 = ctrl.step(_obs(t, lm_open_stance), bounds)
    assert res_arm1.cursor_pos == aim_pos  # Frozen BEFORE mapper ran on frame 1!
    t += 42
    res_arm = ctrl.step(_obs(t, lm_open_stance), bounds)
    assert res_arm.state == AirTouchState.PRE_PINCH
    assert res_arm.photon_active is True
    assert res_arm.cursor_pos == aim_pos
    t += 42

    # 3. Snap thumb+index closed (d48 <= 0.34L for 2 frames >= 40ms) -> CLICKS at exact aim_pos!
    ctrl.step(_obs(t, _make_airtouch_hand((305.0, 295.0), pinch_ratio=0.22)), bounds)
    t += 42
    res_click = ctrl.step(_obs(t, _make_airtouch_hand((305.0, 295.0), pinch_ratio=0.18)), bounds)
    assert res_click.state == AirTouchState.PINCHED
    assert res_click.clicked is True
    assert res_click.click_pos == aim_pos
    assert res_click.cursor_pos == aim_pos
    t += 42

    # 4. Relax back to tucked-thumb pointing pose -> returns to ◯ with ZERO fly-away!
    res_done = ctrl.step(_obs(t, _hand_with_thumb((305.0, 295.0), thumb_from_p5_l=(-0.08, +0.16))), bounds)
    assert res_done.state == AirTouchState.ACTIVE_MOVE
    assert res_done.photon_active is False
    assert res_done.cursor_pos == aim_pos

    # 5. Stance cancel without clicking: open stance (2 frames) -> relax thumb back near P5 for >= 300ms -> back to ◯, zero click!
    t += 450  # past post-release cooldown
    ctrl.step(_obs(t, _hand_with_thumb((305.0, 295.0), thumb_from_p5_l=(-0.75, -0.20))), bounds)
    t += 42
    ctrl.step(_obs(t, _hand_with_thumb((305.0, 295.0), thumb_from_p5_l=(-0.75, -0.20))), bounds)
    assert ctrl.state == AirTouchState.PRE_PINCH
    for _ in range(10):  # 420ms resting tucked
        t += 42
        res_cancel = ctrl.step(_obs(t, _hand_with_thumb((305.0, 295.0), thumb_from_p5_l=(-0.08, +0.16))), bounds)
        assert res_cancel.clicked is False
    assert ctrl.state == AirTouchState.ACTIVE_MOVE
    assert ctrl.click_count == 1  # Still just the 1 click from step 3!


def test_prism_velocity_scaling_gives_fine_precision_at_low_speed_and_high_gain_at_fast_sweep() -> None:
    cfg = AirTouchConfig()
    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)

    # Slow tremor/aiming: +0.5px/frame at 24 FPS over 10 frames (+5px camera total)
    m_slow = RelativeMapper(cfg)
    m_slow.reanchor((320.0, 240.0), (500.0, 500.0), timestamp_ms=0, raw_scale_l=80.0)
    t = 42
    for i in range(1, 11):
        sx, _ = m_slow.update((320.0 + i * 0.5, 240.0), timestamp_ms=t, raw_scale_l=80.0, bounds=bounds)
        t += 42
    slow_travel = sx - 500.0

    # Fast sweep: +5px in a single 42ms frame (same +5px camera total, 10x faster!)
    m_fast = RelativeMapper(cfg)
    m_fast.reanchor((320.0, 240.0), (500.0, 500.0), timestamp_ms=0, raw_scale_l=80.0)
    fx, _ = m_fast.update((325.0, 240.0), timestamp_ms=42, raw_scale_l=80.0, bounds=bounds)
    fast_travel = fx - 500.0

    # PRISM guarantees fast travel for the same physical displacement is dramatically larger than slow precision travel
    assert slow_travel < 12.0
    assert fast_travel > slow_travel * 3.0


# ---------- 5. Safety: Inactive, Hand Loss Freeze, Physical Mouse Takeover & ExtraInfo ----------

def test_safety_inactive_hand_loss_and_physical_mouse_takeover_never_auto_reclaims() -> None:
    cfg = AirTouchConfig(hand_loss_freeze_ms=120, hand_loss_cancel_ms=300)
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)

    # Inactive controller NEVER moves or clicks even with pinch hand present
    res_idle = ctrl.step(_obs(0, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.15)), bounds)
    assert res_idle.state == AirTouchState.IDLE
    assert res_idle.should_move is False
    assert res_idle.clicked is False
    assert res_idle.photon_visible is False

    # Activate & disappear mid-pre-pinch -> freezes immediately, ZERO click, then cancels to IDLE
    ctrl.activate((600.0, 400.0))
    ctrl.step(_obs(0, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.36)), bounds)
    res_loss = ctrl.step(_obs(42, None), bounds)
    assert res_loss.state == AirTouchState.FROZEN_HAND_LOSS
    assert res_loss.clicked is False
    assert res_loss.should_move is False

    res_timeout = ctrl.step(_obs(400, None), bounds)  # > 300ms loss cancel
    assert res_timeout.state == AirTouchState.IDLE
    assert res_timeout.photon_visible is False

    # Physical mouse takeover ends session immediately and NEVER auto-reclaims on later hand frames
    ctrl.activate((600.0, 400.0))
    ctrl.step(_obs(500, _make_airtouch_hand((320.0, 280.0))), bounds)
    ctrl.on_physical_mouse_takeover("实体鼠标移动")
    assert ctrl.state == AirTouchState.YIELDED_BY_MOUSE
    assert ctrl.is_active is False

    for ts in (542, 584, 626, 2000, 5000):
        res_after = ctrl.step(_obs(ts, _make_airtouch_hand((280.0, 240.0), pinch_ratio=0.15)), bounds)
        assert res_after.state == AirTouchState.YIELDED_BY_MOUSE
        assert res_after.should_move is False
        assert res_after.clicked is False
        assert res_after.photon_visible is False


def test_wh_mouse_ll_conservative_injection_filter() -> None:
    # Own AirTouch SendInput event -> ignored (does NOT yield)
    assert is_airtouch_injected_event(LLMHF_INJECTED, AIRTOUCH_EXTRA_INFO) is True
    assert (
        should_yield_on_mouse_event(
            wparam=WM_MOUSEMOVE,
            flags=LLMHF_INJECTED,
            extra_info=AIRTOUCH_EXTRA_INFO,
            pt_x=800,
            pt_y=500,
            ref_x=100,
            ref_y=100,
        )
        is False
    )

    # Real physical mouse movement (>= 4px) -> MUST yield!
    assert (
        should_yield_on_mouse_event(
            wparam=WM_MOUSEMOVE,
            flags=0,
            extra_info=0,
            pt_x=105,
            pt_y=100,
            ref_x=100,
            ref_y=100,
            move_threshold_px=4,
        )
        is True
    )

    # Real physical mouse button click (even 0px move) -> MUST yield!
    assert (
        should_yield_on_mouse_event(
            wparam=WM_LBUTTONDOWN,
            flags=0,
            extra_info=0,
            pt_x=100,
            pt_y=100,
            ref_x=100,
            ref_y=100,
        )
        is True
    )

    # Another app's injected mouse event (wrong dwExtraInfo) -> conservatively MUST yield!
    assert is_airtouch_injected_event(LLMHF_INJECTED, 0x12345678) is False
    assert (
        should_yield_on_mouse_event(
            wparam=WM_MOUSEMOVE,
            flags=LLMHF_INJECTED,
            extra_info=0x12345678,
            pt_x=120,
            pt_y=100,
            ref_x=100,
            ref_y=100,
        )
        is True
    )


# ---------- 6. 3D Palm Frame, Shadow Mode A/B, and 2500ms Hand-Loss Recovery ----------

def test_3d_palm_frame_thumb_straightness_and_shadow_ab_divergence() -> None:
    from src.airtouch.pinch import compute_pinch_geometry

    # Build a clean 3D metric hand (L_3d = 0.09 m) with thumb extended straight along +x (toward P5 from P17)
    w = np.zeros((21, 3), dtype=np.float64)
    w[0] = [0.0, 0.0, 0.0]       # wrist
    w[9] = [0.0, 0.09, 0.0]      # middle MCP (+y)
    w[5] = [0.03, 0.085, 0.0]    # index MCP (+x = thumb side)
    w[17] = [-0.04, 0.075, 0.0]  # pinky MCP (-x)
    w[8] = [0.03, 0.165, 0.0]    # index tip
    w[1] = [0.03, 0.02, 0.0]
    w[2] = [0.055, 0.04, 0.0]
    w[3] = [0.080, 0.06, 0.0]
    w[4] = [0.105, 0.08, 0.0]    # straight extended thumb -> straightness == 1.0, thumb_abduct_3d > 0.7

    lm_2d = make_hand((320.0, 280.0), scale_l=80.0, pose="two_finger")
    g = compute_pinch_geometry(lm_2d, 80.0, world_landmarks=w)
    assert g.has_3d is True
    assert g.thumb_straightness > 0.99
    assert g.thumb_abduct_3d > 0.70
    assert g.thumb_local_x > 0.90
    assert g.d48_3d > 0.80

    # Shadow A/B divergence: flip P5 and P17 horizontally in 2D (simulating side-profile crossover where t_lat < 0
    # while thumb_perp stays large!). Arm A MUST stay HOVER while Arm B enters PRE_PINCH independently!
    cfg = AirTouchConfig(
        stance_arm="A",
        one_euro_enabled=False,
        deadzone_enabled=False,
        stance_confirm_ms=40,
        stance_confirm_min_frames=2,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((500.0, 400.0))

    lm_flip = make_hand((320.0, 280.0), scale_l=80.0, pose="two_finger")
    # Put thumb wide to the left of P5 (-0.80L), AND cross P17 to the left of P5 so u_lat flips!
    lm_flip[17] = lm_flip[5] + np.array([-35.0, 10.0])
    lm_flip[4] = lm_flip[5] + np.array([-64.0, -10.0])
    g_flip = compute_pinch_geometry(lm_flip, 80.0)
    assert g_flip.thumb_lat < 0.0
    assert g_flip.thumb_perp > 0.70

    t = 0
    ctrl.step(AirTouchObservation(t, lm_flip, 640, 480, world_landmarks=w, track_id=1, handedness="Right"), bounds)
    t += 45
    res = ctrl.step(AirTouchObservation(t, lm_flip, 640, 480, world_landmarks=w, track_id=1, handedness="Right"), bounds)
    assert res.arm_a_state == PinchState.HOVER
    assert res.arm_b_state == PinchState.PRE_PINCH
    assert res.state == AirTouchState.ACTIVE_MOVE  # Primary is Arm A so cursor stays moving


def test_hand_loss_2500ms_recovery_preserves_cursor_and_requires_finger_release() -> None:
    cfg = AirTouchConfig(
        hand_loss_freeze_ms=150,
        hand_loss_cancel_ms=2500,
        one_euro_enabled=False,
        deadzone_enabled=False,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((612.0, 330.0))

    # Establish active hand at (320, 280)
    ctrl.step(_obs(0, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.70)), bounds)
    pos_saved = ctrl.cursor_pos

    # Lose hand for 1200ms (< 2500ms): frozen, Photon hidden after 150ms, ZERO click
    r_loss1 = ctrl.step(_obs(50, None), bounds)
    assert r_loss1.state == AirTouchState.FROZEN_HAND_LOSS
    assert r_loss1.photon_visible is True
    assert r_loss1.clicked is False

    r_loss2 = ctrl.step(_obs(1200, None), bounds)
    assert r_loss2.state == AirTouchState.FROZEN_HAND_LOSS
    assert r_loss2.photon_visible is False
    assert r_loss2.cursor_pos == pos_saved

    # Hand returns at 1300ms ALREADY pinched at a very different camera position (150, 150):
    # MUST NOT jump cursor across gap AND MUST NOT click until fingers are released!
    r_rec1 = ctrl.step(_obs(1300, _make_airtouch_hand((150.0, 150.0), pinch_ratio=0.15)), bounds)
    assert r_rec1.clicked is False
    assert math.hypot(r_rec1.cursor_pos[0] - pos_saved[0], r_rec1.cursor_pos[1] - pos_saved[1]) < 1e-6

    r_rec2 = ctrl.step(_obs(1350, _make_airtouch_hand((150.0, 150.0), pinch_ratio=0.15)), bounds)
    assert r_rec2.clicked is False

    # Now lose hand for >= 2500ms -> cleanly transitions to IDLE (does not reset stored cursor)
    ctrl.step(_obs(1400, None), bounds)
    r_end = ctrl.step(_obs(4000, None), bounds)
    assert r_end.state == AirTouchState.IDLE
    assert r_end.cursor_pos == pos_saved


def test_arm_c_3d_gate_closing_protection_and_active_cancellation() -> None:
    from src.airtouch.mouse_action import Win32MouseInjector

    def _world_hand(*, thumb_x_m: float, thumb_y_m: float = 0.08, thumb_z_m: float = 0.02) -> np.ndarray:
        w = np.zeros((21, 3), dtype=np.float64)
        w[0] = [0.0, 0.0, 0.0]
        w[9] = [0.0, 0.09, 0.0]
        w[5] = [0.03, 0.085, 0.0]
        w[17] = [-0.04, 0.075, 0.0]
        w[8] = [0.03, 0.165, 0.0]
        w[1] = [0.02, 0.02, 0.0]
        w[2] = [0.02 + 0.35 * (thumb_x_m - 0.02), 0.04, thumb_z_m * 0.4]
        w[3] = [0.02 + 0.70 * (thumb_x_m - 0.02), 0.06, thumb_z_m * 0.7]
        w[4] = [thumb_x_m, thumb_y_m, thumb_z_m]
        return w

    def _lm_2d_with_thumb(wrist_xy: tuple[float, float], *, thumb_from_p5_l: tuple[float, float]) -> np.ndarray:
        pts = make_hand(wrist_xy=wrist_xy, scale_l=80.0, pose="two_finger")
        pts[4] = pts[5] + np.array([thumb_from_p5_l[0] * 80.0, thumb_from_p5_l[1] * 80.0])
        return pts

    cfg = AirTouchConfig(
        stance_arm="C",
        double_click_enabled=False,
        one_euro_enabled=False,
        deadzone_enabled=False,
        stance_min_thumb_perp=0.36,
        stance_min_thumb_abd_3d=0.20,
        stance_min_thumb_lx=0.50,
        stance_cancel_thumb_abd_3d=0.08,
        stance_cancel_thumb_lx=0.32,
        stance_confirm_ms=80,
        stance_confirm_min_frames=3,
        stance_cancel_hold_ms=320,
        pinch_enter_ratio=0.34,
        pinch_confirm_ms=40,
        pinch_confirm_min_frames=2,
    )
    ctrl = AirTouchController(cfg)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((800.0, 450.0))

    # 1. Side-view tucked thumb: 2D looks HUGE (t_lat > 0.6, perp > 0.75) so Arm A & B falsely enter PRE_PINCH,
    #    while 3D palm-local thumb is tucked (thumb_x = 0.015 -> abd3d < 0, lx ~ 0.17) -> Arm C MUST stay HOVER!
    lm_fake_2d = _lm_2d_with_thumb((320.0, 280.0), thumb_from_p5_l=(-0.75, -0.15))
    w_tucked = _world_hand(thumb_x_m=0.015, thumb_y_m=0.06, thumb_z_m=0.04)
    t = 0
    for _ in range(5):
        res = ctrl.step(AirTouchObservation(t, lm_fake_2d, 640, 480, world_landmarks=w_tucked, track_id=1, handedness="Right"), bounds)
        assert res.arm_c_state == PinchState.HOVER
        assert res.state == AirTouchState.ACTIVE_MOVE
        t += 42
    assert res.arm_a_state == PinchState.PRE_PINCH
    assert res.arm_b_state == PinchState.PRE_PINCH
    aim_pos = res.cursor_pos

    # 2. Intentional thumb abduction (3 frames / >= 80ms) -> Arm C locks PRE_PINCH (⊙)
    w_open = _world_hand(thumb_x_m=0.085, thumb_y_m=0.075, thumb_z_m=0.01)  # abd3d ~ 0.61, lx ~ 0.94
    for _ in range(3):
        res_arm = ctrl.step(AirTouchObservation(t, lm_fake_2d, 640, 480, world_landmarks=w_open, track_id=1, handedness="Right"), bounds)
        t += 42
    assert res_arm.arm_c_state == PinchState.PRE_PINCH
    assert res_arm.state == AirTouchState.PRE_PINCH
    assert res_arm.photon_active is True
    assert res_arm.cursor_pos == aim_pos

    # 3. CLOSING protection (Xilu §2): thumb closes toward index tip; d48 drops 1.00 -> 0.65 -> 0.42 while
    #    3D abd3d & lx drop BELOW exit thresholds (0.08 / 0.32)! MUST NOT abort PRE_PINCH!
    w_closing = _world_hand(thumb_x_m=0.025, thumb_y_m=0.11, thumb_z_m=0.01)  # abd3d < 0, lx < 0.30
    for d48_step in (0.95, 0.68, 0.44):
        lm_cls = _make_airtouch_hand((320.0, 280.0), pinch_ratio=d48_step)
        r_cls = ctrl.step(AirTouchObservation(t, lm_cls, 640, 480, world_landmarks=w_closing, track_id=1, handedness="Right"), bounds)
        assert r_cls.state == AirTouchState.PRE_PINCH
        assert r_cls.clicked is False
        assert r_cls.cursor_pos == aim_pos
        t += 42

    # Final snap close <= 0.34 (2 frames) with genuine 3D contact (d48_3d <= 0.31) -> CLICKS cleanly at exact aim_pos!
    w_pinched = _world_hand(thumb_x_m=0.03, thumb_y_m=0.155, thumb_z_m=0.005)  # 3D tip close to index tip [0.03, 0.165, 0]
    ctrl.step(AirTouchObservation(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.22), 640, 480, world_landmarks=w_pinched, track_id=1, handedness="Right"), bounds)
    t += 42
    r_clk = ctrl.step(AirTouchObservation(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.16), 640, 480, world_landmarks=w_pinched, track_id=1, handedness="Right"), bounds)
    assert r_clk.state == AirTouchState.PINCHED
    assert r_clk.clicked is True
    assert r_clk.click_pos == aim_pos
    t += 42

    # Release back to tucked hover
    r_rel = ctrl.step(AirTouchObservation(t, lm_fake_2d, 640, 480, world_landmarks=w_tucked, track_id=1, handedness="Right"), bounds)
    assert r_rel.state == AirTouchState.ACTIVE_MOVE
    assert r_rel.cursor_pos == aim_pos

    # 4. Active cancellation: arm again -> tuck thumb back (abd3d < 0.08, d48 stays high, NOT closing) -> cancels cleanly with ZERO click!
    t += 450
    for _ in range(3):
        ctrl.step(AirTouchObservation(t, lm_fake_2d, 640, 480, world_landmarks=w_open, track_id=1, handedness="Right"), bounds)
        t += 42
    assert ctrl.state == AirTouchState.PRE_PINCH
    # Halfway pinch (d48=0.55) then reopen wide -> stays armed, ZERO click
    ctrl.step(AirTouchObservation(t, _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.55), 640, 480, world_landmarks=w_closing, track_id=1, handedness="Right"), bounds)
    t += 42
    r_reopen = ctrl.step(AirTouchObservation(t, lm_fake_2d, 640, 480, world_landmarks=w_open, track_id=1, handedness="Right"), bounds)
    assert r_reopen.state == AirTouchState.PRE_PINCH
    assert r_reopen.clicked is False
    # Now clearly tuck thumb back for >= 360ms -> returns to ACTIVE_MOVE, zero click
    for _ in range(10):
        t += 42
        r_can = ctrl.step(AirTouchObservation(t, lm_fake_2d, 640, 480, world_landmarks=w_tucked, track_id=1, handedness="Right"), bounds)
        assert r_can.clicked is False
    assert ctrl.state == AirTouchState.ACTIVE_MOVE
    assert ctrl.click_count == 1

    # 5. Injector baseline sync/reset prevents stale coordinate fallback takeover
    inj = Win32MouseInjector()
    inj.sync_baseline(1024, 600)
    assert inj.last_injected_pos == (1024, 600)
    inj.reset_tracking()
    assert inj.last_injected_pos is None


def test_arm_c1_default_vs_c3_rollback_and_3d_pinch_contact_blocks_wrist_roll_false_click() -> None:
    def _world_pose(*, thumb_tip: tuple[float, float, float]) -> np.ndarray:
        w = np.zeros((21, 3), dtype=np.float64)
        w[0] = [0.0, 0.0, 0.0]
        w[9] = [0.0, 0.09, 0.0]
        w[5] = [0.03, 0.085, 0.0]
        w[17] = [-0.04, 0.075, 0.0]
        w[8] = [0.03, 0.165, 0.0]
        w[1] = [0.02, 0.02, 0.0]
        w[2] = [0.03, 0.04, 0.0]
        w[3] = [0.04, 0.06, 0.0]
        w[4] = list(thumb_tip)
        return w

    lm_open = make_hand((320.0, 280.0), scale_l=80.0, pose="two_finger")
    lm_open[4] = lm_open[5] + np.array([-60.0, -12.0])

    # Default C1 (stance_use_thumb_lx_gate=False) blocks wrist-rotation 2D overlap (2D d48=0.18, 3D d48=0.45 > 0.31)!
    cfg_c1 = AirTouchConfig(
        stance_arm="C",
        stance_use_thumb_lx_gate=False,
        pinch_enter_ratio=0.34,
        pinch_enter_3d_ratio=0.31,
        one_euro_enabled=False,
        deadzone_enabled=False,
    )
    ctrl = AirTouchController(cfg_c1)
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((500.0, 400.0))

    # Arm with open 3D thumb (abd3d ~ +0.55)
    w_open = _world_pose(thumb_tip=(0.08, 0.075, 0.01))
    t = 0
    for _ in range(3):
        ctrl.step(AirTouchObservation(t, lm_open, 640, 480, world_landmarks=w_open, track_id=1, handedness="Right"), bounds)
        t += 42
    assert ctrl.state == AirTouchState.PRE_PINCH

    # Simulate t=329.22s wrist rotation: 2D d48 collapses to 0.18, BUT 3D thumb tip is 0.04m away in Z (d48_3d = 0.44 > 0.31)!
    w_depth_sep = _world_pose(thumb_tip=(0.03, 0.165, 0.04))
    lm_2d_overlap = _make_airtouch_hand((320.0, 280.0), pinch_ratio=0.18)
    for _ in range(3):
        r_fake = ctrl.step(AirTouchObservation(t, lm_2d_overlap, 640, 480, world_landmarks=w_depth_sep, track_id=1, handedness="Right"), bounds)
        assert r_fake.clicked is False  # 3D contact guard blocks wrist-rotation false click!
        t += 42

    # Now bring thumb tip genuinely close in 3D (d48_3d = 0.11 <= 0.31) -> CLICKS cleanly!
    w_real_touch = _world_pose(thumb_tip=(0.03, 0.155, 0.004))
    ctrl.step(AirTouchObservation(t, lm_2d_overlap, 640, 480, world_landmarks=w_real_touch, track_id=1, handedness="Right"), bounds)
    t += 42
    r_real = ctrl.step(AirTouchObservation(t, lm_2d_overlap, 640, 480, world_landmarks=w_real_touch, track_id=1, handedness="Right"), bounds)
    assert r_real.clicked is True

    # Verify C3 rollback switch still enforces thumb_lx >= 0.50 when explicitly enabled
    from src.airtouch.pinch import PinchDetector, compute_pinch_geometry
    w_low_lx = _world_pose(thumb_tip=(0.052, 0.075, 0.0))  # abd3d ~ +0.24 >= 0.20, but lx ~ 0.48 < 0.50 (with P5 shifted)
    w_low_lx[5] = [0.005, 0.085, 0.0]
    w_low_lx[17] = [-0.065, 0.075, 0.0]
    w_low_lx[4] = [0.030, 0.075, 0.0]
    g_low_lx = compute_pinch_geometry(lm_open, 80.0, world_landmarks=w_low_lx)
    assert g_low_lx.thumb_abduct_3d >= 0.20 and g_low_lx.thumb_local_x < 0.50
    assert PinchDetector(AirTouchConfig(stance_arm="C", stance_use_thumb_lx_gate=False))._is_open_stance(g_low_lx) is True
    assert PinchDetector(AirTouchConfig(stance_arm="C", stance_use_thumb_lx_gate=True))._is_open_stance(g_low_lx) is False
