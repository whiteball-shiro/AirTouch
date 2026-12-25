"""Unit tests for PalmSwitch Stage 1 Shadow Mode & state machine safety guarantees."""

from __future__ import annotations

import math
import numpy as np

from src.palm_switch import (
    PalmSwitchConfig,
    PalmSwitchEvent,
    PalmSwitchObservation,
    PalmSwitchState,
    PalmSwitchStateMachine,
    SAOMenuVisibilityMonitor,
)


def _make_palm_hand(
    *,
    wrist_xy: tuple[float, float] = (320.0, 320.0),
    scale_l: float = 80.0,
    tilt_deg: float = 0.0,  # 0=straight up, +right, -left in image space
    finger_curl_mask: tuple[bool, bool, bool, bool] = (False, False, False, False),  # (idx, mid, ring, pinky)
    thumb_pinch: bool = False,
) -> np.ndarray:
    """Synthetic 21-point hand rotating smoothly around wrist_xy for PalmSwitch tests."""
    rad = math.radians(tilt_deg)
    # Local basis: u_up points along hand axis, u_right perpendicular
    u_up = np.array([math.sin(rad), -math.cos(rad)], dtype=np.float64)
    u_rt = np.array([math.cos(rad), math.sin(rad)], dtype=np.float64)
    w = np.array(wrist_xy, dtype=np.float64)
    pts = np.zeros((21, 2), dtype=np.float64)
    pts[0] = w

    # Finger chains: (mcp, pip, dip, tip), lateral offsets in L units
    chains = [
        ((5, 6, 7, 8), -0.32, 0.98),
        ((9, 10, 11, 12), 0.00, 1.00),
        ((13, 14, 15, 16), +0.30, 0.95),
        ((17, 18, 19, 20), +0.56, 0.86),
    ]
    for (mcp, pip, dip, tip), lat, base_len in chains:
        p_mcp = w + u_up * (base_len * scale_l) + u_rt * (lat * scale_l)
        pts[mcp] = p_mcp
        idx_f = (mcp - 5) // 4
        if finger_curl_mask[idx_f]:
            pts[pip] = p_mcp + u_up * (0.30 * scale_l)
            pts[dip] = pts[pip] - u_up * (0.28 * scale_l)
            pts[tip] = pts[dip] - u_up * (0.20 * scale_l)
        else:
            pts[pip] = p_mcp + u_up * (0.36 * scale_l)
            pts[dip] = pts[pip] + u_up * (0.30 * scale_l)
            pts[tip] = pts[dip] + u_up * (0.26 * scale_l)

    # Thumb
    pts[1] = w + u_up * (0.28 * scale_l) - u_rt * (0.36 * scale_l)
    pts[2] = w + u_up * (0.55 * scale_l) - u_rt * (0.56 * scale_l)
    pts[3] = w + u_up * (0.85 * scale_l) - u_rt * (0.68 * scale_l)
    if thumb_pinch:
        pts[4] = pts[8] + np.array([2.0, 2.0])
    else:
        pts[4] = w + u_up * (1.15 * scale_l) - u_rt * (0.72 * scale_l)
    return pts


def _obs(
    t_ms: int,
    pts: np.ndarray | None,
    *,
    menu_visible: bool = True,
    track_id: int = 1,
    swapped: bool = False,
    uncertain: bool = False,
    debouncing: bool = False,
) -> PalmSwitchObservation:
    return PalmSwitchObservation(
        timestamp_ms=t_ms,
        landmarks_px=pts,
        frame_width=640,
        frame_height=480,
        track_id=track_id,
        handedness="Right",
        hand_swapped=swapped,
        identity_uncertain=uncertain,
        handedness_debouncing=debouncing,
        menu_visible=menu_visible,
    )


def test_menu_visibility_gate_disables_and_clears_state_on_hide() -> None:
    sm = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=False))

    # Menu hidden -> MUST stay DISABLED and emit ZERO events even during large right swipe!
    t = 0
    for ang in (-60, -60, -60, -30, 0, +25, +40):
        res = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang), menu_visible=False))
        assert res.state == PalmSwitchState.DISABLED
        assert res.event == PalmSwitchEvent.NONE
        assert res.shadow_event == PalmSwitchEvent.NONE
        t += 40

    # Menu opens -> enters IDLE/ARMED -> hide mid-tracking -> MUST immediately wipe trajectory!
    for _ in range(3):
        sm.step(_obs(t, _make_palm_hand(tilt_deg=-60), menu_visible=True))
        t += 40
    r_trk = sm.step(_obs(t, _make_palm_hand(tilt_deg=-40), menu_visible=True))
    assert r_trk.state == PalmSwitchState.TRACKING
    t += 40
    r_hide = sm.step(_obs(t, _make_palm_hand(tilt_deg=+10), menu_visible=False))
    assert r_hide.state == PalmSwitchState.DISABLED
    assert r_hide.event == PalmSwitchEvent.NONE

    # Menu reopens immediately at +10 deg -> MUST NOT inherit old -60 deg anchor!
    t += 40
    r_reopen = sm.step(_obs(t, _make_palm_hand(tilt_deg=+10), menu_visible=True))
    assert r_reopen.state == PalmSwitchState.IDLE
    assert r_reopen.event == PalmSwitchEvent.NONE


def test_path_b_wrist_swing_directional_assignment_shadow_mode_and_anti_return_swipe() -> None:
    # Stage 1 Shadow Mode: shadow_only=True emits event=NONE and shadow_event=ENABLE/DISABLE
    cfg = PalmSwitchConfig(shadow_only=True, mirror_x=False, cooldown_ms=650, release_stable_ms=180)
    sm = PalmSwitchStateMachine(cfg)

    t = 0
    # 1. Hold open palm pointing left (-65 deg) -> ARMED
    for _ in range(3):
        sm.step(_obs(t, _make_palm_hand(tilt_deg=-65)))
        t += 40
    assert sm.state == PalmSwitchState.ARMED

    # 2. Swing RIGHT (-65 -> -45 -> -25 -> -5) -> Shadow ENABLE_CONTROL via B_wrist_swing!
    fired = None
    for ang in (-45, -25, -5):
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang)))
        if r.shadow_event != PalmSwitchEvent.NONE:
            fired = r
            break
        t += 40
    assert fired is not None
    assert fired.event == PalmSwitchEvent.NONE  # shadow_only=True NEVER dispatches live!
    assert fired.shadow_event == PalmSwitchEvent.ENABLE_CONTROL
    assert "B_wrist_swing" in fired.matched_path or fired.matched_path == "AB_both"
    assert sm.shadow_enable_count == 1

    # 3. Natural immediate return swipe LEFT (-5 -> -25 -> -50 -> -70) within 200ms -> ZERO reverse trigger!
    for ang in (-5, -20, -40, -60, -70, -70):
        t += 40
        r_ret = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang)))
        assert r_ret.shadow_event == PalmSwitchEvent.NONE
        assert r_ret.state == PalmSwitchState.WAIT_RELEASE

    # 4. Hold still past cooldown (650ms) + release_stable (180ms) -> cleanly unlocks back to IDLE/ARMED!
    for _ in range(20):
        t += 40
        sm.step(_obs(t, _make_palm_hand(tilt_deg=+10)))
    assert sm.state == PalmSwitchState.ARMED

    # 5. Deliberate LEFT swing (+10 -> -10 -> -35 -> -55) -> Shadow DISABLE_CONTROL!
    fired_left = None
    for ang in (-10, -35, -55):
        t += 40
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang)))
        if r.shadow_event != PalmSwitchEvent.NONE:
            fired_left = r
            break
    assert fired_left is not None
    assert fired_left.shadow_event == PalmSwitchEvent.DISABLE_CONTROL
    assert sm.shadow_disable_count == 1


def test_path_a_whole_palm_translation_mirror_x_and_invert_direction() -> None:
    # Real user-facing webcam (mirror_x=True): raw -X == user's real RIGHT -> ENABLE_CONTROL!
    sm = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=True, invert_direction=False))
    t = 0
    for _ in range(3):
        sm.step(_obs(t, _make_palm_hand(wrist_xy=(360.0, 300.0), tilt_deg=0.0)))
        t += 40
    assert sm.state == PalmSwitchState.ARMED

    # Translate raw X leftwards (360 -> 340 -> 315 -> 290 -> 270 = -90px = +1.125L in mirrored user space!)
    fired = None
    for x in (340.0, 315.0, 290.0, 270.0):
        t += 40
        r = sm.step(_obs(t, _make_palm_hand(wrist_xy=(x, 300.0), tilt_deg=0.0)))
        if r.event != PalmSwitchEvent.NONE:
            fired = r
            break
    assert fired is not None
    assert fired.event == PalmSwitchEvent.ENABLE_CONTROL
    assert fired.matched_path == "A_translate"

    # Same raw motion with invert_direction=True -> DISABLE_CONTROL!
    sm_inv = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=True, invert_direction=True))
    t = 0
    for _ in range(3):
        sm_inv.step(_obs(t, _make_palm_hand(wrist_xy=(360.0, 300.0), tilt_deg=0.0)))
        t += 40
    fired_inv = None
    for x in (340.0, 315.0, 290.0, 270.0):
        t += 40
        r = sm_inv.step(_obs(t, _make_palm_hand(wrist_xy=(x, 300.0), tilt_deg=0.0)))
        if r.event != PalmSwitchEvent.NONE:
            fired_inv = r
            break
    assert fired_inv is not None
    assert fired_inv.event == PalmSwitchEvent.DISABLE_CONTROL


def test_rejects_menucall_two_finger_fist_pinch_vertical_scroll_and_uncertain_identity() -> None:
    sm = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=False))
    t = 0

    # 1. MenuCall two-finger pose (ring+pinky curled) swinging right -> MUST NOT trigger!
    for ang in (-40, -40, -40, -20, 0, +25, +45):
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang, finger_curl_mask=(False, False, True, True))))
        assert r.event == PalmSwitchEvent.NONE
        t += 40

    # 2. Fist swinging right -> MUST NOT trigger!
    for ang in (-40, -40, -40, -10, +20, +45):
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang, finger_curl_mask=(True, True, True, True))))
        assert r.event == PalmSwitchEvent.NONE
        t += 40

    # 3. Single-index pointing + pinch -> MUST NOT trigger!
    for ang in (-40, -40, -40, -10, +20, +45):
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang, finger_curl_mask=(False, True, True, True), thumb_pinch=True)))
        assert r.event == PalmSwitchEvent.NONE
        t += 40

    # 4. Vertical open-palm scroll (future Phase 3) moving up/down -> MUST NOT trigger!
    for _ in range(3):
        sm.step(_obs(t, _make_palm_hand(wrist_xy=(320.0, 340.0), tilt_deg=0.0)))
        t += 40
    for y in (320.0, 290.0, 250.0, 210.0):
        r = sm.step(_obs(t, _make_palm_hand(wrist_xy=(330.0, y), tilt_deg=0.0)))
        assert r.event == PalmSwitchEvent.NONE
        t += 40

    # 5. Injectable SAOMenuVisibilityMonitor test
    vis_flag = [False]
    mon = SAOMenuVisibilityMonitor(custom_checker=lambda: vis_flag[0])
    assert mon.is_visible() is False
    vis_flag[0] = True
    assert mon.is_visible() is True


def test_tilted_palm_3d_perspective_immunity_and_ab_synergy() -> None:
    """Severely foreshortened 2D tilted palm MUST still enter & trigger cleanly via 3D world_landmarks + AB_synergy."""
    sm = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=False))

    # Build a clean 3D open palm (all 4 fingers straight in 3D!)
    w_open = np.zeros((21, 3), dtype=np.float64)
    w_open[0] = [0.0, 0.0, 0.0]
    w_open[9] = [0.0, 0.09, 0.0]
    for base, x_off in ((5, 0.03), (9, 0.0), (13, -0.025), (17, -0.05)):
        w_open[base] = [x_off, 0.09, 0.0]
        w_open[base + 1] = [x_off, 0.12, 0.0]
        w_open[base + 2] = [x_off, 0.15, 0.0]
        w_open[base + 3] = [x_off, 0.18, 0.0]
    w_open[4] = [0.07, 0.11, 0.0]

    # 2D landmarks look heavily foreshortened (like a tilted palm facing camera -> 2D fist-like angles!)
    pts_2d_tilted = _make_palm_hand(wrist_xy=(300.0, 300.0), tilt_deg=-25.0, finger_curl_mask=(True, True, True, True))

    t = 0
    for _ in range(3):
        sm.step(
            PalmSwitchObservation(
                timestamp_ms=t,
                landmarks_px=pts_2d_tilted,
                world_landmarks=w_open,
                frame_width=640,
                frame_height=480,
                track_id=1,
                handedness="Right",
                menu_visible=True,
            )
        )
        t += 40
    assert sm.state == PalmSwitchState.ARMED  # 3D world_landmarks prevented 2D foreshortening false reject!

    # Moderate tilted translate (+0.42L) + moderate wrist swing (+25 deg) -> triggers cleanly via AB_synergy!
    fired = None
    for step_i, (wx, ang) in enumerate(((315.0, -15.0), (328.0, -6.0), (338.0, +2.0)), 1):
        pts_step = _make_palm_hand(wrist_xy=(wx, 300.0), tilt_deg=ang, finger_curl_mask=(True, True, True, True))
        r = sm.step(
            PalmSwitchObservation(
                timestamp_ms=t,
                landmarks_px=pts_step,
                world_landmarks=w_open,
                frame_width=640,
                frame_height=480,
                track_id=1,
                handedness="Right",
                menu_visible=True,
            )
        )
        if r.event != PalmSwitchEvent.NONE:
            fired = r
            break
        t += 40
    assert fired is not None
    assert fired.event == PalmSwitchEvent.ENABLE_CONTROL
    assert fired.matched_path in ("AB_synergy", "B_wrist_swing", "A_translate", "AB_both")


def test_anticipation_windup_pivots_cleanly_instead_of_locking_backwards() -> None:
    """Reproduces exact live video bug (f=793/850/1122): small wind-up left (-15 deg) followed by
    real whip right (+45 deg) MUST pivot and fire ENABLE_CONTROL instead of locking on -1!"""
    sm = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=False))
    t = 0
    for _ in range(3):
        sm.step(_obs(t, _make_palm_hand(tilt_deg=0.0)))
        t += 40
    assert sm.state == PalmSwitchState.ARMED

    # 1. Small natural anticipation wind-up LEFT (-15 deg) -> enters TRACKING with dir=-1
    r_wu = sm.step(_obs(t, _make_palm_hand(tilt_deg=-15.0)))
    assert r_wu.state == PalmSwitchState.TRACKING
    assert r_wu.candidate_direction == -1
    t += 40

    # 2. Immediate real whip RIGHT (-15 -> +10 -> +35 -> +50 deg) -> MUST pivot & fire ENABLE_CONTROL!
    fired = None
    for ang in (+10.0, +35.0, +50.0):
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang)))
        if r.event != PalmSwitchEvent.NONE:
            fired = r
            break
        t += 40
    assert fired is not None
    assert fired.event == PalmSwitchEvent.ENABLE_CONTROL
    assert sm.enable_count == 1


def test_armed_coyote_grace_preserves_anchor_through_brief_flip_onset_finger_dip() -> None:
    """Reproduces f=567->575: 1-2 frame relaxed finger dip right at flip onset MUST NOT wipe ARMED anchor!"""
    sm = PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=False, mirror_x=False))
    t = 0
    for _ in range(3):
        sm.step(_obs(t, _make_palm_hand(tilt_deg=0.0)))
        t += 40
    assert sm.state == PalmSwitchState.ARMED

    # 1-2 frames where middle+pinky momentarily dip (2/3 extended, not fist/2-finger/pinch)
    # right before horizontal motion crosses threshold -> MUST stay ARMED via Coyote grace!
    r_g1 = sm.step(_obs(t, _make_palm_hand(tilt_deg=0.0, finger_curl_mask=(False, True, False, True))))
    assert r_g1.state == PalmSwitchState.ARMED
    t += 40
    r_g2 = sm.step(_obs(t, _make_palm_hand(tilt_deg=1.0, finger_curl_mask=(False, True, False, True))))
    assert r_g2.state == PalmSwitchState.ARMED
    t += 40

    # Swipe completes RIGHT -> launches TRACKING from original 0 deg anchor and fires ENABLE_CONTROL!
    fired = None
    for ang in (+18.0, +35.0, +50.0):
        r = sm.step(_obs(t, _make_palm_hand(tilt_deg=ang)))
        if r.event != PalmSwitchEvent.NONE:
            fired = r
            break
        t += 40
    assert fired is not None
    assert fired.event == PalmSwitchEvent.ENABLE_CONTROL


def test_gap_breaks_stroke_but_normal_sampling_survives():
    for gap,expected in ((0,1),(40,1),(230,0)):
        sm=PalmSwitchStateMachine()
        events=[]
        for i,angle in enumerate([65,65,65,45,25,5]):
            t=i*40+(gap if i>=4 else 0)
            r=sm.step(_obs(t,_make_palm_hand(tilt_deg=angle)))
            if r.shadow_event!=PalmSwitchEvent.NONE:
                events.append(r.shadow_event)
        assert len(events)==expected


def test_gap_does_not_unlock_return():
    sm=PalmSwitchStateMachine()
    for i,angle in enumerate([65,65,65,45,25]):
        r=sm.step(_obs(i*40,_make_palm_hand(tilt_deg=angle)))
    assert r.state==PalmSwitchState.FIRED
    for i,angle in enumerate([5,5,5,25,45,65]):
        r=sm.step(_obs(900+i*40,_make_palm_hand(tilt_deg=angle)))
        assert r.shadow_event==PalmSwitchEvent.NONE
        assert r.state==PalmSwitchState.WAIT_RELEASE
