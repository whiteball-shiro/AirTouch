import numpy as np

from src.airtouch.controller import AirTouchController, AirTouchObservation, AirTouchState
from src.airtouch.mapper import ScreenBounds
from src.airtouch.pinch import PinchDetector, PinchGeometry, PinchState
from src.config import AirTouchConfig


def trial(events, enabled=True):
    d = PinchDetector(
        AirTouchConfig(
            quick_rebound=enabled,
            double_click_enabled=True,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
        ),
        arm_override="C",
    )
    d.set_os_double_click_time_ms(500)
    d.state = PinchState.PRE_PINCH
    d._locked_pos = (500.0, 400.0)
    d._pre_freeze_start_ms = 0
    hits = []
    for t, x, z, shift in events:
        g = PinchGeometry(x, 1, 1, 1, 50, 1, z is not None, z or 0, thumb_abduct_3d=0.5)
        r = d.update(None, 100.0, (500.0, 400.0), t, None, geom=g, hand_xy=(20.0 + shift, 10.0))
        if r.clicked:
            hits.append((t, r.click_index))
    return hits


def dclick_trial(events, *, dclick_rebound=True, quick_rebound=True, arm="C", os_ms=500):
    """Run a sequence starting from armed PRE_PINCH with regular Click #1 already helper-friendly."""
    d = PinchDetector(
        AirTouchConfig(
            quick_rebound=quick_rebound,
            dclick_rebound=dclick_rebound,
            double_click_enabled=True,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
        ),
        arm_override=arm,
    )
    d.set_os_double_click_time_ms(os_ms)
    d.state = PinchState.PRE_PINCH
    d._locked_pos = (500.0, 400.0)
    d._pre_freeze_start_ms = 0
    results = []
    for t, x, z, shift in events:
        g = PinchGeometry(x, 1.0, 1.0, 1.0, 60.0, 1.0, z is not None, z or 0.0, thumb_abduct_3d=0.5)
        r = d.update(None, 100.0, (500.0, 400.0), t, None, geom=g, hand_xy=(20.0 + shift, 10.0))
        results.append((t, r))
    return d, results


OPEN = (0, 0.90, 0.65, 0)
TAP = (42, 0.15, 0.18, 0)
UP = (84, 0.8, 0.6, 0)

# Regular Click #1 (fires at t=84) + reopen into DOUBLE_CLICK_WINDOW (at t=140)
C1_AND_REOPEN = [
    (0, 1.40, 0.95, 0),
    (42, 0.12, 0.10, 0),
    (84, 0.10, 0.08, 0),   # Click #1 fires at t=84
    (140, 0.70, 0.55, 0),  # Enters DOUBLE_CLICK_WINDOW
]


def test_rebound_then_regular_second():
    assert trial(
        [OPEN, TAP, (84, 0.39, 0.30, 0), (126, 0.8, 0.6, 0), (210, 0.18, 0.2, 0), (252, 0.18, 0.2, 0)]
    ) == [(126, 1), (252, 2)]


def test_requires_release_and_opt_in():
    assert trial([OPEN, TAP]) == []
    assert trial([OPEN, TAP, UP], False) == []
    assert trial([OPEN, TAP, UP]) == [(84, 1)]


def test_rebound_rejects_glitches():
    for events in (
        [TAP, UP],
        [OPEN, TAP, (170, 0.8, 0.6, 0)],
        [OPEN, TAP, (84, 0.8, 0.6, 24)],
        [OPEN, (42, 0.15, None, 0), UP],
        [OPEN, (42, 0.20, 0.223, 0), UP],
        [OPEN, TAP, (84, 0.8, None, 0)],
    ):
        assert trial(events) == []


def test_regular_held_tap_not_duplicated():
    assert trial([OPEN, TAP, (84, 0.15, 0.18, 0), (126, 0.8, 0.6, 0)]) == [(84, 1)]


# ---- Phase 2 Click #2 Single-Frame Strong-Contact Rebound Tests ----


def test_dclick_rebound_basic_opt_in_and_requires_release():
    seq = C1_AND_REOPEN + [
        (205, 0.12, 0.09, 0),  # 1-frame strong contact
        (268, 0.66, 0.56, 0),  # observed release -> Click #2 rebound fires
    ]
    # Opt-in disabled -> no Click #2
    _, res_off = dclick_trial(seq, dclick_rebound=False)
    assert [(t, r.click_index) for t, r in res_off if r.clicked] == [(84, 1)]

    # Without observed release -> no predictive Click #2
    _, res_norel = dclick_trial(seq[:-1], dclick_rebound=True)
    assert [(t, r.click_index) for t, r in res_norel if r.clicked] == [(84, 1)]

    # Opt-in enabled with full cycle -> Click #2 rebound fires at exact locked pos
    det, res_on = dclick_trial(seq, dclick_rebound=True)
    clicks = [(t, r) for t, r in res_on if r.clicked]
    assert [(t, r.click_index) for t, r in clicks] == [(84, 1), (268, 2)]
    c2 = clicks[1][1]
    assert c2.stance_reason == "double_click:rebound"
    assert c2.state == PinchState.HOVER
    assert c2.just_exited_freeze is True
    assert c2.click_pos == (500.0, 400.0)
    assert c2.dclick_gap_ms == 268 - 84
    assert c2.dclick_end_reason == "success"
    # Pre-dispatch OS-window check remains valid right after firing frame!
    assert det.is_click2_within_window(268 + 40) is True
    assert det.is_click2_within_window(84 + 490) is False


def test_dclick_rebound_two_step_closing_and_two_step_release_and_95ms_jitter():
    # Two-step closing (open -> mid-close -> strong contact -> release, like 170238 t=39.952s)
    seq_close2 = C1_AND_REOPEN + [
        (200, 0.35, 0.27, 0),  # intermediate closing frame (> 0.34)
        (265, 0.17, 0.18, 0),  # strong contact (sum 0.35 <= 0.38)
        (328, 0.85, 0.72, 0),  # release
    ]
    _, res1 = dclick_trial(seq_close2, dclick_rebound=True)
    assert [(t, r.click_index, r.stance_reason) for t, r in res1 if r.clicked] == [
        (84, 1, "click:ArmC(3d_abd)"),
        (328, 2, "double_click:rebound"),
    ]

    # Two-step release (strong contact -> intermediate opening -> full release)
    seq_rel2 = C1_AND_REOPEN + [
        (200, 0.13, 0.11, 0),
        (250, 0.39, 0.28, 0),  # intermediate opening (+0.17 in 3D, > 0.34 in 2D)
        (300, 0.78, 0.62, 0),  # full release (span 100 ms <= 130 ms)
    ]
    _, res2 = dclick_trial(seq_rel2, dclick_rebound=True)
    assert [(t, r.click_index) for t, r in res2 if r.clicked] == [(84, 1), (300, 2)]

    # 95 ms camera jitter on release step (like 171108 t=98.641s)
    seq_jitter = C1_AND_REOPEN + [
        (190, 0.10, 0.06, 0),
        (285, 0.69, 0.62, 0),  # dt = 95 ms <= 110 ms
    ]
    _, res3 = dclick_trial(seq_jitter, dclick_rebound=True)
    assert [(t, r.click_index) for t, r in res3 if r.clicked] == [(84, 1), (285, 2)]


def test_dclick_rebound_regular_2frame_takes_priority_and_never_duplicates():
    seq = C1_AND_REOPEN + [
        (200, 0.12, 0.09, 0),
        (245, 0.14, 0.10, 0),  # regular 2-frame Click #2 fires here!
        (295, 0.85, 0.70, 0),  # release from PINCHED_2 must NOT fire a 3rd click
        (350, 1.10, 0.85, 0),
    ]
    _, res = dclick_trial(seq, dclick_rebound=True)
    clicks = [(t, r.click_index, r.stance_reason) for t, r in res if r.clicked]
    assert clicks == [(84, 1, "click:ArmC(3d_abd)"), (245, 2, "double_click:ArmC")]


def test_dclick_rebound_rejects_glitches_weak_contact_and_non_arm_c():
    bad_tails = [
        # Stale release gap > 110 ms
        [(200, 0.12, 0.09, 0), (330, 0.75, 0.60, 0)],
        # Palm moved > 0.20 * L (25 px > 20 px)
        [(200, 0.12, 0.09, 0), (260, 0.75, 0.60, 25)],
        # Missing 3D on contact
        [(200, 0.12, None, 0), (260, 0.75, 0.60, 0)],
        # Missing 3D on release
        [(200, 0.12, 0.09, 0), (260, 0.75, None, 0)],
        # Weak 3D / sum > 0.38
        [(200, 0.21, 0.23, 0), (260, 0.75, 0.60, 0)],
        # Weak 2D > 0.22
        [(200, 0.24, 0.12, 0), (260, 0.75, 0.60, 0)],
        # Weak 3D > 0.24
        [(200, 0.12, 0.25, 0), (260, 0.75, 0.60, 0)],
        # Non-monotonic (did not actually open past 0.48 / 0.42)
        [(200, 0.12, 0.09, 0), (260, 0.45, 0.38, 0)],
    ]
    for tail in bad_tails:
        _, res = dclick_trial(C1_AND_REOPEN + tail, dclick_rebound=True)
        assert [(t, r.click_index) for t, r in res if r.clicked] == [(84, 1)], f"unexpected hit on {tail}"

    # Arm A must not run Arm C rebound path
    _, res_a = dclick_trial(C1_AND_REOPEN + [(200, 0.12, 0.09, 0), (260, 0.75, 0.60, 0)], arm="A")
    assert [(t, r.click_index) for t, r in res_a if r.clicked] == [(84, 1)]


def test_dclick_rebound_expired_window_never_fires_and_hover_clears_anchor():
    # Window budget = min(470, 500 - 30) = 470 ms -> expires at 84 + 470 = 554 ms
    seq_expired = C1_AND_REOPEN + [
        (460, 0.75, 0.60, 0),  # keep open refreshed
        (510, 0.11, 0.08, 0),  # strong contact at +426 ms
        (570, 0.75, 0.60, 0),  # release at +486 ms (> 470 ms) -> MUST NOT fire!
    ]
    _, res = dclick_trial(seq_expired, dclick_rebound=True)
    assert [(t, r.click_index) for t, r in res if r.clicked] == [(84, 1)]
    assert res[-1][1].dclick_end_reason == "reclose_insufficient"

    # When Click #2 rebound DOES fire, next HOVER frame clears _click1_ts_ms
    seq_valid = C1_AND_REOPEN + [
        (205, 0.12, 0.09, 0),
        (268, 0.66, 0.56, 0),  # rebound Click #2 fires
        (310, 1.30, 0.90, 0),  # next frame in HOVER clears anchor
    ]
    det, res_v = dclick_trial(seq_valid, dclick_rebound=True)
    assert [(t, r.click_index) for t, r in res_v if r.clicked] == [(84, 1), (268, 2)]
    assert det.is_click2_within_window(310) is False


def test_dclick_rebound_anti_triple_click_and_cancel_clears_candidate():
    # Rapid bounce after Click #2 rebound must NEVER produce a 3rd click during cooldown (380 ms)
    seq_bounce = C1_AND_REOPEN + [
        (205, 0.12, 0.09, 0),
        (268, 0.66, 0.56, 0),  # Click #2 rebound fires -> cooldown until 268 + 380 = 648 ms
        (310, 1.40, 0.95, 0),
        (355, 1.40, 0.95, 0),
        (400, 1.40, 0.95, 0),
        (445, 0.10, 0.08, 0),
        (490, 0.10, 0.08, 0),
        (540, 0.80, 0.65, 0),
    ]
    _, res = dclick_trial(seq_bounce, dclick_rebound=True)
    assert [(t, r.click_index) for t, r in res if r.clicked] == [(84, 1), (268, 2)]

    # suppress_until() / cancel_double_click() / reset() clear pending _dclick_tap
    det, _ = dclick_trial(C1_AND_REOPEN + [(205, 0.12, 0.09, 0)], dclick_rebound=True)
    assert det._dclick_tap is not None
    det.suppress_until(300)
    assert det._dclick_tap is None
    g_rel = PinchGeometry(0.75, 1.0, 1.0, 1.0, 60.0, 1.0, True, 0.60, thumb_abduct_3d=0.5)
    r_after = det.update(None, 100.0, (500.0, 400.0), 265, None, geom=g_rel, hand_xy=(20.0, 10.0))
    assert r_after.clicked is False

    det2, _ = dclick_trial(C1_AND_REOPEN + [(205, 0.12, 0.09, 0)], dclick_rebound=True)
    assert det2._dclick_tap is not None
    cancelled, _ = det2.cancel_double_click(230)
    assert cancelled is True
    assert det2._dclick_tap is None
    assert det2.state == PinchState.HOVER


def _make_hand(thumb_tip_2d, thumb_tip_3d, palm_offset=(0.0, 0.0)):
    """Build synthetic 21-point 2D & 3D right hand with controllable thumb-index distance."""
    ox, oy = palm_offset
    pts = np.zeros((21, 2), dtype=np.float32)
    pts[0] = (300.0 + ox, 320.0 + oy)
    pts[5] = (340.0 + ox, 220.0 + oy)
    pts[9] = (300.0 + ox, 210.0 + oy)
    pts[13] = (265.0 + ox, 220.0 + oy)
    pts[17] = (235.0 + ox, 235.0 + oy)
    pts[6] = (340.0 + ox, 175.0 + oy)
    pts[7] = (340.0 + ox, 140.0 + oy)
    pts[8] = (340.0 + ox, 110.0 + oy)  # index tip
    pts[10] = (300.0 + ox, 255.0 + oy)
    pts[12] = (300.0 + ox, 290.0 + oy)
    pts[14] = (265.0 + ox, 260.0 + oy)
    pts[16] = (265.0 + ox, 295.0 + oy)
    pts[18] = (235.0 + ox, 270.0 + oy)
    pts[20] = (235.0 + ox, 300.0 + oy)
    pts[1] = (325.0 + ox, 300.0 + oy)
    pts[2] = (355.0 + ox, 270.0 + oy)
    pts[3] = (380.0 + ox, 235.0 + oy)
    pts[4] = (thumb_tip_2d[0] + ox, thumb_tip_2d[1] + oy)

    w = np.zeros((21, 3), dtype=np.float32)
    # 3D palm scale L = ||P9 - P0|| = 0.10 m; x_axis = normalize(P5 - P17) = (+1, 0, 0)
    w[0] = (0.0, 0.0, 0.0)
    w[5] = (0.04, 0.09, 0.0)
    w[9] = (0.0, 0.10, 0.0)
    w[13] = (-0.03, 0.09, 0.0)
    w[17] = (-0.06, 0.075, 0.0)
    w[8] = (0.04, 0.20, 0.0)
    w[1] = (0.02, 0.02, 0.0)
    w[2] = (0.05, 0.05, 0.0)
    w[3] = (0.07, 0.09, 0.0)
    w[4] = thumb_tip_3d
    return pts, w


def test_dclick_rebound_controller_end_to_end():
    cfg = AirTouchConfig(
        quick_rebound=True,
        dclick_rebound=True,
        double_click_enabled=True,
        pinch_confirm_ms=30,
        dclick_confirm_ms=30,
        dclick_pair_limit=0.33,
    )
    ctrl = AirTouchController(cfg)
    ctrl.set_os_double_click_time_ms(500)
    bounds = ScreenBounds(0, 0, 1920, 1080)
    ctrl.activate((960.0, 540.0))

    # Helper thumb poses relative to index tip (340, 110) and 3D index tip (0.04, 0.20, 0)
    # Scale L_2d ~ 110 px, L_3d = 0.10 m
    pose_stance = ((460.0, 180.0), (0.14, 0.14, 0.0))    # wide open stance (abd3d > 0.20, perp > 0.36)
    pose_pinch = ((346.0, 114.0), (0.046, 0.194, 0.0))   # strong contact (d2 ~ 0.07, d3 ~ 0.08)
    pose_reopen = ((415.0, 150.0), (0.095, 0.155, 0.0))  # clean reopen (d2 ~ 0.77, d3 ~ 0.71)

    def feed(ts_ms, pose, offset=(0.0, 0.0)):
        pts, w = _make_hand(pose[0], pose[1], palm_offset=offset)
        obs = AirTouchObservation(
            timestamp_ms=ts_ms,
            landmarks_px=pts,
            frame_width=640,
            frame_height=480,
            handedness="Right",
            track_id=1,
            world_landmarks=w,
        )
        return ctrl.step(obs, bounds)

    # 1. Arm open stance (3 frames / >= 80 ms)
    for ts in (100, 145, 190):
        r = feed(ts, pose_stance)
    assert r.state == AirTouchState.PRE_PINCH
    lock_pos = r.cursor_pos

    # 2. Regular Click #1 (2 frames >= 30 ms)
    r = feed(235, pose_pinch)
    assert r.clicked is False
    r = feed(280, pose_pinch)
    assert r.clicked is True and r.click_index == 1
    ctrl.note_click1_dispatched(280)

    # 3. Reopen into DOUBLE_CLICK_WINDOW
    r = feed(335, pose_reopen)
    assert r.state == AirTouchState.DOUBLE_CLICK_WINDOW

    # 4. Single-frame strong contact -> immediate observed release -> Click #2 rebound!
    r = feed(395, pose_pinch)
    assert r.clicked is False
    r = feed(455, pose_reopen)
    assert r.clicked is True
    assert r.click_index == 2
    assert r.stance_reason == "double_click:rebound"
    assert r.click_pos == lock_pos
    assert r.should_move is False
    assert r.state == AirTouchState.ACTIVE_MOVE
    assert ctrl.double_click_count == 1
    assert ctrl.can_dispatch_click2(455 + 30) is True
    assert ctrl.can_dispatch_click2(280 + 490) is False

    # 5. Next frame resumes normal movement cleanly with zero jump!
    r_next = feed(505, pose_reopen, offset=(15.0, 0.0))
    assert r_next.clicked is False
    assert r_next.state == AirTouchState.ACTIVE_MOVE


# ---- Phase 2 Group D (Entry-Only Reopen 3D = 0.35), Replay Terminal-Frame & Pad Logger Tests ----


def test_group_d_entry_reopen_3d_scoped_only_to_pinched_entry():
    """dclick_entry_reopen_3d_ratio=0.35 ONLY relaxes PINCHED -> DOUBLE_CLICK_WINDOW entry;
    both Click #1 and Click #2 rebound release gates MUST remain strictly 0.42."""
    # 1. PINCHED -> DOUBLE_CLICK_WINDOW entry at d48=0.60, d48_3d=0.38
    seq_short_entry = [
        (0, 1.40, 0.95, 0),
        (42, 0.12, 0.10, 0),
        (84, 0.10, 0.08, 0),   # Click #1
        (140, 0.60, 0.38, 0),  # 0.35 <= 0.38 < 0.42
        (195, 0.14, 0.12, 0),
        (240, 0.14, 0.12, 0),  # Regular Click #2
    ]

    def run_cfg(entry_r3d):
        d = PinchDetector(
            AirTouchConfig(
                quick_rebound=True,
                dclick_rebound=True,
                double_click_enabled=True,
                pinch_confirm_ms=30,
                dclick_confirm_ms=30,
                dclick_pair_limit=0.33,
                dclick_reopen_3d_ratio=0.42,
                dclick_entry_reopen_3d_ratio=entry_r3d,
            ),
            arm_override="C",
        )
        d.set_os_double_click_time_ms(500)
        d.state = PinchState.PRE_PINCH
        d._locked_pos = (500.0, 400.0)
        d._pre_freeze_start_ms = 0
        hits = []
        for t, x, z, shift in seq_short_entry:
            g = PinchGeometry(x, 1.0, 1.0, 1.0, 60.0, 1.0, True, z, thumb_abduct_3d=0.5)
            r = d.update(None, 100.0, (500.0, 400.0), t, None, geom=g, hand_xy=(20.0 + shift, 10.0))
            if r.clicked:
                hits.append((t, r.click_index, r.stance_reason))
        return hits

    # Group C (entry_r3d=0.0 -> 0.42) stays in PINCHED -> no Click #2
    assert run_cfg(0.0) == [(84, 1, "click:ArmC(3d_abd)")]
    # Group D (entry_r3d=0.35) enters DOUBLE_CLICK_WINDOW -> regular Click #2 fires
    assert run_cfg(0.35) == [(84, 1, "click:ArmC(3d_abd)"), (240, 2, "double_click:ArmC")]

    # 2. Click #1 quick_rebound release MUST STILL require d48_3d >= 0.42 (0.38 rejected!)
    d1 = PinchDetector(
        AirTouchConfig(
            quick_rebound=True,
            dclick_rebound=True,
            double_click_enabled=True,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_reopen_3d_ratio=0.42,
            dclick_entry_reopen_3d_ratio=0.35,
        ),
        arm_override="C",
    )
    d1.set_os_double_click_time_ms(500)
    d1.state = PinchState.PRE_PINCH
    d1._locked_pos = (500.0, 400.0)
    d1._pre_freeze_start_ms = 0
    c1_hits = []
    for t, x, z in [(0, 0.90, 0.65), (42, 0.12, 0.10), (84, 0.62, 0.38)]:
        g = PinchGeometry(x, 1.0, 1.0, 1.0, 60.0, 1.0, True, z, thumb_abduct_3d=0.5)
        r = d1.update(None, 100.0, (500.0, 400.0), t, None, geom=g, hand_xy=(20.0, 10.0))
        if r.clicked:
            c1_hits.append((t, r.click_index))
    assert c1_hits == []

    # 3. Click #2 dclick_rebound release MUST STILL require d48_3d >= 0.42 (0.38 rejected!)
    d2 = PinchDetector(
        AirTouchConfig(
            quick_rebound=True,
            dclick_rebound=True,
            double_click_enabled=True,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
            dclick_reopen_3d_ratio=0.42,
            dclick_entry_reopen_3d_ratio=0.35,
        ),
        arm_override="C",
    )
    d2.set_os_double_click_time_ms(500)
    d2.state = PinchState.PRE_PINCH
    d2._locked_pos = (500.0, 400.0)
    d2._pre_freeze_start_ms = 0
    c2_hits = []
    for t, x, z in [
        (0, 1.40, 0.95),
        (42, 0.12, 0.10),
        (84, 0.10, 0.08),
        (140, 0.70, 0.55),  # enters DOUBLE_CLICK_WINDOW
        (200, 0.11, 0.09),  # strong single-frame contact
        (260, 0.62, 0.38),  # release 3D=0.38 < 0.42 -> MUST NOT fire Click #2 rebound!
    ]:
        g = PinchGeometry(x, 1.0, 1.0, 1.0, 60.0, 1.0, True, z, thumb_abduct_3d=0.5)
        r = d2.update(None, 100.0, (500.0, 400.0), t, None, geom=g, hand_xy=(20.0, 10.0))
        if r.clicked:
            c2_hits.append((t, r.click_index))
    assert c2_hits == [(84, 1)]


def test_replay_episode_handles_terminal_rebound_hover_without_borrowing():
    from compare_dclick_rebound import replay_episode

    def row(t_ms, st, d2, d3, clk="0"):
        return {
            "t_sec": f"{t_ms / 1000.0:.3f}",
            "capture_ms": str(t_ms),
            "hand_ok": "1",
            "live_level": "live_full",
            "arm_c_state": st,
            "d48": str(d2),
            "d45": "1.0",
            "t_lat": "1.0",
            "thumb_perp": "1.0",
            "ang_deg": "60.0",
            "thumb_straight": "1.0",
            "has_depth": "1",
            "d48_3d": str(d3),
            "thumb_lx": "0.8",
            "thumb_ly": "0.0",
            "thumb_lz": "0.0",
            "thumb_abd_3d": "0.5",
            "L_px": "100.0",
            "hand_cx": "20.0",
            "hand_cy": "10.0",
            "clicked": clk,
        }

    # Terminal frame at t=260 has arm_c_state=="hover" (live double_click:rebound returned HOVER);
    # Subsequent hover frames at t=310..400 belong to the next interval and MUST NOT be borrowed.
    rows = [
        row(0, "pre_pinch", 1.40, 0.95),
        row(42, "pre_pinch", 0.12, 0.10),
        row(84, "pinched", 0.10, 0.08, "1"),
        row(140, "double_click_window", 0.75, 0.60),
        row(200, "double_click_window", 0.11, 0.12),
        row(260, "hover", 0.56, 0.45, "1"),   # terminal hover frame: Click #2 rebound fires here
        row(310, "hover", 0.10, 0.08),        # post-episode hover noise (must NOT be fed)
        row(360, "hover", 0.10, 0.08),
    ]
    cfg = AirTouchConfig(
        quick_rebound=True,
        dclick_rebound=True,
        double_click_enabled=True,
        pinch_confirm_ms=30,
        dclick_confirm_ms=30,
        dclick_pair_limit=0.33,
    )
    events, aborted = replay_episode(rows, 0, len(rows), cfg)
    assert aborted == []
    assert [(e["click_index"], e["row"], e["reason"]) for e in events] == [
        (1, 2, "click:ArmC(3d_abd)"),
        (2, 5, "double_click:rebound"),
    ]


def test_pad_event_logger_persistence_and_summary(tmp_path):
    import json
    from src.airtouch.native_clicks import PadEventLogger

    logger = PadEventLogger(tmp_path, os_dblclk_ms=500, trial_tag="group_d_test", initial_mode="double")
    logger.record_event("single", x=160, y=140, mode="double", gap_ms=0, button="大按钮 120px")
    logger.record_event("double", x=160, y=140, mode="double", gap_ms=210, button="大按钮 120px")
    logger.record_control("mode_change", mode="single")
    logger.record_event("single", x=460, y=130, mode="single", gap_ms=1200, button="中按钮 64px")
    logger.record_event("double", x=460, y=130, mode="single", gap_ms=190, button="中按钮 64px")
    logger.record_event("triple", x=460, y=130, mode="single", gap_ms=150, button="中按钮 64px")

    s1 = logger.finalize()
    # Repeat after a synthetic elapsed-time change to catch rounding-dependent drift.
    logger._start_mono -= 2.0
    s2 = logger.finalize()  # idempotent
    assert s1 == s2
    assert logger.events_path.exists()
    assert logger.summary_path.exists()

    lines = [json.loads(line) for line in logger.events_path.read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "session_start"
    assert lines[-1]["event"] == "session_end"
    assert [l["event"] for l in lines[1:-1]] == ["single", "double", "mode_change", "single", "double", "triple"]

    saved = json.loads(logger.summary_path.read_text(encoding="utf-8"))
    assert saved["trial_tag"] == "group_d_test"
    assert saved["native_single_clicks"] == 2
    assert saved["native_double_clicks_wm_lbuttondblclk"] == 2
    assert saved["native_triple_click_candidates"] == 1
    assert saved["false_double_in_single_mode"] == 1
    assert saved["double_gap_ms"] == {"n": 2, "min": 190, "median": 210, "p95": 210, "max": 210}
    assert saved["per_button"]["大按钮 120px"] == {"single": 1, "double": 1}


def test_cancel_double_click_window_during_pinched_blocks_future_double_click():
    """Calling cancel_double_click_window while still in PINCHED (e.g. unrelated foreground switch)
    must invalidate Click #1's double-click intent so opening & re-pinching never fires Click #2."""
    cfg = AirTouchConfig(
        quick_rebound=True,
        dclick_rebound=True,
        double_click_enabled=True,
        pinch_confirm_ms=30,
        dclick_confirm_ms=30,
        dclick_pair_limit=0.33,
        dclick_entry_reopen_3d_ratio=0.35,
    )
    ctrl = AirTouchController(cfg)
    ctrl.set_os_double_click_time_ms(500)
    bounds = ScreenBounds(0, 0, 1920, 1080)
    ctrl.activate((960.0, 540.0))

    pose_stance = ((460.0, 180.0), (0.14, 0.14, 0.0))
    pose_pinch = ((346.0, 114.0), (0.046, 0.194, 0.0))
    pose_reopen = ((415.0, 150.0), (0.095, 0.155, 0.0))

    def feed(ts_ms, pose):
        pts, w = _make_hand(pose[0], pose[1])
        obs = AirTouchObservation(
            timestamp_ms=ts_ms,
            landmarks_px=pts,
            frame_width=640,
            frame_height=480,
            handedness="Right",
            track_id=1,
            world_landmarks=w,
        )
        return ctrl.step(obs, bounds)

    for ts in (100, 145, 190):
        r = feed(ts, pose_stance)
    assert r.state == AirTouchState.PRE_PINCH
    feed(235, pose_pinch)
    r1 = feed(280, pose_pinch)
    assert r1.clicked is True and r1.click_index == 1 and r1.state == AirTouchState.PINCHED
    ctrl.note_click1_dispatched(280)

    # Unrelated foreground switch while fingers are STILL pinched!
    cancelled = ctrl.cancel_double_click_window("foreground_changed", 300)
    assert cancelled is True
    assert ctrl.dclick_end_reasons.get("foreground_changed") == 1
    assert ctrl.can_dispatch_click2(340) is False

    # Now user opens fingers and quickly pinches again -> MUST return to ACTIVE_MOVE, NEVER DOUBLE_CLICK_WINDOW or Click #2!
    r_open = feed(330, pose_reopen)
    assert r_open.state == AirTouchState.ACTIVE_MOVE
    assert r_open.clicked is False
    r_p1 = feed(375, pose_pinch)
    r_p2 = feed(420, pose_pinch)
    assert r_p1.clicked is False and r_p2.clicked is False
    assert ctrl.double_click_count == 0


