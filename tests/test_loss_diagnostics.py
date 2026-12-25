"""Unit tests for 6-layer hand-loss diagnostics & HandTracker additive telemetry."""

from __future__ import annotations

import numpy as np

from airtouch_loss_diag import LossEpisodeTracker, classify_loss_layer
from src.airtouch.controller import AirTouchState
from src.config import TrackerConfig
from src.hand_tracker import DetectedHand, HandTracker, TrackingResult


def _fake_hand(
    *,
    center_xy: tuple[float, float] = (320.0, 240.0),
    scale_l: float = 80.0,
    handedness: str = "Right",
    score: float = 0.92,
) -> DetectedHand:
    pts = np.zeros((21, 2), dtype=np.float64)
    pts[0] = [center_xy[0], center_xy[1] + scale_l * 0.5]
    pts[9] = [center_xy[0], center_xy[1] - scale_l * 0.5]
    return DetectedHand(
        landmarks_px=pts,
        handedness=handedness,
        handedness_score=score,
        wrist_px=pts[0],
        palm_center_px=np.array(center_xy, dtype=np.float64),
        palm_scale_px=scale_l,
    )


def _bare_tracker(cfg: TrackerConfig | None = None) -> HandTracker:
    """Create a HandTracker instance without loading MediaPipe model for pure _select_target_hand tests."""
    tr = object.__new__(HandTracker)
    tr.config = cfg or TrackerConfig()
    tr._landmarker = None
    tr._last_ts_ms = -1
    tr._active_track_id = 0
    tr._last_center = None
    tr._last_scale = 0.0
    tr._last_handedness = ""
    tr._last_ok_ts_ms = None
    tr._debounce_streak = 0
    return tr


def test_hand_tracker_diagnoses_all_rejection_layers_without_altering_logic() -> None:
    tr = _bare_tracker(
        TrackerConfig(
            target_handedness="Right",
            min_handedness_score=0.65,
            same_hand_max_jump_scale=1.8,
        )
    )

    # 1. MediaPipe 0 hands -> mp_no_hands
    r0 = tr._select_target_hand(100, [])
    assert r0.target_hand is None
    assert r0.loss_layer == "mp_no_hands"
    assert r0.raw_hand_count == 0

    # 2. Handedness flipped to Left -> handedness_flip
    r_flip = tr._select_target_hand(140, [_fake_hand(handedness="Left", score=0.88)])
    assert r_flip.target_hand is None
    assert r_flip.loss_layer == "handedness_flip"
    assert r_flip.best_handedness == "Left"

    # 3. Right hand but low handedness score -> handedness_low_score
    r_low = tr._select_target_hand(180, [_fake_hand(handedness="Right", score=0.52)])
    assert r_low.target_hand is None
    assert r_low.identity_uncertain is True
    assert r_low.loss_layer == "handedness_low_score"

    # 4. Valid initial lock -> ok, track_id=1
    r_ok = tr._select_target_hand(220, [_fake_hand(center_xy=(300.0, 240.0), scale_l=80.0)])
    assert r_ok.target_hand is not None
    assert r_ok.loss_layer == "ok"
    assert r_ok.track_id == 1

    # 5. Jump > 1.8L (200 px / 80 px = 2.5L) -> continuity_jump, hand_swapped=True, track_id=2
    r_jump = tr._select_target_hand(260, [_fake_hand(center_xy=(500.0, 240.0), scale_l=80.0)])
    assert r_jump.target_hand is not None
    assert r_jump.hand_swapped is True
    assert r_jump.loss_layer == "continuity_jump"
    assert r_jump.jump_dist_l > 2.4
    assert r_jump.track_id == 2


def test_classify_loss_layer_catches_controller_track_id_mismatch_and_records_cascade() -> None:
    hand = _fake_hand(center_xy=(320.0, 240.0), scale_l=80.0)
    tr_ok_tid2 = TrackingResult(
        timestamp_ms=300,
        all_hands=[hand],
        target_hand=hand,
        track_id=2,
        loss_layer="ok",
        raw_hand_count=1,
        raw_hands_summary="Right:0.92(L=80)",
        best_handedness="Right",
        best_handedness_score=0.92,
    )

    # HandTracker has a valid hand on track_id=2, but AirTouchController is still locked on track_id=1 -> FROZEN!
    layer, reason = classify_loss_layer(
        tr_ok_tid2,
        ctrl_state=AirTouchState.FROZEN_HAND_LOSS,
        ctrl_active_track_id=1,
        ctrl_active_handedness="Right",
    )
    assert layer == "ctrl_track_id_mismatch"
    assert "track_id=1" in reason and "track_id=2" in reason

    # Episode tracker records cascading jump -> ctrl_track_id_mismatch -> recovery cleanly
    ep_trk = LossEpisodeTracker()
    tr_jump = TrackingResult(
        timestamp_ms=260,
        all_hands=[hand],
        target_hand=hand,
        track_id=2,
        hand_swapped=True,
        loss_layer="continuity_jump",
        jump_dist_l=2.5,
        raw_hand_count=1,
        raw_hands_summary="Right:0.92(L=80)",
    )
    assert ep_trk.update(
        condition_id="3_face_front",
        trial_num=1,
        t_sec=1.0,
        t_ms=220,
        layer="ok",
        reason="",
        tr=tr_ok_tid2,
        ctrl_state=AirTouchState.ACTIVE_MOVE,
    ) is None
    assert ep_trk.update(
        condition_id="3_face_front",
        trial_num=1,
        t_sec=1.04,
        t_ms=260,
        layer="continuity_jump",
        reason="jump",
        tr=tr_jump,
        ctrl_state=AirTouchState.FROZEN_HAND_LOSS,
    ) is None
    assert ep_trk.update(
        condition_id="3_face_front",
        trial_num=1,
        t_sec=1.08,
        t_ms=300,
        layer="ctrl_track_id_mismatch",
        reason="mismatch",
        tr=tr_ok_tid2,
        ctrl_state=AirTouchState.FROZEN_HAND_LOSS,
    ) is None
    done = ep_trk.update(
        condition_id="3_face_front",
        trial_num=1,
        t_sec=1.24,
        t_ms=460,
        layer="ok",
        reason="",
        tr=tr_ok_tid2,
        ctrl_state=AirTouchState.ACTIVE_MOVE,
    )
    assert done is not None
    assert done.primary_layer == "continuity_jump"
    assert done.all_layers == "continuity_jump>ctrl_track_id_mismatch"
    assert done.duration_ms == 200
    assert done.recovery_ms == 200


def test_p0_rebind_continuous_discontinuous_wrong_hand_mid_pinch_mouse_takeover_and_persistent_mode() -> None:
    import math
    from src.airtouch.controller import AirTouchController, AirTouchObservation
    from src.airtouch.mapper import ScreenBounds
    from src.config import AirTouchConfig
    from tests.test_airtouch import _make_airtouch_hand

    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    cfg = AirTouchConfig(
        one_euro_enabled=False,
        deadzone_enabled=False,
        hand_loss_cancel_ms=2500,
        rebind_enabled=True,
        rebind_confirm_frames=2,
        rebind_strict_confirm_frames=5,
    )
    ctrl = AirTouchController(cfg)
    ctrl.activate((700.0, 420.0))

    def _obs(t_ms: int, xy: tuple[float, float] | None, *, tid: int = 1, hand: str = "Right",
             swapped: bool = False, unc: bool = False, pinch_ratio: float = 0.80, fist: bool = False) -> AirTouchObservation:
        lm = _make_airtouch_hand(xy, pinch_ratio=pinch_ratio, fist=fist) if xy is not None else None
        return AirTouchObservation(
            timestamp_ms=t_ms,
            landmarks_px=lm,
            frame_width=640,
            frame_height=480,
            track_id=tid,
            handedness=hand,
            hand_swapped=swapped,
            identity_uncertain=unc,
        )

    # 1. Establish track_id=1 at (320, 260)
    r0 = ctrl.step(_obs(0, (320.0, 260.0), tid=1), bounds)
    assert r0.state == AirTouchState.ACTIVE_MOVE
    saved_pos = r0.cursor_pos

    # 2. Brief drop + track_id increments 1->2 with hand_swapped=True on frame 1 (MUST NOT count toward confirm!)
    r_drop = ctrl.step(_obs(45, None, tid=1), bounds)
    assert r_drop.state == AirTouchState.FROZEN_HAND_LOSS
    r_swp = ctrl.step(_obs(90, (340.0, 260.0), tid=2, swapped=True), bounds)
    assert r_swp.state == AirTouchState.FROZEN_HAND_LOSS
    assert r_swp.should_move is False and r_swp.clicked is False

    # Clean frame 1 of new track_id=2 (spatially continuous: 20px = 0.25L) -> candidate 1/2, still frozen
    r_c1 = ctrl.step(_obs(135, (345.0, 260.0), tid=2, swapped=False), bounds)
    assert r_c1.state == AirTouchState.FROZEN_HAND_LOSS
    assert r_c1.stance_reason == "rebind_cand:1/2"
    assert r_c1.cursor_pos == saved_pos

    # Clean frame 2 of new track_id=2 (even if pinched!) -> REBINDS, recovery frame 1 MUST NOT move or click!
    r_c2 = ctrl.step(_obs(180, (350.0, 260.0), tid=2, swapped=False, pinch_ratio=0.15), bounds)
    assert r_c2.state == AirTouchState.ACTIVE_MOVE
    assert r_c2.stance_reason == "rebind:recovered"
    assert r_c2.should_move is False
    assert r_c2.clicked is False
    assert math.hypot(r_c2.cursor_pos[0] - saved_pos[0], r_c2.cursor_pos[1] - saved_pos[1]) < 1e-6
    assert ctrl.rebind_count == 1
    assert ctrl._active_track_id == 2

    # Frame after recovery while still pinched -> MUST NOT click until fingers released!
    r_post = ctrl.step(_obs(225, (350.0, 260.0), tid=2, pinch_ratio=0.15), bounds)
    assert r_post.clicked is False

    # 3. Right disappears leaving ONLY Left hand -> MUST NEVER take over Left hand!
    for k in range(6):
        r_left = ctrl.step(_obs(300 + k * 45, (350.0, 260.0), tid=3, hand="Left"), bounds)
        assert r_left.state == AirTouchState.FROZEN_HAND_LOSS
        assert r_left.clicked is False
    assert ctrl._active_track_id == 2

    # 4. Spatially DISCONTINUOUS Right hand re-enters far away (10, 10) (~5.3L > 4.5L cap!) -> requires strict 5 frames, ZERO jump!
    pos_before_far = ctrl.cursor_pos
    for k in range(4):
        r_far = ctrl.step(_obs(600 + k * 45, (10.0, 10.0), tid=4, hand="Right"), bounds)
        assert r_far.state == AirTouchState.FROZEN_HAND_LOSS
        assert r_far.stance_reason == f"rebind_cand:{k + 1}/5"
        assert r_far.cursor_pos == pos_before_far
    r_far5 = ctrl.step(_obs(780, (10.0, 10.0), tid=4, hand="Right"), bounds)
    assert r_far5.state == AirTouchState.ACTIVE_MOVE
    assert r_far5.should_move is False and r_far5.clicked is False
    assert r_far5.cursor_pos == pos_before_far
    assert ctrl._active_track_id == 4

    # 5. Fist/clutch mid-loss clears clutch cleanly on loss & recovery
    ctrl.step(_obs(825, (10.0, 10.0), tid=4, fist=True), bounds)
    ctrl.step(_obs(960, (10.0, 10.0), tid=4, fist=True), bounds)
    ctrl.step(_obs(1005, (10.0, 10.0), tid=4, fist=True), bounds)
    r_drop_fist = ctrl.step(_obs(1050, None, tid=4), bounds)
    assert r_drop_fist.state == AirTouchState.FROZEN_HAND_LOSS
    assert ctrl.clutch.is_clutched is False

    # 6. Physical mouse takeover -> hand reappearing MUST NEVER rebind, move, or click!
    ctrl.on_physical_mouse_takeover("实体鼠标移动")
    assert ctrl.state == AirTouchState.YIELDED_BY_MOUSE
    for k in range(6):
        r_y = ctrl.step(_obs(1100 + k * 45, (320.0, 260.0), tid=5, hand="Right"), bounds)
        assert r_y.state == AirTouchState.YIELDED_BY_MOUSE
        assert r_y.should_move is False and r_y.clicked is False

    # 7. Persistent-control interface (hand_loss_auto_exit_enabled=False): stays frozen past 2500ms, recovers cleanly!
    cfg_persist = AirTouchConfig(
        one_euro_enabled=False,
        deadzone_enabled=False,
        hand_loss_cancel_ms=2500,
        hand_loss_auto_exit_enabled=False,
        rebind_enabled=True,
    )
    ctrl_p = AirTouchController(cfg_persist)
    ctrl_p.activate((500.0, 300.0))
    ctrl_p.step(_obs(0, (300.0, 250.0), tid=1), bounds)
    r_long = ctrl_p.step(_obs(5000, None, tid=1), bounds)
    assert r_long.state == AirTouchState.FROZEN_HAND_LOSS  # Did NOT auto-exit to IDLE!
    r_back = ctrl_p.step(_obs(5045, (300.0, 250.0), tid=1), bounds)
    assert r_back.state == AirTouchState.ACTIVE_MOVE
    assert r_back.should_move is False and r_back.clicked is False


def test_p1_handedness_debounce_blocks_clicks_rejects_distant_left_and_dedups_overlapping_boxes() -> None:
    from src.airtouch.controller import AirTouchController, AirTouchObservation
    from src.airtouch.mapper import ScreenBounds
    from src.config import AirTouchConfig
    from tests.test_airtouch import _make_airtouch_hand

    def _box_hand(cx: float, cy: float, scale_l: float, handedness: str = "Right", score: float = 0.92) -> DetectedHand:
        pts = _make_airtouch_hand((cx, cy), scale_l=scale_l)
        return DetectedHand(
            landmarks_px=pts,
            handedness=handedness,
            handedness_score=score,
            wrist_px=pts[0],
            palm_center_px=np.mean(pts[[0, 5, 9, 13, 17]], axis=0),
            palm_scale_px=float(np.linalg.norm(pts[9] - pts[0])),
        )

    tr = _bare_tracker(
        TrackerConfig(
            target_handedness="Right",
            min_handedness_score=0.65,
            handedness_debounce_enabled=True,
            handedness_debounce_max_frames=3,
            handedness_debounce_max_dist_scale=1.5,
            duplicate_box_dedup_enabled=True,
        )
    )

    # 1. Lock Right hand at (320, 240)
    h_right = _box_hand(320.0, 240.0, 80.0, "Right", 0.96)
    r1 = tr._select_target_hand(100, [h_right])
    assert r1.target_hand is not None and r1.handedness_debouncing is False
    tid = r1.track_id

    # 2. Motion blur flips same hand at (332, 242) to Left:0.80 for 3 frames -> smoothly debounced (track_id kept!),
    #    then on frame 4 (> max_frames=3) MUST expire and reject as handedness_flip!
    for k in range(3):
        rk = tr._select_target_hand(142 + k * 42, [_box_hand(332.0 + k * 4, 242.0, 78.0, "Left", 0.80)])
        assert rk.target_hand is not None
        assert rk.handedness_debouncing is True
        assert rk.effective_handedness == "Right"
        assert rk.track_id == tid
    r_exp = tr._select_target_hand(142 + 3 * 42, [_box_hand(344.0, 242.0, 78.0, "Left", 0.80)])
    assert r_exp.target_hand is None
    assert r_exp.loss_layer == "handedness_flip"

    # 3. Real Right re-locks, then disappears leaving ONLY a real distant Left hand at waist (80, 440) -> NEVER re-interpreted!
    tr._select_target_hand(310, [_box_hand(320.0, 240.0, 80.0, "Right", 0.96)])
    r_waist = tr._select_target_hand(352, [_box_hand(80.0, 440.0, 80.0, "Left", 0.98)])
    assert r_waist.target_hand is None
    assert r_waist.loss_layer == "handedness_flip"

    # 4. Real two-hand crossing (2 hands both within 1.5L of _last_center, neither matching Right) -> refuses debounce!
    tr._select_target_hand(400, [_box_hand(320.0, 240.0, 80.0, "Right", 0.96)])
    r_cross = tr._select_target_hand(
        442,
        [_box_hand(300.0, 240.0, 80.0, "Left", 0.85), _box_hand(345.0, 245.0, 78.0, "Left", 0.82)],
    )
    assert r_cross.target_hand is None

    # 5. Same-hand overlapping duplicate boxes (Right:0.99 & Right:0.90 overlapping) -> deduplicates without resetting track_id!
    r_base = tr._select_target_hand(500, [_box_hand(320.0, 240.0, 80.0, "Right", 0.96)])
    tid_dup = r_base.track_id
    r_dup = tr._select_target_hand(
        542,
        [_box_hand(322.0, 241.0, 79.0, "Right", 0.99), _box_hand(326.0, 244.0, 62.0, "Right", 0.90)],
    )
    assert r_dup.target_hand is not None
    assert r_dup.dedup_applied is True
    assert r_dup.identity_uncertain is False
    assert r_dup.track_id == tid_dup

    # 6. Two NON-overlapping equidistant Right hands -> still strictly triggers identity_uncertain!
    r_amb = tr._select_target_hand(
        584,
        [_box_hand(230.0, 240.0, 80.0, "Right", 0.95), _box_hand(415.0, 240.0, 80.0, "Right", 0.95)],
    )
    assert r_amb.target_hand is None
    assert r_amb.identity_uncertain is True

    # 7. Controller strictly forbids clicking during handedness_debouncing=True!
    ctrl = AirTouchController(AirTouchConfig(pinch_strategy="basic", pinch_confirm_ms=40, pinch_confirm_min_frames=2))
    bounds = ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    ctrl.activate((500.0, 400.0))
    ctrl.step(AirTouchObservation(0, _make_airtouch_hand((320.0, 240.0), pinch_ratio=0.80), 640, 480, track_id=1, handedness="Right"), bounds)
    for k in range(3):
        r_deb = ctrl.step(
            AirTouchObservation(
                45 + k * 45,
                _make_airtouch_hand((325.0 + k * 2, 240.0), pinch_ratio=0.15),
                640,
                480,
                track_id=1,
                handedness="Right",
                handedness_debouncing=True,
            ),
            bounds,
        )
        assert r_deb.state != AirTouchState.FROZEN_HAND_LOSS  # Hover stays smooth!
        assert r_deb.clicked is False  # Clicking strictly blocked while debouncing!
    assert ctrl.click_count == 0


def test_skin_overlap_glitch_guard_blocks_wild_jitter_without_throttling_fast_sweeps() -> None:
    import math
    from src.airtouch.controller import AirTouchController, AirTouchObservation
    from src.airtouch.mapper import ScreenBounds
    from src.config import AirTouchConfig
    from tests.test_airtouch import _make_airtouch_hand

    bounds = ScreenBounds(0.0, 0.0, 2560.0, 1440.0)
    ctrl = AirTouchController(
        AirTouchConfig(
            one_euro_enabled=False,
            deadzone_enabled=False,
            glitch_guard_enabled=True,
        )
    )
    ctrl.activate((1280.0, 720.0))

    def _obs(t_ms: int, xy: tuple[float, float], *, scale_l: float = 80.0, debouncing: bool = False) -> AirTouchObservation:
        return AirTouchObservation(
            timestamp_ms=t_ms,
            landmarks_px=_make_airtouch_hand(xy, scale_l=scale_l, pinch_ratio=0.80),
            frame_width=640,
            frame_height=480,
            track_id=1,
            handedness="Right",
            handedness_debouncing=debouncing,
        )

    # 1. Anchor at (320, 240), L=80
    r0 = ctrl.step(_obs(0, (320.0, 240.0), scale_l=80.0), bounds)
    assert r0.state == AirTouchState.ACTIVE_MOVE
    pos_anchor = r0.cursor_pos

    # 2. Corrupted handedness_debouncing=True frame jumping +1.2L (96px) -> 0px cursor fling, 0 hand-loss freeze!
    r_deb = ctrl.step(_obs(42, (416.0, 240.0), scale_l=80.0, debouncing=True), bounds)
    assert r_deb.state == AirTouchState.ACTIVE_MOVE
    assert r_deb.should_move is False and r_deb.clicked is False
    assert r_deb.cursor_pos == pos_anchor
    assert ctrl.hand_loss_freeze_count == 0
    # Next clean Right frame returns at (322, 240) -> re-anchors seamlessly with 0px fling!
    r_rec = ctrl.step(_obs(84, (322.0, 240.0), scale_l=80.0, debouncing=False), bounds)
    assert r_rec.cursor_pos == pos_anchor

    # 3. Multi-frame wild bare-arm thrashing (collapse L=11, scale explosion L=155, +/-2.2L teleport) -> 0px fling!
    r_col = ctrl.step(_obs(126, (325.0, 240.0), scale_l=11.0), bounds)
    assert r_col.should_move is False and r_col.cursor_pos == pos_anchor
    r_exp = ctrl.step(_obs(168, (325.0, 240.0), scale_l=155.0), bounds)
    assert r_exp.should_move is False and r_exp.cursor_pos == pos_anchor
    r_jmp1 = ctrl.step(_obs(210, (520.0, 240.0), scale_l=80.0), bounds)
    assert r_jmp1.should_move is False and r_jmp1.cursor_pos == pos_anchor
    r_jmp2 = ctrl.step(_obs(252, (120.0, 240.0), scale_l=80.0), bounds)
    assert r_jmp2.should_move is False and r_jmp2.cursor_pos == pos_anchor

    # 4. Two clean consistent frames at new genuine position (125, 240) -> anti-deadlock re-anchor with 0px jump, then glides!
    r_ok1 = ctrl.step(_obs(294, (125.0, 240.0), scale_l=78.0), bounds)
    assert r_ok1.cursor_pos == pos_anchor  # Consistent with r_jmp2 -> confirmed & zero-jump re-anchored!
    # Now normal fast cross-screen sweep (0.25L/frame = 20px/frame) -> 0 glitch holds, full PRISM glide!
    holds_before = ctrl.glitch_hold_count
    prev_x = r_ok1.cursor_pos[0]
    for k in range(1, 4):
        rs = ctrl.step(_obs(294 + k * 42, (125.0 + k * 20.0, 240.0), scale_l=78.0), bounds)
        assert rs.should_move is True
        assert rs.cursor_pos[0] < prev_x - 100.0  # Full PRISM ballistic speed!
        prev_x = rs.cursor_pos[0]
    assert ctrl.glitch_hold_count == holds_before

    # 5. Legitimate far-sitting foreshortened hand (L=22px smoothly) is NOT blocked!
    ctrl_far = AirTouchController(AirTouchConfig(one_euro_enabled=False, deadzone_enabled=False))
    ctrl_far.activate((1000.0, 600.0))
    ctrl_far.step(_obs(0, (320.0, 240.0), scale_l=22.0), bounds)
    r_far = ctrl_far.step(_obs(42, (315.0, 240.0), scale_l=22.5), bounds)
    assert r_far.should_move is True
    assert ctrl_far.glitch_hold_count == 0
    assert math.hypot(r_far.cursor_pos[0] - 1000.0, r_far.cursor_pos[1] - 600.0) > 1.0
