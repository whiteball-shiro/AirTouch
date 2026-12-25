"""Unit tests for MenuNav 2: non-blocking executor, session isolation, quick_rebound decoupling, and gesture router."""

from __future__ import annotations

import threading
import time
import numpy as np

from src.airtouch.controller import AirTouchObservation
from src.airtouch.menunav import (
    MenuNavAction,
    MenuNavConfig,
    MenuNavController,
    MenuNavMode,
    MonitorRect,
)
from src.airtouch.menunav_executor import MenuNavAsyncExecutor
from src.airtouch.menunav_gestures import (
    MenuNavGestureConfig,
    MenuNavGestureRouter,
)
from src.airtouch.palm_arbiter import ArbiterWinner, PalmDirectionalArbiter
from src.airtouch.pinch import PinchDetector, PinchGeometry, PinchState, PositionRingBuffer, compute_pinch_geometry
from src.config import AirTouchConfig
from test_menunav import FakeMenuNavBackend, _bright_menu_patch, _dark_patch
from test_phase3_scroll_and_arbiter import _make_obs


def _make_habit_a_pinch_hand(
    *,
    cx: float = 320.0,
    cy: float = 240.0,
    scale_l: float = 110.0,
    d48_2d: float = 1.25,
    d48_3d: float = 1.15,
    thumb_abd_3d: float = 0.55,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic Habit-A hand: index extended, middle/ring/pinky curled, thumb abducted or pinched."""
    lm = np.zeros((21, 3), dtype=np.float32)
    lm[0, :2] = [cx, cy + 0.55 * scale_l]
    lm[5, :2] = [cx + 0.30 * scale_l, cy - 0.15 * scale_l]
    lm[9, :2] = [cx + 0.05 * scale_l, cy - 0.45 * scale_l]
    lm[13, :2] = [cx - 0.18 * scale_l, cy - 0.35 * scale_l]
    lm[17, :2] = [cx - 0.38 * scale_l, cy - 0.20 * scale_l]

    lm[6, :2] = [cx + 0.30 * scale_l, cy - 0.55 * scale_l]
    lm[7, :2] = [cx + 0.30 * scale_l, cy - 0.85 * scale_l]
    lm[8, :2] = [cx + 0.30 * scale_l, cy - 1.15 * scale_l]

    for mcp, pip, dip, tip in ((9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)):
        mx, my = lm[mcp, :2]
        lm[pip, :2] = [mx, my - 0.10 * scale_l]
        lm[dip, :2] = [mx, my + 0.10 * scale_l]
        lm[tip, :2] = [mx, my + 0.25 * scale_l]

    lm[1, :2] = [cx + 0.22 * scale_l, cy + 0.25 * scale_l]
    lm[2, :2] = [cx + 0.45 * scale_l, cy + 0.05 * scale_l]
    if d48_2d <= 0.25:
        lm[3, :2] = [lm[8, 0] + 0.18 * scale_l, lm[8, 1] + 0.25 * scale_l]
        lm[4, :2] = [lm[8, 0] + d48_2d * scale_l * 0.7, lm[8, 1] + d48_2d * scale_l * 0.7]
    else:
        # Wide open Habit-A stance: d48 >= 1.25, aperture_deg >= 50 deg, thumb_perp >= 0.9
        lm[3, :2] = [cx + 1.05 * scale_l, cy - 0.05 * scale_l]
        lm[4, :2] = [lm[8, 0] + d48_2d * scale_l * 0.86, lm[8, 1] + d48_2d * scale_l * 0.51]

    # 3D world landmarks (right-hand palm frame: x = norm(P5 - P17) along +X, P9-P0 along +Y)
    wl = np.zeros((21, 3), dtype=np.float32)
    L3 = 0.08
    wl[0] = [0.0, -0.50 * L3, 0.0]
    wl[5] = [0.45 * L3, 0.20 * L3, 0.0]
    wl[9] = [0.0, 0.50 * L3, 0.0]
    wl[13] = [-0.25 * L3, 0.40 * L3, 0.0]
    wl[17] = [-0.45 * L3, 0.20 * L3, 0.0]
    wl[8] = [0.45 * L3, 1.15 * L3, 0.0]
    if d48_3d <= 0.25:
        wl[4] = [wl[8, 0] + d48_3d * L3, wl[8, 1], 0.0]
    else:
        dx = max(0.0, thumb_abd_3d) * L3
        dy = -max(0.0, (d48_3d * L3) ** 2 - dx ** 2) ** 0.5 if d48_3d * L3 > dx else 0.0
        wl[4] = [wl[5, 0] + dx, wl[8, 1] + dy, 0.0]
    return lm, wl


class SlowSleepBackend(FakeMenuNavBackend):
    """Fake backend whose sleep_ms actually sleeps in real time to verify non-blocking worker & abort."""

    def sleep_ms(self, ms: int) -> None:
        self.sleeps.append(int(ms))
        time.sleep(float(ms) / 1000.0)


def test_quick_rebound_works_when_double_click_disabled():
    """Decoupling check (Xilu 3.3): Click #1 single-frame quick_rebound works with double_click_enabled=False."""
    cfg = AirTouchConfig(
        pinch_strategy="open_stance",
        stance_arm="C",
        double_click_enabled=False,
        quick_rebound=True,
        stance_confirm_ms=60,
        stance_confirm_min_frames=2,
        pinch_confirm_ms=30,
        pinch_confirm_min_frames=2,
    )
    det = PinchDetector(cfg, arm_override="C")
    hist = PositionRingBuffer()

    # Arm C1 open stance (3 frames @ 40ms)
    g_open = PinchGeometry(1.20, 1.0, 1.0, 1.0, 50.0, 1.0, True, 0.95, thumb_abduct_3d=0.50)
    for t in (0, 40, 80):
        det.update(None, 100.0, (0.0, 0.0), t, hist, geom=g_open, hand_xy=(320.0, 240.0))
    assert det.state == PinchState.PRE_PINCH

    # Single-frame strong contact (d48=0.14, d48_3d=0.14) -> NOT enough for 2-frame regular path
    g_hit = PinchGeometry(0.14, 1.0, 1.0, 1.0, 15.0, 1.0, True, 0.14, thumb_abduct_3d=0.05)
    res_hit = det.update(None, 100.0, (0.0, 0.0), 120, hist, geom=g_hit, hand_xy=(320.0, 240.0))
    assert not res_hit.clicked

    # Immediate next frame rebounds wide open -> triggers click:rebound and exits cleanly to HOVER!
    res_rel = det.update(None, 100.0, (0.0, 0.0), 160, hist, geom=g_open, hand_xy=(320.0, 240.0))
    assert res_rel.clicked is True
    assert res_rel.stance_reason == "click:rebound"
    assert det.state == PinchState.HOVER  # Never enters DOUBLE_CLICK_WINDOW!


def test_async_executor_non_blocking_busy_reject_and_fast_abort_on_takeover():
    """Executor never blocks caller, rejects busy duplicates, and aborts mid-sleep on physical takeover."""
    backend = SlowSleepBackend(hwnd=525270, cursor=(1450, 620))
    backend.patch_queue = [_dark_patch(35)]
    backend.default_patch = _dark_patch(35)  # Stays dark -> polls up to max_wait=240ms
    cfg = MenuNavConfig(
        open_settle_ms=0,
        confirm_cooldown_ms=0,
        level_transition_initial_wait_ms=100,
        level_transition_poll_ms=40,
        level_transition_max_wait_ms=240,
        use_local_patch_probe=True,
    )
    ctrl = MenuNavController(backend, cfg)
    exec_ = MenuNavAsyncExecutor(ctrl)
    try:
        exec_.sync_visibility(now_ms=0)
        ctrl.confirmed_open_depth = 0
        ctrl.l0_auto_expanded = False

        t0 = time.perf_counter()
        sub1 = exec_.submit(MenuNavAction.CONFIRM, now_ms=10)
        submit_ms = (time.perf_counter() - t0) * 1000.0
        assert sub1.accepted is True
        assert submit_ms < 50.0  # Main inference loop NEVER blocks!

        # Submitting a duplicate action while worker is busy is immediately dropped (no burst queue!)
        sub2 = exec_.submit(MenuNavAction.DOWN, now_ms=20)
        assert sub2.accepted is False and sub2.reason == "executor_busy"

        # Physical mouse takeover mid-animation immediately invalidates session & aborts worker!
        time.sleep(0.03)
        t_abort = time.perf_counter()
        exec_.on_physical_mouse_takeover()
        assert exec_.wait_idle(timeout_sec=0.5)
        abort_elapsed_ms = (time.perf_counter() - t_abort) * 1000.0
        assert abort_elapsed_ms < 120.0  # Aborted early instead of sleeping full 240ms!
        snap = exec_.snapshot()
        assert snap.mode == MenuNavMode.YIELDED
        assert snap.dropped_busy_count == 1
        assert snap.aborted_count >= 1
    finally:
        exec_.shutdown()


def test_session_generation_isolation_prevents_cross_session_leak():
    """Closing and reopening the SAO menu bumps session_id so stale tasks never leak."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1450, 620))
    ctrl = MenuNavController(backend, MenuNavConfig(open_settle_ms=0))

    ctrl.sync_visibility(now_ms=0)
    sid1 = ctrl.active_session_id
    assert sid1 == 1

    # Menu closes -> active_session_id becomes 0
    backend.hwnd = 0
    ctrl.sync_visibility(now_ms=100)
    assert ctrl.active_session_id == 0

    # Menu reopens -> new session_id = 2
    backend.hwnd = 525270
    ctrl.sync_visibility(now_ms=200)
    sid2 = ctrl.active_session_id
    assert sid2 == 2

    # Action tagged with stale sid1 is strictly rejected!
    res = ctrl.handle_action(MenuNavAction.DOWN, now_ms=250, expected_session_id=sid1)
    assert not res.ok and res.reason == "session_invalidated"
    assert not backend.wheels


def test_palm_arbiter_menunav_mode_enables_both_axes_when_airtouch_off():
    """MenuNav mode unlocks BOTH scroll & palm-switch independently of AirTouch global OFF."""
    arb = PalmDirectionalArbiter()
    triggered_scroll = False
    for i in range(18):
        t = i * 40
        y_l = 0.0 if i < 4 else -(i - 3) * 0.14
        obs = _make_obs(t, y_l=y_l)
        res = arb.step(
            obs,
            menu_visible=True,
            airtouch_active=False,
            menunav_active=True,
        )
        assert res.allow_palm_switch is True
        assert res.allow_scroll is True
        if res.wheel_ticks != 0 or res.shadow_wheel_ticks != 0:
            triggered_scroll = True
            break
    assert triggered_scroll


def test_gesture_router_mutual_exclusion_guards():
    """Verify post-open guard, Habit-A pinch confirm + release lock + post-confirm palm suppression."""
    router = MenuNavGestureRouter(
        nav_gesture_cfg=MenuNavGestureConfig(
            post_open_guard_ms=400,
            post_confirm_palm_guard_ms=350,
            post_confirm_reconfirm_guard_ms=300,
            allow_menucall_toggle=False,
        )
    )
    # 1. Menu opens at t=1000 -> post-open guard suppresses gestures until t=1400
    st0 = router.step(_make_obs(1000), menu_visible=True)
    assert st0.action is None and st0.reject_reason == "post_open_guard"

    # 2. After guard expires, open palm MUST NOT arm PinchDetector PRE_PINCH!
    for i in range(6):
        st_p = router.step(_make_obs(1500 + i * 40), menu_visible=True)
        assert st_p.pinch_state == PinchState.HOVER

    # 3. Habit-A pinch stance -> snap close -> emits exactly ONE CONFIRM, then blocks open-palm spread!
    lm_open, wl_open = _make_habit_a_pinch_hand(d48_2d=1.25, d48_3d=1.15, thumb_abd_3d=0.55)
    lm_pinch, wl_pinch = _make_habit_a_pinch_hand(d48_2d=0.14, d48_3d=0.14, thumb_abd_3d=0.05)

    for i in range(5):
        obs_a = AirTouchObservation(
            timestamp_ms=2000 + i * 40, landmarks_px=lm_open, frame_width=640, frame_height=480,
            world_landmarks=wl_open, track_id=1, handedness="Right",
        )
        router.step(obs_a, menu_visible=True)

    confirm_count = 0
    for i in range(4):
        obs_c = AirTouchObservation(
            timestamp_ms=2200 + i * 40, landmarks_px=lm_pinch, frame_width=640, frame_height=480,
            world_landmarks=wl_pinch, track_id=1, handedness="Right",
        )
        st_c = router.step(obs_c, menu_visible=True)
        if st_c.action == MenuNavAction.CONFIRM:
            confirm_count += 1
    assert confirm_count == 1  # Never double-confirms while held!

    # 4. Immediately release & spread into open palm -> suppressed by post_confirm_palm_guard!
    obs_rel = AirTouchObservation(
        timestamp_ms=2360, landmarks_px=lm_open, frame_width=640, frame_height=480,
        world_landmarks=wl_open, track_id=1, handedness="Right",
    )
    router.step(obs_rel, menu_visible=True)
    st_spread = router.step(_make_obs(2400), menu_visible=True)
    assert st_spread.action is None
    assert st_spread.reject_reason == "post_confirm_palm_guard"
