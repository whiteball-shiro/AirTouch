"""Unit tests for MenuNav — SAO Utils 2 cursor-free menu navigation engine (Phase 0/1)."""

from __future__ import annotations

import numpy as np

from src.airtouch.menunav import (
    MenuNavAction,
    MenuNavConfig,
    MenuNavController,
    MenuNavMode,
    MonitorRect,
    SAOMenuGeometry,
    compute_3d_column_snap_offset,
    evaluate_patch_menu_presence,
    evaluate_submenu_appearance,
    read_sao_menu_metadata,
)


class FakeMenuNavBackend:
    """Deterministic fake Win32 backend for verifying every MenuNav safety & layout invariant."""

    def __init__(
        self,
        *,
        hwnd: int = 0,
        cursor: tuple[int, int] = (1280, 720),
        monitor: MonitorRect = MonitorRect(0, 0, 2560, 1440),
        dpi: float = 1.25,
    ) -> None:
        self.hwnd = hwnd
        self.cursor = cursor
        self.monitor = monitor
        self.dpi = dpi
        self.blocked_rect: tuple[int, int, int, int] | None = None
        self.moves: list[tuple[int, int]] = []
        self.clicks: list[tuple[int, int]] = []
        self.wheels: list[int] = []
        self.cancels: int = 0
        self.sleeps: list[int] = []
        self.close_on_next_click: bool = False
        self.fail_next_move: bool = False
        # Sequence of patches returned by capture_patch_rgb; when exhausted returns last_patch
        self.patch_queue: list[np.ndarray | None] = []
        self.default_patch: np.ndarray | None = None

    def get_menu_hwnd(self, force_refresh: bool = True) -> int:
        return self.hwnd

    def get_monitor_and_dpi(self, x: int, y: int) -> tuple[MonitorRect, float]:
        return self.monitor, self.dpi

    def get_cursor_pos(self) -> tuple[int, int]:
        return self.cursor

    def get_root_hwnd_at(self, x: int, y: int) -> int:
        if not self.hwnd:
            return 9999  # underlying desktop window
        if self.blocked_rect is not None:
            l, t, r, b = self.blocked_rect
            if l <= x < r and t <= y < b:
                return 8888  # MenuSwitch overlay HWND != sao_hwnd
        return self.hwnd

    def move_to(self, x: int, y: int) -> bool:
        if self.fail_next_move:
            self.fail_next_move = False
            return False
        self.cursor = (int(x), int(y))
        self.moves.append((int(x), int(y)))
        return True

    def left_click(self, x: int, y: int) -> bool:
        self.cursor = (int(x), int(y))
        self.clicks.append((int(x), int(y)))
        if self.close_on_next_click:
            self.hwnd = 0
            self.close_on_next_click = False
        return True

    def wheel(self, ticks: int) -> bool:
        self.wheels.append(int(ticks))
        return True

    def send_cancel_hotkey(self) -> bool:
        self.cancels += 1
        self.hwnd = 0
        return True

    def capture_patch_rgb(self, cx: int, cy: int, half_size: int = 20) -> np.ndarray | None:
        if self.patch_queue:
            return self.patch_queue.pop(0)
        return self.default_patch

    def sleep_ms(self, ms: int) -> None:
        self.sleeps.append(int(ms))


def _dark_patch(val: int = 35) -> np.ndarray:
    return np.full((40, 40, 3), val, dtype=np.uint8)


def _bright_menu_patch(val: int = 230) -> np.ndarray:
    return np.full((40, 40, 3), val, dtype=np.uint8)


def test_geometry_matches_sao_live_calibrated_1to1_layout():
    """Verify calibrated 1:1 physical-pixel SAO geometry matches live Band 0/1 measurements."""
    cfg = MenuNavConfig(root_item_count=5)
    geom = SAOMenuGeometry(
        spawn_cursor_px=(1450, 620),
        monitor=MonitorRect(0, 0, 2560, 1440),
        dpi_scale=1.25,
        cfg=cfg,
    )
    # Effective scale is 1.0 (SAO Utils 2 renders 1:1 physical pixels on 125% DPI desktop)
    assert abs(geom.dpi_scale - 1.0) < 1e-6
    x0, y0 = geom.column_anchor_px(0)
    x1, y1 = geom.column_anchor_px(1)
    x2, y2 = geom.column_anchor_px(2)
    # Matches live task-2247 Band 0: x=[1407,1457], Slot 0 y=[525,589]
    assert 1407 <= x0 <= 1457
    assert 525 <= y0 <= 589
    # Matches live task-2247 Band 1: x=[1504,1681]
    assert 1504 <= x1 <= 1681
    assert abs((x2 - x1) - 182) <= 1
    assert y2 == y1


def test_geometry_right_edge_auto_shift_mirrors_launcher_template():
    """Opening deep submenu near right screen edge slides launcher left identically to QML."""
    cfg = MenuNavConfig(root_item_count=5)
    # Spawn near right clamp: logical right = 2560, max_x = 2560 - 365 = 2195
    geom = SAOMenuGeometry(
        spawn_cursor_px=(2450, 600),
        monitor=MonitorRect(0, 0, 2560, 1440),
        dpi_scale=1.25,
        cfg=cfg,
    )
    assert abs(geom.main_x_lpx - 2195.0) < 1e-6
    assert geom.update_right_edge_for_depth(1) == 0.0
    # L2 opens: L1.x = 2195 + 64 + 22 = 2281; L1.x + 182*2 = 2645 > 2560 -> shifts left by -85 px
    delta = geom.update_right_edge_for_depth(2)
    assert abs(delta - (2560.0 - 2645.0)) < 1e-6
    assert abs(geom.main_x_lpx - (2195.0 + delta)) < 1e-6
    px2, _ = geom.column_anchor_px(2)
    assert 0 <= px2 < 2560


def test_session_lifecycle_saves_and_restores_cursor_and_preserves_airtouch_off():
    """MenuNav activates on visibility regardless of AirTouch OFF, then restores cursor on close."""
    backend = FakeMenuNavBackend(hwnd=0, cursor=(420, 310))
    ctrl = MenuNavController(backend, MenuNavConfig(open_settle_ms=100))

    res = ctrl.handle_action(MenuNavAction.DOWN, now_ms=100)
    assert not res.ok and res.reason == "menu_not_visible"
    assert not backend.moves and not backend.clicks and not backend.wheels

    backend.hwnd = 525270
    enter_res = ctrl.sync_visibility(now_ms=200, airtouch_was_enabled=False)
    assert enter_res.mode == MenuNavMode.ACTIVE
    assert ctrl.saved_cursor_px == (420, 310)
    assert ctrl.saved_airtouch_enabled is False
    assert len(backend.moves) == 1

    backend.hwnd = 0
    exit_res = ctrl.sync_visibility(now_ms=500)
    assert exit_res.mode == MenuNavMode.INACTIVE
    assert backend.cursor == (420, 310)
    assert ctrl.saved_airtouch_enabled is False


def test_right_never_clicks_on_leaf_unknown_closed_or_probe_failure():
    """RIGHT is strictly prohibited from dispatching clicks or blindly incrementing depth."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1000, 600))
    cfg = MenuNavConfig(
        open_settle_ms=0,
        wheel_min_interval_ms=0,
        confirm_cooldown_ms=0,
        level_transition_initial_wait_ms=0,
        level_transition_max_wait_ms=0,
        use_local_patch_probe=True,
    )
    ctrl = MenuNavController(backend, cfg)
    ctrl.sync_visibility(now_ms=0)

    # 1. Probe failure (None) even on auto-expanded L1 -> RIGHT stays at L0, ZERO clicks!
    backend.default_patch = None
    r_fail = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=10)
    assert not r_fail.ok and r_fail.reason == "submenu_probe_uncertain"
    assert ctrl.depth == 0 and len(backend.clicks) == 0

    # 2. Dark backdrop at L1 target -> RIGHT stays at L0, ZERO clicks!
    backend.default_patch = _dark_patch(35)
    r_dark = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=20)
    assert not r_dark.ok and r_dark.reason == "submenu_not_visible_at_target"
    assert ctrl.depth == 0 and len(backend.clicks) == 0

    # 3. Valid bright L1, but move_to fails -> depth MUST NOT commit!
    backend.default_patch = _bright_menu_patch(230)
    backend.fail_next_move = True
    r_mvfail = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=30)
    assert not r_mvfail.ok and r_mvfail.reason == "move_submenu_failed"
    assert ctrl.depth == 0 and len(backend.clicks) == 0

    # 4. After scrolling L0 (no confirmed submenu / leaf item) -> RIGHT is a safe no-op, ZERO clicks!
    ctrl.handle_action(MenuNavAction.DOWN, now_ms=40)
    assert ctrl.confirmed_open_depth == 0
    r_leaf = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=50)
    assert not r_leaf.ok and r_leaf.reason == "no_confirmed_submenu"
    assert ctrl.depth == 0 and len(backend.clicks) == 0

    # 5. Menu closed -> RIGHT blocked cleanly, ZERO clicks!
    backend.hwnd = 0
    r_closed = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=60)
    assert not r_closed.ok and r_closed.reason == "menu_not_visible"
    assert len(backend.clicks) == 0


def test_left_move_only_preserves_child_for_right_reentry_and_scroll_collapses():
    """Pure-move LEFT returns to parent without clicking; RIGHT re-enters; scrolling parent collapses child."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1000, 600))
    backend.default_patch = _bright_menu_patch(230)
    cfg = MenuNavConfig(
        left_back_mode="move_only",
        open_settle_ms=0,
        wheel_min_interval_ms=0,
        use_local_patch_probe=True,
    )
    ctrl = MenuNavController(backend, cfg)
    ctrl.sync_visibility(now_ms=0)

    # Enter auto-expanded L1 via RIGHT (0 clicks)
    r_in = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=10)
    assert r_in.ok and r_in.depth == 1 and r_in.reason == "entered_auto_expanded_l1"
    assert len(backend.clicks) == 0

    # Pure-move LEFT back to L0 (0 clicks, L1 still confirmed open!)
    r_back = ctrl.handle_action(MenuNavAction.LEFT, now_ms=20)
    assert r_back.ok and r_back.depth == 0 and r_back.reason == "backed_move_to_L0"
    assert ctrl.confirmed_open_depth == 1 and len(backend.clicks) == 0

    # Immediate RIGHT re-enters existing L1 without clicking!
    r_reenter = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=30)
    assert r_reenter.ok and r_reenter.depth == 1 and r_reenter.reason == "entered_existing_L1"
    assert len(backend.clicks) == 0

    # Go LEFT again, then scroll L0 -> SAO onMovementStarted collapses L1!
    ctrl.handle_action(MenuNavAction.LEFT, now_ms=40)
    r_scroll = ctrl.handle_action(MenuNavAction.DOWN, now_ms=50)
    assert r_scroll.ok and backend.wheels == [-1]
    assert ctrl.confirmed_open_depth == 0

    # Now RIGHT must NOT re-enter collapsed L1 (safe no-op, 0 clicks)
    r_nope = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=60)
    assert not r_nope.ok and r_nope.reason == "no_confirmed_submenu"
    assert ctrl.depth == 0 and len(backend.clicks) == 0

    # LEFT at root L0 stays at L0 without closing menu
    r_root = ctrl.handle_action(MenuNavAction.LEFT, now_ms=70)
    assert r_root.ok and r_root.depth == 0 and r_root.reason == "already_at_root"
    assert backend.cancels == 0


def test_left_click_parent_fallback_mode_collapses_and_blocks_right():
    """Fallback click_parent LEFT clicks checked parent once and prevents RIGHT until CONFIRM re-expands."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1000, 600))
    cfg = MenuNavConfig(
        left_back_mode="click_parent",
        open_settle_ms=0,
        confirm_cooldown_ms=50,
        use_local_patch_probe=False,
    )
    ctrl = MenuNavController(backend, cfg)
    ctrl.sync_visibility(now_ms=0)

    r_in = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=10)
    assert r_in.ok and r_in.depth == 1 and len(backend.clicks) == 0

    r_back = ctrl.handle_action(MenuNavAction.LEFT, now_ms=100)
    assert r_back.ok and r_back.depth == 0 and r_back.reason == "backed_click_to_L0"
    assert len(backend.clicks) == 1
    assert ctrl.confirmed_open_depth == 0

    r_nope = ctrl.handle_action(MenuNavAction.RIGHT, now_ms=200)
    assert not r_nope.ok and r_nope.reason == "no_confirmed_submenu"
    assert len(backend.clicks) == 1


def test_confirm_adaptive_polling_distinguishes_submenu_leaf_close_and_uncertain_probe():
    """CONFIRM handles already-open child, adaptive fade-in, leaf item, app launch close, and uncertain probe."""
    present, luma_p = evaluate_patch_menu_presence(_bright_menu_patch(220))
    assert present is True and luma_p > 200.0
    appeared, mad, luma = evaluate_submenu_appearance(_dark_patch(35), _bright_menu_patch(230))
    assert appeared is True and mad > 150.0 and luma > 200.0

    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1000, 600))
    cfg = MenuNavConfig(
        open_settle_ms=0,
        confirm_cooldown_ms=50,
        level_transition_initial_wait_ms=100,
        level_transition_poll_ms=50,
        level_transition_max_wait_ms=300,
        use_local_patch_probe=True,
    )
    ctrl = MenuNavController(backend, cfg)
    ctrl.sync_visibility(now_ms=0)

    # 1. Fresh open: L0 already has auto-expanded L1 -> CONFIRM moves into L1 WITHOUT clicking!
    backend.patch_queue = [_bright_menu_patch(230)]
    r_auto = ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=10)
    assert r_auto.ok and r_auto.depth == 1 and len(backend.clicks) == 0

    # 2. At L1: CONFIRM clicks once; submenu fades in on 2nd poll -> advances to L2!
    backend.patch_queue = [
        _dark_patch(35),        # before_patch
        _dark_patch(45),        # poll 1 (still fading)
        _bright_menu_patch(235),  # poll 2 (appeared!)
    ]
    r_open = ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=100)
    assert r_open.ok and r_open.depth == 2 and r_open.reason == "confirmed_and_entered_submenu"
    assert len(backend.clicks) == 1 and ctrl.confirmed_open_depth == 2

    # 3. At L2: probe returns None (uncertain) -> does NOT blindly increment depth or repeat click!
    backend.patch_queue = [None]
    backend.default_patch = None
    r_unc = ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=200)
    assert r_unc.ok and r_unc.depth == 2 and r_unc.reason == "confirmed_probe_uncertain"
    assert len(backend.clicks) == 2

    # 4. At L2: leaf item stays open (no new column) -> stays at depth 2
    backend.patch_queue = [_dark_patch(40)]
    backend.default_patch = _dark_patch(42)
    r_leaf = ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=300)
    assert r_leaf.ok and r_leaf.depth == 2 and r_leaf.reason == "confirmed_leaf_or_no_submenu"

    # 5. At L2: clicking app launches & closes menu -> exits immediately and restores cursor (1000, 600)
    backend.close_on_next_click = True
    r_launch = ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=400)
    assert r_launch.ok and r_launch.mode == MenuNavMode.INACTIVE
    assert r_launch.reason == "confirmed_and_menu_closed"
    assert backend.cursor == (1000, 600)


def test_anti_bleed_through_blocks_closed_menu_and_menuswitch_overlay():
    """Never inject wheel/click if target hits non-SAO HWND (desktop or top MenuSwitch)."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1000, 600))
    ctrl = MenuNavController(backend, MenuNavConfig(open_settle_ms=0, confirm_cooldown_ms=200))
    ctrl.sync_visibility(now_ms=0)
    l0_x, l0_y = ctrl.geometry.column_anchor_px(0)

    backend.blocked_rect = (l0_x - 20, l0_y - 20, l0_x + 20, l0_y + 20)
    r_blocked = ctrl.handle_action(MenuNavAction.DOWN, now_ms=100)
    assert not r_blocked.ok and r_blocked.reason == "blocked_outside_sao_hwnd"
    assert not backend.wheels

    backend.blocked_rect = None
    ctrl.confirmed_open_depth = 0
    ctrl.l0_auto_expanded = False
    ctrl.cfg.use_local_patch_probe = False
    ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=150)
    r_cool = ctrl.handle_action(MenuNavAction.CONFIRM, now_ms=200)
    assert not r_cool.ok and r_cool.reason == "cooldown_active"
    assert len(backend.clicks) == 1


def test_physical_mouse_takeover_yields_and_disables_cursor_snapback():
    """Physical mouse has highest priority: yields immediately and never snaps cursor back on close."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(500, 500))
    ctrl = MenuNavController(backend, MenuNavConfig(open_settle_ms=0))
    ctrl.sync_visibility(now_ms=0)

    backend.cursor = (1600, 900)
    ctrl.on_physical_mouse_takeover()
    assert ctrl.mode == MenuNavMode.YIELDED

    r = ctrl.handle_action(MenuNavAction.DOWN, now_ms=100)
    assert not r.ok and r.reason == "yielded_to_physical_mouse"
    assert not backend.wheels

    backend.hwnd = 0
    ctrl.sync_visibility(now_ms=300)
    assert ctrl.mode == MenuNavMode.INACTIVE
    assert backend.cursor == (1600, 900)


def test_cancel_closes_menu_only_when_visible():
    """CANCEL triggers Alt+S only while menu is verified visible."""
    backend = FakeMenuNavBackend(hwnd=525270, cursor=(1000, 600))
    ctrl = MenuNavController(backend, MenuNavConfig(open_settle_ms=500))
    ctrl.sync_visibility(now_ms=0)

    r1 = ctrl.handle_action(MenuNavAction.CANCEL, now_ms=50)
    assert r1.ok and backend.cancels == 1
    r2 = ctrl.handle_action(MenuNavAction.CANCEL, now_ms=100)
    assert not r2.ok and r2.reason == "menu_not_visible"
    assert backend.cancels == 1


def test_read_sao_menu_metadata_graceful_fallback():
    """Missing path falls back cleanly when directory does not exist."""
    fallback = read_sao_menu_metadata(r"Z:\nonexistent_sao_path_xyz")
    assert fallback.root_item_count == 5
    assert fallback.first_item_has_submenu is True
    assert fallback.source_loaded is False


def test_3d_column_snap_offset_centers_on_shifted_button_and_ignores_side_panel():
    """Local bright-band centroid snapper compensates 3D perspective shift without jumping to adjacent panel."""
    # 84x84 dark backdrop with a shifted SAO button (+14 px right, -8 px up) + separate left PanelView
    patch = np.full((84, 84, 3), 40, dtype=np.uint8)
    patch[10:74, 0:16, :] = 220     # Left neighbor PanelView (separated by dark gap 16..38)
    patch[16:52, 38:74, :] = 220    # Actual shifted L0 button centered at x=55.5 (+13.5), y=33.5 (-8.5)
    delta = compute_3d_column_snap_offset(patch, min_bright_luma=138.0)
    assert delta is not None
    dx, dy = delta
    assert 12 <= dx <= 15
    assert -10 <= dy <= -7

