"""Unit tests for FixedTimelinePacer (30->24 FPS no aliasing), SingleInstanceGuard, and Tray icons."""

from __future__ import annotations

import uuid

from src.camera import FixedTimelinePacer
from src.single_instance import SingleInstanceGuard
from src.tray import build_tray_icon_image


def test_fixed_timeline_pacer_avoids_30_to_15_fps_aliasing() -> None:
    """Simulate a 30 FPS camera (dt = 33.333 ms) paced to target_fps = 24."""
    pacer = FixedTimelinePacer(24.0)
    emitted = 0
    dt = 1.0 / 30.0
    total_sec = 10.0
    steps = int(total_sec * 30)

    for i in range(steps):
        if pacer.should_run(i * dt):
            emitted += 1

    fps = emitted / total_sec
    # Must achieve ~24 FPS (old 0.85 reset pacer collapsed to 15 FPS!)
    assert 23.0 <= fps <= 24.5


def test_fixed_timeline_pacer_unlimited_and_stall_snap() -> None:
    p_unlim = FixedTimelinePacer(0.0)
    assert all(p_unlim.should_run(i * 0.01) for i in range(20))

    p = FixedTimelinePacer(24.0)
    assert p.should_run(1.0) is True
    # Simulate a 5-second stall -> snaps forward instead of bursting 120 frames
    assert p.should_run(6.0) is True
    assert p.should_run(6.005) is False


def test_single_instance_mutex_blocks_duplicate_and_releases_cleanly() -> None:
    mutex_name = f"Local\\MenuCall_UnitTest_{uuid.uuid4().hex}"
    g1 = SingleInstanceGuard(mutex_name)
    g2 = SingleInstanceGuard(mutex_name)
    try:
        assert g1.acquire() is True
        assert g1.already_running is False
        assert g2.acquire() is False
        assert g2.already_running is True
    finally:
        g1.release()
        g2.release()

    # After g1 released, a fresh guard can acquire cleanly
    g3 = SingleInstanceGuard(mutex_name)
    try:
        assert g3.acquire() is True
    finally:
        g3.release()


def test_tray_icon_images_render_for_all_states() -> None:
    for state in ("live", "dry_run", "paused", "error"):
        img = build_tray_icon_image(state, size=64)
        assert img.size == (64, 64)
        assert img.mode == "RGBA"


def test_tray_menu_builds_all_items_and_submenus_cleanly() -> None:
    import queue
    from src.tray import TrayController, TraySnapshot

    q: queue.Queue = queue.Queue()
    ctrl = TrayController(q, TraySnapshot(camera_index=0, available_cameras=(0, 1)))
    menu = ctrl._build_menu()
    # Trigger pystray's lazy generator & _assert_action validation across root + submenus
    root_items = list(menu.items)
    assert len(root_items) > 0
    for item in root_items:
        _ = item.visible
        if item.submenu is not None:
            sub_items = list(item.submenu.items)
            assert len(sub_items) >= 3
            for sub in sub_items:
                _ = sub.visible
                _ = sub.checked
