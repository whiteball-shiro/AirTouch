import threading
from test_menunav import FakeMenuNavBackend
from src.airtouch.menunav import MenuNavAction as A, MenuNavController, MenuNavConfig
from src.airtouch.menunav_executor import MenuNavAsyncExecutor


def lab():
    b = FakeMenuNavBackend(hwnd=42)
    e = MenuNavAsyncExecutor(MenuNavController(b, MenuNavConfig()))
    e.sync_visibility(0)
    return b, e


def test_toggle_renews_visible_session():
    b, e = lab()
    try:
        old = e.controller.active_session_id
        e.invalidate_current_session("toggle_live_mode")
        e.sync_visibility(900)
        assert e.controller.active_session_id > old
        assert e.submit(A.DOWN, 2000).accepted
    finally:
        e.shutdown()


def test_cancel_failure_and_disabled():
    b, e = lab()
    try:
        b.send_cancel_hotkey = lambda: False
        assert e.submit(A.CANCEL, 900).accepted
        assert e.wait_idle()
        e.sync_visibility(1000)
        assert e.controller.is_active
        e.controller.cfg.allow_alt_s_cancel = False
        assert e.submit(A.CANCEL, 1100).reason == "cancel_disabled"
    finally:
        e.shutdown()


def test_cancel_once_during_send_and_until_hidden():
    b, e = lab()
    entered, release = threading.Event(), threading.Event()
    def slow():
        b.cancels += 1
        entered.set()
        return release.wait(1)
    b.send_cancel_hotkey = slow
    try:
        assert e.submit(A.CANCEL, 1000).accepted and entered.wait(1)
        assert not e.submit(A.CANCEL, 1010).accepted
        release.set()
        assert e.wait_idle()
        assert not e.submit(A.CANCEL, 1350).accepted
        assert not e.submit(A.DOWN, 1351).accepted
        assert b.cancels == 1
        b.hwnd = 0
        e.sync_visibility(1400)
        b.hwnd = 42
        e.sync_visibility(1500)
        assert e.submit(A.CANCEL, 2500).accepted
        assert e.wait_idle() and b.cancels == 2
    finally:
        release.set()
        e.shutdown()


def test_pending_hook_interrupt_during_final_target_check():
    from src.airtouch.mouse_action import PhysicalMouseAndEscMonitor
    b, e = lab()
    try:
        mon = PhysicalMouseAndEscMonitor()
        e.controller.interrupt_pending = mon.interrupt_pending
        original = b.get_root_hwnd_at
        def trigger(x, y):
            mon._takeover_flag = True
            return original(x, y)
        b.get_root_hwnd_at = trigger
        assert e.submit(A.DOWN, 1900).accepted
        assert e.wait_idle()
        assert mon.interrupt_pending() and not b.wheels
        assert not e.snapshot().last_result.ok
        assert mon.consume_takeover()[0]
        mon._esc_flag = True
        assert e.submit(A.CONFIRM, 2900).accepted
        assert e.wait_idle() and not b.clicks
        assert mon.consume_esc()
    finally:
        e.shutdown()


def test_close_sent_but_menu_stays_visible():
    b, e = lab()
    try:
        b.send_cancel_hotkey = lambda: True
        sid = e.controller.active_session_id
        assert e.submit(A.CANCEL, 1000).accepted
        assert e.wait_idle()
        e._close_deadline = 0
        e.sync_visibility(2300)
        assert e.controller.active_session_id > sid
        assert e.submit(A.DOWN, 3000).accepted
    finally:
        e.shutdown()
