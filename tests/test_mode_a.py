"""DSH-013 offline regression for integrated/desktop.py App (AirTouch 0.8 mode A).

Uses only unittest/mock and lightweight fakes with App.__new__; App.__init__
is never called, no camera/tracker/UI/hook/service/config is touched. Run:
    reports/AirTouchDev/runtime/python.exe -B -m unittest discover -s tests -p test_mode_a.py
"""

from __future__ import annotations

import ast
import inspect
import queue
from pathlib import Path
import sys
import types
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import integrated.desktop as D  # noqa: E402  (module top-level only defines/chdir; no App instance)


class StopLoop(Exception):
    pass


class OfflineNav:
    """Fake desktop menu bridge with no SAO connected: only desktop-facing API."""

    def __init__(self):
        self.enabled = False
        self.events = []
        self.ready = None
        self.server = None

    def enable(self, value):
        self.events.append(("enable", bool(value)))
        self.enabled = bool(value)
        if value:
            self.ready = None

    def reset(self):
        self.events.append(("reset",))

    def step(self, *args, **kwargs):
        raise AssertionError("cursor mode must not route gestures into MenuNav")

    def close(self):
        self.events.append(("close",))


def make_app(*, nav=None):
    """Construct an App shell without __init__ and inject mocks/fakes."""
    a = D.App.__new__(D.App)
    a.c = types.SimpleNamespace(airtouch=types.SimpleNamespace(double_click_enabled=True))
    a.cam = mock.MagicMock()
    a.cam.is_connected = True
    a.cam.is_running = True
    a.sm = mock.MagicMock()
    a.act = mock.MagicMock()
    a.air = mock.MagicMock()
    a.air.is_active = False
    a.mon = mock.MagicMock()
    a.mon.is_healthy = True
    a.mon._kbd_hook_ok = True
    a.mouse = mock.MagicMock()
    a.mouse.last_injected_pos = None
    a.ph = mock.MagicMock()
    a.nav = nav if nav is not None else mock.MagicMock()
    a.menu_watch = mock.MagicMock()
    a.menu_watch.is_visible.return_value = False
    a.shadow = mock.MagicMock()
    a.three = a.three_window = None
    a.mode_guard_until = a.mode_settle_until = 0
    a.nav.launch_guard = mock.MagicMock()
    a.nav.launch_guard.desktop_swipe.return_value = False
    a.icon = mock.MagicMock()
    a.icon.title = ""
    a.icon.icon = None
    a.icon.menu = mock.MagicMock(items=[])
    a.q = queue.Queue()
    a.paused = False
    a.locked = False
    a.switch_resume = False
    a.cursor_mode = False
    a.selected = False
    a.pending = 0
    a.switching = False
    a.handoff = 0
    a.full = False
    a.ts = 1000
    a.last = 0
    a.fg = 0
    a.seq = -1
    a.label = ""
    a.sent = 0
    a.frames = 0
    a.report_at = 0
    a.bootcheck = False
    a._fg_before_c1 = 0
    a._fg_expected_c1 = 0
    a._dclick_pending_c1 = False
    return a


def run_one_loop_pass(app):
    """Run real App.loop until its post-command interrupted() hook is reached."""
    app.icon.run_detached.side_effect = lambda setup: setup(app.icon)
    app.interrupted = mock.MagicMock(side_effect=StopLoop)
    with mock.patch.object(D, "is_normal_desktop", return_value=(True, "normal")), \
         mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
         mock.patch.object(D, "is_vk_pressed", return_value=False), \
         mock.patch.object(D.time, "perf_counter", return_value=100.0):
        with unittest.TestCase().assertRaises(StopLoop):
            D.App.loop(app)


class ModeASelectionTests(unittest.TestCase):
    def test_mouse_menu_click_selects_cursor_mode_and_arms_pending(self):
        app = make_app()
        self.assertFalse(app.cursor_mode)
        app.q.put("click")  # tray item "手势光标 · Cursor" / MenuSwitch click
        run_one_loop_pass(app)

        self.assertTrue(app.cursor_mode)
        self.assertTrue(app.selected)
        self.assertAlmostEqual(app.pending, 100.45)
        self.assertFalse(app.switch_resume)
        self.assertEqual(app.rest, (500, 600))
        app.sm.reset_and_wait_release.assert_called_once_with("mode", now_ms=app.ts)
        app.nav.enable.assert_called_with(False)
        app.nav.reset.assert_called()
        app.air.deactivate.assert_called()
        app.mon.disarm.assert_called()
        app.mouse.reset_tracking.assert_called()
        app.ph.hide.assert_called()
        self.assertGreaterEqual(app.icon.update_menu.call_count, 2)
        # Only tray-selected cursor activation is armed; no click/move has been sent.
        app.air.activate.assert_not_called()
        app.mouse.left_click.assert_not_called()
        app.mouse.move_to.assert_not_called()

    def test_mouse_menu_end_switches_back_to_pure_gesture_and_stops_air(self):
        app = make_app()
        app.cursor_mode = True
        app.selected = True
        app.pending = 123.45
        app.full = True
        app.air.is_active = True
        app.switching = True
        app.handoff = 999
        app._fg_before_c1 = 111
        app._fg_expected_c1 = 222
        app._dclick_pending_c1 = True
        app.q.put("end")  # tray item "纯手势 · MenuNav" / MenuSwitch active click
        run_one_loop_pass(app)

        self.assertFalse(app.cursor_mode)
        self.assertEqual(app.pending, 0)
        self.assertFalse(app.full)
        self.assertFalse(app.switching)
        self.assertEqual(app.handoff, 0)
        app.nav.enable.assert_called_with(False)
        app.nav.reset.assert_called()
        app.air.deactivate.assert_called()
        app.mon.disarm.assert_called()
        app.mouse.reset_tracking.assert_called()
        app.ph.hide.assert_called()
        reset_call = app.sm.reset_and_wait_release.call_args_list[-1]
        self.assertEqual(reset_call.args, ("mode",))
        self.assertEqual(reset_call.kwargs, {"now_ms": app.ts})
        app.icon.update_menu.assert_called()
        self.assertEqual(app._fg_before_c1, 0)
        self.assertEqual(app._fg_expected_c1, 0)
        self.assertFalse(app._dclick_pending_c1)

    def test_choose_true_resets_swipe_state_then_enters_cursor_pending(self):
        app = make_app()
        order = []
        app.sm.reset_and_wait_release.side_effect = lambda *a, **k: order.append("sm_reset")
        app.air.deactivate.side_effect = lambda *a, **k: order.append("air_deactivate")
        with mock.patch.object(D, "get_cursor_pos", return_value=(700, 600)), \
             mock.patch.object(D.time, "perf_counter", return_value=200.0):
            app.choose(True)
        self.assertEqual(order[:2], ["sm_reset", "air_deactivate"])
        self.assertTrue(app.cursor_mode)
        self.assertTrue(app.selected)
        self.assertEqual(app.pending, 200.45)
        self.assertFalse(app.full)  # full/air active only after ready()->startair()

    def test_choose_true_while_paused_selects_but_does_not_arm_pending(self):
        app = make_app()
        app.paused = True
        with mock.patch.object(D, "get_cursor_pos", return_value=(700, 600)), \
             mock.patch.object(D.time, "perf_counter", return_value=200.0):
            app.choose(True)
        self.assertTrue(app.cursor_mode)
        self.assertTrue(app.selected)
        self.assertEqual(app.pending, 0)
        app.icon.notify.assert_called_once()
        app.air.activate.assert_not_called()


class ModeAPendingTests(unittest.TestCase):
    def test_pending_does_not_activate_early_and_is_not_lost_when_due(self):
        app = make_app()
        app.air.is_active = False
        app.startair = mock.MagicMock()
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.0):
            app.choose(True)
        self.assertEqual(app.pending, 100.45)
        # Before deadline: no AirTouch start, no mouse injection, pending intact.
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.30):
            app.ready()
        app.startair.assert_not_called()
        self.assertEqual(app.pending, 100.45)
        app.mouse.left_click.assert_not_called()
        app.mouse.move_to.assert_not_called()
        # At deadline, still connected and still: one startair(selected=True).
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.50):
            app.ready()
        app.startair.assert_called_once_with(True)
        app.mouse.left_click.assert_not_called()
        app.mouse.move_to.assert_not_called()

    def test_mouse_movement_during_pending_extends_quiet_window_without_dropping_request(self):
        app = make_app()
        app.startair = mock.MagicMock()
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.0):
            app.choose(True)
        # Mouse moves: rest baseline updates and deadline becomes now+.85.
        with mock.patch.object(D, "get_cursor_pos", return_value=(503, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.10):
            app.ready()
        self.assertEqual(app.rest, (503, 600))
        self.assertAlmostEqual(app.pending, 100.95)
        app.startair.assert_not_called()
        # Old 450ms deadline passes but extended deadline does not: still waiting.
        with mock.patch.object(D, "get_cursor_pos", return_value=(503, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.60):
            app.ready()
        app.startair.assert_not_called()
        # Once quiet through extended deadline, activation request still delivered.
        with mock.patch.object(D, "get_cursor_pos", return_value=(503, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=101.00):
            app.ready()
        app.startair.assert_called_once_with(True)

    def test_held_modifier_delays_pending_and_eventually_delivers_selected_click(self):
        app = make_app()
        app.startair = mock.MagicMock()
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.0):
            app.choose(True)
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", side_effect=lambda v: v == 17), \
             mock.patch.object(D.time, "perf_counter", return_value=100.20):
            app.ready()
        self.assertAlmostEqual(app.pending, 101.05)
        app.startair.assert_not_called()
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=101.20):
            app.ready()
        app.startair.assert_called_once_with(True)

    def test_camera_disconnected_past_deadline_keeps_pending_and_starts_once_connected(self):
        app = make_app()
        app.startair = mock.MagicMock()
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=100.0):
            app.choose(True)
        app.cam.is_connected = False
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=101.0):
            app.ready()
        app.startair.assert_not_called()
        self.assertEqual(app.pending, 100.45)
        app.cam.is_connected = True
        with mock.patch.object(D, "get_cursor_pos", return_value=(500, 600)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=102.0):
            app.ready()
        app.startair.assert_called_once_with(True)

    def test_startair_arms_mouse_photon_and_activates_selected_cursor_mode(self):
        app = make_app()
        app.pending = 100.45
        app._fg_before_c1 = 111
        app._fg_expected_c1 = 222
        app._dclick_pending_c1 = True
        with mock.patch.object(D, "get_cursor_pos", return_value=(700, 800)), \
             mock.patch.object(D, "get_os_double_click_time_ms", return_value=500), \
             mock.patch.object(D.time, "perf_counter", return_value=200.0):
            app.startair(True)
        self.assertTrue(app.selected)
        self.assertTrue(app.full)
        self.assertFalse(app.pending)
        self.assertEqual(app.last, 200.0)
        app.air.set_os_double_click_time_ms.assert_called_once_with(500)
        app.mon.arm.assert_called_once_with((700, 800))
        app.mouse.sync_baseline.assert_called_once_with(700, 800)
        app.air.activate.assert_called_once_with((700, 800))
        self.assertTrue(app.air._recovery_wait_release)
        self.assertEqual(app._fg_before_c1, 0)
        self.assertEqual(app._fg_expected_c1, 0)
        self.assertFalse(app._dclick_pending_c1)
        app.mouse.left_click.assert_not_called()
        app.mouse.move_to.assert_not_called()

    def test_step_during_pending_keeps_air_and_menu_navigation_idle(self):
        # With cursor pending and air inactive, a normal camera frame must not
        # inject mouse input or call MenuNav; legacy recognizer may tick only.
        app = make_app()
        app.cursor_mode = True
        app.pending = 100.45
        app.air.is_active = False
        app.fg = 555
        app.report_at = 10 ** 30
        app.handoff = 0
        app.interrupted = mock.MagicMock(return_value=False)
        app.tr = mock.MagicMock()
        app.tr.process.return_value = types.SimpleNamespace(
            target_hand=None, track_id=0, hand_swapped=False, identity_uncertain=False,
            handedness_debouncing=False, effective_handedness="", status_note="")
        app.three = mock.MagicMock()
        app.three.step.return_value = types.SimpleNamespace(trigger=True, state=D.SwipeState.TRIGGERED)
        app.shadow = mock.MagicMock()
        app.shadow.step.return_value = True
        app.sm = mock.MagicMock()
        app.sm.step.return_value = types.SimpleNamespace(trigger=None, state=D.SwipeState.IDLE)
        packet = types.SimpleNamespace(timestamp_ms=2000, frame_bgr=None,
                                       capture_ns=10_000_000_000, width=640, height=480)
        with mock.patch.object(D, "get_foreground_window_info", return_value=(555, "app")), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D.time, "perf_counter", return_value=50.0), \
             mock.patch.object(D.time, "perf_counter_ns", return_value=10_000_000_001), \
             mock.patch.object(D.time, "monotonic", return_value=0.0):
            app.step(packet)
        app.sm.step.assert_called_once()
        app.shadow.step.assert_not_called()  # menu is hidden
        self.assertTrue(app.cursor_mode)
        self.assertEqual(app.pending, 100.45)
        app.air.step.assert_not_called()
        app.nav.step.assert_not_called()
        app.act.dispatch.assert_not_called()
        app.mouse.left_click.assert_not_called()
        app.mouse.move_to.assert_not_called()
        app.mouse.wheel.assert_not_called()
        app.ph.hide.assert_called()
        self.assertEqual(app.ts, 2000)
        self.assertEqual(app.pending, 100.45)


class ModeASwitchCleanupTests(unittest.TestCase):
    def test_mode_switch_stopair_clears_python_dclick_fields_and_deactivates_air(self):
        app = make_app()
        app._fg_before_c1 = 0x111
        app._fg_expected_c1 = 0x222
        app._dclick_pending_c1 = True
        app.full = True
        app.pending = 99.0
        app.switching = True
        app.handoff = 55
        app.stopair()
        self.assertEqual(app._fg_before_c1, 0)
        self.assertEqual(app._fg_expected_c1, 0)
        self.assertFalse(app._dclick_pending_c1)
        self.assertFalse(app.full)
        self.assertEqual(app.pending, 0)
        self.assertFalse(app.switching)
        self.assertEqual(app.handoff, 0)
        app.air.deactivate.assert_called_once()
        app.mon.disarm.assert_called_once()
        app.mouse.reset_tracking.assert_called_once()
        app.ph.hide.assert_called_once()

    def test_clear_dclick_ctx_with_reason_cancels_window_using_current_timestamp(self):
        app = make_app()
        app.ts = 4321
        app._fg_before_c1 = 10
        app._fg_expected_c1 = 20
        app._dclick_pending_c1 = True
        app._clear_dclick_ctx("unit_reason")
        app.air.cancel_double_click_window.assert_called_once_with("unit_reason", 4321)
        self.assertEqual((app._fg_before_c1, app._fg_expected_c1, app._dclick_pending_c1), (0, 0, False))

    def test_toggle_double_click_off_clears_context_and_persists_without_real_write(self):
        app = make_app()
        app.c.airtouch.double_click_enabled = True
        app._fg_before_c1 = 10
        app._fg_expected_c1 = 20
        app._dclick_pending_c1 = True
        app._persist_double_click_flag = mock.MagicMock()  # no config file I/O
        app.toggle_double_click()
        self.assertFalse(app.c.airtouch.double_click_enabled)
        app._persist_double_click_flag.assert_called_once_with(False)
        app.air.cancel_double_click_window.assert_called_once_with("user_disabled_dclick", app.ts)
        self.assertEqual((app._fg_before_c1, app._fg_expected_c1, app._dclick_pending_c1), (0, 0, False))
        app.icon.update_menu.assert_called_once()

    def test_toggle_double_click_on_does_not_cancel_window(self):
        app = make_app()
        app.c.airtouch.double_click_enabled = False
        app._persist_double_click_flag = mock.MagicMock()
        app.toggle_double_click()
        self.assertTrue(app.c.airtouch.double_click_enabled)
        app._persist_double_click_flag.assert_called_once_with(True)
        app.air.cancel_double_click_window.assert_not_called()

    def test_choose_from_active_cursor_clears_context_and_resets_swipe_release(self):
        app = make_app()
        app.cursor_mode = True
        app.full = True
        app.air.is_active = True
        app.pending = 0
        app._fg_before_c1 = 0xABC
        app._fg_expected_c1 = 0xDEF
        app._dclick_pending_c1 = True
        with mock.patch.object(D, "get_cursor_pos", return_value=(10, 20)), \
             mock.patch.object(D.time, "perf_counter", return_value=300.0):
            app.choose(True)
        self.assertEqual((app._fg_before_c1, app._fg_expected_c1, app._dclick_pending_c1), (0, 0, False))
        self.assertEqual(app.pending, 300.45)
        self.assertFalse(app.full)
        app.air.deactivate.assert_called()
        app.sm.reset_and_wait_release.assert_called_once_with("mode", now_ms=app.ts)


class ModeAIsolationTests(unittest.TestCase):
    def test_legacy_swipe_action_dispatches_only_old_hotkey_not_mode_switch(self):
        for air_active, switching, handoff in ((False, False, 0), (True, True, 12345)):
            app = make_app()
            app.cursor_mode = False
            app.pending = 0
            app.selected = False
            app.air.is_active = air_active
            app.switching = switching
            app.handoff = handoff
            app.act.dispatch.return_value = types.SimpleNamespace(sent=True)
            trig = types.SimpleNamespace(action_id="mc-00001-test")
            with mock.patch.object(D, "get_foreground_window_info", return_value=(4242, "app")):
                app.swipe_action(trig)
            app.act.dispatch.assert_called_once_with("mc-00001-test", dry_run=False)
            self.assertEqual(app.sent, 1)
            # Old two-finger trigger never enables cursor_mode/pending/selected.
            self.assertFalse(app.cursor_mode)
            self.assertFalse(app.selected)
            self.assertEqual(app.pending, 0)
            if air_active:
                app._clear_dclick_ctx  # reason path covered via mock call below
                app.air.cancel_double_click_window.assert_called_with("menucall_swipe", app.ts)
                app.air.pinch.reset.assert_called()
                self.assertTrue(app.switching)
            else:
                self.assertEqual(app.switching, switching)
                self.assertEqual(app.handoff, handoff)

    def test_hidden_menu_cannot_switch_mode_by_three_finger_swipe(self):
        app = make_app()
        app.make_three = mock.Mock()
        self.assertEqual(app.menu_three(mock.Mock(), False), (False, False))
        app.make_three.assert_not_called()
        self.assertFalse(app.cursor_mode)

    def test_mode_switch_disarms_previous_hand_and_sets_guard(self):
        app = make_app()
        app.three = mock.Mock()
        app.set_mode(False)
        app.three.reset_and_wait_release.assert_called_once_with("mode", now_ms=app.ts)
        self.assertIsNone(app.shadow.anchor)
        self.assertGreater(app.mode_guard_until, app.mode_settle_until)
        self.assertGreater(app.mode_settle_until, app.ts)

    def test_mode_assignments_in_ast_only_expected_methods(self):
        tree = ast.parse(inspect.getsource(D.App).lstrip())
        # inspect source begins at class line (already indented? dedent then locate class)
        tree = ast.parse(inspect.getsource(D.App))
        found = []
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Assign):
                        for target in sub.targets:
                            if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) \
                                    and target.value.id == "self" and target.attr == "cursor_mode":
                                found.append((node.name, ast.unparse(sub.value)))
        # FunctionDef walk also visits nested? App methods not nested; sorted expectation.
        self.assertEqual(sorted(found), sorted([
            ("__init__", "False"), ("choose", "True"), ("set_mode", "False")
        ]))

    def test_desktop_activation_and_mode_work_with_nav_offline_no_sao(self):
        nav = OfflineNav()
        app = make_app(nav=nav)
        self.assertFalse(nav.enabled)
        self.assertIsNone(nav.server)
        with mock.patch.object(D, "get_cursor_pos", return_value=(640, 480)), \
             mock.patch.object(D, "is_vk_pressed", return_value=False), \
             mock.patch.object(D, "get_os_double_click_time_ms", return_value=500), \
             mock.patch.object(D.time, "perf_counter", return_value=400.0):
            app.choose(True)
            self.assertEqual(nav.enabled, False)
            self.assertTrue(app.cursor_mode)
            self.assertAlmostEqual(app.pending, 400.45)
            with mock.patch.object(D.time, "perf_counter", return_value=401.0):
                app.ready()
        # ready() called real startair: cursor mode works with zero SAO availability.
        app.air.activate.assert_called_once_with((640, 480))
        self.assertTrue(app.full and app.selected)
        self.assertFalse(nav.enabled)
        self.assertEqual(nav.ready, None)
        self.assertNotIn("step", [e[0] for e in nav.events])
        # Switch back pure gesture also independent of SAO; only enable/reset calls.
        app.stopair()
        self.assertFalse(app.full)
        self.assertIn(("enable", False), nav.events)
        self.assertGreaterEqual(sum(1 for e in nav.events if e == ("reset",)), 1)

    def test_status_text_distinguishes_pure_gesture_and_cursor_pending_states(self):
        app = make_app()
        app.cursor_mode = False
        app.full = False
        app.air.is_active = False
        app.pending = 0
        app.status()
        title = app.icon.title
        self.assertIn("纯手势", title)
        app.cursor_mode = True
        app.pending = 123.0
        app.status()
        self.assertIn("等待静止", app.icon.title)
        app.pending = 0
        app.full = True
        app.c.airtouch.double_click_enabled = False
        app.status()
        self.assertIn("单击", app.icon.title)


if __name__ == "__main__":
    unittest.main()
