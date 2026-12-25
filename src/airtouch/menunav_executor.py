"""Non-Blocking Serial Navigation Executor for MenuNav 2.

Separates real-time camera/hand gesture inference (~24-30 FPS) from SAO menu
animation waits & 40x40 patch verification inside `MenuNavController`:

- Main inference thread NEVER blocks on `sleep_ms()`.
- Single serial daemon worker thread executes at most ONE MenuNav action at a time.
- Busy policy (Xilu Section 3.1): rejects duplicate/stale actions while busy (zero
  unbounded queuing, zero post-animation burst replay).
- Session generation isolation (Section 3.2): menu close, reopen, window change, or
  physical mouse takeover immediately invalidates the active `session_id`, aborting
  worker waits at the next polling point (20 ms sleep slices).
- `CANCEL` preempts any non-cancel wait and closes the menu without waiting behind an animation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import threading
import time
from typing import Callable

from .menunav import (
    MenuNavAction,
    MenuNavController,
    MenuNavMode,
    MenuNavStepResult,
)


def classify_exec_outcome(res: MenuNavStepResult) -> str:
    """Classify a `MenuNavStepResult` into confirmed | noop | unknown | rejected."""
    r = res.reason
    if r == "already_at_root":
        return "noop"
    if not res.ok:
        return "rejected"
    # Dispatch alone doesn't prove that the UI reacted.
    if r in {"confirmed_and_entered_submenu", "confirmed_and_menu_closed"}:
        return "confirmed"
    return "unknown"


@dataclass(slots=True)
class ExecutorSubmitResult:
    accepted: bool
    reason: str
    session_id: int
    busy: bool
    event_id: int = 0


@dataclass(slots=True)
class ExecutorSnapshot:
    busy: bool
    mode: MenuNavMode
    session_id: int
    depth: int
    confirmed_open_depth: int
    anchor_px: tuple[int, int] | None
    inflight_action: MenuNavAction | None
    inflight_event_id: int
    last_event_id: int
    last_session_id: int
    last_result: MenuNavStepResult | None
    last_latency_ms: float
    submitted_count: int
    dispatched_count: int
    confirmed_count: int
    rejected_count: int
    noop_count: int
    unknown_count: int
    dropped_busy_count: int
    aborted_count: int
    reject_reasons: dict[str, int] = field(default_factory=dict)


class MenuNavAsyncExecutor:
    """Thread-safe, non-blocking single-slot serial executor wrapping `MenuNavController`."""

    def __init__(
        self,
        controller: MenuNavController,
        *,
        on_result: Callable[[MenuNavStepResult, float], None] | None = None,
    ) -> None:
        self.controller = controller
        self._on_result = on_result

        self._cond = threading.Condition()
        self._pending: tuple[int, MenuNavAction, int, int, float] | None = None  # (eid, action, sid, now_ms, t0)
        self._busy: bool = False
        self._inflight_action: MenuNavAction | None = None
        self._inflight_event_id: int = 0
        self._stop_requested: bool = False
        self._close_deadline: float | None = None
        self._closing_sid = 0

        self._next_event_id: int = 0
        self._last_event_id: int = 0
        self._last_session_id: int = 0
        self._last_result: MenuNavStepResult | None = None
        self._last_latency_ms: float = 0.0
        self._submitted_count: int = 0
        self._dispatched_count: int = 0
        self._confirmed_count: int = 0
        self._rejected_count: int = 0
        self._noop_count: int = 0
        self._unknown_count: int = 0
        self._dropped_busy_count: int = 0
        self._aborted_count: int = 0
        self._reject_reasons: Counter[str] = Counter()

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="MenuNavAsyncExecutor",
            daemon=True,
        )
        self._thread.start()

    @property
    def is_busy(self) -> bool:
        with self._cond:
            return self._busy or self._pending is not None

    def sync_visibility(
        self,
        now_ms: int,
        *,
        airtouch_was_enabled: bool | None = None,
    ) -> MenuNavStepResult:
        """Poll actual SAO visibility from the main thread without blocking on worker waits."""
        # Fast non-blocking check: if menu just disappeared while worker is mid-sleep,
        # invalidate session BEFORE acquiring exit lock so the worker can abort.
        hwnd = int(self.controller.backend.get_menu_hwnd(force_refresh=True) or 0)
        if not hwnd and self.controller.mode != MenuNavMode.INACTIVE:
            self.controller.invalidate_session("menu_closed_fast_abort")
            with self._cond:
                self._pending = None
        elif hwnd and self.controller.mode == MenuNavMode.ACTIVE and self.controller.sao_hwnd and hwnd != self.controller.sao_hwnd:
            # Target HWND changed -> invalidate stale session immediately!
            self.controller.invalidate_session("hwnd_changed")
            with self._cond:
                self._pending = None
            self.controller._exit_session("hwnd_changed")

        with self._cond:
            if (hwnd and self._closing_sid and self._closing_sid == self.controller.active_session_id
                    and self._close_deadline is not None and time.monotonic() >= self._close_deadline):
                # Sent but still visible: recover controls without repeating Alt+S.
                self._closing_sid = 0
                self._close_deadline = None
                self.controller.renew_visible_session()
        return self.controller.sync_visibility(now_ms, airtouch_was_enabled=airtouch_was_enabled)

    def on_physical_mouse_takeover(self) -> None:
        """Highest-priority immediate yield: signals any in-flight worker."""
        self.controller.on_physical_mouse_takeover()
        with self._cond:
            self._pending = None

    def invalidate_current_session(self, reason: str = "mode_switch") -> None:
        with self._cond:
            self.controller.invalidate_session(reason)
            self._pending = None
            if reason in ("toggle_live_mode", "mode_switch"):
                self.controller.renew_visible_session()

    def submit(
        self,
        action: MenuNavAction,
        now_ms: int,
        *,
        event_id: int | None = None,
    ) -> ExecutorSubmitResult:
        """Submit an abstract navigation action non-blockingly with correlated `event_id`."""
        with self._cond:
            if event_id is None:
                self._next_event_id += 1
                eid = self._next_event_id
            else:
                eid = int(event_id)
                self._next_event_id = max(self._next_event_id, eid)

        if self._stop_requested:
            with self._cond:
                self._rejected_count += 1
                self._reject_reasons["executor_stopped"] += 1
            return ExecutorSubmitResult(False, "executor_stopped", self.controller.active_session_id, False, eid)

        sid = self.controller.active_session_id
        with self._cond:
            if sid and self._closing_sid == sid:
                self._rejected_count += 1
                self._reject_reasons["already_cancelling"] += 1
                return ExecutorSubmitResult(False, "already_cancelling", sid, self.is_busy, eid)
            if action == MenuNavAction.CANCEL and sid:
                if not self.controller.cfg.allow_alt_s_cancel:
                    self._rejected_count += 1
                    self._reject_reasons["cancel_disabled"] += 1
                    return ExecutorSubmitResult(False, "cancel_disabled", sid, False, eid)
                self._closing_sid = sid
                self._close_deadline = None
                self.controller._abort_event.set()
                if self._pending is not None:
                    self._rejected_count += 1
                    self._reject_reasons["preempted_by_cancel"] += 1
                self._submitted_count += 1
                self._pending = (eid, action, sid, int(now_ms), time.perf_counter())
                self._cond.notify()
                return ExecutorSubmitResult(True, "queued_cancel", sid, True, eid)

        if not self.controller.is_active or sid == 0:
            reason = "yielded_to_physical_mouse" if self.controller.mode == MenuNavMode.YIELDED else "menu_not_visible"
            with self._cond:
                self._rejected_count += 1
                self._reject_reasons[reason] += 1
            return ExecutorSubmitResult(False, reason, sid, False, eid)

        with self._cond:
            if self._busy or self._pending is not None:
                self._dropped_busy_count += 1
                self._rejected_count += 1
                self._reject_reasons["executor_busy"] += 1
                return ExecutorSubmitResult(False, "executor_busy", sid, True, eid)
            self._submitted_count += 1
            self._pending = (eid, action, sid, int(now_ms), time.perf_counter())
            self._cond.notify()
            return ExecutorSubmitResult(True, "accepted", sid, True, eid)

    def wait_idle(self, timeout_sec: float = 2.0) -> bool:
        """Test/shutdown helper: wait until worker finishes current action."""
        deadline = time.monotonic() + max(0.01, float(timeout_sec))
        with self._cond:
            while self._busy or self._pending is not None:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._cond.wait(timeout=rem)
            return True

    def snapshot(self) -> ExecutorSnapshot:
        with self._cond:
            return ExecutorSnapshot(
                busy=self._busy or (self._pending is not None),
                mode=self.controller.mode,
                session_id=self.controller.active_session_id,
                depth=self.controller.depth,
                confirmed_open_depth=self.controller.confirmed_open_depth,
                anchor_px=self.controller._current_anchor_px,
                inflight_action=self._inflight_action,
                inflight_event_id=self._inflight_event_id,
                last_event_id=self._last_event_id,
                last_session_id=self._last_session_id,
                last_result=self._last_result,
                last_latency_ms=self._last_latency_ms,
                submitted_count=self._submitted_count,
                dispatched_count=self._dispatched_count,
                confirmed_count=self._confirmed_count,
                rejected_count=self._rejected_count,
                noop_count=self._noop_count,
                unknown_count=self._unknown_count,
                dropped_busy_count=self._dropped_busy_count,
                aborted_count=self._aborted_count,
                reject_reasons=dict(self._reject_reasons),
            )

    def shutdown(self, timeout_sec: float = 2.0) -> None:
        self._stop_requested = True
        self.controller.invalidate_session("shutdown")
        with self._cond:
            self._pending = None
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_sec)

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending is None and not self._stop_requested:
                    self._cond.wait(timeout=0.1)
                if self._stop_requested:
                    return
                task = self._pending
                self._pending = None
                self._busy = True
                self._inflight_event_id = task[0]
                self._inflight_action = task[1]

            eid, action, sid, now_ms, t0 = task
            try:
                if action == MenuNavAction.CANCEL:
                    if (self.controller.backend.get_menu_hwnd(force_refresh=True) == self.controller.sao_hwnd
                            and self.controller.cfg.allow_alt_s_cancel
                            and sid == self.controller.active_session_id
                            and not self.controller.interrupt_pending()):
                        ok = self.controller.backend.send_cancel_hotkey()
                        res = MenuNavStepResult(
                            ok,
                            MenuNavAction.CANCEL,
                            self.controller.mode,
                            self.controller.depth,
                            self.controller._current_anchor_px,
                            "cancel_sent" if ok else "cancel_failed",
                            dispatched="hotkey(alt+s)" if ok else "",
                        )
                    else:
                        res = MenuNavStepResult(
                            False,
                            MenuNavAction.CANCEL,
                            MenuNavMode.INACTIVE,
                            0,
                            None,
                            "menu_already_closed",
                        )
                else:
                    res = self.controller.handle_action(
                        action,
                        now_ms,
                        expected_session_id=sid,
                    )
            except Exception as exc:
                res = MenuNavStepResult(
                    False,
                    action,
                    self.controller.mode,
                    self.controller.depth,
                    self.controller._current_anchor_px,
                    f"executor_error:{exc}",
                )

            lat_ms = (time.perf_counter() - t0) * 1000.0
            outcome = classify_exec_outcome(res)
            with self._cond:
                if action == MenuNavAction.CANCEL and res.ok and self._closing_sid == sid:
                    self._close_deadline = time.monotonic() + 1.0
                if action == MenuNavAction.CANCEL and not res.ok and self._closing_sid == sid:
                    self._closing_sid = 0
                    if sid == self.controller.active_session_id:
                        self.controller.renew_visible_session()
                self._busy = False
                self._inflight_action = None
                self._inflight_event_id = 0
                self._last_event_id = eid
                self._last_session_id = sid
                self._last_result = res
                self._last_latency_ms = lat_ms
                if res.dispatched:
                    self._dispatched_count += 1
                if outcome == "confirmed":
                    self._confirmed_count += 1
                elif outcome == "noop":
                    self._noop_count += 1
                elif outcome == "unknown":
                    self._unknown_count += 1
                else:
                    self._rejected_count += 1
                    self._reject_reasons[res.reason] += 1
                    if res.reason == "session_invalidated":
                        self._aborted_count += 1
                self._cond.notify_all()

            if self._on_result is not None:
                try:
                    self._on_result(res, lat_ms)
                except Exception:
                    pass
