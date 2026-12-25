"""Windows Win32 SendInput mouse injection + WH_MOUSE_LL physical mouse priority + global Esc hook.

Safety invariants (per Xilu review):
- Every synthetic mouse event is stamped with unique `dwExtraInfo = AIRTOUCH_EXTRA_INFO`.
- Single atomic `SendInput([MOVE_ABS, LEFTDOWN, LEFTUP])` call minimizes interruption window.
- Never changes global Windows cursor settings; never auto-elevates.
- WH_MOUSE_LL conservatively yields on ANY event not confirmed to be AirTouch's own injection.
- If WH_MOUSE_LL cannot be installed, `is_healthy` is False and Live desktop control is blocked.
- Global WH_KEYBOARD_LL detects Esc even when the test window does not have focus.
"""

from __future__ import annotations

import ctypes
import math
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

from .mapper import ScreenBounds

AIRTOUCH_EXTRA_INFO: int = 0x41545243  # ASCII "ATRC"

INPUT_MOUSE = 0
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

WH_KEYBOARD_LL = 13
WH_MOUSE_LL = 14
WM_QUIT = 0x0012
WM_KEYDOWN = 0x0100
WM_SYSKEYDOWN = 0x0104
WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
VK_LBUTTON = 0x01
VK_ESCAPE = 0x1B

LLMHF_INJECTED = 0x00000001
LLMHF_LOWER_IL_INJECTED = 0x00000002

ULONG_PTR = ctypes.c_size_t
LRESULT = ctypes.c_ssize_t


def is_airtouch_injected_event(flags: int, extra_info: int) -> bool:
    """Return True ONLY when event is proven to originate from AirTouch's own SendInput."""
    return bool((flags & LLMHF_INJECTED) != 0 and int(extra_info) == AIRTOUCH_EXTRA_INFO)


def should_yield_on_mouse_event(
    *,
    wparam: int,
    flags: int,
    extra_info: int,
    pt_x: int,
    pt_y: int,
    ref_x: int | None,
    ref_y: int | None,
    move_threshold_px: int = 4,
) -> bool:
    """Pure decision helper for WH_MOUSE_LL conservative physical-mouse priority."""
    if is_airtouch_injected_event(flags, extra_info):
        return False
    # Any non-AirTouch button press/release or wheel immediately yields control
    if wparam != WM_MOUSEMOVE:
        return True
    if ref_x is None or ref_y is None:
        return False
    return math.hypot(pt_x - ref_x, pt_y - ref_y) >= max(1, int(move_threshold_px))


@dataclass(slots=True)
class MouseActionResult:
    ok: bool
    sent_events: int
    expected_events: int
    message: str


# ---- Win32 ctypes structures ----

class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", wintypes.DWORD),
        ("union", _INPUT_UNION),
    ]


class _MSLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("pt", wintypes.POINT),
        ("mouseData", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _KBDLLHOOKSTRUCT(ctypes.Structure):
    _fields_ = [
        ("vkCode", wintypes.DWORD),
        ("scanCode", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


_HOOKPROC = ctypes.WINFUNCTYPE(LRESULT, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM)


def enable_per_monitor_dpi_awareness() -> bool:
    """Enable Per-Monitor V2 DPI awareness so GetCursorPos, SendInput, WH_MOUSE_LL, and Photon share physical pixels."""
    if sys.platform != "win32":
        return False
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        if ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
        return True
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return True
    except Exception:
        return False


def get_virtual_screen_bounds() -> ScreenBounds:
    if sys.platform != "win32":
        return ScreenBounds(0.0, 0.0, 1920.0, 1080.0)
    user32 = ctypes.windll.user32
    vx = float(user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
    vy = float(user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
    vw = float(max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)))
    vh = float(max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)))
    return ScreenBounds(vx, vy, vw, vh)


def get_cursor_pos() -> tuple[int, int]:
    if sys.platform != "win32":
        return (0, 0)
    pt = wintypes.POINT()
    if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
        return int(pt.x), int(pt.y)
    return (0, 0)


def get_os_double_click_time_ms() -> int:
    """Query Windows GetDoubleClickTime() with defensive bounds for abnormal/non-Win32 values."""
    if sys.platform != "win32":
        return 500
    try:
        raw = int(ctypes.windll.user32.GetDoubleClickTime())
        if 100 <= raw <= 5000:
            return raw
    except Exception:
        pass
    return 500


def get_foreground_hwnd() -> int:
    """Return current foreground window HWND (0 on non-Windows or error)."""
    if sys.platform != "win32":
        return 0
    try:
        return int(ctypes.windll.user32.GetForegroundWindow() or 0)
    except Exception:
        return 0


def get_root_window_at_point(x: float, y: float) -> int:
    """Return the root top-level HWND under screen pixel (x, y) to distinguish expected click focus."""
    if sys.platform != "win32":
        return 0
    try:
        user32 = ctypes.windll.user32
        pt = wintypes.POINT(int(round(x)), int(round(y)))
        hwnd = int(user32.WindowFromPoint(pt) or 0)
        if not hwnd:
            return 0
        # GA_ROOT = 2
        root = int(user32.GetAncestor(hwnd, 2) or 0)
        return root if root else hwnd
    except Exception:
        return 0


def _to_absolute_virtual_coords(x: float, y: float, bounds: ScreenBounds) -> tuple[int, int]:
    nx = (float(x) - bounds.x) * 65535.0 / max(1.0, bounds.width - 1.0)
    ny = (float(y) - bounds.y) * 65535.0 / max(1.0, bounds.height - 1.0)
    dx = int(round(min(max(nx, 0.0), 65535.0)))
    dy = int(round(min(max(ny, 0.0), 65535.0)))
    return dx, dy


class Win32MouseInjector:
    """Thin Win32 SendInput mouse injector stamped with AIRTOUCH_EXTRA_INFO."""

    def __init__(self) -> None:
        self._user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        self.last_injected_pos: tuple[int, int] | None = None
        self.last_inject_mono: float = 0.0

    def sync_baseline(self, x: int, y: int) -> None:
        """Align baseline with current OS cursor on session activation (prevents stale fallback triggers)."""
        self.last_injected_pos = (int(x), int(y))
        self.last_inject_mono = time.perf_counter()

    def reset_tracking(self) -> None:
        """Clear last injected position when leaving Live mode so stale coordinates never persist."""
        self.last_injected_pos = None
        self.last_inject_mono = 0.0

    def _make_mouse_input(self, dx: int, dy: int, flags: int) -> _INPUT:
        return _INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=dx,
                    dy=dy,
                    mouseData=0,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=AIRTOUCH_EXTRA_INFO,
                )
            ),
        )

    def wheel(self, ticks: int) -> MouseActionResult:
        """One stationary Windows scroll event. Positive ticks scroll up."""
        if type(ticks) is not int or not 1 <= abs(ticks) <= 12:
            raise ValueError("Expected 1..12 wheel ticks in either direction")
        if self._user32 is None:
            return MouseActionResult(False, 0, 1, "Windows required")
        event = self._make_mouse_input(0, 0, 0x0800)  # MOUSEEVENTF_WHEEL
        event.union.mi.mouseData = (120 * ticks) & 0xffffffff
        sent = int(self._user32.SendInput(1, ctypes.byref(event), ctypes.sizeof(_INPUT)))
        return MouseActionResult(sent == 1, sent, 1, f"wheel {ticks:+d}: {sent}/1")

    def move_to(self, x: float, y: float) -> MouseActionResult:
        if self._user32 is None:
            return MouseActionResult(False, 0, 1, "非 Windows 平台")
        bounds = get_virtual_screen_bounds()
        dx, dy = _to_absolute_virtual_coords(x, y, bounds)
        ev = self._make_mouse_input(
            dx,
            dy,
            MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
        )
        arr = (_INPUT * 1)(ev)
        sent = int(self._user32.SendInput(1, ctypes.byref(arr), ctypes.sizeof(_INPUT)))
        if sent == 1:
            self.last_injected_pos = (int(round(x)), int(round(y)))
            self.last_inject_mono = time.perf_counter()
            return MouseActionResult(True, 1, 1, "OK")
        return MouseActionResult(False, sent, 1, f"SendInput 移动失败 ({sent}/1)")

    def left_click(self, x: float, y: float) -> MouseActionResult:
        """Atomically move and submit LEFTDOWN + LEFTUP in a single SendInput call."""
        if self._user32 is None:
            return MouseActionResult(False, 0, 3, "非 Windows 平台")
        bounds = get_virtual_screen_bounds()
        dx, dy = _to_absolute_virtual_coords(x, y, bounds)
        arr = (_INPUT * 3)(
            self._make_mouse_input(
                dx,
                dy,
                MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            ),
            self._make_mouse_input(0, 0, MOUSEEVENTF_LEFTDOWN),
            self._make_mouse_input(0, 0, MOUSEEVENTF_LEFTUP),
        )
        sent = int(self._user32.SendInput(3, ctypes.byref(arr), ctypes.sizeof(_INPUT)))
        self.last_injected_pos = (int(round(x)), int(round(y)))
        self.last_inject_mono = time.perf_counter()
        if sent != 3:
            # Safety fallback: if LEFTDOWN succeeded without LEFTUP, explicitly release it
            if sent == 2:
                self.ensure_left_button_released()
            return MouseActionResult(False, sent, 3, f"SendInput 左键单击部分失败 ({sent}/3)")
        return MouseActionResult(True, 3, 3, "已发送左键单击 (3/3)")

    def ensure_left_button_released(self) -> None:
        """Defensive guard so AirTouch never leaves the virtual left mouse button pressed."""
        if self._user32 is None:
            return
        if (self._user32.GetAsyncKeyState(VK_LBUTTON) & 0x8000) != 0:
            up = (_INPUT * 1)(self._make_mouse_input(0, 0, MOUSEEVENTF_LEFTUP))
            self._user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(_INPUT))


class PhysicalMouseAndEscMonitor:
    """Dedicated low-level Win32 hook thread for physical mouse takeover & global Esc exit.

    Callbacks do ZERO blocking work (pure struct inspection + flag set).
    """

    def __init__(self, move_threshold_px: int = 4) -> None:
        self.move_threshold_px = max(1, int(move_threshold_px))
        self._thread: threading.Thread | None = None
        self._thread_id: int = 0
        self._ready_event = threading.Event()
        self._stop_requested = threading.Event()

        self._mouse_hook_ok: bool = False
        self._kbd_hook_ok: bool = False
        self._hook_error: str = ""

        self._lock = threading.Lock()
        self._takeover_flag: bool = False
        self._takeover_reason: str = ""
        self._takeover_time_ms: int = 0
        self._esc_flag: bool = False
        self._ref_x: int | None = None
        self._ref_y: int | None = None
        self._armed: bool = False

        # Keep ctypes callback references alive for thread lifetime
        self._mouse_cb = None
        self._kbd_cb = None

    @property
    def is_healthy(self) -> bool:
        """True ONLY when WH_MOUSE_LL is installed and pump thread is alive."""
        return (
            self._mouse_hook_ok
            and self._thread is not None
            and self._thread.is_alive()
        )

    @property
    def hook_error(self) -> str:
        return self._hook_error

    def start(self, timeout_sec: float = 2.0) -> bool:
        if sys.platform != "win32":
            self._hook_error = "非 Windows 平台不支持 WH_MOUSE_LL"
            return False
        if self._thread is not None and self._thread.is_alive():
            return self.is_healthy

        self._ready_event.clear()
        self._stop_requested.clear()
        self._thread = threading.Thread(
            target=self._run_pump,
            name="AirTouchHookThread",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=timeout_sec)
        return self.is_healthy

    def stop(self) -> None:
        self._stop_requested.set()
        if sys.platform == "win32" and self._thread_id:
            try:
                ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        self._thread_id = 0
        self._mouse_hook_ok = False
        self._kbd_hook_ok = False

    def arm(self, initial_pos: tuple[int, int] | None = None) -> None:
        """Start monitoring physical mouse takeover from current cursor position."""
        px, py = initial_pos if initial_pos is not None else get_cursor_pos()
        with self._lock:
            self._ref_x = int(px)
            self._ref_y = int(py)
            self._takeover_flag = False
            self._takeover_reason = ""
            self._armed = True

    def disarm(self) -> None:
        with self._lock:
            self._armed = False
            self._takeover_flag = False
            self._takeover_reason = ""

    def note_airtouch_position(self, x: int, y: int) -> None:
        """Update expected cursor baseline right before/after AirTouch injects movement."""
        with self._lock:
            self._ref_x = int(x)
            self._ref_y = int(y)

    def interrupt_pending(self) -> bool:
        """Non-consuming guard for worker threads between camera frames."""
        with self._lock:
            return self._takeover_flag or self._esc_flag

    def consume_takeover(self) -> tuple[bool, str]:
        with self._lock:
            if self._takeover_flag:
                reason = self._takeover_reason
                self._takeover_flag = False
                self._takeover_reason = ""
                return True, reason
            return False, ""

    def consume_esc(self) -> bool:
        with self._lock:
            if self._esc_flag:
                self._esc_flag = False
                return True
            return False

    def _run_pump(self) -> None:
        user32 = ctypes.windll.user32
        kernel32 = ctypes.windll.kernel32
        user32.SetWindowsHookExW.argtypes = [ctypes.c_int, _HOOKPROC, wintypes.HINSTANCE, wintypes.DWORD]
        user32.SetWindowsHookExW.restype = wintypes.HHOOK
        user32.CallNextHookEx.argtypes = [wintypes.HHOOK, ctypes.c_int, wintypes.WPARAM, wintypes.LPARAM]
        user32.CallNextHookEx.restype = LRESULT
        user32.UnhookWindowsHookEx.argtypes = [wintypes.HHOOK]
        user32.UnhookWindowsHookEx.restype = wintypes.BOOL

        self._thread_id = int(kernel32.GetCurrentThreadId())

        # Ensure thread message queue exists before signalling ready
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, 0)

        mouse_hook = None
        kbd_hook = None

        def _mouse_proc(n_code: int, wparam: int, lparam: int) -> int:
            if n_code >= 0 and lparam:
                info = ctypes.cast(lparam, ctypes.POINTER(_MSLLHOOKSTRUCT)).contents
                if self._armed:
                    # Fast non-blocking inspection
                    if is_airtouch_injected_event(int(info.flags), int(info.dwExtraInfo)):
                        self._ref_x = int(info.pt.x)
                        self._ref_y = int(info.pt.y)
                    else:
                        if should_yield_on_mouse_event(
                            wparam=int(wparam),
                            flags=int(info.flags),
                            extra_info=int(info.dwExtraInfo),
                            pt_x=int(info.pt.x),
                            pt_y=int(info.pt.y),
                            ref_x=self._ref_x,
                            ref_y=self._ref_y,
                            move_threshold_px=self.move_threshold_px,
                        ):
                            with self._lock:
                                if self._armed and not self._takeover_flag:
                                    self._takeover_flag = True
                                    self._takeover_time_ms = int(time.monotonic() * 1000)
                                    self._takeover_reason = (
                                        "实体鼠标/外部按键接管"
                                        if int(wparam) != WM_MOUSEMOVE
                                        else "实体鼠标/外部移动接管"
                                    )
                                    self._armed = False
            return int(user32.CallNextHookEx(mouse_hook, n_code, wparam, lparam))

        def _kbd_proc(n_code: int, wparam: int, lparam: int) -> int:
            if n_code >= 0 and lparam and int(wparam) in (WM_KEYDOWN, WM_SYSKEYDOWN):
                info = ctypes.cast(lparam, ctypes.POINTER(_KBDLLHOOKSTRUCT)).contents
                if int(info.vkCode) == VK_ESCAPE:
                    with self._lock:
                        self._esc_flag = True
            return int(user32.CallNextHookEx(kbd_hook, n_code, wparam, lparam))

        self._mouse_cb = _HOOKPROC(_mouse_proc)
        self._kbd_cb = _HOOKPROC(_kbd_proc)

        try:
            mouse_hook = user32.SetWindowsHookExW(WH_MOUSE_LL, self._mouse_cb, None, 0)
            if mouse_hook:
                self._mouse_hook_ok = True
            else:
                self._hook_error = f"WH_MOUSE_LL 安装失败 (err={ctypes.GetLastError()})"

            kbd_hook = user32.SetWindowsHookExW(WH_KEYBOARD_LL, self._kbd_cb, None, 0)
            if kbd_hook:
                self._kbd_hook_ok = True
            elif not self._hook_error:
                self._hook_error = f"WH_KEYBOARD_LL 安装失败 (err={ctypes.GetLastError()})"
        except Exception as exc:
            self._hook_error = f"钩子初始化异常: {exc}"
        finally:
            self._ready_event.set()

        if not self._mouse_hook_ok and not self._kbd_hook_ok:
            return

        while not self._stop_requested.is_set():
            ret = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if ret <= 0:
                break
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        if mouse_hook:
            user32.UnhookWindowsHookEx(mouse_hook)
        if kbd_hook:
            user32.UnhookWindowsHookEx(kbd_hook)
        self._mouse_hook_ok = False
        self._kbd_hook_ok = False
