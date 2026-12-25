"""Photon: Ultra-lightweight Win32 Layered Window circular stance/cursor indicator.

Design (Unified Minimal Circular Indicator for MenuCall v1.2 & future AirTouch):
- Hidden:         not in gesture interaction (zero idle rendering / 0% refresh overhead)
- Hollow ring ◯:  visible=True, active=False  (MenuCall PREPARING / AirTouch hover)
- Ring + dot ⊙:   visible=True, active=True   (MenuCall READY & TRACKING / AirTouch pinch)

Guarantees:
- Pure Win32 Layered Window + Pillow 4x supersampled anti-aliasing (no PySide6 bloat, <1 MB RAM).
- Transparent background, 100% mouse click-through (WS_EX_TRANSPARENT), never steals focus
  (WS_EX_NOACTIVATE + SW_SHOWNOACTIVATE), hidden from taskbar & Alt+Tab (WS_EX_TOOLWINDOW).
- Never alters Windows system mouse cursor.
- Multi-monitor & negative virtual desktop coordinate safe, Per-Monitor DPI aware.
- Runs its own tiny Win32 message loop on a daemon thread; never blocks camera, MediaPipe,
  or hotkey dispatch.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import math
import queue
import threading
import time
import numpy as np
from PIL import Image, ImageDraw

from .config import PhotonConfig


# Win32 window styles & constants
WS_POPUP = 0x80000000
WS_EX_TOPMOST = 0x00000008
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_LAYERED = 0x00080000
WS_EX_NOACTIVATE = 0x08000000

SW_HIDE = 0
SW_SHOWNOACTIVATE = 4

WM_APP = 0x8000
WM_PHOTON_SYNC = WM_APP + 101
WM_PHOTON_QUIT = WM_APP + 102
WM_DESTROY = 0x0002
WM_TIMER = 0x0113
TIMER_POP_ID = 1
CLICK_POP_DURATION_MS = 150.0
CLICK_POP_PEAK_SCALE = 1.24

ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0x00
AC_SRC_ALPHA = 0x01
DIB_RGB_COLORS = 0
BI_RGB = 0
MONITOR_DEFAULTTONEAREST = 2
MDT_EFFECTIVE_DPI = 0


LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_byte),
        ("BlendFlags", ctypes.c_byte),
        ("SourceConstantAlpha", ctypes.c_byte),
        ("AlphaFormat", ctypes.c_byte),
    ]


def enable_per_monitor_dpi_awareness() -> None:
    """Safely opt into Per-Monitor V2 DPI awareness if not already configured."""
    try:
        user32 = ctypes.windll.user32
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 == (HANDLE)-4
        user32.SetProcessDpiAwarenessContext.argtypes = (ctypes.c_void_p,)
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def get_cursor_pos() -> tuple[int, int]:
    """Return current screen cursor position (x, y) via Win32 GetCursorPos."""
    pt = wintypes.POINT()
    if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
        return int(pt.x), int(pt.y)
    return 0, 0


def get_dpi_scale_at(x: int, y: int) -> float:
    """Return DPI scale factor (1.0 = 96 DPI, 1.5 = 144 DPI, etc.) for the monitor at (x, y)."""
    try:
        user32 = ctypes.windll.user32
        shcore = ctypes.windll.shcore
        pt = wintypes.POINT(int(x), int(y))
        hmon = user32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)
        if hmon:
            dpi_x = wintypes.UINT(96)
            dpi_y = wintypes.UINT(96)
            hr = shcore.GetDpiForMonitor(hmon, MDT_EFFECTIVE_DPI, ctypes.byref(dpi_x), ctypes.byref(dpi_y))
            if hr == 0 and dpi_x.value > 0:
                return float(dpi_x.value) / 96.0
    except Exception:
        pass
    try:
        dpi = ctypes.windll.user32.GetDpiForSystem()
        if dpi > 0:
            return float(dpi) / 96.0
    except Exception:
        pass
    return 1.0


def render_indicator_rgba(
    *,
    active: bool,
    ring_diameter_px: float,
    ring_stroke_px: float,
    dot_diameter_px: float,
    dpi_scale: float = 1.0,
) -> Image.Image:
    """Render a crisp 4x-supersampled transparent RGBA image of ◯ (active=False) or ⊙ (active=True).

    Includes a subtle dark outer/inner outline so the white indicator remains clearly visible
    over both pure white and pure black backgrounds.
    """
    scale = max(0.5, float(dpi_scale))
    ring_d = max(12.0, ring_diameter_px * scale)
    stroke = max(1.0, ring_stroke_px * scale)
    dot_d = max(3.0, dot_diameter_px * scale)
    outline = max(1.0, 1.1 * scale)

    # Compact canvas tightly framing the indicator (+ padding for anti-aliased outline)
    pad = max(6.0, outline * 3.0 + stroke)
    canvas_px = int(np.ceil(ring_d + pad * 2.0))
    if canvas_px % 2 == 1:
        canvas_px += 1

    ss = 4  # 4x supersampling for crisp circular anti-aliasing
    hi = canvas_px * ss
    cx = hi / 2.0
    cy = hi / 2.0

    img_hi = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img_hi)

    r_ring = (ring_d * ss) / 2.0
    w_stroke = max(2, int(round(stroke * ss)))
    w_outline = max(2, int(round(outline * ss)))

    # 1. Subtle dark outline ring (ensures crisp legibility on bright white pages)
    r_dark = r_ring + w_outline / 2.0
    draw.ellipse(
        (cx - r_dark, cy - r_dark, cx + r_dark, cy + r_dark),
        outline=(18, 22, 30, 165),
        width=w_stroke + w_outline * 2,
    )

    # 2. Clean white main ring
    draw.ellipse(
        (cx - r_ring, cy - r_ring, cx + r_ring, cy + r_ring),
        outline=(255, 255, 255, 248),
        width=w_stroke,
    )

    # 3. Optional center dot ⊙ (active=True)
    if active:
        r_dot = (dot_d * ss) / 2.0
        r_dot_dark = r_dot + w_outline
        draw.ellipse(
            (cx - r_dot_dark, cy - r_dot_dark, cx + r_dot_dark, cy + r_dot_dark),
            fill=(18, 22, 30, 175),
        )
        draw.ellipse(
            (cx - r_dot, cy - r_dot, cx + r_dot, cy + r_dot),
            fill=(255, 255, 255, 255),
        )

    return img_hi.resize((canvas_px, canvas_px), Image.Resampling.LANCZOS)


def rgba_to_premultiplied_bgra_bytes(img: Image.Image) -> bytes:
    """Convert PIL RGBA image to premultiplied BGRA bytes expected by Win32 UpdateLayeredWindow."""
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint16)
    alpha = arr[:, :, 3]
    r_pm = (arr[:, :, 0] * alpha + 127) // 255
    g_pm = (arr[:, :, 1] * alpha + 127) // 255
    b_pm = (arr[:, :, 2] * alpha + 127) // 255

    bgra = np.empty((arr.shape[0], arr.shape[1], 4), dtype=np.uint8)
    bgra[:, :, 0] = b_pm.astype(np.uint8)
    bgra[:, :, 1] = g_pm.astype(np.uint8)
    bgra[:, :, 2] = r_pm.astype(np.uint8)
    bgra[:, :, 3] = alpha.astype(np.uint8)
    return bgra.tobytes()


def compute_click_pop_scale(
    elapsed_ms: float,
    duration_ms: float = CLICK_POP_DURATION_MS,
    peak_scale: float = CLICK_POP_PEAK_SCALE,
) -> float:
    """Subtle expand-then-shrink tactile pop curve (1.0 -> peak_scale -> 1.0)."""
    if elapsed_ms < 0.0 or duration_ms <= 0.0 or elapsed_ms >= duration_ms:
        return 1.0
    t = elapsed_ms / duration_ms
    if t <= 0.40:
        s = math.sin((t / 0.40) * (math.pi * 0.5))
    else:
        u = (t - 0.40) / 0.60
        s = math.cos(u * (math.pi * 0.5))
    return 1.0 + (peak_scale - 1.0) * s


@dataclass
class _DesiredState:
    visible: bool = False
    active: bool = False
    x: int = 0
    y: int = 0
    enabled: bool = True
    pop_start_mono: float = 0.0


class PhotonIndicator:
    """Thread-safe minimal circular indicator (◯ / ⊙) backed by a Win32 Layered Window.

    Core API (shared by MenuCall v1.2 and future AirTouch):
      - set_position(x, y)
      - set_visible(visible)
      - set_active(active)
      - set_state(visible=..., active=..., x=..., y=...)
      - shutdown()

    Reserved AirTouch convenience methods:
      - arm(x, y), release(), cancel(), hide()
      - show_pointer(x, y), move_pointer(x, y), set_pinch_progress(p), click_feedback()
    """

    _class_counter = 0
    _class_lock = threading.Lock()

    def __init__(self, config: PhotonConfig | None = None) -> None:
        self.config = config or PhotonConfig()
        self._lock = threading.Lock()
        self._desired = _DesiredState(enabled=self.config.enabled)
        self._ready_event = threading.Event()
        self._hwnd: int = 0
        self._thread: threading.Thread | None = None
        self._closed = False
        self._start_error: str = ""

        # Cached rendered bitmaps keyed by (active, dpi_bucket)
        self._sprite_cache: dict[tuple[bool, int], tuple[int, int, bytes]] = {}

        if self.config.dpi_aware:
            enable_per_monitor_dpi_awareness()

        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._configure_win32_types()

        self._start_thread()

    def _configure_win32_types(self) -> None:
        u = self._user32
        g = self._gdi32
        k = self._kernel32

        k.GetModuleHandleW.argtypes = (wintypes.LPCWSTR,)
        k.GetModuleHandleW.restype = wintypes.HMODULE

        u.RegisterClassExW.argtypes = (ctypes.POINTER(WNDCLASSEXW),)
        u.RegisterClassExW.restype = wintypes.ATOM
        u.UnregisterClassW.argtypes = (wintypes.LPCWSTR, wintypes.HINSTANCE)
        u.UnregisterClassW.restype = wintypes.BOOL
        u.CreateWindowExW.argtypes = (
            wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
        )
        u.CreateWindowExW.restype = wintypes.HWND
        u.DestroyWindow.argtypes = (wintypes.HWND,)
        u.DestroyWindow.restype = wintypes.BOOL
        u.ShowWindow.argtypes = (wintypes.HWND, ctypes.c_int)
        u.ShowWindow.restype = wintypes.BOOL
        u.DefWindowProcW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        u.DefWindowProcW.restype = LRESULT
        u.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        u.PostMessageW.restype = wintypes.BOOL
        u.GetMessageW.argtypes = (ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT)
        u.GetMessageW.restype = wintypes.BOOL
        u.TranslateMessage.argtypes = (ctypes.POINTER(wintypes.MSG),)
        u.DispatchMessageW.argtypes = (ctypes.POINTER(wintypes.MSG),)
        u.PostQuitMessage.argtypes = (ctypes.c_int,)
        u.SetTimer.argtypes = (wintypes.HWND, ctypes.c_size_t, wintypes.UINT, ctypes.c_void_p)
        u.SetTimer.restype = ctypes.c_size_t
        u.KillTimer.argtypes = (wintypes.HWND, ctypes.c_size_t)
        u.KillTimer.restype = wintypes.BOOL
        u.GetDC.argtypes = (wintypes.HWND,)
        u.GetDC.restype = wintypes.HDC
        u.ReleaseDC.argtypes = (wintypes.HWND, wintypes.HDC)
        u.ReleaseDC.restype = ctypes.c_int
        u.UpdateLayeredWindow.argtypes = (
            wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
            ctypes.POINTER(wintypes.SIZE), wintypes.HDC, ctypes.POINTER(wintypes.POINT),
            wintypes.COLORREF, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD,
        )
        u.UpdateLayeredWindow.restype = wintypes.BOOL

        g.CreateCompatibleDC.argtypes = (wintypes.HDC,)
        g.CreateCompatibleDC.restype = wintypes.HDC
        g.DeleteDC.argtypes = (wintypes.HDC,)
        g.DeleteDC.restype = wintypes.BOOL
        g.CreateDIBSection.argtypes = (
            wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
            ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
        )
        g.CreateDIBSection.restype = wintypes.HBITMAP
        g.SelectObject.argtypes = (wintypes.HDC, wintypes.HGDIOBJ)
        g.SelectObject.restype = wintypes.HGDIOBJ
        g.DeleteObject.argtypes = (wintypes.HGDIOBJ,)
        g.DeleteObject.restype = wintypes.BOOL

    def _start_thread(self) -> None:
        self._thread = threading.Thread(
            target=self._ui_thread_main,
            name="MenuCall-Photon-Overlay",
            daemon=True,
        )
        self._thread.start()
        self._ready_event.wait(timeout=3.0)

    def _signal_sync(self) -> None:
        hwnd = self._hwnd
        if hwnd and not self._closed:
            self._user32.PostMessageW(hwnd, WM_PHOTON_SYNC, 0, 0)

    # ---- Core Public API ----

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._desired.enabled = bool(enabled)
            if not enabled:
                self._desired.visible = False
        self._signal_sync()

    def set_position(self, x: int, y: int) -> None:
        with self._lock:
            self._desired.x = int(x)
            self._desired.y = int(y)
        self._signal_sync()

    def set_visible(self, visible: bool) -> None:
        with self._lock:
            self._desired.visible = bool(visible)
        self._signal_sync()

    def set_active(self, active: bool) -> None:
        with self._lock:
            self._desired.active = bool(active)
        self._signal_sync()

    def set_state(
        self,
        *,
        visible: bool,
        active: bool | None = None,
        x: int | None = None,
        y: int | None = None,
    ) -> None:
        with self._lock:
            changed = False
            if self._desired.visible != bool(visible):
                self._desired.visible = bool(visible)
                changed = True
            if active is not None and self._desired.active != bool(active):
                self._desired.active = bool(active)
                changed = True
            if x is not None and self._desired.x != int(x):
                self._desired.x = int(x)
                changed = True
            if y is not None and self._desired.y != int(y):
                self._desired.y = int(y)
                changed = True
        if changed:
            self._signal_sync()

    def reload_config(self, config: PhotonConfig) -> None:
        with self._lock:
            self.config = config
            self._desired.enabled = bool(config.enabled)
            if not config.enabled:
                self._desired.visible = False
            self._sprite_cache.clear()
        self._signal_sync()

    # ---- AirTouch & MenuCall Convenience Aliases ----

    def arm(self, x: int, y: int) -> None:
        self.set_state(visible=True, active=True, x=x, y=y)

    def release(self) -> None:
        self.hide()

    def cancel(self) -> None:
        self.hide()

    def show_pointer(self, x: int, y: int) -> None:
        self.set_state(visible=True, active=False, x=x, y=y)

    def move_pointer(self, x: int, y: int) -> None:
        self.set_position(x, y)

    def set_pinch_progress(self, progress: float) -> None:
        self.set_active(progress >= 0.5)

    def click_feedback(self) -> None:
        with self._lock:
            self._desired.active = True
            self._desired.pop_start_mono = time.perf_counter()
        self._signal_sync()

    def hide(self) -> None:
        self.set_state(visible=False, active=False)

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        hwnd = self._hwnd
        if hwnd:
            self._user32.PostMessageW(hwnd, WM_PHOTON_QUIT, 0, 0)
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._hwnd = 0

    # ---- Win32 UI Thread Implementation ----

    def _get_sprite(
        self,
        active: bool,
        dpi_scale: float,
        pop_scale: float = 1.0,
    ) -> tuple[int, int, bytes]:
        eff_scale = max(0.5, float(dpi_scale) * max(0.8, float(pop_scale)))
        bucket = int(round(eff_scale * 25))  # 4% smooth quantized scale steps
        key = (active, bucket)
        cached = self._sprite_cache.get(key)
        if cached is not None:
            return cached
        img = render_indicator_rgba(
            active=active,
            ring_diameter_px=self.config.ring_diameter_px,
            ring_stroke_px=self.config.ring_stroke_px,
            dot_diameter_px=self.config.dot_diameter_px,
            dpi_scale=bucket / 25.0,
        )
        raw = rgba_to_premultiplied_bgra_bytes(img)
        val = (img.width, img.height, raw)
        self._sprite_cache[key] = val
        return val

    def _apply_layered_frame(
        self,
        hwnd: int,
        state: _DesiredState,
        pop_scale: float = 1.0,
    ) -> None:
        if not state.enabled or not state.visible:
            self._user32.ShowWindow(hwnd, SW_HIDE)
            return

        cx = state.x + int(self.config.offset_x)
        cy = state.y + int(self.config.offset_y)
        dpi_scale = get_dpi_scale_at(cx, cy) if self.config.dpi_aware else 1.0
        w, h, bgra_bytes = self._get_sprite(state.active, dpi_scale, pop_scale=pop_scale)

        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = w
        bmi.bmiHeader.biHeight = -h  # Top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = BI_RGB

        screen_dc = self._user32.GetDC(None)
        mem_dc = self._gdi32.CreateCompatibleDC(screen_dc)
        bits_ptr = ctypes.c_void_p()
        hbm = self._gdi32.CreateDIBSection(
            screen_dc,
            ctypes.byref(bmi),
            DIB_RGB_COLORS,
            ctypes.byref(bits_ptr),
            None,
            0,
        )
        if hbm and bits_ptr.value:
            ctypes.memmove(bits_ptr.value, bgra_bytes, len(bgra_bytes))
            old_obj = self._gdi32.SelectObject(mem_dc, hbm)

            pt_dst = wintypes.POINT(cx - w // 2, cy - h // 2)
            sz = wintypes.SIZE(w, h)
            pt_src = wintypes.POINT(0, 0)
            blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)

            self._user32.UpdateLayeredWindow(
                hwnd,
                screen_dc,
                ctypes.byref(pt_dst),
                ctypes.byref(sz),
                mem_dc,
                ctypes.byref(pt_src),
                0,
                ctypes.byref(blend),
                ULW_ALPHA,
            )
            self._user32.ShowWindow(hwnd, SW_SHOWNOACTIVATE)
            self._gdi32.SelectObject(mem_dc, old_obj)
            self._gdi32.DeleteObject(hbm)

        self._gdi32.DeleteDC(mem_dc)
        self._user32.ReleaseDC(None, screen_dc)

    def _ui_thread_main(self) -> None:
        with PhotonIndicator._class_lock:
            PhotonIndicator._class_counter += 1
            class_name = f"MenuCallPhotonWnd_{PhotonIndicator._class_counter}"

        hinst = self._kernel32.GetModuleHandleW(None)
        applied_state: tuple[bool, bool, bool, int, int, int] | None = None
        pop_timer_active = False

        def sync_window(hwnd: int) -> None:
            nonlocal applied_state, pop_timer_active
            with self._lock:
                snap = _DesiredState(**self._desired.__dict__)

            pop_scale = 1.0
            if snap.visible and snap.enabled and snap.pop_start_mono > 0.0:
                elapsed_ms = (time.perf_counter() - snap.pop_start_mono) * 1000.0
                if elapsed_ms < CLICK_POP_DURATION_MS:
                    pop_scale = compute_click_pop_scale(elapsed_ms)
                    if not pop_timer_active:
                        self._user32.SetTimer(hwnd, TIMER_POP_ID, 16, None)
                        pop_timer_active = True
                else:
                    if pop_timer_active:
                        self._user32.KillTimer(hwnd, TIMER_POP_ID)
                        pop_timer_active = False
            elif pop_timer_active:
                self._user32.KillTimer(hwnd, TIMER_POP_ID)
                pop_timer_active = False

            scale_bucket = int(round(pop_scale * 25))
            sig = (snap.enabled, snap.visible, snap.active, snap.x, snap.y, scale_bucket)
            if sig != applied_state:
                applied_state = sig
                self._apply_layered_frame(hwnd, snap, pop_scale=pop_scale)

        def wnd_proc(hwnd, msg, wparam, lparam):
            if msg in (0x21,0x201,0x202,0x215) and hasattr(self,"on_message"):
                handled=self.on_message(hwnd,msg)
                if handled is not None:return handled
            if msg == WM_PHOTON_SYNC or (msg == WM_TIMER and wparam == TIMER_POP_ID):
                sync_window(hwnd)
                return 0
            if msg == WM_PHOTON_QUIT:
                if pop_timer_active:
                    self._user32.KillTimer(hwnd, TIMER_POP_ID)
                self._user32.DestroyWindow(hwnd)
                return 0
            if msg == WM_DESTROY:
                self._user32.PostQuitMessage(0)
                return 0
            return self._user32.DefWindowProcW(hwnd, msg, wparam, lparam)

        wnd_proc_ref = WNDPROC(wnd_proc)
        wc = WNDCLASSEXW()
        wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
        wc.lpfnWndProc = wnd_proc_ref
        wc.hInstance = hinst
        wc.lpszClassName = class_name

        atom = self._user32.RegisterClassExW(ctypes.byref(wc))
        if not atom:
            self._start_error = f"RegisterClassExW failed ({ctypes.get_last_error()})"
            self._ready_event.set()
            return

        ex_style = (
            WS_EX_LAYERED
            | WS_EX_TRANSPARENT
            | WS_EX_TOPMOST
            | WS_EX_TOOLWINDOW
            | WS_EX_NOACTIVATE
        )
        hwnd = self._user32.CreateWindowExW(
            ex_style,
            class_name,
            "MenuCall Photon",
            WS_POPUP,
            0, 0, 1, 1,
            None, None, hinst, None,
        )
        if not hwnd:
            self._start_error = f"CreateWindowExW failed ({ctypes.get_last_error()})"
            self._user32.UnregisterClassW(class_name, hinst)
            self._ready_event.set()
            return

        self._hwnd = int(hwnd)
        self._ready_event.set()

        msg = wintypes.MSG()
        while self._user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            self._user32.TranslateMessage(ctypes.byref(msg))
            self._user32.DispatchMessageW(ctypes.byref(msg))

        self._hwnd = 0
        self._user32.UnregisterClassW(class_name, hinst)
