"""MenuNav — SAO Utils 2 Dedicated Cursor-Free Menu Navigation Engine (Phase 0/1).

Design & Safety Boundaries (per Xilu & user MenuNav spec):
- Completely decoupled from camera / hand tracking so MenuNav 1 can be validated
  independently via keyboard-simulated abstract actions:
      UP, DOWN, LEFT, RIGHT, CONFIRM, CANCEL
- Activated strictly by actual `SAO Utils - Launcher` window visibility
  (`Qt5QWindowOwnDCIcon`, `SAO Utils - Launcher`), NEVER inferred from Alt+S counts.
- Independent of AirTouch global ON/OFF: pauses free cursor while SAO menu is open,
  and restores previous cursor position + AirTouch mode on menu close (never enabling
  global AirTouch if it was previously OFF).
- Geometry derived directly from SAO Utils 2 v1.7.0 QML sources:
      ThemeLauncher.qml, LauncherTemplate.qml, MainView.qml, MenuView.qml
- Three-layer anti-bleed-through protection before every mouse/wheel injection:
      1. Real-time `is_menu_visible(force_refresh=True)` check.
      2. Real-time `get_root_window_at_point(x, y) == sao_hwnd` check (also prevents
         clicking the non-transparent top `AIR TOUCH` MenuSwitch overlay).
      3. Post-confirm animation/dismiss cooldown so residual actions cannot leak.
- Physical mouse movement/click has highest priority: immediately yields MenuNav for
  the current menu session and disables cursor snap-back on close.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
from enum import Enum
import math
from pathlib import Path
import sys
import threading
import time
from typing import Callable, Protocol
import xml.etree.ElementTree as ET

import numpy as np

from .mouse_action import (
    MouseActionResult,
    PhysicalMouseAndEscMonitor,
    Win32MouseInjector,
    get_cursor_pos,
    get_root_window_at_point,
)


class MenuNavAction(str, Enum):
    """Abstract menu navigation intents (shared by keyboard prototype & future gestures)."""

    UP = "UP"
    DOWN = "DOWN"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    CONFIRM = "CONFIRM"
    CANCEL = "CANCEL"


class MenuNavMode(str, Enum):
    INACTIVE = "INACTIVE"
    ACTIVE = "ACTIVE"
    YIELDED = "YIELDED"  # Physical mouse took over during this menu session


@dataclass(frozen=True)
class MonitorRect:
    """Physical-pixel bounding rectangle of the monitor hosting the SAO menu."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return max(1, self.right - self.left)

    @property
    def height(self) -> int:
        return max(1, self.bottom - self.top)


@dataclass(frozen=True)
class SAOMenuMetadata:
    """Read-only metadata parsed from SAO Utils 2's XML configs (never writes)."""

    root_item_count: int = 5
    first_item_has_submenu: bool = True
    menu_position_mode: int = 0  # 0 = cursor-following (Qt default in core.xml)
    background_opacity: float = 0.48
    source_loaded: bool = False


def read_sao_menu_metadata(sao_root: str | Path | None = None) -> SAOMenuMetadata:
    """Read-only inspection of SAO Utils 2 core.xml & menu.xml for exact layout defaults."""
    candidates: list[Path] = []
    if sao_root is not None:
        candidates.append(Path(sao_root))
    else:
        candidates.extend(
            [
                Path(r"E:\steam\steamapps\common\SAO Utils 2"),
                Path(r"C:\Program Files (x86)\Steam\steamapps\common\SAO Utils 2"),
                Path(r"D:\SteamLibrary\steamapps\common\SAO Utils 2"),
            ]
        )

    root_dir = next((p for p in candidates if (p / "Configs" / "system").exists()), None)
    if root_dir is None:
        return SAOMenuMetadata()

    root_count = 5
    first_has_sub = True
    menu_pos = 0
    bg_opacity = 0.48
    loaded = False

    core_xml = root_dir / "Configs" / "system" / "core.xml"
    if core_xml.is_file():
        try:
            tree = ET.parse(core_xml)
            for m in tree.getroot().findall("./map[@name='launcher']"):
                for val in m.findall("./value"):
                    name = val.attrib.get("name", "")
                    text = (val.text or "").strip()
                    if name == "menu_position":
                        menu_pos = int(float(text))
                    elif name == "background_opacity":
                        bg_opacity = float(text)
            loaded = True
        except Exception:
            pass

    menu_xml = root_dir / "Configs" / "system" / "launcher" / "menu.xml"
    if menu_xml.is_file():
        try:
            tree = ET.parse(menu_xml)
            top_menu = tree.getroot().find("./menu")
            if top_menu is not None:
                items = top_menu.findall("./item")
                if items:
                    root_count = len(items)
                    first_item = items[0]
                    first_type = (first_item.findtext("type") or "").strip()
                    # type 100 = submenu, type 101 = folder; both populate modelData.items
                    first_has_sub = (
                        first_type in ("100", "101")
                        or first_item.find("./menu") is not None
                        or first_item.find("./folder") is not None
                    )
                    loaded = True
        except Exception:
            pass

    return SAOMenuMetadata(
        root_item_count=max(1, root_count),
        first_item_has_submenu=first_has_sub,
        menu_position_mode=menu_pos,
        background_opacity=bg_opacity,
        source_loaded=loaded,
    )


@dataclass
class MenuNavConfig:
    """Configuration for SAO Utils 2 MenuNav (Route B geometry + optional local patch check)."""

    enabled: bool = True
    # ThemeLauncher.qml / MainView.qml / MenuView.qml constants.
    # Live probe on 2560x1440@125%DPI proved SAO Utils 2 renders MainView/MenuView in 1:1
    # physical pixels (ui_scale=1.0: L0 5-btn height=331px, L1 width=178px) rather than OS DPI.
    use_os_dpi_for_layout: bool = False
    ui_scale_override: float = 1.0
    display_left_margin_lpx: float = 606.0
    display_right_margin_lpx: float = 365.0
    display_top_margin_lpx: float = 200.0
    display_bottom_margin_lpx: float = 300.0
    menu_mouse_offset_lpx: float = 32.0
    menu_mouse_y_offset_lpx: float = 150.0
    menu_align_height_lpx: float = 150.0

    l0_width_lpx: float = 64.0
    l0_height_lpx: float = 414.0
    l0_btn_size_lpx: float = 64.0
    l0_btn_margin_lpx: float = 6.0
    l0_path_item_count: int = 7
    l0_x_nudge_lpx: float = -10.0     # Aligns with bright circular icon core (verified Band 0 dx=-18)
    l0_y_nudge_lpx: float = 13.0      # Aligns with Slot 0 center (verified Band 0 y=[525,589] for spawn_y=620)

    sub_width_lpx: float = 182.0
    sub_height_lpx: float = 310.0
    l0_to_l1_gap_lpx: float = 22.0    # Verified Band 1 center = L0_center + 155 px (64/2 + 22 + 91 + 10)
    sub_overlap_lpx: float = 0.0      # Verified L1->L2 step = ~182-202 px (182 lands dead-center inside bar)
    # Offset -10 lpx inside submenu avoids the 2-px overlap seam on even item counts (2/4/6)
    # while staying comfortably inside 1/3/5/7/8+ item rows.
    submenu_y_offset_lpx: float = -10.0

    # Metadata defaults (refreshed from SAO XML if available)
    root_item_count: int = 5
    first_item_has_submenu: bool = True
    menu_position_mode: int = 0
    max_depth: int = 5

    # Interaction & pacing
    left_back_mode: str = "move_only"  # "move_only" (preserve child for RIGHT re-entry; scroll parent auto-collapses) | "click_parent"
    wheel_ticks_per_step: int = 1
    invert_scroll: bool = False       # False: UP -> wheel(+1), DOWN -> wheel(-1)
    open_settle_ms: int = 220         # Brief guard while MainView slides in
    confirm_cooldown_ms: int = 360    # Prevents double-trigger / bleed-through during fade-out
    level_transition_initial_wait_ms: int = 180  # Initial settle for click + 250ms scroll start
    level_transition_poll_ms: int = 50           # Adaptive polling step
    level_transition_max_wait_ms: int = 550      # Covers 400ms fade-in / updateRightEdge / exit animation
    wheel_min_interval_ms: int = 80
    restore_cursor_on_close: bool = True

    # Optional closed-loop local patch probe (zero OCR, ~40x40 px before/after diff)
    # Calibrated from live probe: 48.1% black veil caps ANY backdrop at luma<=132.4;
    # semi-transparent SAO item.png renders at luma~145-160 over dark windows and 180-243 over light windows.
    use_local_patch_probe: bool = True
    patch_diff_min_mad: float = 16.0      # Mean absolute RGB diff confirming a submenu column appeared
    patch_bright_min_luma: float = 138.0  # Physically above max dimmed white backdrop (255*0.519=132.4)

    # Cancel behavior
    allow_alt_s_cancel: bool = True


class SAOMenuGeometry:
    """Exact logical-to-physical coordinate model of SAO Utils 2's default SAO theme."""

    def __init__(
        self,
        *,
        spawn_cursor_px: tuple[int, int],
        monitor: MonitorRect,
        dpi_scale: float,
        cfg: MenuNavConfig,
    ) -> None:
        self.spawn_cursor_px = (int(spawn_cursor_px[0]), int(spawn_cursor_px[1]))
        self.monitor = monitor
        self.dpi_scale = (
            max(0.5, float(dpi_scale))
            if cfg.use_os_dpi_for_layout
            else max(0.5, float(cfg.ui_scale_override))
        )
        self.cfg = cfg

        # Compute logical geometry matching LauncherTemplate.qml updateMenuPosition()
        geom_left = monitor.left / self.dpi_scale
        geom_top = monitor.top / self.dpi_scale
        geom_right = monitor.right / self.dpi_scale
        geom_bottom = monitor.bottom / self.dpi_scale
        geom_w = geom_right - geom_left
        geom_h = geom_bottom - geom_top

        min_x = geom_left + cfg.display_left_margin_lpx
        max_x = geom_right - cfg.display_right_margin_lpx
        min_y = geom_top + cfg.display_top_margin_lpx
        max_y = geom_bottom - cfg.display_bottom_margin_lpx

        mx_lpx = self.spawn_cursor_px[0] / self.dpi_scale
        my_lpx = self.spawn_cursor_px[1] / self.dpi_scale

        # menu_position_mode: 0=cursor (default), other modes map to alignment in Qt
        if cfg.menu_position_mode == 0:
            x = min(max(mx_lpx - cfg.menu_mouse_offset_lpx, min_x), max_x)
            y = min(max(my_lpx - cfg.menu_mouse_y_offset_lpx, min_y), max_y)
        else:
            # Fallback centered alignment matching LauncherTemplate.qml L81-90
            x = geom_left + geom_w * 0.5
            y = geom_top + (geom_h - cfg.menu_align_height_lpx) * 0.5

        self.geom_left_lpx = geom_left
        self.geom_right_lpx = geom_right
        self.base_main_x_lpx = x
        self.main_y_lpx = y
        self.launcher_offset_x_lpx = 0.0
        self.left_edge_lpx = x
        self.right_edge_lpx = x + cfg.l0_width_lpx

        # MainView.qml L14-18
        visible_count = min(max(1, int(cfg.root_item_count)), int(cfg.l0_path_item_count))
        content_h = visible_count * cfg.l0_btn_size_lpx + (visible_count - 1) * cfg.l0_btn_margin_lpx
        self.padding_top_lpx = max(cfg.l0_height_lpx - content_h, 0.0) * 0.5
        self.y0_lpx = self.main_y_lpx + self.padding_top_lpx + cfg.l0_btn_size_lpx * 0.5

    @property
    def main_x_lpx(self) -> float:
        return self.base_main_x_lpx + self.launcher_offset_x_lpx

    def column_left_lpx(self, depth: int) -> float:
        """Left X edge (logical px) of menu column at `depth` (0 = MainView, >=1 = MenuView)."""
        if depth <= 0:
            return self.main_x_lpx
        l1_x = self.main_x_lpx + self.cfg.l0_width_lpx + self.cfg.l0_to_l1_gap_lpx
        step = self.cfg.sub_width_lpx - self.cfg.sub_overlap_lpx  # 172 lpx
        return l1_x + (depth - 1) * step

    def column_center_lpx(self, depth: int) -> tuple[float, float]:
        """Target logical-pixel anchor (x, y) inside column `depth`."""
        left = self.column_left_lpx(depth)
        if depth <= 0:
            return (
                left + self.cfg.l0_width_lpx * 0.5 + self.cfg.l0_x_nudge_lpx,
                self.y0_lpx + self.cfg.l0_y_nudge_lpx,
            )
        return (
            left + self.cfg.sub_width_lpx * 0.5,
            self.y0_lpx + self.cfg.l0_y_nudge_lpx + self.cfg.submenu_y_offset_lpx,
        )

    def column_anchor_px(self, depth: int) -> tuple[int, int]:
        """Target physical-pixel anchor (x, y) inside column `depth`, clamped inside monitor."""
        lx, ly = self.column_center_lpx(depth)
        px = int(round(lx * self.dpi_scale))
        py = int(round(ly * self.dpi_scale))
        px = min(max(px, self.monitor.left + 4), self.monitor.right - 5)
        py = min(max(py, self.monitor.top + 4), self.monitor.bottom - 5)
        return px, py

    def update_right_edge_for_depth(self, opened_depth: int) -> float:
        """Mirror LauncherTemplate.qml updateRightEdge() when level `opened_depth` expands/collapses.

        Returns the applied logical delta offsetX (negative = shifted left).
        """
        if opened_depth <= 0:
            right = self.main_x_lpx + self.cfg.l0_width_lpx
        elif opened_depth == 1:
            right = self.column_left_lpx(1) + self.cfg.sub_width_lpx
        else:
            # MenuView.qml L40: launcher.updateRightEdge(parent.x + width * 2)
            parent_left = self.column_left_lpx(opened_depth - 1)
            right = parent_left + self.cfg.sub_width_lpx * 2.0

        offset_x = 0.0
        if right > self.geom_right_lpx:
            offset_x = self.geom_right_lpx - right
        elif self.left_edge_lpx < self.geom_left_lpx and right < self.geom_right_lpx:
            offset_x = min(self.geom_left_lpx - self.left_edge_lpx, self.geom_right_lpx - right)

        if offset_x != 0.0:
            self.launcher_offset_x_lpx += offset_x
            self.left_edge_lpx += offset_x
            self.right_edge_lpx = right + offset_x
        else:
            self.right_edge_lpx = right
        return offset_x


# ---- Optional lightweight zero-OCR local patch probe ----

class PatchCaptureProtocol(Protocol):
    def capture_patch_rgb(self, cx: int, cy: int, half_size: int = 20) -> np.ndarray | None:
        ...


class Win32LocalPatchCapture:
    """Captures ONLY a tiny ~40x40 px RGB patch around (cx, cy) via GDI BitBlt (<0.5 ms).

    Never captures the full screen; never runs OCR; used strictly on discrete
    RIGHT / CONFIRM transitions to verify whether a submenu column actually opened.
    """

    def capture_patch_rgb(self, cx: int, cy: int, half_size: int = 20) -> np.ndarray | None:
        if sys.platform != "win32":
            return None
        w = max(4, int(half_size) * 2)
        h = w
        left = int(cx) - int(half_size)
        top = int(cy) - int(half_size)
        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32

        hdc_screen = user32.GetDC(0)
        if not hdc_screen:
            return None
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, w, h)
        if not hdc_mem or not hbmp:
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if hdc_mem:
                gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)
            return None

        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        try:
            SRCCOPY = 0x00CC0020
            if not gdi32.BitBlt(hdc_mem, 0, 0, w, h, hdc_screen, left, top, SRCCOPY):
                return None

            class _BITMAPINFOHEADER(ctypes.Structure):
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

            bmi = _BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # top-down
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = np.empty((h, w, 4), dtype=np.uint8)
            lines = gdi32.GetDIBits(
                hdc_mem,
                hbmp,
                0,
                h,
                buf.ctypes.data_as(ctypes.c_void_p),
                ctypes.byref(bmi),
                0,
            )
            if lines != h:
                return None
            # BGRA -> RGB
            return buf[:, :, [2, 1, 0]].copy()
        finally:
            gdi32.SelectObject(hdc_mem, old_obj)
            gdi32.DeleteObject(hbmp)
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)


def compute_3d_column_snap_offset(
    patch_rgb: np.ndarray | None,
    *,
    min_bright_luma: float = 138.0,
    max_shift_x: int = 38,
    max_shift_y: int = 24,
) -> tuple[int, int] | None:
    """Locate the nearest bright SAO button/bar inside a local patch to compensate 3D perspective shift.

    Picks the contiguous horizontal bright run closest to patch center so adjacent panels
    (e.g. PanelView to the left of L0) cannot pull the anchor off-column.
    Returns `(dx, dy)` pixel adjustment or `None` if no bright menu region is present.
    """
    if patch_rgb is None or patch_rgb.size == 0 or patch_rgb.ndim != 3:
        return None
    h, w = patch_rgb.shape[:2]
    if h < 8 or w < 8:
        return None
    luma = (
        0.299 * patch_rgb[:, :, 0].astype(np.float32)
        + 0.587 * patch_rgb[:, :, 1].astype(np.float32)
        + 0.114 * patch_rgb[:, :, 2].astype(np.float32)
    )
    bright = luma >= float(min_bright_luma)
    col_counts = bright.sum(axis=0)
    min_col_px = max(4, h // 6)
    active_x = np.where(col_counts >= min_col_px)[0]
    if active_x.size < 6:
        return None

    splits = np.where(np.diff(active_x) > 3)[0]
    runs = np.split(active_x, splits + 1)
    cx_mid = w * 0.5
    cy_mid = h * 0.5

    best_run = min(runs, key=lambda r: abs(0.5 * (float(r[0]) + float(r[-1])) - cx_mid))
    if best_run.size < 6:
        return None

    run_cx = 0.5 * (float(best_run[0]) + float(best_run[-1]))
    dx = int(round(run_cx - cx_mid))
    if abs(dx) > int(max_shift_x):
        return None

    sub = bright[:, int(best_run[0]):int(best_run[-1]) + 1]
    ys = np.where(sub.any(axis=1))[0]
    if ys.size < 4:
        return None
    run_cy = 0.5 * (float(ys[0]) + float(ys[-1]))
    dy = int(round(run_cy - cy_mid))
    dy = max(-int(max_shift_y), min(int(max_shift_y), dy))
    return dx, dy


def evaluate_patch_menu_presence(
    patch_rgb: np.ndarray | None,
    *,
    min_bright_luma: float = 115.0,
) -> tuple[bool | None, float]:
    """Check whether a single 40x40 patch shows a visible SAO menu card (returns None if probe unavailable)."""
    if patch_rgb is None or patch_rgb.size == 0 or patch_rgb.ndim != 3:
        return None, 0.0
    luma = (
        0.299 * patch_rgb[:, :, 0].astype(np.float32)
        + 0.587 * patch_rgb[:, :, 1].astype(np.float32)
        + 0.114 * patch_rgb[:, :, 2].astype(np.float32)
    )
    bright_p75 = float(np.percentile(luma, 75))
    return bright_p75 >= float(min_bright_luma), bright_p75


def evaluate_submenu_appearance(
    before_rgb: np.ndarray | None,
    after_rgb: np.ndarray | None,
    *,
    min_mad: float = 16.0,
    min_bright_luma: float = 115.0,
) -> tuple[bool | None, float, float]:
    """Judge whether a submenu column appeared between `before_rgb` and `after_rgb`.

    Returns `(appeared_or_none, mad_score, after_bright_p75)`.
    """
    if before_rgb is None or after_rgb is None:
        return None, 0.0, 0.0
    if before_rgb.shape != after_rgb.shape or before_rgb.size == 0:
        return None, 0.0, 0.0
    diff = np.abs(after_rgb.astype(np.float32) - before_rgb.astype(np.float32))
    mad = float(np.mean(diff))
    # Luminance of `after_rgb` (SAO ItemButton background is crisp white/light-gray or amber)
    luma = (
        0.299 * after_rgb[:, :, 0].astype(np.float32)
        + 0.587 * after_rgb[:, :, 1].astype(np.float32)
        + 0.114 * after_rgb[:, :, 2].astype(np.float32)
    )
    bright_p75 = float(np.percentile(luma, 75))
    appeared = (mad >= float(min_mad)) and (bright_p75 >= float(min_bright_luma))
    return appeared, mad, bright_p75


# ---- Backend protocol & Win32 concrete backend ----

class MenuNavBackend(Protocol):
    def get_menu_hwnd(self, force_refresh: bool = True) -> int:
        """Return visible non-iconic SAO Launcher HWND, or 0 if menu is hidden."""
        ...

    def get_monitor_and_dpi(self, x: int, y: int) -> tuple[MonitorRect, float]:
        ...

    def get_cursor_pos(self) -> tuple[int, int]:
        ...

    def get_root_hwnd_at(self, x: int, y: int) -> int:
        ...

    def move_to(self, x: int, y: int) -> bool:
        ...

    def left_click(self, x: int, y: int) -> bool:
        ...

    def wheel(self, ticks: int) -> bool:
        ...

    def send_cancel_hotkey(self) -> bool:
        ...

    def capture_patch_rgb(self, cx: int, cy: int, half_size: int = 20) -> np.ndarray | None:
        ...

    def sleep_ms(self, ms: int) -> None:
        ...


def get_monitor_rect_and_dpi_at(x: int, y: int) -> tuple[MonitorRect, float]:
    """Return physical-pixel monitor rect and DPI scale at `(x, y)`."""
    if sys.platform != "win32":
        return MonitorRect(0, 0, 1920, 1080), 1.0

    user32 = ctypes.windll.user32
    MONITOR_DEFAULTTONEAREST = 2
    pt = wintypes.POINT(int(x), int(y))
    hmon = user32.MonitorFromPoint(pt, MONITOR_DEFAULTTONEAREST)

    class _MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    rect = MonitorRect(0, 0, 1920, 1080)
    if hmon:
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            rect = MonitorRect(int(r.left), int(r.top), int(r.right), int(r.bottom))

    dpi_scale = 1.0
    if hmon:
        try:
            dpi_x = wintypes.UINT(96)
            dpi_y = wintypes.UINT(96)
            res = ctypes.windll.shcore.GetDpiForMonitor(
                hmon, 0, ctypes.byref(dpi_x), ctypes.byref(dpi_y)
            )
            if res == 0 and dpi_x.value >= 48:
                dpi_scale = float(dpi_x.value) / 96.0
        except Exception:
            pass
    return rect, dpi_scale


class Win32MenuNavBackend:
    """Production Win32 backend reusing Win32MouseInjector & SAOMenuVisibilityMonitor."""

    def __init__(
        self,
        *,
        injector: Win32MouseInjector | None = None,
        monitor: PhysicalMouseAndEscMonitor | None = None,
        patch_capture: PatchCaptureProtocol | None = None,
        cancel_fn: Callable[[], bool] | None = None,
        sao_window_class: str = "Qt5QWindowOwnDCIcon",
        sao_window_title: str = "SAO Utils - Launcher",
        dry_run: bool = False,
    ) -> None:
        self.injector = injector or Win32MouseInjector()
        self.monitor = monitor
        self.patch_capture = patch_capture or Win32LocalPatchCapture()
        self._cancel_fn = cancel_fn
        self.sao_window_class = sao_window_class
        self.sao_window_title = sao_window_title
        self.dry_run = bool(dry_run)
        self._user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        if self._user32 is not None:
            self._user32.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
            self._user32.FindWindowW.restype = wintypes.HWND

    def get_menu_hwnd(self, force_refresh: bool = True) -> int:
        if self._user32 is None:
            return 0
        hwnd = int(self._user32.FindWindowW(self.sao_window_class, self.sao_window_title) or 0)
        if not hwnd:
            return 0
        if not bool(self._user32.IsWindowVisible(hwnd)):
            return 0
        if bool(self._user32.IsIconic(hwnd)):
            return 0
        return hwnd

    def get_monitor_and_dpi(self, x: int, y: int) -> tuple[MonitorRect, float]:
        return get_monitor_rect_and_dpi_at(x, y)

    def get_cursor_pos(self) -> tuple[int, int]:
        return get_cursor_pos()

    def get_root_hwnd_at(self, x: int, y: int) -> int:
        return get_root_window_at_point(x, y)

    def move_to(self, x: int, y: int) -> bool:
        if self.dry_run:
            return True
        if self.monitor is not None:
            self.monitor.note_airtouch_position(int(x), int(y))
        res = self.injector.move_to(float(x), float(y))
        return res.ok

    def left_click(self, x: int, y: int) -> bool:
        if self.dry_run:
            return True
        if self.monitor is not None:
            self.monitor.note_airtouch_position(int(x), int(y))
        res = self.injector.left_click(float(x), float(y))
        return res.ok

    def wheel(self, ticks: int) -> bool:
        if self.dry_run:
            return True
        res = self.injector.wheel(int(ticks))
        return res.ok

    def send_cancel_hotkey(self) -> bool:
        if self.dry_run:
            return True
        if self._cancel_fn is not None:
            return bool(self._cancel_fn())
        try:
            from src.action import WinSendInputHotkeyAction
            from src.config import ActionConfig

            act = WinSendInputHotkeyAction(ActionConfig())
            res = act.dispatch("menunav_cancel", dry_run=False)
            return bool(res.ok)
        except Exception:
            return False

    def capture_patch_rgb(self, cx: int, cy: int, half_size: int = 20) -> np.ndarray | None:
        if self.patch_capture is None:
            return None
        return self.patch_capture.capture_patch_rgb(cx, cy, half_size=half_size)

    def sleep_ms(self, ms: int) -> None:
        if ms > 0:
            time.sleep(float(ms) / 1000.0)


@dataclass
class MenuNavStepResult:
    ok: bool
    action: MenuNavAction | None
    mode: MenuNavMode
    depth: int
    anchor_px: tuple[int, int] | None
    reason: str
    dispatched: str = ""
    patch_mad: float = 0.0
    patch_luma: float = 0.0


class MenuNavController:
    """State machine managing cursor-free SAO Utils 2 menu navigation.

    Owns:
    - Menu open/close lifecycle & saved desktop cursor/mode snapshot.
    - Active column depth (`0 = MainView`, `1..N = MenuView`) & geometry anchors.
    - Strict 3-layer anti-bleed-through checks before every injected mouse/wheel event.
    - Physical mouse yield (highest priority) & clean state reset on exit.
    """

    def __init__(
        self,
        backend: MenuNavBackend,
        cfg: MenuNavConfig | None = None,
    ) -> None:
        self.backend = backend
        self.cfg = cfg or MenuNavConfig()

        self.mode: MenuNavMode = MenuNavMode.INACTIVE
        self.sao_hwnd: int = 0
        self.geometry: SAOMenuGeometry | None = None
        self.depth: int = 0
        self.confirmed_open_depth: int = 0  # Deepest submenu level confirmed open right now
        self.l0_auto_expanded: bool = False

        # Monotonic session generation for async/non-blocking executor isolation
        self.session_id: int = 0
        self._active_session_id: int = 0
        self._abort_event = threading.Event()
        self.interrupt_pending = lambda: False
        self._state_lock = threading.RLock()

        # Snapshot taken on Hidden -> Visible transition
        self.saved_cursor_px: tuple[int, int] | None = None
        self.saved_airtouch_enabled: bool | None = None
        self.physical_takeover_in_session: bool = False

        # Pacing timestamps (monotonic ms)
        self._opened_ms: int = 0
        self._last_wheel_ms: int = -10_000
        self._cooldown_until_ms: int = 0
        self._current_anchor_px: tuple[int, int] | None = None
        self._depth_anchors: dict[int, tuple[int, int]] = {}
        self._needs_hover_wake: bool = False

    @property
    def is_active(self) -> bool:
        return self.mode == MenuNavMode.ACTIVE and self._active_session_id != 0

    @property
    def active_session_id(self) -> int:
        return self._active_session_id

    def invalidate_session(self, reason: str = "invalidated") -> None:
        """Immediately invalidate any in-flight async action for the current session (lock-free safe)."""
        self._active_session_id = 0
        self._abort_event.set()

    def _is_session_valid(self, expected_sid: int | None) -> bool:
        if self._abort_event.is_set() or self.interrupt_pending():
            return False
        if self.mode != MenuNavMode.ACTIVE:
            return False
        if expected_sid is not None and self._active_session_id != expected_sid:
            return False
        return self._active_session_id != 0

    def renew_visible_session(self) -> None:
        """Rotate the action generation without re-parking or losing the saved cursor."""
        with self._state_lock:
            if self.mode == MenuNavMode.ACTIVE:
                self.session_id += 1
                self._active_session_id = self.session_id
                self._abort_event.clear()

    def _dispatch(self, sid, op, *args):
        # A native call already in progress cannot be revoked.
        return self._is_session_valid(sid) and op(*args)

    def _sleep_abortable(self, ms: int, expected_sid: int | None) -> bool:
        """Sleep up to `ms` in <=20ms slices; returns False immediately if session invalidated."""
        rem = max(0, int(ms))
        while rem > 0:
            if not self._is_session_valid(expected_sid):
                return False
            chunk = min(20, rem)
            self.backend.sleep_ms(chunk)
            rem -= chunk
        return self._is_session_valid(expected_sid)

    def on_physical_mouse_takeover(self) -> None:
        """Called immediately when WH_MOUSE_LL detects real physical mouse activity."""
        self._active_session_id = 0
        self._abort_event.set()
        with self._state_lock:
            if self.mode == MenuNavMode.ACTIVE:
                self.mode = MenuNavMode.YIELDED
                self.physical_takeover_in_session = True

    def sync_visibility(
        self,
        now_ms: int,
        *,
        airtouch_was_enabled: bool | None = None,
    ) -> MenuNavStepResult:
        """Poll actual SAO Launcher visibility and handle Hidden <-> Visible transitions."""
        if not self.cfg.enabled:
            if self.mode != MenuNavMode.INACTIVE:
                return self._exit_session("disabled")
            return MenuNavStepResult(True, None, self.mode, 0, None, "disabled")

        hwnd = int(self.backend.get_menu_hwnd(force_refresh=True) or 0)
        if hwnd and self.mode == MenuNavMode.INACTIVE:
            return self._enter_session(hwnd, now_ms, airtouch_was_enabled=airtouch_was_enabled)

        if not hwnd and self.mode != MenuNavMode.INACTIVE:
            return self._exit_session("menu_closed")

        if hwnd:
            self.sao_hwnd = hwnd

        return MenuNavStepResult(
            True,
            None,
            self.mode,
            self.depth,
            self._current_anchor_px,
            "steady",
        )

    def _enter_session(
        self,
        hwnd: int,
        now_ms: int,
        *,
        airtouch_was_enabled: bool | None,
    ) -> MenuNavStepResult:
        cx, cy = self.backend.get_cursor_pos()
        mon, dpi = self.backend.get_monitor_and_dpi(cx, cy)

        with self._state_lock:
            self.session_id += 1
            self._active_session_id = self.session_id
            self._abort_event.clear()
            self.sao_hwnd = hwnd
            self.saved_cursor_px = (int(cx), int(cy))
            self.saved_airtouch_enabled = airtouch_was_enabled
            self.physical_takeover_in_session = False
            self.depth = 0
            self.l0_auto_expanded = bool(self.cfg.first_item_has_submenu)
            self.confirmed_open_depth = 1 if self.l0_auto_expanded else 0
            self._opened_ms = int(now_ms)
            self._cooldown_until_ms = int(now_ms) + max(0, int(self.cfg.open_settle_ms))
            self.geometry = SAOMenuGeometry(
                spawn_cursor_px=(cx, cy),
                monitor=mon,
                dpi_scale=dpi,
                cfg=self.cfg,
            )
            self.mode = MenuNavMode.ACTIVE

            # Park cursor cleanly at L0 slot 0 center (only if under SAO window).
            # Mark `_needs_hover_wake = True` so the first scroll AFTER MainView's 600ms slide-in
            # emits a 1-px WM_MOUSEMOVE wake-up (Windows suppresses no-op MOVE_ABS to identical coords).
            ax, ay = self.geometry.column_anchor_px(0)
            self._current_anchor_px = (ax, ay)
            self._depth_anchors.clear()
            self._needs_hover_wake = True
            if self._is_point_safe_in_menu(ax, ay, hwnd):
                self.backend.move_to(ax, ay)

            return MenuNavStepResult(
                True,
                None,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "session_entered",
                dispatched=f"park_l0({ax},{ay})",
            )

    def _exit_session(self, reason: str) -> MenuNavStepResult:
        self._active_session_id = 0
        self._abort_event.set()
        with self._state_lock:
            restored = ""
            if (
                self.cfg.restore_cursor_on_close
                and self.saved_cursor_px is not None
                and not self.physical_takeover_in_session
                and not self.interrupt_pending()
            ):
                sx, sy = self.saved_cursor_px
                if self.backend.move_to(sx, sy):
                    restored = f"restore_cursor({sx},{sy})"

            self.mode = MenuNavMode.INACTIVE
            self.sao_hwnd = 0
            self.geometry = None
            self.depth = 0
            self.confirmed_open_depth = 0
            self.l0_auto_expanded = False
            self._current_anchor_px = None
            self._depth_anchors.clear()
            self._cooldown_until_ms = 0
            self._needs_hover_wake = False
            self.physical_takeover_in_session = False
            return MenuNavStepResult(True, None, self.mode, 0, None, reason, dispatched=restored)

    def _is_point_safe_in_menu(self, x: int, y: int, hwnd: int) -> bool:
        """Layer 1+2 anti-bleed-through guard: menu visible AND point hits `sao_hwnd` (not desktop/MenuSwitch)."""
        live_hwnd = int(self.backend.get_menu_hwnd(force_refresh=True) or 0)
        if not live_hwnd or (hwnd and live_hwnd != hwnd):
            return False
        root = int(self.backend.get_root_hwnd_at(x, y) or 0)
        return root == live_hwnd

    def handle_action(
        self,
        action: MenuNavAction,
        now_ms: int,
        *,
        expected_session_id: int | None = None,
    ) -> MenuNavStepResult:
        """Execute one abstract MenuNav action with full safety, visibility & session guards."""
        if expected_session_id is not None and not self._is_session_valid(expected_session_id):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")

        # Always re-verify real window visibility first!
        self.sync_visibility(now_ms)
        if expected_session_id is not None and not self._is_session_valid(expected_session_id):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        if self.mode == MenuNavMode.INACTIVE:
            return MenuNavStepResult(False, action, self.mode, 0, None, "menu_not_visible")
        if self.mode == MenuNavMode.YIELDED:
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "yielded_to_physical_mouse")
        if self.geometry is None:
            return MenuNavStepResult(False, action, self.mode, 0, None, "missing_geometry")

        sid = expected_session_id if expected_session_id is not None else self._active_session_id

        # CANCEL bypasses open_settle / confirm cooldowns (except must still verify menu is visible)
        if action == MenuNavAction.CANCEL:
            if not self.cfg.allow_alt_s_cancel:
                return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "cancel_disabled")
            if not self.backend.get_menu_hwnd(force_refresh=True):
                self._exit_session("menu_already_closed")
                return MenuNavStepResult(False, action, self.mode, 0, None, "menu_already_closed")
            ok = self.backend.send_cancel_hotkey()
            self._cooldown_until_ms = int(now_ms) + int(self.cfg.confirm_cooldown_ms)
            return MenuNavStepResult(
                ok,
                action,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "cancel_sent" if ok else "cancel_failed",
                dispatched="hotkey(alt+s)" if ok else "",
            )

        # Layer 3 cooldown guard
        if now_ms < self._cooldown_until_ms:
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "cooldown_active")

        if action in (MenuNavAction.UP, MenuNavAction.DOWN):
            return self._handle_scroll(action, now_ms, sid)
        if action == MenuNavAction.RIGHT:
            return self._handle_enter_existing(action, now_ms, sid)
        if action == MenuNavAction.CONFIRM:
            return self._handle_confirm(now_ms, sid)
        if action == MenuNavAction.LEFT:
            return self._handle_back(now_ms, sid)

        return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "unsupported_action")

    def _get_snapped_anchor(self, depth: int, now_ms: int, *, force_snap: bool = False) -> tuple[int, int]:
        """Return 3D-perspective-compensated anchor for `depth`, caching per menu session."""
        assert self.geometry is not None
        if not force_snap and depth in self._depth_anchors:
            return self._depth_anchors[depth]

        ax, ay = self.geometry.column_anchor_px(depth)
        if self.cfg.use_local_patch_probe and (depth > 0 or (int(now_ms) - self._opened_ms) >= 650):
            half = 42 if depth == 0 else 56
            patch = self.backend.capture_patch_rgb(ax, ay, half_size=half)
            delta = compute_3d_column_snap_offset(
                patch,
                min_bright_luma=self.cfg.patch_bright_min_luma,
                max_shift_x=36 if depth == 0 else 48,
                max_shift_y=24,
            )
            if delta is not None:
                sx = min(max(ax + delta[0], self.geometry.monitor.left + 4), self.geometry.monitor.right - 5)
                sy = min(max(ay + delta[1], self.geometry.monitor.top + 4), self.geometry.monitor.bottom - 5)
                self._depth_anchors[depth] = (sx, sy)
                return sx, sy
        return ax, ay

    def _handle_scroll(self, action: MenuNavAction, now_ms: int, sid: int) -> MenuNavStepResult:
        assert self.geometry is not None
        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        if now_ms - self._last_wheel_ms < int(self.cfg.wheel_min_interval_ms):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "wheel_throttled")

        ax, ay = self._get_snapped_anchor(self.depth, now_ms)
        if not self._is_point_safe_in_menu(ax, ay, self.sao_hwnd):
            return MenuNavStepResult(False, action, self.mode, self.depth, (ax, ay), "blocked_outside_sao_hwnd")

        if self._current_anchor_px != (ax, ay) or self._needs_hover_wake:
            if not self._is_session_valid(sid):
                return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
            if self._needs_hover_wake:
                nudge_x = ax + 1 if ax + 1 < self.geometry.monitor.right else ax - 1
                self._dispatch(sid, self.backend.move_to, nudge_x, ay)
            if not self._dispatch(sid, self.backend.move_to, ax, ay):
                return MenuNavStepResult(False, action, self.mode, self.depth, (ax, ay), "move_failed")
            self._current_anchor_px = (ax, ay)
            self._needs_hover_wake = False

        # Re-check session + visibility immediately before injecting wheel
        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        if not self._is_point_safe_in_menu(ax, ay, self.sao_hwnd):
            return MenuNavStepResult(False, action, self.mode, self.depth, (ax, ay), "blocked_pre_wheel")

        base_sign = 1 if action == MenuNavAction.UP else -1
        if self.cfg.invert_scroll:
            base_sign = -base_sign
        ticks = base_sign * max(1, int(self.cfg.wheel_ticks_per_step))

        ok = self._dispatch(sid, self.backend.wheel, ticks)
        if ok:
            self._last_wheel_ms = int(now_ms)
            self.confirmed_open_depth = min(self.confirmed_open_depth, self.depth)
            if self.depth == 0:
                self.l0_auto_expanded = False
        return MenuNavStepResult(
            ok,
            action,
            self.mode,
            self.depth,
            self._current_anchor_px,
            "scrolled" if ok else "wheel_failed",
            dispatched=f"wheel({ticks:+d})@L{self.depth}({ax},{ay})" if ok else "",
        )

    def _handle_enter_existing(
        self,
        action: MenuNavAction,
        now_ms: int,
        sid: int,
    ) -> MenuNavStepResult:
        """Move internal cursor into an ALREADY-CONFIRMED open submenu. NEVER dispatches left_click!"""
        assert self.geometry is not None
        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        if self.depth >= int(self.cfg.max_depth):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "max_depth_reached")

        next_depth = self.depth + 1
        if self.confirmed_open_depth < next_depth:
            return MenuNavStepResult(
                False,
                action,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "no_confirmed_submenu",
            )

        nx, ny = self._depth_anchors.get(next_depth, self.geometry.column_anchor_px(next_depth))
        if not self._is_point_safe_in_menu(nx, ny, self.sao_hwnd):
            return MenuNavStepResult(
                False,
                action,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "submenu_target_unsafe",
            )

        luma = 0.0
        if self.cfg.use_local_patch_probe:
            half = 42 if next_depth == 0 else 56
            patch = self.backend.capture_patch_rgb(nx, ny, half_size=half)
            present, luma = evaluate_patch_menu_presence(
                patch,
                min_bright_luma=self.cfg.patch_bright_min_luma,
            )
            if (
                present is False
                and self.depth == 0
                and self.l0_auto_expanded
                and (int(now_ms) - self._opened_ms) < 1050
                and self.cfg.level_transition_max_wait_ms > 0
            ):
                waited = 0
                poll_step = max(10, int(self.cfg.level_transition_poll_ms))
                max_auto_wait = min(450, int(self.cfg.level_transition_max_wait_ms))
                while waited < max_auto_wait and present is False:
                    if not self._is_session_valid(sid):
                        return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
                    if not self.backend.get_menu_hwnd(force_refresh=True):
                        return MenuNavStepResult(
                            False,
                            action,
                            self.mode,
                            self.depth,
                            self._current_anchor_px,
                            "menu_closed_during_wait",
                        )
                    step = min(poll_step, max_auto_wait - waited)
                    if not self._sleep_abortable(step, sid):
                        return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
                    waited += step
                    patch = self.backend.capture_patch_rgb(nx, ny, half_size=half)
                    present, luma = evaluate_patch_menu_presence(
                        patch,
                        min_bright_luma=self.cfg.patch_bright_min_luma,
                    )
            if present is not True:
                reason = "submenu_probe_uncertain" if present is None else "submenu_not_visible_at_target"
                return MenuNavStepResult(
                    False,
                    action,
                    self.mode,
                    self.depth,
                    self._current_anchor_px,
                    reason,
                    patch_luma=luma,
                )
            # Reuse the ALREADY-captured patch to snap (nx, ny) to the exact 3D-projected bar center!
            if next_depth not in self._depth_anchors:
                delta = compute_3d_column_snap_offset(
                    patch,
                    min_bright_luma=self.cfg.patch_bright_min_luma,
                    max_shift_x=48,
                    max_shift_y=24,
                )
                if delta is not None:
                    nx = min(max(nx + delta[0], self.geometry.monitor.left + 4), self.geometry.monitor.right - 5)
                    ny = min(max(ny + delta[1], self.geometry.monitor.top + 4), self.geometry.monitor.bottom - 5)
                    self._depth_anchors[next_depth] = (nx, ny)

        if not self._is_session_valid(sid) or not self._is_point_safe_in_menu(nx, ny, self.sao_hwnd):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")

        ok = self._dispatch(sid, self.backend.move_to, nx, ny)
        if not ok:
            return MenuNavStepResult(
                False,
                action,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "move_submenu_failed",
                patch_luma=luma,
            )

        was_auto_l1 = self.depth == 0 and self.l0_auto_expanded
        self.depth = next_depth
        if self.depth >= 1:
            self.l0_auto_expanded = False
        self._current_anchor_px = (nx, ny)
        self._needs_hover_wake = True
        return MenuNavStepResult(
            True,
            action,
            self.mode,
            self.depth,
            self._current_anchor_px,
            "entered_auto_expanded_l1" if was_auto_l1 else f"entered_existing_L{self.depth}",
            dispatched=f"move->L{self.depth}({nx},{ny})",
            patch_luma=luma,
        )

    def _handle_confirm(self, now_ms: int, sid: int) -> MenuNavStepResult:
        assert self.geometry is not None
        if self.confirmed_open_depth >= self.depth + 1:
            return self._handle_enter_existing(MenuNavAction.CONFIRM, now_ms, sid)
        return self._click_and_verify_submenu(MenuNavAction.CONFIRM, now_ms, sid)

    def _click_and_verify_submenu(
        self,
        action: MenuNavAction,
        now_ms: int,
        sid: int,
    ) -> MenuNavStepResult:
        assert self.geometry is not None
        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        ax, ay = self._get_snapped_anchor(self.depth, now_ms)
        if not self._is_point_safe_in_menu(ax, ay, self.sao_hwnd):
            return MenuNavStepResult(False, action, self.mode, self.depth, (ax, ay), "blocked_outside_sao_hwnd")

        next_depth = self.depth + 1
        can_probe_next = (
            self.cfg.use_local_patch_probe
            and next_depth <= int(self.cfg.max_depth)
        )

        pred_nx, pred_ny = self.geometry.column_anchor_px(next_depth)
        before_patch = (
            self.backend.capture_patch_rgb(pred_nx, pred_ny) if can_probe_next else None
        )

        if not self._is_session_valid(sid) or not self._is_point_safe_in_menu(ax, ay, self.sao_hwnd):
            return MenuNavStepResult(False, action, self.mode, self.depth, (ax, ay), "session_invalidated")

        ok = self._dispatch(sid, self.backend.left_click, ax, ay)
        self._current_anchor_px = (ax, ay)
        self._cooldown_until_ms = int(now_ms) + int(self.cfg.confirm_cooldown_ms)
        if not ok:
            return MenuNavStepResult(False, action, self.mode, self.depth, (ax, ay), "click_failed")

        max_wait = max(0, int(self.cfg.level_transition_max_wait_ms))
        init_wait = min(max_wait, max(0, int(self.cfg.level_transition_initial_wait_ms)))
        poll_step = max(10, int(self.cfg.level_transition_poll_ms))

        elapsed = 0
        if init_wait > 0:
            if not self._sleep_abortable(init_wait, sid):
                return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
            elapsed += init_wait

        mad = 0.0
        luma = 0.0
        opened_sub: bool | None = None
        last_after_patch: np.ndarray | None = None
        test_offset = self._peek_right_edge_shift_px(next_depth)
        probe_x = pred_nx + test_offset

        while True:
            if not self._is_session_valid(sid):
                return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")

            if not self.backend.get_menu_hwnd(force_refresh=True):
                clicked_depth = self.depth
                exit_res = self._exit_session("menu_closed_after_confirm")
                return MenuNavStepResult(
                    True,
                    action,
                    self.mode,
                    0,
                    None,
                    "confirmed_and_menu_closed",
                    dispatched=f"click@L{clicked_depth}({ax},{ay}); {exit_res.dispatched}".strip("; "),
                )

            if can_probe_next and before_patch is not None:
                after_patch = self.backend.capture_patch_rgb(probe_x, pred_ny)
                last_after_patch = after_patch
                appeared, mad, luma = evaluate_submenu_appearance(
                    before_patch,
                    after_patch,
                    min_mad=self.cfg.patch_diff_min_mad,
                    min_bright_luma=self.cfg.patch_bright_min_luma,
                )
                opened_sub = appeared
                if appeared is True:
                    if self.cfg.level_transition_max_wait_ms > 0:
                        if not self._sleep_abortable(min(120, poll_step * 2), sid):
                            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
                        if not self.backend.get_menu_hwnd(force_refresh=True):
                            clicked_depth = self.depth
                            exit_res = self._exit_session("menu_closed_after_confirm")
                            return MenuNavStepResult(
                                True,
                                action,
                                self.mode,
                                0,
                                None,
                                "confirmed_and_menu_closed",
                                dispatched=f"click@L{clicked_depth}({ax},{ay}); {exit_res.dispatched}".strip("; "),
                            )
                    break

            if elapsed >= max_wait:
                break
            step = min(poll_step, max_wait - elapsed)
            if not self._sleep_abortable(step, sid):
                return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
            elapsed += step

        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, action, self.mode, self.depth, self._current_anchor_px, "session_invalidated")

        if opened_sub is True and next_depth <= int(self.cfg.max_depth):
            saved_offset = self.geometry.launcher_offset_x_lpx
            saved_left = self.geometry.left_edge_lpx
            saved_right = self.geometry.right_edge_lpx
            self.geometry.update_right_edge_for_depth(next_depth)
            if self.geometry.launcher_offset_x_lpx != saved_offset:
                self._depth_anchors.clear()
            nx, ny = self.geometry.column_anchor_px(next_depth)
            # Reuse the verified `last_after_patch` (zero extra BitBlt!) to snap to 3D bar center
            if last_after_patch is not None:
                delta = compute_3d_column_snap_offset(
                    last_after_patch,
                    min_bright_luma=self.cfg.patch_bright_min_luma,
                    max_shift_x=48,
                    max_shift_y=24,
                )
                if delta is not None:
                    nx = min(max(nx + delta[0], self.geometry.monitor.left + 4), self.geometry.monitor.right - 5)
                    ny = min(max(ny + delta[1], self.geometry.monitor.top + 4), self.geometry.monitor.bottom - 5)
                    self._depth_anchors[next_depth] = (nx, ny)
            if self._is_session_valid(sid) and self._is_point_safe_in_menu(nx, ny, self.sao_hwnd) and self._dispatch(sid, self.backend.move_to, nx, ny):
                self.depth = next_depth
                self.confirmed_open_depth = max(self.confirmed_open_depth, next_depth)
                self._current_anchor_px = (nx, ny)
                self._needs_hover_wake = True
                return MenuNavStepResult(
                    True,
                    action,
                    self.mode,
                    self.depth,
                    self._current_anchor_px,
                    "confirmed_and_entered_submenu",
                    dispatched=f"click@L{next_depth - 1}({ax},{ay})->move@L{self.depth}({nx},{ny})",
                    patch_mad=mad,
                    patch_luma=luma,
                )
            self.geometry.launcher_offset_x_lpx = saved_offset
            self.geometry.left_edge_lpx = saved_left
            self.geometry.right_edge_lpx = saved_right
            return MenuNavStepResult(
                True,
                action,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "confirmed_submenu_move_blocked",
                dispatched=f"click@L{self.depth}({ax},{ay})",
                patch_mad=mad,
                patch_luma=luma,
            )

        if opened_sub is None:
            self.confirmed_open_depth = min(self.confirmed_open_depth, self.depth)
            return MenuNavStepResult(
                True,
                action,
                self.mode,
                self.depth,
                self._current_anchor_px,
                "confirmed_probe_uncertain",
                dispatched=f"click@L{self.depth}({ax},{ay})",
                patch_mad=mad,
                patch_luma=luma,
            )

        self.confirmed_open_depth = min(self.confirmed_open_depth, self.depth)
        return MenuNavStepResult(
            True,
            action,
            self.mode,
            self.depth,
            self._current_anchor_px,
            "confirmed_leaf_or_no_submenu",
            dispatched=f"click@L{self.depth}({ax},{ay})",
            patch_mad=mad,
            patch_luma=luma,
        )

    def _peek_right_edge_shift_px(self, opened_depth: int) -> int:
        assert self.geometry is not None
        if opened_depth <= 1:
            return 0
        parent_left = self.geometry.column_left_lpx(opened_depth - 1)
        right = parent_left + self.cfg.sub_width_lpx * 2.0
        if right > self.geometry.geom_right_lpx:
            return int(round((self.geometry.geom_right_lpx - right) * self.geometry.dpi_scale))
        return 0

    def _handle_back(self, now_ms: int, sid: int) -> MenuNavStepResult:
        """LEFT: step back to parent column `depth - 1`."""
        assert self.geometry is not None
        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, MenuNavAction.LEFT, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        if self.depth <= 0:
            return MenuNavStepResult(
                True,
                MenuNavAction.LEFT,
                self.mode,
                0,
                self._current_anchor_px,
                "already_at_root",
            )

        parent_depth = self.depth - 1
        px, py = self._get_snapped_anchor(parent_depth, now_ms)
        if not self._is_point_safe_in_menu(px, py, self.sao_hwnd):
            return MenuNavStepResult(
                False,
                MenuNavAction.LEFT,
                self.mode,
                self.depth,
                (px, py),
                "blocked_outside_sao_hwnd",
            )

        if self.cfg.left_back_mode == "move_only":
            if not self._is_session_valid(sid):
                return MenuNavStepResult(False, MenuNavAction.LEFT, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
            ok = self._dispatch(sid, self.backend.move_to, px, py)
            if not ok:
                return MenuNavStepResult(
                    False,
                    MenuNavAction.LEFT,
                    self.mode,
                    self.depth,
                    self._current_anchor_px,
                    "back_move_failed",
                )
            self.depth = parent_depth
            self._current_anchor_px = (px, py)
            self._needs_hover_wake = True
            return MenuNavStepResult(
                True,
                MenuNavAction.LEFT,
                self.mode,
                self.depth,
                self._current_anchor_px,
                f"backed_move_to_L{self.depth}",
                dispatched=f"move_parent@L{parent_depth}({px},{py})",
            )

        if not self._is_session_valid(sid):
            return MenuNavStepResult(False, MenuNavAction.LEFT, self.mode, self.depth, self._current_anchor_px, "session_invalidated")
        ok = self._dispatch(sid, self.backend.left_click, px, py)
        self._cooldown_until_ms = int(now_ms) + int(self.cfg.confirm_cooldown_ms)
        if not ok:
            return MenuNavStepResult(False, MenuNavAction.LEFT, self.mode, self.depth, (px, py), "back_click_failed")

        self.depth = parent_depth
        self.confirmed_open_depth = min(self.confirmed_open_depth, parent_depth)
        self.l0_auto_expanded = False
        self.geometry.update_right_edge_for_depth(self.depth)
        nx, ny = self.geometry.column_anchor_px(self.depth)
        if (nx, ny) != (px, py) and self._is_point_safe_in_menu(nx, ny, self.sao_hwnd):
            self._dispatch(sid, self.backend.move_to, nx, ny)
        self._current_anchor_px = (nx, ny)
        self._needs_hover_wake = True
        return MenuNavStepResult(
            True,
            MenuNavAction.LEFT,
            self.mode,
            self.depth,
            self._current_anchor_px,
            f"backed_click_to_L{self.depth}",
            dispatched=f"click_parent@L{parent_depth}({px},{py})",
        )
