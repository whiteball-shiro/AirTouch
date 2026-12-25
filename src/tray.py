"""System tray controller for MenuCall v1.1 (Phase 3 daily use).

Features:
- Thread-safe command queue so all camera/OpenCV/FSM actions execute cleanly on the main thread.
- Dynamic anti-aliased status icon (Live / DryRun / Paused-Locked / Camera-Error).
- Menu: Pause/Resume (releases camera), Live/DryRun toggle, Debug Preview toggle,
  Camera selector & retry/rescan, Algorithm switch/rollback, Reload config, Exit.
- Desktop notifications (e.g., when camera is occupied by another app).
"""

from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
from typing import Any
from PIL import Image, ImageDraw
import pystray


@dataclass(frozen=True)
class TrayCommand:
    kind: str
    value: Any = None


@dataclass
class TraySnapshot:
    dry_run: bool = True
    paused: bool = False
    locked: bool = False
    show_preview: bool = False
    photon_enabled: bool = True
    camera_index: int = 0
    available_cameras: tuple[int, ...] = (0,)
    camera_connected: bool = False
    camera_error: str = ""
    primary_algorithm: str = "dynamic"
    trigger_count: int = 0


def build_tray_icon_image(state: str, size: int = 64) -> Image.Image:
    """Draw a crisp 64x64 RGBA tray icon matching the current MenuCall status."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    palettes = {
        "live": ((16, 175, 130, 255), (255, 255, 255, 255)),
        "dry_run": ((45, 118, 210, 255), (255, 255, 255, 255)),
        "paused": ((110, 118, 130, 255), (235, 238, 245, 255)),
        "error": ((225, 125, 30, 255), (255, 255, 255, 255)),
    }
    bg, fg = palettes.get(state, palettes["dry_run"])

    # Outer badge
    draw.ellipse((4, 4, size - 4, size - 4), fill=bg, outline=(255, 255, 255, 210), width=3)

    if state == "paused":
        # Pause bars
        draw.rounded_rectangle((21, 18, 29, 46), radius=2, fill=fg)
        draw.rounded_rectangle((35, 18, 43, 46), radius=2, fill=fg)
    elif state == "error":
        # Warning exclamation mark
        draw.rounded_rectangle((29, 15, 35, 37), radius=2, fill=fg)
        draw.ellipse((28, 42, 36, 50), fill=fg)
    else:
        # Two-finger downward swipe motif (two parallel bars + downward chevron)
        draw.rounded_rectangle((22, 14, 29, 34), radius=3, fill=fg)
        draw.rounded_rectangle((35, 14, 42, 34), radius=3, fill=fg)
        draw.polygon([(19, 36), (45, 36), (32, 50)], fill=fg)

    return img


class TrayController:
    """Runs pystray in a detached thread and forwards user actions via command_queue."""

    def __init__(
        self,
        command_queue: queue.Queue[TrayCommand],
        initial: TraySnapshot,
    ) -> None:
        self._queue = command_queue
        self._lock = threading.Lock()
        self._snap = initial
        self._icons = {
            k: build_tray_icon_image(k) for k in ("live", "dry_run", "paused", "error")
        }
        self._icon: pystray.Icon | None = None
        self._last_icon_state: str = ""

    def _get_snap(self) -> TraySnapshot:
        with self._lock:
            return TraySnapshot(**self._snap.__dict__)

    def _icon_state(self, s: TraySnapshot) -> str:
        if s.paused or s.locked:
            return "paused"
        if not s.camera_connected and s.camera_error:
            return "error"
        return "dry_run" if s.dry_run else "live"

    def _tooltip_text(self, s: TraySnapshot) -> str:
        if s.locked:
            status = "锁屏保护中（已释放摄像头）"
        elif s.paused:
            status = "已暂停（已释放摄像头）"
        elif not s.camera_connected and s.camera_error:
            status = f"摄像头 #{s.camera_index} 异常/占用"
        else:
            mode = "DRY RUN" if s.dry_run else "LIVE"
            status = f"{mode} | 相机 #{s.camera_index} | 触发 {s.trigger_count}"
        return f"MenuCall v1.1 - {status}"

    def _emit(self, kind: str, value: Any = None) -> None:
        self._queue.put(TrayCommand(kind=kind, value=value))

    def _make_select_camera_action(self, cam_idx: int):
        def _action(_icon, _item) -> None:
            self._emit("select_camera", cam_idx)
        return _action

    def _make_camera_checked(self, cam_idx: int):
        def _checked(_item) -> bool:
            return self._get_snap().camera_index == cam_idx
        return _checked

    def _build_camera_menu(self) -> pystray.Menu:
        def items():
            snap = self._get_snap()
            cams = list(snap.available_cameras)
            if snap.camera_index not in cams:
                cams.append(snap.camera_index)
            cams = sorted(set(cams))

            for idx in cams:
                yield pystray.MenuItem(
                    f"摄像头 #{idx}",
                    self._make_select_camera_action(idx),
                    checked=self._make_camera_checked(idx),
                    radio=True,
                )
            yield pystray.Menu.SEPARATOR
            yield pystray.MenuItem(
                "重试连接当前摄像头",
                lambda _icon, _item: self._emit("retry_camera"),
            )
            yield pystray.MenuItem(
                "重新扫描可用摄像头",
                lambda _icon, _item: self._emit("rescan_cameras"),
            )

        return pystray.Menu(items)

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem(
                lambda _item: self._tooltip_text(self._get_snap()),
                None,
                enabled=False,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                lambda _item: "恢复识别" if self._get_snap().paused else "暂停识别（释放摄像头）",
                lambda _icon, _item: self._emit("toggle_pause"),
            ),
            pystray.MenuItem(
                lambda _item: "切换至 LIVE（发送 Alt+S）" if self._get_snap().dry_run else "切换至 DRY RUN（仅识别）",
                lambda _icon, _item: self._emit("toggle_live"),
                checked=lambda _item: not self._get_snap().dry_run,
            ),
            pystray.MenuItem(
                "调试预览窗口",
                lambda _icon, _item: self._emit("toggle_preview"),
                checked=lambda _item: self._get_snap().show_preview,
                default=True,
            ),
            pystray.MenuItem(
                "视觉指示器 Photon (◯/⊙)",
                lambda _icon, _item: self._emit("toggle_photon"),
                checked=lambda _item: self._get_snap().photon_enabled,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("选择摄像头", self._build_camera_menu()),
            pystray.MenuItem(
                lambda _item: (
                    "主算法：动态投影（点此回滚旧2D）"
                    if self._get_snap().primary_algorithm == "dynamic"
                    else "主算法：旧2D（点此切动态投影）"
                ),
                lambda _icon, _item: self._emit("toggle_algorithm"),
            ),
            pystray.MenuItem(
                "重载配置 (config.json)",
                lambda _icon, _item: self._emit("reload_config"),
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "退出 MenuCall",
                lambda _icon, _item: self._emit("quit"),
            ),
        )

    def start(self) -> None:
        if self._icon is not None:
            return
        snap = self._get_snap()
        st = self._icon_state(snap)
        self._last_icon_state = st
        self._icon = pystray.Icon(
            name="MenuCall",
            icon=self._icons[st],
            title=self._tooltip_text(snap),
            menu=self._build_menu(),
        )
        self._icon.run_detached()

    def update(self, snap: TraySnapshot) -> None:
        with self._lock:
            self._snap = snap
        if self._icon is None:
            return
        st = self._icon_state(snap)
        try:
            if st != self._last_icon_state:
                self._icon.icon = self._icons[st]
                self._last_icon_state = st
            self._icon.title = self._tooltip_text(snap)
            self._icon.update_menu()
        except Exception:
            pass

    def notify(self, message: str, title: str = "MenuCall v1.1") -> None:
        if self._icon is None:
            return
        try:
            self._icon.notify(message, title)
        except Exception:
            pass

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
            self._icon = None
