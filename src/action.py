"""Phase 0 & Phase 2 action output module: Windows SendInput Alt+S dispatcher.

Design goals from MenuCall v1.1:
- Pluggable ActionDispatcher interface (no unverified IPC dependency).
- Before sending:
  1. Confirm SAO Utils 2 is running (unless disabled in config for synthetic test).
  2. Confirm current desktop is the normal interactive desktop (not locked / UAC / screensaver).
  3. Confirm no modifier keys (Alt, Ctrl, Shift, Win) are currently held down.
- Send explicit sequence: Alt down -> S down -> S up -> Alt up via Win32 SendInput.
- Verify SendInput return count and verify no residual stuck keys afterward.
- On failure: stop immediately, report detailed reason (including privilege/UIPI hints),
  NEVER auto-elevate and NEVER continuously retry.
- Support DryRun mode and foreground window / desktop change monitoring for Phase 2 safety.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import time
from typing import Protocol
import psutil

from .config import ActionConfig, HotkeyConfig


# Win32 constants
INPUT_KEYBOARD = 1
KEYEVENTF_EXTENDEDKEY = 0x0001
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

MAPVK_VK_TO_VSC = 0
DESKTOP_SWITCHDESKTOP = 0x0100
UOI_NAME = 2

VK_MAP: dict[str, int] = {
    "alt": 0xA4,     # VK_LMENU (matches physical Left Alt; updates both VK_LMENU & VK_MENU)
    "lalt": 0xA4,    # VK_LMENU
    "ralt": 0xA5,    # VK_RMENU
    "ctrl": 0xA2,    # VK_LCONTROL
    "shift": 0xA0,   # VK_LSHIFT
    "win": 0x5B,     # VK_LWIN
}

MODIFIER_VKS: dict[str, tuple[int, ...]] = {
    "Alt": (0x12, 0xA4, 0xA5),
    "Ctrl": (0x11, 0xA2, 0xA3),
    "Shift": (0x10, 0xA0, 0xA1),
    "Win": (0x5B, 0x5C),
}


# Correct 64-bit Win32 INPUT union layout (ULONG_PTR size matters!)
ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


@dataclass
class PreflightStatus:
    ok: bool
    sao_running: bool
    sao_matches: list[str] = field(default_factory=list)
    normal_desktop: bool = True
    desktop_name: str = ""
    pressed_modifiers: list[str] = field(default_factory=list)
    foreground_title: str = ""
    foreground_hwnd: int = 0
    is_elevated: bool = False
    reason: str = ""


@dataclass
class DispatchResult:
    action_id: str
    sent: bool
    dry_run: bool
    ok: bool
    reason: str
    events_expected: int = 0
    events_inserted: int = 0
    residual_keys: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    preflight: PreflightStatus | None = None


class ActionDispatcher(Protocol):
    """Swappable output interface for MenuCall actions."""

    def dispatch(self, action_id: str, *, dry_run: bool) -> DispatchResult: ...

    def check_preflight(self) -> PreflightStatus: ...


def _resolve_vk(key_name: str) -> int:
    k = key_name.strip().lower()
    if k in VK_MAP:
        return VK_MAP[k]
    if len(k) == 1 and ("a" <= k <= "z" or "0" <= k <= "9"):
        return ord(k.upper())
    raise ValueError(f"Unsupported key name: {key_name!r}")


def is_process_elevated() -> bool:
    """Return True if current Python process has administrator privileges."""
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def get_foreground_window_info() -> tuple[int, str]:
    """Return (hwnd, title) of the current foreground window."""
    try:
        user32 = ctypes.windll.user32
        hwnd = int(user32.GetForegroundWindow())
        if not hwnd:
            return 0, ""
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return hwnd, ""
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        return hwnd, buf.value
    except Exception:
        return 0, ""


def is_normal_desktop() -> tuple[bool, str]:
    """Check whether the active input desktop is the standard 'Default' user desktop.

    Returns (False, name_or_error) when locked, on UAC secure desktop, or screensaver.
    """
    try:
        user32 = ctypes.windll.user32
        hdesk = user32.OpenInputDesktop(0, False, DESKTOP_SWITCHDESKTOP)
        if not hdesk:
            err = ctypes.get_last_error()
            return False, f"OpenInputDesktop 失败 (可能是锁屏或安全桌面, err={err})"
        try:
            needed = wintypes.DWORD(0)
            buf = ctypes.create_unicode_buffer(128)
            ok = user32.GetUserObjectInformationW(
                hdesk, UOI_NAME, buf, ctypes.sizeof(buf), ctypes.byref(needed)
            )
            name = buf.value if ok else ""
            if name and name.lower() != "default":
                return False, f"非普通桌面 ({name})"
            return True, name or "Default"
        finally:
            user32.CloseDesktop(hdesk)
    except Exception as exc:
        return False, f"桌面状态检测异常: {exc}"


def get_pressed_modifiers() -> list[str]:
    """Return names of modifier keys currently pressed (high bit of GetAsyncKeyState)."""
    user32 = ctypes.windll.user32
    pressed: list[str] = []
    for label, vks in MODIFIER_VKS.items():
        if any(bool(user32.GetAsyncKeyState(vk) & 0x8000) for vk in vks):
            pressed.append(label)
    return pressed


def is_vk_pressed(vk: int) -> bool:
    user32 = ctypes.windll.user32
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def find_sao_utils_processes(
    process_names: list[str],
    path_keywords: list[str],
) -> list[str]:
    """Find running SAO Utils 2 processes by exact exe name or path keyword."""
    target_names = {n.strip().lower() for n in process_names if n.strip()}
    keywords = [k.strip().lower() for k in path_keywords if k.strip()]
    matches: list[str] = []

    for proc in psutil.process_iter(["pid", "name", "exe"]):
        try:
            name = (proc.info.get("name") or "").strip()
            exe = (proc.info.get("exe") or "").strip()
            name_low = name.lower()
            exe_low = exe.lower()

            matched = False
            if name_low in target_names:
                matched = True
            elif keywords and exe_low and any(kw in exe_low for kw in keywords):
                matched = True

            if matched:
                matches.append(f"{name} (PID {proc.info['pid']})")
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return matches


class WinSendInputHotkeyAction:
    """Sends configured hotkey (default Alt+S) using Win32 SendInput."""

    def __init__(self, config: ActionConfig) -> None:
        self.config = config
        self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._user32.SendInput.argtypes = (
            wintypes.UINT,
            ctypes.POINTER(INPUT),
            ctypes.c_int,
        )
        self._user32.SendInput.restype = wintypes.UINT

    def _build_key_input(self, vk: int, *, key_up: bool) -> INPUT:
        scan = self._user32.MapVirtualKeyW(vk, MAPVK_VK_TO_VSC)
        flags = KEYEVENTF_KEYUP if key_up else 0
        ki = KEYBDINPUT(
            wVk=vk,
            wScan=scan,
            dwFlags=flags,
            time=0,
            dwExtraInfo=0,
        )
        return INPUT(type=INPUT_KEYBOARD, ki=ki)

    def _send_single(self, vk: int, *, key_up: bool) -> tuple[int, int]:
        inp = self._build_key_input(vk, key_up=key_up)
        ctypes.set_last_error(0)
        inserted = int(self._user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)))
        err = ctypes.get_last_error()
        return inserted, err

    def check_preflight(self) -> PreflightStatus:
        sao_matches = find_sao_utils_processes(
            self.config.sao_process_names,
            self.config.sao_path_keywords,
        )
        sao_running = len(sao_matches) > 0
        normal_desk, desk_name = is_normal_desktop()
        pressed_mods = get_pressed_modifiers()
        fg_hwnd, fg_title = get_foreground_window_info()
        elevated = is_process_elevated()

        reasons: list[str] = []
        if self.config.require_sao_running and not sao_running:
            reasons.append("未检测到 SAO Utils 2 运行中")
        if self.config.require_normal_desktop and not normal_desk:
            reasons.append(f"当前非普通桌面 ({desk_name})")
        if self.config.require_no_modifiers_pressed and pressed_mods:
            reasons.append(f"检测到修饰键被按下: {', '.join(pressed_mods)}")

        return PreflightStatus(
            ok=len(reasons) == 0,
            sao_running=sao_running,
            sao_matches=sao_matches,
            normal_desktop=normal_desk,
            desktop_name=desk_name,
            pressed_modifiers=pressed_mods,
            foreground_title=fg_title,
            foreground_hwnd=fg_hwnd,
            is_elevated=elevated,
            reason="; ".join(reasons) if reasons else "就绪",
        )

    def _hotkey_sequence(self, hk: HotkeyConfig) -> list[tuple[int, bool, str]]:
        mod_vks = [(_resolve_vk(m), m.upper()) for m in hk.modifiers]
        main_vk = _resolve_vk(hk.key)
        main_label = hk.key.upper()

        seq: list[tuple[int, bool, str]] = []
        for vk, lbl in mod_vks:
            seq.append((vk, False, f"{lbl} Down"))
        seq.append((main_vk, False, f"{main_label} Down"))
        seq.append((main_vk, True, f"{main_label} Up"))
        for vk, lbl in reversed(mod_vks):
            seq.append((vk, True, f"{lbl} Up"))
        return seq

    def dispatch(self, action_id: str, *, dry_run: bool) -> DispatchResult:
        t0 = time.perf_counter()
        if dry_run:
            return DispatchResult(
                action_id=action_id,
                sent=False,
                dry_run=True,
                ok=True,
                reason="DRY RUN: 已识别手势，未发送按键",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        preflight = self.check_preflight()
        if not preflight.ok:
            return DispatchResult(
                action_id=action_id,
                sent=False,
                dry_run=False,
                ok=False,
                reason=f"发送前检查未通过: {preflight.reason}",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                preflight=preflight,
            )

        seq = self._hotkey_sequence(self.config.hotkey)
        mod_delay_sec = max(0.0, self.config.key_press_delay_ms / 1000.0)
        hold_delay_sec = max(mod_delay_sec, self.config.key_hold_ms / 1000.0)
        inserted_total = 0
        failed_step: str | None = None
        last_err = 0

        # Track pressed VKs so if a middle step fails we always release already-pressed keys
        pressed_so_far: list[int] = []
        main_down_idx = len(self.config.hotkey.modifiers)

        for idx, (vk, is_up, label) in enumerate(seq):
            inserted, err = self._send_single(vk, key_up=is_up)
            inserted_total += inserted
            if inserted != 1:
                failed_step = label
                last_err = err
                break
            if not is_up:
                pressed_so_far.append(vk)
            elif vk in pressed_so_far:
                pressed_so_far.remove(vk)
            if idx < len(seq) - 1:
                sleep_sec = hold_delay_sec if idx == main_down_idx else mod_delay_sec
                if sleep_sec > 0:
                    time.sleep(sleep_sec)

        # Emergency release if aborted mid-sequence
        if failed_step and pressed_so_far:
            for vk in reversed(pressed_so_far):
                self._send_single(vk, key_up=True)

        # Brief settle before checking residual key states
        time.sleep(0.01)
        unique_vks = list(dict.fromkeys(vk for vk, _, _ in seq))
        residual: list[str] = []
        for vk in unique_vks:
            if is_vk_pressed(vk):
                residual.append(f"VK(0x{vk:02X})")

        latency_ms = (time.perf_counter() - t0) * 1000.0

        if failed_step is not None:
            hint = (
                "可能被 UIPI 权限隔离拦截（例如目标进程以管理员权限运行而本程序为普通权限）"
                if last_err == 5
                else f"Win32 GetLastError={last_err}"
            )
            return DispatchResult(
                action_id=action_id,
                sent=False,
                dry_run=False,
                ok=False,
                reason=f"SendInput 在 {failed_step} 失败 ({hint})；已停止发送，不自动提权",
                events_expected=len(seq),
                events_inserted=inserted_total,
                residual_keys=residual,
                latency_ms=latency_ms,
                preflight=preflight,
            )

        if residual:
            return DispatchResult(
                action_id=action_id,
                sent=True,
                dry_run=False,
                ok=False,
                reason=f"按键发送完成但检测到残留按下状态: {', '.join(residual)}",
                events_expected=len(seq),
                events_inserted=inserted_total,
                residual_keys=residual,
                latency_ms=latency_ms,
                preflight=preflight,
            )

        hk_str = "+".join([m.capitalize() for m in self.config.hotkey.modifiers] + [self.config.hotkey.key.upper()])
        return DispatchResult(
            action_id=action_id,
            sent=True,
            dry_run=False,
            ok=True,
            reason=f"已发送 {hk_str} ({inserted_total}/{len(seq)} 事件, 无残留按键)",
            events_expected=len(seq),
            events_inserted=inserted_total,
            residual_keys=[],
            latency_ms=latency_ms,
            preflight=preflight,
        )
