"""Windows single-instance guard using a named Win32 Mutex.

Prevents launching multiple MenuCall processes that would compete for the webcam
or emit duplicate Alt+S events.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes


ERROR_ALREADY_EXISTS = 183
MB_OK = 0x00000000
MB_ICONINFORMATION = 0x00000040


class SingleInstanceGuard:
    """Acquires a named Win32 Mutex for the lifetime of the MenuCall process."""

    def __init__(self, name: str = r"Local\MenuCall_v1_SingleInstance_Mutex") -> None:
        self.name = name
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateMutexW.argtypes = (
            wintypes.LPVOID,
            wintypes.BOOL,
            wintypes.LPCWSTR,
        )
        self._kernel32.CreateMutexW.restype = wintypes.HANDLE
        self._kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._kernel32.CloseHandle.restype = wintypes.BOOL

        self._handle: int | None = None
        self.already_running: bool = False

    def acquire(self) -> bool:
        """Return True if this process owns the mutex; False if another instance exists."""
        ctypes.set_last_error(0)
        handle = self._kernel32.CreateMutexW(None, False, self.name)
        err = ctypes.get_last_error()
        if not handle:
            raise OSError(f"CreateMutexW failed with Win32 error {err}")
        if err == ERROR_ALREADY_EXISTS:
            self._kernel32.CloseHandle(handle)
            self._handle = None
            self.already_running = True
            return False
        self._handle = int(handle)
        self.already_running = False
        return True

    def release(self) -> None:
        if self._handle:
            self._kernel32.CloseHandle(wintypes.HANDLE(self._handle))
            self._handle = None

    def __enter__(self) -> SingleInstanceGuard:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()


def show_already_running_dialog() -> None:
    """Show a non-blocking informational Win32 dialog when a second instance is started."""
    try:
        ctypes.windll.user32.MessageBoxW(
            None,
            "MenuCall 已在后台运行中，请在右下角系统托盘查看图标。",
            "MenuCall v1.1",
            MB_OK | MB_ICONINFORMATION,
        )
    except Exception:
        pass
