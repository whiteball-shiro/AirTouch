"""Current-user Startup shortcut. Never change an unrelated shortcut."""
import ctypes
import os
from pathlib import Path
import subprocess
import winreg

def shortcut():
    buf = ctypes.create_unicode_buffer(32768)
    if ctypes.windll.shell32.SHGetFolderPathW(None, 7, None, 0, buf):
        raise OSError('Startup folder unavailable')
    return Path(buf.value) / 'AirTouch.lnk'

def disabled_by_windows():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                r'Software\Microsoft\Windows\CurrentVersion\Explorer\StartupApproved\StartupFolder') as key:
            data = winreg.QueryValueEx(key, 'AirTouch.lnk')[0]
            return bool(data and data[0] in (3,7))
    except FileNotFoundError:
        return False

def enabled():
    return shortcut().is_file() and not disabled_by_windows()

def toggle(root):
    if disabled_by_windows():
        raise OSError('请先在 Windows 启动应用中启用 AirTouch')
    exe = (root / 'AirTouch.exe').resolve(strict=True)
    target = shortcut()
    want = not target.exists()
    script = r"""
$ErrorActionPreference='Stop'
$p=$env:AT_LINK
$exe=$env:AT_EXE
$w=New-Object -ComObject WScript.Shell
$l=$w.CreateShortcut($p)
if ($env:AT_ON -eq '1') {
 if (Test-Path -LiteralPath $p) {throw 'Shortcut already exists'}
 $l.TargetPath=$exe
 $l.WorkingDirectory=Split-Path -Parent $exe
 $l.Description='AirTouch 0.8.0-dev'
 $l.Save()
 if ($w.CreateShortcut($p).TargetPath -ne $exe) {throw 'Shortcut verification failed'}
} else {
 if ($l.TargetPath -ne $exe -or $l.Arguments) {throw 'Different startup shortcut'}
 Remove-Item -LiteralPath $p -ErrorAction Stop
}
"""
    ps = Path(os.environ['SystemRoot'])/'System32/WindowsPowerShell/v1.0/powershell.exe'
    subprocess.run([str(ps),'-NoProfile','-NonInteractive','-Command',script],
        env=dict(os.environ,AT_EXE=str(exe),AT_LINK=str(target),AT_ON=str(int(want))),
        capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=8,check=True)
    if enabled()!=want:
        raise OSError('启动项状态校验失败')
    return want
