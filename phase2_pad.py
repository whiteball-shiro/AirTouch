"""Paired native pad and gesture window. Opt-in recording, default sandbox."""
from pathlib import Path
import subprocess
import sys
from airtouch_click_pad import ClickPadApp


def _parse_entry_reopen_3d(argv: list[str]) -> str | None:
    for i, arg in enumerate(argv):
        if arg == "--entry-reopen-3d" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--entry-reopen-3d="):
            return arg.split("=", 1)[1]
    return None


def main():
    entry_r3d = _parse_entry_reopen_3d(sys.argv)
    tags = []
    if "--quick-tap" in sys.argv:
        tags.append("quick_tap")
    if "--rebound" in sys.argv:
        tags.append("c1_rebound")
    if "--dclick-rebound" in sys.argv:
        tags.append("c2_rebound")
    if entry_r3d:
        tags.append(f"entry_r3d_{entry_r3d}")
    trial_tag = "+".join(tags) if tags else "default"

    pad = ClickPadApp(trial_tag=trial_tag)
    pad.root.update()
    pad.root.title("AirTouch | Phase 2 | 仅靶区允许点击")
    if "--quick-tap" in sys.argv:
        pad.root.title("AirTouch | 30 ms + 30 ms | 仅靶区允许点击")
    if "--rebound" in sys.argv:
        pad.root.title("AirTouch | Strong contact + release | 仅靶区允许点击")
    if "--dclick-rebound" in sys.argv:
        pad.root.title("AirTouch | Rebound C1+C2 | 仅靶区允许点击")
    if entry_r3d:
        pad.root.title(f"AirTouch | Group D (entry_3d={entry_r3d}) | 仅靶区允许点击")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "airtouch_sandbox.py",
            "--allow-live-full",
            "--pad-hwnd",
            str(pad.canvas.winfo_id()),
            *(["--quick-tap"] if "--quick-tap" in sys.argv else []),
            *(["--rebound"] if "--rebound" in sys.argv else []),
            *(["--dclick-rebound"] if "--dclick-rebound" in sys.argv else []),
            *(["--entry-reopen-3d", entry_r3d] if entry_r3d else []),
            *(["--record"] if "--record" in sys.argv else []),
        ],
        cwd=Path(__file__).resolve().parent,
    )

    def check():
        if proc.poll() is None:
            pad.root.after(500, check)
        else:
            pad.finalize_logging()
            pad.root.destroy()

    pad.root.protocol("WM_DELETE_WINDOW", lambda: pad.status_var.set("请在手势窗口按 Q 退出，两窗会一起关闭"))
    check()
    pad.run()


if __name__ == "__main__":
    main()
