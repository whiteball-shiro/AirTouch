"""AirTouch Phase 3.2 Independent Native Windows Scroll Test Pad (3-layer verification)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import sys
import tkinter as tk

from src.airtouch.mouse_action import enable_per_monitor_dpi_awareness
from src.airtouch.native_scroll import ScrollPadEventLogger


def get_system_wheel_scroll_lines() -> int:
    if sys.platform != "win32":
        return 3
    u = ctypes.WinDLL("user32", use_last_error=True)
    val = wintypes.UINT(3)
    if u.SystemParametersInfoW(0x0068, 0, ctypes.byref(val), 0):
        return int(val.value)
    return 3


class ScrollTestPadApp:
    """Long ruled scrollable list that records native Windows WM_MOUSEWHEEL messages."""

    TOTAL_LINES = 300

    def __init__(
        self,
        *,
        log_dir: Path | str | None = None,
        trial_tag: str = "phase3_scroll_pad",
    ) -> None:
        enable_per_monitor_dpi_awareness()
        self.root = tk.Tk()
        self.spi_lines = get_system_wheel_scroll_lines()
        self.root.title("AirTouch Phase 3 | 独立滚轮测试台（原生 WM_MOUSEWHEEL 三层对照）")
        self.root.geometry("760x700+80+70")
        self.root.configure(bg="#151922")

        default_dir = Path(__file__).resolve().parent / "reports"
        self.event_logger = ScrollPadEventLogger(
            log_dir if log_dir is not None else default_dir,
            trial_tag=trial_tag,
            wheel_scroll_lines=self.spi_lines,
        )

        header = tk.Label(
            self.root,
            text=f"AirTouch Phase 3 原生滚轮测试台（SPI_GETWHEELSCROLLLINES = {self.spi_lines} · 300 行刻度尺）",
            bg="#151922",
            fg="#e6f2ff",
            font=("Microsoft YaHei UI", 12, "bold"),
            pady=10,
        )
        header.pack(fill="x")

        self.metrics_var = tk.StringVar(
            value="原生滚轮事件: 0 | 向上浏览(+delta): 0 | 向下浏览(-delta): 0 | 当前首行: 135 | 最近 delta: -"
        )
        tk.Label(
            self.root,
            textvariable=self.metrics_var,
            bg="#1e2432",
            fg="#8de5ff",
            font=("Microsoft YaHei UI", 10),
            pady=7,
        ).pack(fill="x", padx=14, pady=(0, 8))

        frame = tk.Frame(self.root, bg="#151922")
        frame.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        self.scrollbar = tk.Scrollbar(frame, orient="vertical")
        self.scrollbar.pack(side="right", fill="y")

        self.listbox = tk.Listbox(
            frame,
            yscrollcommand=self.scrollbar.set,
            bg="#1b202c",
            fg="#dbe7f5",
            selectbackground="#2c5d8f",
            font=("Consolas", 12),
            activestyle="none",
            borderwidth=1,
            highlightthickness=1,
            highlightbackground="#3d4963",
        )
        self.listbox.pack(side="left", fill="both", expand=True)
        self.scrollbar.config(command=self.listbox.yview)

        for i in range(1, self.TOTAL_LINES + 1):
            marker = "========== MAJOR ==========" if i % 10 == 0 else ("---------- 5 ----------" if i % 5 == 0 else "")
            self.listbox.insert("end", f"  LINE {i:03d}  |  {marker}")
        # Start near middle so both up & down scrolling have ample room
        self.listbox.yview(135)

        footer = tk.Frame(self.root, bg="#151922")
        footer.pack(fill="x", padx=14, pady=(0, 12))
        tk.Button(
            footer,
            text="重置到中部 (LINE 135) & 清零计数",
            command=self._reset,
            bg="#2d384c",
            fg="#ffffff",
            relief="flat",
            padx=12,
            pady=5,
            font=("Microsoft YaHei UI", 10),
        ).pack(side="left")
        tk.Label(
            footer,
            text="将光标悬停在列表区即可接收原生 WM_MOUSEWHEEL",
            bg="#151922",
            fg="#9aa8bf",
            font=("Microsoft YaHei UI", 9),
        ).pack(side="right")

        self.listbox.bind("<MouseWheel>", self._on_wheel)
        self.root.bind("<MouseWheel>", self._on_wheel)

    @property
    def target_hwnd(self) -> int:
        return int(self.root.winfo_id())

    def _current_top_line(self) -> int:
        first_frac = self.listbox.yview()[0]
        return int(round(first_frac * self.TOTAL_LINES)) + 1

    def _on_wheel(self, event: tk.Event) -> str:
        delta = int(getattr(event, "delta", 0) or 0)
        if delta == 0:
            return "break"
        # Standard Windows behavior: 1 detent (+/-120) scrolls spi_lines lines
        lines = int(round((-delta / 120.0) * max(1, self.spi_lines)))
        if lines == 0:
            lines = -1 if delta > 0 else 1
        self.listbox.yview_scroll(lines, "units")
        top_line = self._current_top_line()
        self.event_logger.record_wheel(
            delta=delta,
            x=int(getattr(event, "x_root", 0)),
            y=int(getattr(event, "y_root", 0)),
            top_line=top_line,
        )
        s = self.event_logger
        self.metrics_var.set(
            f"原生滚轮事件: {s.total_wheel_events} | 向上浏览(+delta): {s.wheel_up_events} ({s.total_ticks_up}t) "
            f"| 向下浏览(-delta): {s.wheel_down_events} ({s.total_ticks_down}t) "
            f"| 当前首行: {top_line:03d} | 最近 delta: {delta:+d}"
        )
        return "break"

    def _reset(self) -> None:
        self.event_logger.record_control("reset", top_line=135)
        self.listbox.yview(135)
        self.metrics_var.set("已重置至 LINE 135（历史事件已保留在日志中）")

    def finalize_logging(self) -> dict:
        summary = self.event_logger.finalize()
        print(
            f"[ScrollPad] 原生滚轮日志: {self.event_logger.events_path} | "
            f"汇总: {self.event_logger.summary_path} | "
            f"总事件={summary['native_wheel_events']} "
            f"上(+delta)={summary['wheel_up_events']}({summary['total_ticks_up']}t) "
            f"下(-delta)={summary['wheel_down_events']}({summary['total_ticks_down']}t)",
            flush=True,
        )
        return summary

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.finalize_logging()


if __name__ == "__main__":
    ScrollTestPadApp().run()
