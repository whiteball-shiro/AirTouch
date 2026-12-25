"""Standalone camera-free demo for the Photon circular indicator (◯ / ⊙).

Controls (small Tkinter control window; indicator draws directly on desktop at cursor):
  [Space 按住]  模拟 Preparing(◯ 100ms) -> Armed(⊙)
  [Space 松开]  模拟释放并隐藏
  [1]           固定显示空心圆圈 ◯ (Preparing / AirTouch 悬停)
  [2]           固定显示实心点圆圈 ⊙ (Armed / AirTouch 捏合)
  [F]           开关「跟随鼠标移动」(预览未来 AirTouch 隔空光标效果)
  [C / 0]       隐藏指示器
  [Esc]         退出
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import ttk

from src.config import DEFAULT_CONFIG_PATH, load_config
from src.photon import PhotonIndicator, get_cursor_pos


def main() -> int:
    cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg.photon.enabled = True
    indicator = PhotonIndicator(cfg.photon)

    root = tk.Tk()
    root.title("Photon 视觉指示器独立演示 (◯ / ⊙)")
    root.geometry("460x260")
    root.resizable(False, False)

    state = {
        "space_down": False,
        "follow": False,
        "visible": False,
        "active": False,
        "arm_job": None,
    }

    frame = ttk.Frame(root, padding=14)
    frame.pack(fill="both", expand=True)

    ttk.Label(
        frame,
        text="Photon 统一圆形指示器演示（无摄像头、不发快捷键）",
        font=("Microsoft YaHei UI", 11, "bold"),
    ).pack(anchor="w")

    info = (
        "• 按住 [Space]：在当前鼠标位置先显 ◯ (100ms)，随后中心点亮起 ⊙\n"
        "• 松开 [Space]：模拟释放并立即隐藏\n"
        "• 按 [1] 显示 ◯   |   按 [2] 显示 ⊙   |   按 [C] 隐藏\n"
        "• 按 [F] 开关跟随鼠标（测试明暗背景可见性与 AirTouch 光标手感）\n"
        "• 按 [Esc] 退出"
    )
    ttk.Label(frame, text=info, font=("Microsoft YaHei UI", 9), justify="left").pack(anchor="w", pady=10)

    status_var = tk.StringVar(value="当前状态：隐藏 (IDLE)")
    ttk.Label(frame, textvariable=status_var, font=("Microsoft YaHei UI", 10, "bold"), foreground="#0B5394").pack(anchor="w", pady=6)

    def show_ring(active: bool, label: str) -> None:
        x, y = get_cursor_pos()
        state["visible"] = True
        state["active"] = active
        indicator.set_state(visible=True, active=active, x=x, y=y)
        status_var.set(f"当前状态：{label} @ ({x}, {y})")

    def hide_all(label: str = "隐藏 (IDLE)") -> None:
        if state["arm_job"] is not None:
            root.after_cancel(state["arm_job"])
            state["arm_job"] = None
        state["visible"] = False
        state["active"] = False
        indicator.hide()
        status_var.set(f"当前状态：{label}")

    def on_space_press(_event) -> None:
        if state["space_down"]:
            return
        state["space_down"] = True
        show_ring(False, "◯ PREPARING (100ms)...")
        state["arm_job"] = root.after(100, lambda: show_ring(True, "⊙ ARMED (剑技架势已就绪)"))

    def on_space_release(_event) -> None:
        state["space_down"] = False
        hide_all("已释放 -> 隐藏")

    def on_key(event) -> None:
        k = event.keysym.lower()
        if k == "escape":
            root.destroy()
        elif k == "1":
            show_ring(False, "◯ 空心圆圈")
        elif k == "2":
            show_ring(True, "⊙ 带中心点圆圈")
        elif k in ("c", "0"):
            hide_all("已取消 -> 隐藏")
        elif k == "f":
            state["follow"] = not state["follow"]
            status_var.set(f"跟随鼠标模式：{'开启' if state['follow'] else '关闭'}")

    def poll_follow() -> None:
        if state["follow"] and state["visible"]:
            x, y = get_cursor_pos()
            indicator.set_position(x, y)
        root.after(16, poll_follow)

    root.bind("<KeyPress-space>", on_space_press)
    root.bind("<KeyRelease-space>", on_space_release)
    root.bind("<KeyPress>", on_key)

    btn_row = ttk.Frame(frame)
    btn_row.pack(fill="x", pady=(8, 0))
    ttk.Button(btn_row, text="显 ◯", command=lambda: show_ring(False, "◯ 空心圆圈")).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="显 ⊙", command=lambda: show_ring(True, "⊙ 带中心点圆圈")).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="隐藏", command=lambda: hide_all()).pack(side="left", padx=(0, 6))
    ttk.Button(btn_row, text="退出", command=root.destroy).pack(side="right")

    poll_follow()
    try:
        root.mainloop()
    finally:
        indicator.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
