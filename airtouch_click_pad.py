"""AirTouch native Windows click pad. Triple clicks are inferred from consecutive messages."""
from __future__ import annotations

from pathlib import Path
import time
import tkinter as tk

from src.airtouch.mouse_action import (
    enable_per_monitor_dpi_awareness,
    get_os_double_click_time_ms,
)
from src.airtouch.native_clicks import NativeClicks, PadEventLogger


class ClickPadApp:
    def __init__(
        self,
        *,
        log_dir: Path | str | None = None,
        trial_tag: str = "",
    ) -> None:
        enable_per_monitor_dpi_awareness()
        self.root = tk.Tk()
        self.os_dblclk_ms = get_os_double_click_time_ms()
        self.root.title("AirTouch LIVE FULL 安全单击/双击验证台（原生 WM_LBUTTONDBLCLK · 零副作用）")
        self.root.geometry("940x650+120+100")
        self.root.configure(bg="#181b22")

        self.mode: str = "double"  # "single" (30x 0 false dbl) | "double" (20x >=90% OS dbl)
        self.total_clicks: int = 0
        self.button_hits: int = 0
        self.native_double_clicks: int = 0
        self.native_triple_clicks: int = 0
        self.false_double_in_single_mode: int = 0
        self.dbl_gaps_ms: list[int] = []
        self._last_click_mono: float = 0.0
        self._last_click_xy: tuple[int, int] | None = None
        default_log_dir = Path(__file__).resolve().parent / "reports"
        self.event_logger = PadEventLogger(
            log_dir if log_dir is not None else default_log_dir,
            os_dblclk_ms=self.os_dblclk_ms,
            trial_tag=trial_tag,
            initial_mode=self.mode,
        )

        header = tk.Label(
            self.root,
            text=(
                f"AirTouch Phase 2 原生 Windows 单击 / 双击验证台"
                f"（OS GetDoubleClickTime = {self.os_dblclk_ms} ms · 无任何外部副作用）"
            ),
            bg="#181b22",
            fg="#e6f2ff",
            font=("Microsoft YaHei UI", 13, "bold"),
            pady=12,
        )
        header.pack(fill="x")

        self.status_var = tk.StringVar(
            value="就绪 [双击模式]：先切沙盒到 LIVE FULL (按 3 -> Space)，在下方按钮上短程连续捏合两下检验原生双击"
        )
        self.status_lbl = tk.Label(
            self.root,
            textvariable=self.status_var,
            bg="#222733",
            fg="#9ee6c0",
            font=("Microsoft YaHei UI", 11),
            pady=10,
        )
        self.status_lbl.pack(fill="x", padx=18, pady=(0, 8))

        self.metrics_var = tk.StringVar(
            value="单击事件: 0 | 原生双击(WM_LBUTTONDBLCLK): 0 | 误三击: 0 | 单击模式误双击: 0 | 双击间隔: -"
        )
        self.metrics_lbl = tk.Label(
            self.root,
            textvariable=self.metrics_var,
            bg="#1e2330",
            fg="#9ad8ff",
            font=("Microsoft YaHei UI", 10),
            pady=6,
        )
        self.metrics_lbl.pack(fill="x", padx=18, pady=(0, 10))

        self.canvas = tk.Canvas(
            self.root,
            bg="#202530",
            highlightthickness=1,
            highlightbackground="#455066",
        )
        self.canvas.pack(fill="both", expand=True, padx=18, pady=(0, 14))
        # Harmless test buttons across large -> tiny sizes, including right & top-right edge targets
        self.buttons: list[dict] = [
            {"label": "大按钮\n120px", "x": 160, "y": 140, "w": 120, "h": 72, "hits": 0, "dbl": 0, "color": "#2f6fb0"},
            {"label": "中按钮\n64px", "x": 460, "y": 130, "w": 84, "h": 64, "hits": 0, "dbl": 0, "color": "#2f8c7a"},
            {"label": "右上边\n48px", "x": 770, "y": 95, "w": 64, "h": 48, "hits": 0, "dbl": 0, "color": "#94632f"},
            {"label": "小按钮\n36px", "x": 240, "y": 330, "w": 48, "h": 36, "hits": 0, "dbl": 0, "color": "#6f4ea8"},
            {"label": "右侧小\n32px", "x": 750, "y": 310, "w": 42, "h": 32, "hits": 0, "dbl": 0, "color": "#a84e6f"},
            {"label": "极小\n24px", "x": 490, "y": 360, "w": 32, "h": 24, "hits": 0, "dbl": 0, "color": "#b05535"},
        ]
        self._redraw_buttons()

        footer = tk.Frame(self.root, bg="#181b22")
        footer.pack(fill="x", padx=18, pady=(0, 12))
        self.mode_btn = tk.Button(
            footer,
            text="当前：短程双击验收（点此切普通单击验收）",
            command=self._toggle_mode,
            bg="#2b6cb0",
            fg="#ffffff",
            activebackground="#3b82f6",
            relief="flat",
            padx=14,
            pady=5,
            font=("Microsoft YaHei UI", 10),
        )
        self.mode_btn.pack(side="left", padx=(0, 10))
        tk.Button(
            footer,
            text="重置计数",
            command=self._reset,
            bg="#31394a",
            fg="#e6f2ff",
            activebackground="#46526b",
            relief="flat",
            padx=14,
            pady=5,
            font=("Microsoft YaHei UI", 10),
        ).pack(side="left")
        tk.Label(
            footer,
            text="提示：晃动实体鼠标立即接管 | Esc 全局急停",
            bg="#181b22",
            fg="#9aa8bf",
            font=("Microsoft YaHei UI", 10),
        ).pack(side="right")

        self.native = NativeClicks(self.canvas, self._on_canvas_single,
                                   self._on_canvas_double, self._on_canvas_triple)

    def _find_button(self, x: int, y: int) -> dict | None:
        for b in self.buttons:
            if abs(x - b["x"]) <= b["w"] / 2 and abs(y - b["y"]) <= b["h"] / 2:
                return b
        return None

    def _redraw_buttons(self) -> None:
        self.canvas.delete("all")
        for b in self.buttons:
            x0 = b["x"] - b["w"] // 2
            y0 = b["y"] - b["h"] // 2
            x1 = b["x"] + b["w"] // 2
            y1 = b["y"] + b["h"] // 2
            self.canvas.create_rectangle(
                x0, y0, x1, y1,
                fill=b["color"],
                outline="#d9ecff",
                width=2,
            )
            txt = f"{b['label']}\n单:{b['hits']} 双:{b['dbl']}" if b["h"] >= 48 else f"{b['hits']}/{b['dbl']}"
            self.canvas.create_text(
                b["x"], b["y"],
                text=txt,
                fill="#ffffff",
                font=("Microsoft YaHei UI", 9 if b["h"] >= 48 else 8, "bold"),
            )
            if b["h"] < 48:
                self.canvas.create_text(
                    b["x"], y0 - 14,
                    text=b["label"].replace("\n", " "),
                    fill="#c8d6eb",
                    font=("Microsoft YaHei UI", 9),
                )

    def _refresh_metrics(self) -> None:
        if self.dbl_gaps_ms:
            s = sorted(self.dbl_gaps_ms)
            med = s[len(s) // 2]
            gap_str = f"n={len(s)} min={s[0]} med={med} P95={s[(95*len(s)-1)//100]}ms"
        else:
            gap_str = "-"
        self.metrics_var.set(
            f"单击事件: {self.total_clicks} | 原生双击(WM_LBUTTONDBLCLK): {self.native_double_clicks} "
            f"| 误三击: {self.native_triple_clicks} | 单击模式误双击: {self.false_double_in_single_mode} "
            f"| 双击间隔: {gap_str}"
        )

    def _on_canvas_single(self, event: tk.Event) -> None:
        now = time.perf_counter()
        self._last_click_mono = now
        self._last_click_xy = (int(event.x), int(event.y))
        self.total_clicks += 1

        btn = self._find_button(int(event.x), int(event.y))
        hit_name = ""
        if btn is not None:
            btn["hits"] += 1
            self.button_hits += 1
            hit_name = btn["label"].replace("\n", " ")

        self.event_logger.record_event(
            "single",
            x=int(event.x),
            y=int(event.y),
            mode=self.mode,
            gap_ms=int(getattr(event, "gap", 0) or 0),
            button=hit_name,
        )
        self._redraw_buttons()
        ring_col = "#64f0a0" if hit_name else "#ff7a7a"
        self.canvas.create_oval(
            event.x - 10, event.y - 10, event.x + 10, event.y + 10,
            outline=ring_col, width=2,
        )
        res_txt = f"命中 [{hit_name}]" if hit_name else "空白区域"
        self.status_var.set(f"原生 OS 单击 #{self.total_clicks}: {res_txt} @ ({event.x},{event.y})")
        self._refresh_metrics()

    def _on_canvas_double(self, event: tk.Event) -> None:
        dt_ms = event.gap
        self.native_double_clicks += 1
        if 0 < dt_ms <= 2000:
            self.dbl_gaps_ms.append(dt_ms)
        if self.mode == "single":
            self.false_double_in_single_mode += 1

        btn = self._find_button(int(event.x), int(event.y))
        hit_name = ""
        if btn is not None:
            btn["dbl"] += 1
            hit_name = btn["label"].replace("\n", " ")

        self.event_logger.record_event(
            "double",
            x=int(event.x),
            y=int(event.y),
            mode=self.mode,
            gap_ms=int(dt_ms),
            button=hit_name,
        )
        self._redraw_buttons()
        # Concentric double ring for native WM_LBUTTONDBLCLK visual confirmation
        col = "#ff6b6b" if self.mode == "single" else "#50f2ff"
        self.canvas.create_oval(
            event.x - 14, event.y - 14, event.x + 14, event.y + 14,
            outline=col, width=3,
        )
        self.canvas.create_oval(
            event.x - 7, event.y - 7, event.x + 7, event.y + 7,
            outline=col, width=2,
        )
        tag = "⚠️ [单击模式误双击!]" if self.mode == "single" else "✅ 原生 OS 双击成功!"
        res_txt = f"命中 [{hit_name}]" if hit_name else "空白区域"
        self.status_var.set(
            f"{tag} #{self.native_double_clicks}: {res_txt} @ ({event.x},{event.y}) | 间隔={dt_ms}ms"
        )
        self._refresh_metrics()

    def _on_canvas_triple(self, event: tk.Event) -> None:
        self.native_triple_clicks += 1
        btn = self._find_button(int(event.x), int(event.y))
        hit_name = btn["label"].replace("\n", " ") if btn is not None else ""
        self.event_logger.record_event(
            "triple",
            x=int(event.x),
            y=int(event.y),
            mode=self.mode,
            gap_ms=int(getattr(event, "gap", 0) or 0),
            button=hit_name,
        )
        self.status_var.set(f"⚠️ 检测到误三击 (#{self.native_triple_clicks}) @ ({event.x},{event.y})")
        self._refresh_metrics()

    def _toggle_mode(self) -> None:
        if self.mode == "double":
            self.mode = "single"
            self.mode_btn.configure(text="当前：普通单击验收（点此切短程双击验收）", bg="#2f855a")
            self.status_var.set("已切至 [普通单击验收]：连续做 30 次单击+移手，检验 0 误双击与无粘滞感")
        else:
            self.mode = "double"
            self.mode_btn.configure(text="当前：短程双击验收（点此切普通单击验收）", bg="#2b6cb0")
            self.status_var.set("已切至 [短程双击验收]：连续做 20 次短程捏合两下，检验原生 WM_LBUTTONDBLCLK 成功率")
        self.event_logger.record_control("mode_change", mode=self.mode)

    def _reset(self) -> None:
        self.event_logger.record_control("reset", mode=self.mode)
        self.total_clicks = 0
        self.button_hits = 0
        self.native_double_clicks = 0
        self.native_triple_clicks = 0
        self.false_double_in_single_mode = 0
        self.native.events.clear()
        self.native.previous = None
        self.dbl_gaps_ms.clear()
        self._last_click_mono = 0.0
        self._last_click_xy = None
        for b in self.buttons:
            b["hits"] = 0
            b["dbl"] = 0
        self._redraw_buttons()
        self._refresh_metrics()
        self.status_var.set("计数已清零，可重新开始 Phase 2 单击/双击验证")

    def finalize_logging(self) -> dict:
        summary = self.event_logger.finalize()
        print(
            f"[ClickPad] 原生事件日志: {self.event_logger.events_path} | "
            f"汇总: {self.event_logger.summary_path} | "
            f"单={summary['native_single_clicks']} "
            f"双(WM_LBUTTONDBLCLK)={summary['native_double_clicks_wm_lbuttondblclk']} "
            f"三击候选={summary['native_triple_click_candidates']} "
            f"单击模式误双击={summary['false_double_in_single_mode']}",
            flush=True,
        )
        return summary

    def run(self) -> None:
        try:
            self.root.mainloop()
        finally:
            self.finalize_logging()


if __name__ == "__main__":
    ClickPadApp().run()
