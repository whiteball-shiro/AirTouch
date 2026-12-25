"""Count Windows mouse messages on the test canvas, without a global hook."""
import ctypes as c
from ctypes import wintypes as w
from collections import deque
from datetime import datetime
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any


class PadEventLogger:
    """Lightweight line-flushed local recorder for native Windows click-pad events."""

    def __init__(
        self,
        log_dir: Path | str,
        *,
        os_dblclk_ms: int = 500,
        trial_tag: str = "",
        initial_mode: str = "double",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.events_path = self.log_dir / f"click_pad_{stamp}.jsonl"
        self.summary_path = self.log_dir / f"click_pad_{stamp}_summary.json"
        self.os_dblclk_ms = int(os_dblclk_ms)
        self.trial_tag = str(trial_tag)
        self._start_mono = time.perf_counter()
        self._final_summary = None

        self.single_count = 0
        self.double_count = 0
        self.triple_count = 0
        self.false_double_in_single_mode = 0
        self.button_hits = 0
        self.dbl_gaps_ms: list[int] = []
        self.per_button: dict[str, dict[str, int]] = {}

        self._fh = self.events_path.open("w", encoding="utf-8", newline="\n")
        self._write_record(
            {
                "event": "session_start",
                "os_dblclk_ms": self.os_dblclk_ms,
                "trial_tag": self.trial_tag,
                "mode": initial_mode,
            }
        )

    def _write_record(self, payload: dict[str, Any]) -> None:
        if self._fh.closed:
            return
        now = datetime.now()
        rec = {
            "wall_ts": now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}",
            "mono_ms": round((time.perf_counter() - self._start_mono) * 1000.0, 1),
            **payload,
        }
        self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._fh.flush()

    def record_event(
        self,
        kind: str,
        *,
        x: int,
        y: int,
        mode: str,
        gap_ms: int = 0,
        button: str = "",
    ) -> None:
        """Record a native single / double (WM_LBUTTONDBLCLK) / triple click immediately."""
        if kind == "single":
            self.single_count += 1
            if button:
                self.button_hits += 1
                b = self.per_button.setdefault(button, {"single": 0, "double": 0})
                b["single"] += 1
        elif kind == "double":
            self.double_count += 1
            if 0 < int(gap_ms) <= 2000:
                self.dbl_gaps_ms.append(int(gap_ms))
            if mode == "single":
                self.false_double_in_single_mode += 1
            if button:
                b = self.per_button.setdefault(button, {"single": 0, "double": 0})
                b["double"] += 1
        elif kind == "triple":
            self.triple_count += 1

        self._write_record(
            {
                "event": kind,
                "x": int(x),
                "y": int(y),
                "gap_ms": int(gap_ms),
                "mode": str(mode),
                "button": str(button),
                "totals": {
                    "single": self.single_count,
                    "double": self.double_count,
                    "triple": self.triple_count,
                    "false_double_in_single_mode": self.false_double_in_single_mode,
                },
            }
        )

    def record_control(self, action: str, **extra: Any) -> None:
        self._write_record({"event": action, **extra})

    def build_summary(self) -> dict[str, Any]:
        gaps = sorted(self.dbl_gaps_ms)
        gap_stats: dict[str, int] = {}
        if gaps:
            gap_stats = {
                "n": len(gaps),
                "min": gaps[0],
                "median": gaps[len(gaps) // 2],
                "p95": gaps[(95 * len(gaps) - 1) // 100],
                "max": gaps[-1],
            }
        return {
            "trial_tag": self.trial_tag,
            "os_dblclk_ms": self.os_dblclk_ms,
            "duration_sec": round(time.perf_counter() - self._start_mono, 2),
            "native_single_clicks": self.single_count,
            "native_double_clicks_wm_lbuttondblclk": self.double_count,
            "native_triple_click_candidates": self.triple_count,
            "false_double_in_single_mode": self.false_double_in_single_mode,
            "button_single_hits": self.button_hits,
            "double_gap_ms": gap_stats,
            "per_button": self.per_button,
            "events_log": str(self.events_path),
        }

    def finalize(self) -> dict[str, Any]:
        if self._final_summary is not None:
            return self._final_summary
        summary = self.build_summary()
        self._write_record({"event": "session_end", "summary": summary})
        if not self._fh.closed:
            self._fh.close()
        self.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._final_summary = summary
        return summary


class NativeClicks:
    def __init__(self, canvas, single, double, triple):
        self.events = deque()
        self.handlers = single, double, triple
        self.canvas = canvas
        self.previous = None
        self.user = u = c.WinDLL("user32", use_last_error=True)
        lib = c.WinDLL("comctl32", use_last_error=True)
        hwnd = canvas.winfo_id()
        # Tk shares its window class within this test process.
        style = u.GetClassLongW(hwnd, -26)
        if not style & 8:
            u.SetClassLongW(hwnd, -26, style | 8)  # CS_DBLCLKS
        if not u.GetClassLongW(hwnd, -26) & 8:
            raise RuntimeError("CS_DBLCLKS unavailable")
        args = [w.HWND, w.UINT, w.WPARAM, w.LPARAM]
        callback = c.WINFUNCTYPE(c.c_ssize_t, *args, c.c_size_t, c.c_size_t)
        lib.DefSubclassProc.argtypes = args
        lib.DefSubclassProc.restype = c.c_ssize_t
        lib.SetWindowSubclass.argtypes = [w.HWND, callback, c.c_size_t, c.c_size_t]
        lib.RemoveWindowSubclass.argtypes = [w.HWND, callback, c.c_size_t]

        @callback
        def proc(h, msg, wp, lp, ident, data):
            if msg in (0x201, 0x203):
                self.events.append((msg, u.GetMessageTime() & 0xffffffff,
                                    c.c_short(lp).value, c.c_short(lp >> 16).value))
                return 0
            if msg == 0x82:
                lib.RemoveWindowSubclass(h, proc, ident)
            return lib.DefSubclassProc(h, msg, wp, lp)

        self.proc = proc
        if not lib.SetWindowSubclass(hwnd, proc, 1, 0):
            raise RuntimeError("Could not monitor the click pad")
        canvas.after(10, self.drain)

    def drain(self):
        while self.events:
            msg, stamp, x, y = self.events.popleft()
            prev = self.previous
            gap = ((stamp - prev[1]) & 0xffffffff) if prev else 0
            kind = int(msg == 0x203)
            if (not kind and prev and prev[0] == 0x203 and gap <= self.user.GetDoubleClickTime()
                    and 2 * abs(x-prev[2]) <= self.user.GetSystemMetrics(36)
                    and 2 * abs(y-prev[3]) <= self.user.GetSystemMetrics(37)):
                kind = 2
            self.previous = (msg, stamp, x, y)
            self.handlers[kind](SimpleNamespace(x=x, y=y, gap=gap))
        self.canvas.after(10, self.drain)
