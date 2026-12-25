"""Lightweight local recorder for native Windows WM_MOUSEWHEEL events on the Scroll Test Pad."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time
from typing import Any


class ScrollPadEventLogger:
    """Line-flushed JSONL + exit summary recorder for 3-layer wheel verification."""

    def __init__(
        self,
        log_dir: Path | str,
        *,
        trial_tag: str = "phase3_scroll_pad",
        wheel_scroll_lines: int = 3,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.events_path = self.log_dir / f"scroll_pad_{stamp}.jsonl"
        self.summary_path = self.log_dir / f"scroll_pad_{stamp}_summary.json"
        self.trial_tag = str(trial_tag)
        self.wheel_scroll_lines = int(wheel_scroll_lines)
        self._start_mono = time.perf_counter()
        self._final_summary = None

        self.total_wheel_events: int = 0
        self.wheel_up_events: int = 0      # delta > 0 (browse UP / content DOWN)
        self.wheel_down_events: int = 0    # delta < 0 (browse DOWN / content UP)
        self.total_ticks_up: int = 0
        self.total_ticks_down: int = 0
        self.deltas: list[int] = []

        self._fh = self.events_path.open("w", encoding="utf-8", newline="\n")
        self._write(
            {
                "event": "session_start",
                "trial_tag": self.trial_tag,
                "spi_wheel_scroll_lines": self.wheel_scroll_lines,
            }
        )

    def _write(self, payload: dict[str, Any]) -> None:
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

    def record_wheel(
        self,
        *,
        delta: int,
        x: int,
        y: int,
        top_line: int,
        source_mode: str = "native_wm_mousewheel",
    ) -> None:
        d = int(delta)
        ticks = int(round(d / 120.0)) if d != 0 else 0
        self.total_wheel_events += 1
        self.deltas.append(d)
        if d > 0:
            self.wheel_up_events += 1
            self.total_ticks_up += abs(ticks)
        elif d < 0:
            self.wheel_down_events += 1
            self.total_ticks_down += abs(ticks)
        self._write(
            {
                "event": "wheel",
                "delta": d,
                "ticks": ticks,
                "x": int(x),
                "y": int(y),
                "top_line": int(top_line),
                "source_mode": str(source_mode),
                "totals": {
                    "events": self.total_wheel_events,
                    "up_events": self.wheel_up_events,
                    "down_events": self.wheel_down_events,
                    "ticks_up": self.total_ticks_up,
                    "ticks_down": self.total_ticks_down,
                },
            }
        )

    def record_control(self, action: str, **extra: Any) -> None:
        self._write({"event": action, **extra})

    def build_summary(self) -> dict[str, Any]:
        return {
            "trial_tag": self.trial_tag,
            "spi_wheel_scroll_lines": self.wheel_scroll_lines,
            "duration_sec": round(time.perf_counter() - self._start_mono, 2),
            "native_wheel_events": self.total_wheel_events,
            "wheel_up_events": self.wheel_up_events,
            "wheel_down_events": self.wheel_down_events,
            "total_ticks_up": self.total_ticks_up,
            "total_ticks_down": self.total_ticks_down,
            "events_log": str(self.events_path),
        }

    def finalize(self) -> dict[str, Any]:
        if self._final_summary is not None:
            return self._final_summary
        summary = self.build_summary()
        self._write({"event": "session_end", "summary": summary})
        if not self._fh.closed:
            self._fh.close()
        self.summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._final_summary = summary
        return summary
