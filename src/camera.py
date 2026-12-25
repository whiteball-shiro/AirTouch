"""Threaded OpenCV camera capture with Raw/Emit FPS telemetry and FixedTimelinePacer.

Upgrades from FPS bottleneck verification:
- Measures Raw FPS BEFORE any pacing and Published/Emit FPS separately.
- Queries negotiated width, height, FPS, and FOURCC format on camera open.
- Default mode ('native'): camera captures continuously at native rate (e.g. 30 FPS) keeping
  only the newest frame to minimize latency; inference paces independently via FixedTimelinePacer.
- Optional 'fixed_timeline' camera pacing avoids periodic frame-drop aliasing (e.g. 30->15 FPS).
- Immediately releases camera hardware on stop()/pause()/lock-screen.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import struct
import threading
import time
import cv2
import numpy as np

from .config import CameraConfig


@dataclass
class FramePacket:
    frame_bgr: np.ndarray
    seq: int
    capture_ns: int
    timestamp_ms: int
    width: int
    height: int


@dataclass
class CameraFormatInfo:
    width: int = 0
    height: int = 0
    fps: float = 0.0
    fourcc: str = ""


class FixedTimelinePacer:
    """Drift-free fixed-timeline rate limiter (accumulator scheduler).

    Avoids resetting the timer from actual emission time, preventing periodic beat/half-rate
    aliasing (e.g., 30 FPS source paced to 24 FPS dropping every second frame to 15 FPS).
    """

    def __init__(self, target_fps: float) -> None:
        self.target_fps = float(target_fps)
        self._interval = (1.0 / self.target_fps) if self.target_fps > 0 else 0.0
        self._next_due: float = 0.0

    def reset(self) -> None:
        self._next_due = 0.0

    def set_target_fps(self, target_fps: float) -> None:
        self.target_fps = float(target_fps)
        self._interval = (1.0 / self.target_fps) if self.target_fps > 0 else 0.0
        self._next_due = 0.0

    def should_run(self, now: float) -> bool:
        if self._interval <= 0.0:
            return True
        if self._next_due == 0.0:
            self._next_due = now + self._interval
            return True
        if now < self._next_due:
            return False
        self._next_due += self._interval
        # Snap forward if caller stalled for > 2 intervals to avoid burst catch-up
        if self._next_due < now - self._interval:
            self._next_due = now + self._interval
        return True


def decode_fourcc(val: float) -> str:
    code = int(val)
    if code <= 0:
        return "N/A"
    raw = struct.pack("<I", code)
    return "".join(chr(b) if 32 <= b <= 126 else "?" for b in raw)


def _backend_flag(backend_name: str) -> int:
    name = backend_name.strip().lower()
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "msmf":
        return cv2.CAP_MSMF
    return cv2.CAP_ANY


def list_available_cameras(max_index: int = 5, backend: str = "dshow") -> list[int]:
    """Probe camera indices 0..max_index-1 and return indices that open cleanly."""
    found: list[int] = []
    flag = _backend_flag(backend)
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, flag)
        if not cap.isOpened() and flag != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(idx, cv2.CAP_ANY)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append(idx)
        cap.release()
    return found


def _calc_window_fps(times: deque[float]) -> float:
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    return (len(times) - 1) / span if span > 1e-6 else 0.0


class LatestFrameCamera:
    """Single-slot latest-frame threaded webcam reader with Raw/Emit FPS & clean release."""

    def __init__(self, config: CameraConfig) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._latest: FramePacket | None = None
        self._seq: int = 0
        self._raw_times: deque[float] = deque(maxlen=60)
        self._emit_times: deque[float] = deque(maxlen=60)
        self._raw_fps: float = 0.0
        self._emit_fps: float = 0.0
        self._format_info = CameraFormatInfo()
        self._connected: bool = False
        self._last_error: str = ""
        self._reconnect_count: int = 0
        self._ever_connected: bool = False
        self._start_ns: int = time.perf_counter_ns()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def raw_fps(self) -> float:
        with self._lock:
            return self._raw_fps

    @property
    def emit_fps(self) -> float:
        with self._lock:
            return self._emit_fps

    @property
    def actual_fps(self) -> float:
        """Backward-compatible alias for emit_fps."""
        return self.emit_fps

    @property
    def format_info(self) -> CameraFormatInfo:
        with self._lock:
            return CameraFormatInfo(**self._format_info.__dict__)

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def reconnect_count(self) -> int:
        with self._lock:
            return self._reconnect_count

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._new_frame_event.clear()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"MenuCall-Camera-{self.config.index}",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        with self._lock:
            self._connected = False
            self._latest = None
            self._raw_times.clear()
            self._emit_times.clear()
            self._raw_fps = 0.0
            self._emit_fps = 0.0

    def switch_camera(self, new_index: int) -> None:
        was_running = self.is_running
        self.stop()
        self.config.index = int(new_index)
        with self._lock:
            self._ever_connected = False
            self._last_error = ""
        if was_running:
            self.start()

    def retry_now(self) -> None:
        was_running = self.is_running
        self.stop()
        if was_running:
            self.start()

    def get_latest(
        self,
        last_seen_seq: int = -1,
        timeout: float = 0.1,
    ) -> FramePacket | None:
        """Return the newest frame if its seq > last_seen_seq, waiting up to timeout."""
        deadline = time.perf_counter() + timeout
        while not self._stop_event.is_set():
            with self._lock:
                if self._latest is not None and self._latest.seq > last_seen_seq:
                    return self._latest
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None
            self._new_frame_event.wait(timeout=min(remaining, 0.05))
            self._new_frame_event.clear()
        return None

    def _open_capture(self) -> cv2.VideoCapture | None:
        flag = _backend_flag(self.config.backend)
        cap = cv2.VideoCapture(self.config.index, flag)
        if not cap.isOpened() and flag != cv2.CAP_ANY:
            cap.release()
            cap = cv2.VideoCapture(self.config.index, cv2.CAP_ANY)
        if not cap.isOpened():
            cap.release()
            return None

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.config.width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.config.height))

        # In native capture mode, request native 30 FPS (or camera default) so hardware runs smooth
        req_fps = (
            float(self.config.capture_fps)
            if self.config.capture_fps > 0
            else (30.0 if self.config.capture_pace_mode == "native" else float(self.config.target_fps))
        )
        if req_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, req_fps)

        fmt = CameraFormatInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(cap.get(cv2.CAP_PROP_FPS)),
            fourcc=decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC)),
        )
        with self._lock:
            self._format_info = fmt
        return cap

    def _capture_loop(self) -> None:
        cap: cv2.VideoCapture | None = None
        last_ok_time = time.perf_counter()
        pace_mode = self.config.capture_pace_mode.strip().lower()
        pacer = FixedTimelinePacer(
            self.config.target_fps if pace_mode == "fixed_timeline" else 0.0
        )

        try:
            while not self._stop_event.is_set():
                if cap is None:
                    cap = self._open_capture()
                    if cap is None:
                        with self._lock:
                            self._connected = False
                            self._last_error = f"无法打开摄像头 #{self.config.index}（可能被占用或未连接）"
                        self._stop_event.wait(timeout=self.config.reconnect_interval_sec)
                        continue
                    pacer.reset()
                    with self._lock:
                        if self._ever_connected:
                            self._reconnect_count += 1
                        self._ever_connected = True
                        self._connected = True
                        self._last_error = ""
                    last_ok_time = time.perf_counter()

                ok, frame = cap.read()
                now = time.perf_counter()
                if not ok or frame is None:
                    if (now - last_ok_time) >= self.config.read_timeout_sec:
                        cap.release()
                        cap = None
                        with self._lock:
                            self._connected = False
                            self._last_error = f"摄像头 #{self.config.index} 读取超时，正在重连..."
                        self._stop_event.wait(timeout=self.config.reconnect_interval_sec)
                    else:
                        time.sleep(0.01)
                    continue

                last_ok_time = now

                # 1. Record Raw capture FPS BEFORE any software pacing
                with self._lock:
                    self._raw_times.append(now)
                    self._raw_fps = _calc_window_fps(self._raw_times)

                # 2. Optional fixed-timeline pacing (native mode emits every frame!)
                if not pacer.should_run(now):
                    continue

                capture_ns = time.perf_counter_ns()
                ts_ms = (capture_ns - self._start_ns) // 1_000_000
                h, w = frame.shape[:2]

                with self._lock:
                    self._seq += 1
                    self._latest = FramePacket(
                        frame_bgr=frame,
                        seq=self._seq,
                        capture_ns=capture_ns,
                        timestamp_ms=int(ts_ms),
                        width=w,
                        height=h,
                    )
                    self._emit_times.append(now)
                    self._emit_fps = _calc_window_fps(self._emit_times)
                self._new_frame_event.set()
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._connected = False
