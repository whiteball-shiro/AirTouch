"""Standalone camera FPS & pacing diagnostic benchmark for MenuCall v1.1.

Measures on real webcam #0 without altering gesture thresholds:
1. Negotiated width, height, FPS, FOURCC, and real Raw FPS at 640x480, 1280x720, 1920x1080
   (comparing DSHOW default, DSHOW+MJPG, and MSMF).
2. Exact comparison of target_fps in (0, 24, 30) showing:
   - Raw capture FPS (before any software pacing)
   - Current (old) reset-timer pacer published FPS (0.85 * min_interval)
   - Fixed-timeline (accumulator) pacer published FPS
   - MediaPipe HandLandmarker VIDEO-mode inference FPS + mean/p95 infer ms + whole-CPU %
"""

from __future__ import annotations

import os
from pathlib import Path
import struct
import time
import cv2
import numpy as np
import psutil

from src.config import PROJECT_ROOT, load_config
from src.hand_tracker import HandTracker


def decode_fourcc(val: float) -> str:
    code = int(val)
    if code <= 0:
        return f"0x{code:08X}"
    raw = struct.pack("<I", code)
    chars = "".join(chr(b) if 32 <= b <= 126 else "?" for b in raw)
    return chars


def probe_resolution(
    cam_index: int,
    backend_name: str,
    backend_flag: int,
    req_w: int,
    req_h: int,
    req_fps: int = 30,
    force_mjpg: bool = False,
    duration_sec: float = 2.5,
) -> dict:
    cap = cv2.VideoCapture(cam_index, backend_flag)
    if not cap.isOpened():
        return {"ok": False, "error": "open failed"}

    try:
        if force_mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(req_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(req_h))
        if req_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(req_fps))

        # Warmup 5 frames (auto-exposure settle)
        first_shape = None
        for _ in range(5):
            ok, f = cap.read()
            if ok and f is not None:
                first_shape = f.shape[:2]

        neg_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        neg_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        neg_fps = float(cap.get(cv2.CAP_PROP_FPS))
        fourcc = decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        ts: list[float] = []
        t_end = time.perf_counter() + duration_sec
        while time.perf_counter() < t_end:
            ok, f = cap.read()
            if ok and f is not None:
                ts.append(time.perf_counter())

        if len(ts) >= 2:
            span = ts[-1] - ts[0]
            raw_fps = (len(ts) - 1) / span if span > 0 else 0.0
            dts = np.diff(ts) * 1000.0
            dt_med = float(np.median(dts))
            dt_p95 = float(np.percentile(dts, 95))
        else:
            raw_fps = dt_med = dt_p95 = 0.0

        return {
            "ok": True,
            "backend": backend_name + ("+MJPG" if force_mjpg else ""),
            "req": f"{req_w}x{req_h}",
            "neg": f"{neg_w}x{neg_h}",
            "actual_shape": f"{first_shape[1]}x{first_shape[0]}" if first_shape else "N/A",
            "neg_fps": neg_fps,
            "fourcc": fourcc,
            "raw_fps": raw_fps,
            "dt_med_ms": dt_med,
            "dt_p95_ms": dt_p95,
            "frames": len(ts),
        }
    finally:
        cap.release()


def benchmark_pacing_and_inference(
    cam_index: int,
    target_fps: int,
    mode: str,
    *,
    duration_sec: float = 4.0,
) -> dict:
    """Measure Raw FPS, Published FPS, and MediaPipe Inference FPS for a given pacing strategy.

    mode:
      - 'old_reset': current camera.py `(now - last_emit) < min_interval * 0.85`
      - 'fixed_timeline': fixed-grid accumulator `next_emit += interval` (catches up if lagging)
      - 'native_capture_infer_pace': camera captures at native speed (Raw==Emit), inference paces independently
    """
    cfg = load_config()
    tracker = HandTracker(cfg.tracker, base_dir=PROJECT_ROOT)
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        tracker.close()
        return {"ok": False}

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640.0)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480.0)
    if target_fps > 0 and mode != "native_capture_infer_pace":
        cap.set(cv2.CAP_PROP_FPS, float(target_fps))
    else:
        cap.set(cv2.CAP_PROP_FPS, 30.0)

    # Warmup
    for _ in range(6):
        cap.read()

    proc = psutil.Process(os.getpid())
    cpu_count = os.cpu_count() or 1
    proc.cpu_percent(interval=None)

    raw_ts: list[float] = []
    emit_ts: list[float] = []
    infer_ts: list[float] = []
    infer_ms: list[float] = []

    min_interval = (1.0 / float(target_fps)) if target_fps > 0 else 0.0
    last_emit = 0.0
    next_due = 0.0
    start_ns = time.perf_counter_ns()
    t_start = time.perf_counter()
    t_end = t_start + duration_sec

    try:
        while time.perf_counter() < t_end:
            ok, frame = cap.read()
            now = time.perf_counter()
            if not ok or frame is None:
                continue
            raw_ts.append(now)

            should_emit = True
            should_infer = True

            if mode == "old_reset":
                if min_interval > 0.0 and (now - last_emit) < (min_interval * 0.85):
                    should_emit = False
                    should_infer = False
                else:
                    last_emit = now
            elif mode == "fixed_timeline":
                if min_interval > 0.0:
                    if next_due == 0.0:
                        next_due = now + min_interval
                    elif now < next_due:
                        should_emit = False
                        should_infer = False
                    else:
                        # Advance fixed timeline without drift; snap if stalled > 2 intervals
                        next_due += min_interval
                        if next_due < now - min_interval:
                            next_due = now + min_interval
            elif mode == "native_capture_infer_pace":
                # Camera publishes every native frame; inference paces on fixed timeline
                if min_interval > 0.0:
                    if next_due == 0.0:
                        next_due = now + min_interval
                    elif now < next_due:
                        should_infer = False
                    else:
                        next_due += min_interval
                        if next_due < now - min_interval:
                            next_due = now + min_interval

            if should_emit:
                emit_ts.append(now)
            if should_infer:
                ts_ms = (time.perf_counter_ns() - start_ns) // 1_000_000
                ti0 = time.perf_counter()
                tracker.process(frame, int(ts_ms))
                ti1 = time.perf_counter()
                infer_ts.append(ti1)
                infer_ms.append((ti1 - ti0) * 1000.0)
    finally:
        cap.release()
        tracker.close()

    whole_cpu_pct = proc.cpu_percent(interval=None) / cpu_count
    rss_mb = proc.memory_info().rss / (1024 * 1024)

    def calc_fps(times: list[float]) -> float:
        if len(times) < 2:
            return 0.0
        span = times[-1] - times[0]
        return (len(times) - 1) / span if span > 1e-6 else 0.0

    return {
        "ok": True,
        "mode": mode,
        "target_fps": target_fps,
        "raw_fps": calc_fps(raw_ts),
        "emit_fps": calc_fps(emit_ts),
        "infer_fps": calc_fps(infer_ts),
        "infer_med_ms": float(np.median(infer_ms)) if infer_ms else 0.0,
        "infer_p95_ms": float(np.percentile(infer_ms, 95)) if infer_ms else 0.0,
        "whole_cpu_pct": whole_cpu_pct,
        "rss_mb": rss_mb,
    }


def main() -> None:
    from pathlib import Path
    from src.config import load_config
    camera_index = load_config(Path(__file__).with_name("config.json")).camera.index
    print("=== [Part A] Camera Negotiated Format & Raw FPS by Resolution ===")
    tests = [
        ("DSHOW", cv2.CAP_DSHOW, 640, 480, False),
        ("DSHOW", cv2.CAP_DSHOW, 640, 480, True),
        ("DSHOW", cv2.CAP_DSHOW, 1280, 720, False),
        ("DSHOW", cv2.CAP_DSHOW, 1280, 720, True),
        ("DSHOW", cv2.CAP_DSHOW, 1920, 1080, False),
        ("DSHOW", cv2.CAP_DSHOW, 1920, 1080, True),
        ("MSMF", cv2.CAP_MSMF, 640, 480, False),
        ("MSMF", cv2.CAP_MSMF, 1280, 720, False),
    ]
    print(f"{'Backend':<12} {'Req':<10} {'Neg':<10} {'FOURCC':<8} {'NegFPS':>6} {'RawFPS':>7} {'dtMed':>7} {'dtP95':>7}")
    for bname, bflag, w, h, mjpg in tests:
        r = probe_resolution(camera_index, bname, bflag, w, h, req_fps=30, force_mjpg=mjpg, duration_sec=2.0)
        if not r["ok"]:
            print(f"{bname:<12} {w}x{h:<6} FAILED: {r.get('error')}")
        else:
            print(
                f"{r['backend']:<12} {r['req']:<10} {r['neg']:<10} {r['fourcc']:<8} "
                f"{r['neg_fps']:6.1f} {r['raw_fps']:7.2f} {r['dt_med_ms']:6.1f}ms {r['dt_p95_ms']:6.1f}ms"
            )

    print("\n=== [Part B] target_fps (0, 24, 30) x Pacing Strategy @ 640x480 DSHOW ===")
    print(f"{'Mode':<26} {'Target':>6} {'RawFPS':>7} {'EmitFPS':>8} {'InferFPS':>9} {'InfMed':>7} {'InfP95':>7} {'CPU%':>6} {'RAM(MB)':>8}")
    pacing_runs = [
        ("old_reset", 0),
        ("old_reset", 24),
        ("old_reset", 30),
        ("fixed_timeline", 24),
        ("fixed_timeline", 30),
        ("native_capture_infer_pace", 0),
        ("native_capture_infer_pace", 24),
        ("native_capture_infer_pace", 30),
    ]
    for mode, tfps in pacing_runs:
        r = benchmark_pacing_and_inference(camera_index, tfps, mode, duration_sec=3.0)
        if not r["ok"]:
            print(f"{mode:<26} {tfps:>6} FAILED")
        else:
            print(
                f"{r['mode']:<26} {r['target_fps']:>6} {r['raw_fps']:7.2f} {r['emit_fps']:8.2f} "
                f"{r['infer_fps']:9.2f} {r['infer_med_ms']:6.1f}ms {r['infer_p95_ms']:6.1f}ms "
                f"{r['whole_cpu_pct']:5.2f}% {r['rss_mb']:7.1f}"
            )


if __name__ == "__main__":
    main()
