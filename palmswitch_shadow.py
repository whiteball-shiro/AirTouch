"""PalmSwitch Stage 1 Independent Shadow Mode Runner (Live Webcam & Offline Video Replay).

Does NOT switch actual desktop control (shadow_only=True by default).
Records Feature A (palm translation), Feature B (wrist-relative MCP & fingertip swing),
Feature C (3D palm normal rotation), candidate direction, matched path, duration, and
rejection reasons into reports/palmswitch_shadow_*.csv & .md.

Usage:
    # 1. Offline video replay (POV video -> --no-mirror)
    python palmswitch_shadow.py --video <path.mp4> --no-mirror

    # 2. Live webcam Shadow Mode gated by real SAO Utils 2 Launcher window visibility
    python palmswitch_shadow.py --live-menu

    # 3. Live webcam Shadow Mode with menu simulated open (for rapid feature sampling)
    python palmswitch_shadow.py --force-menu-open
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import time

import cv2
import numpy as np

from src.camera import FixedTimelinePacer, LatestFrameCamera
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.hand_tracker import HAND_CONNECTIONS, HandTracker
from src.palm_switch import (
    PalmSwitchConfig,
    PalmSwitchEvent,
    PalmSwitchObservation,
    PalmSwitchStateMachine,
    SAOMenuVisibilityMonitor,
)


def _write_shadow_report(
    *,
    source_desc: str,
    cfg: PalmSwitchConfig,
    events: list[dict],
    sm: PalmSwitchStateMachine,
    total_frames: int,
    csv_path: Path,
) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rpt_path = PROJECT_ROOT / "reports" / f"palmswitch_shadow_{ts}.md"
    lines = [
        f"# PalmSwitch Stage 1 Shadow Mode 报告 ({ts})",
        "",
        f"- 数据源: `{source_desc}` | 总帧数: **{total_frames}**",
        f"- 配置: `shadow_only={cfg.shadow_only}`, `mirror_x={cfg.mirror_x}`, `invert_direction={cfg.invert_direction}`",
        f"- 候选阈值: Path A `dx>={cfg.path_a_min_dx_l:.2f}L` (vert<={cfg.path_a_max_vert_to_horiz_ratio:.2f}) | "
        f"Path B `mcp_ang>={cfg.path_b_min_mcp_ang_deg:.0f}°` / `tip_dx>={cfg.path_b_min_tip_dx_l:.2f}L & tip_ang>={cfg.path_b_min_tip_ang_deg:.0f}°`",
        f"- 冷却与释放锁: `cooldown={cfg.cooldown_ms} ms`, `release_stable={cfg.release_stable_ms} ms`",
        f"- 逐帧 CSV: `{csv_path.name}`",
        "",
        "## Shadow 触发汇总（未实际切换操控）",
        f"- Shadow `ENABLE_CONTROL` (向右): **{sm.shadow_enable_count}** 次",
        f"- Shadow `DISABLE_CONTROL` (向左): **{sm.shadow_disable_count}** 次",
        f"- 拒绝原因分布: {sm.reject_counts if sm.reject_counts else '无'}",
        "",
        "## 候选事件明细",
        "| # | t (s) | 事件 | 命中路径 | 耗时 | A: Δpalm_x/y | B: Δmcp_ang / Δtip_dx / Δtip_ang | C: Δ3D_rot / Δnx |",
        "| ---: | ---: | :---: | :---: | ---: | :---: | :---: | :---: |",
    ]
    for i, ev in enumerate(events, 1):
        lines.append(
            f"| {i} | {ev['t_s']:.2f} | `{ev['event']}` | `{ev['path']}` | {ev['dur_ms']} ms | "
            f"{ev['dx_l']:+.2f}L / {ev['dy_l']:+.2f}L | "
            f"{ev['mcp_ang']:+.1f}° / {ev['tip_dx']:+.2f}L / {ev['tip_ang']:+.1f}° | "
            f"{ev['rot3d']:.1f}° / {ev['dnx']:+.2f} |"
        )
    rpt_path.write_text("\n".join(lines), encoding="utf-8")
    return rpt_path


def run_video_replay(video_path: Path, cfg: PalmSwitchConfig, *, handedness: str = "Right") -> int:
    app_cfg = load_config(DEFAULT_CONFIG_PATH)
    app_cfg.tracker.target_handedness = handedness
    tracker = HandTracker(app_cfg.tracker, base_dir=PROJECT_ROOT)
    sm = PalmSwitchStateMachine(cfg)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"无法打开视频: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = PROJECT_ROOT / "reports" / f"palmswitch_shadow_video_{ts}.csv"
    events: list[dict] = []

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame", "t_ms", "state", "shadow_event", "cand_dir", "matched_path",
            "claiming", "dur_ms", "dx_l", "dy_l", "mcp_ang", "tip_dx_l", "tip_ang",
            "rot_3d_deg", "dnx_3d", "open_palm", "ext_fingers", "reject_reason",
        ])
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = int(round((idx / fps) * 1000.0))
            tr = tracker.process(frame, t_ms)
            hand = tr.target_hand
            obs = PalmSwitchObservation(
                timestamp_ms=t_ms,
                landmarks_px=hand.landmarks_px if hand is not None else None,
                world_landmarks=hand.world_landmarks if hand is not None else None,
                frame_width=w,
                frame_height=h,
                track_id=tr.track_id,
                handedness=(tr.effective_handedness or hand.handedness) if hand is not None else "",
                hand_swapped=tr.hand_swapped,
                identity_uncertain=tr.identity_uncertain,
                handedness_debouncing=tr.handedness_debouncing,
                menu_visible=True,
            )
            res = sm.step(obs)
            ft = res.features
            writer.writerow([
                idx, t_ms, res.state.value, res.shadow_event.value, res.candidate_direction,
                res.matched_path, int(res.is_claiming_control), res.duration_ms,
                f"{res.delta_palm_dx_l:+.3f}", f"{res.delta_palm_dy_l:+.3f}",
                f"{res.delta_mcp_ang_deg:+.1f}", f"{res.delta_tip_dx_l:+.3f}",
                f"{res.delta_tip_ang_deg:+.1f}", f"{res.delta_3d_rot_deg:.1f}",
                f"{res.delta_3d_nx:+.3f}",
                int(ft.is_open_palm) if ft else 0,
                ft.extended_fingers if ft else 0,
                res.reject_reason,
            ])
            if res.shadow_event != PalmSwitchEvent.NONE:
                ev = {
                    "t_s": t_ms / 1000.0,
                    "event": res.shadow_event.value,
                    "path": res.matched_path,
                    "dur_ms": res.duration_ms,
                    "dx_l": res.delta_palm_dx_l,
                    "dy_l": res.delta_palm_dy_l,
                    "mcp_ang": res.delta_mcp_ang_deg,
                    "tip_dx": res.delta_tip_dx_l,
                    "tip_ang": res.delta_tip_ang_deg,
                    "rot3d": res.delta_3d_rot_deg,
                    "dnx": res.delta_3d_nx,
                }
                events.append(ev)
                print(
                    f"[t={ev['t_s']:5.2f}s] SHADOW {ev['event']:15s} ({ev['path']:13s}) "
                    f"dur={ev['dur_ms']:3d}ms | A:dx={ev['dx_l']:+.2f}L dy={ev['dy_l']:+.2f}L | "
                    f"B:mcp={ev['mcp_ang']:+.1f}deg tip_dx={ev['tip_dx']:+.2f}L tip_a={ev['tip_ang']:+.1f}deg | "
                    f"C:rot={ev['rot3d']:.1f}deg dnx={ev['dnx']:+.2f}"
                )
            idx += 1

    cap.release()
    tracker.close()
    rpt = _write_shadow_report(
        source_desc=str(video_path.name),
        cfg=cfg,
        events=events,
        sm=sm,
        total_frames=idx,
        csv_path=csv_path,
    )
    print(f"Replay complete: frames={idx} | ENABLE={sm.shadow_enable_count} | DISABLE={sm.shadow_disable_count} | report={rpt}")
    return 0


def run_live_shadow(cfg: PalmSwitchConfig, *, force_menu_open: bool = False, record_video: bool = False) -> int:
    app_cfg = load_config(DEFAULT_CONFIG_PATH)
    camera = LatestFrameCamera(app_cfg.camera)
    tracker = HandTracker(app_cfg.tracker, base_dir=PROJECT_ROOT)
    pacer = FixedTimelinePacer(app_cfg.camera.target_fps)
    menu_mon = SAOMenuVisibilityMonitor(
        window_class=cfg.sao_window_class,
        window_title=cfg.sao_window_title,
        poll_interval_ms=cfg.window_poll_interval_ms,
    )
    sm = PalmSwitchStateMachine(cfg)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = PROJECT_ROOT / "reports" / f"palmswitch_shadow_live_{ts}.csv"
    video_writer = None
    rec_video_path: Path | None = None
    if record_video:
        rec_video_path = PROJECT_ROOT / "reports" / f"palmswitch_shadow_video_{ts}.mp4"
    events: list[dict] = []
    camera.start()
    last_seq = -1
    last_ts = 0
    total_frames = 0
    virtual_control_on = False
    flash_until = 0.0
    flash_color = (80, 235, 180)
    flash_text = ""
    banner = "Ready | [F]ForceMenu [I]Invert [R]Reset [Q]Quit"

    cv2.namedWindow("PalmSwitch Stage 1 - Shadow Mode", cv2.WINDOW_NORMAL)
    print(f"[PalmSwitch] Shadow Mode 启动 | force_menu_open={force_menu_open} | 等待摄像头 #{app_cfg.camera.index}...", flush=True)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "frame", "t_ms", "menu_vis", "state", "shadow_event", "cand_dir", "matched_path",
            "dur_ms", "dx_l", "dy_l", "mcp_ang", "tip_dx_l", "tip_ang", "rot_3d_deg", "dnx_3d", "reject_reason",
        ])
        try:
            while True:
                now = time.perf_counter()
                if not pacer.should_run(now):
                    if (cv2.waitKey(5) & 0xFF) in (ord("q"), ord("Q"), 27):
                        break
                    continue
                pkt = camera.get_latest(last_seen_seq=last_seq, timeout=0.05)
                if pkt is None:
                    placeholder = np.full((480, 640, 3), (24, 28, 36), dtype=np.uint8)
                    err = camera.last_error or f"Waiting for camera #{app_cfg.camera.index} (check if AirTouchPreview is using it)..."
                    cv2.putText(placeholder, "PalmSwitch SHADOW - No Camera Frame", (24, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (100, 220, 255), 2)
                    cv2.putText(placeholder, err[:72], (24, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 230), 1)
                    cv2.putText(placeholder, "Pause/Exit AirTouchPreview in tray, or press Q to quit.", (24, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (150, 235, 180), 1)
                    cv2.imshow("PalmSwitch Stage 1 - Shadow Mode", placeholder)
                    if (cv2.waitKey(20) & 0xFF) in (ord("q"), ord("Q"), 27):
                        break
                    continue
                last_seq = pkt.seq
                t_ms = max(last_ts + 1, pkt.timestamp_ms)
                last_ts = t_ms
                total_frames += 1

                menu_vis = True if force_menu_open else menu_mon.is_visible()
                tr = tracker.process(pkt.frame_bgr, t_ms)
                hand = tr.target_hand
                h, w = pkt.frame_bgr.shape[:2]
                obs = PalmSwitchObservation(
                    timestamp_ms=t_ms,
                    landmarks_px=hand.landmarks_px if hand is not None else None,
                    world_landmarks=hand.world_landmarks if hand is not None else None,
                    frame_width=w,
                    frame_height=h,
                    track_id=tr.track_id,
                    handedness=(tr.effective_handedness or hand.handedness) if hand is not None else "",
                    hand_swapped=tr.hand_swapped,
                    identity_uncertain=tr.identity_uncertain,
                    handedness_debouncing=tr.handedness_debouncing,
                    menu_visible=menu_vis,
                )
                res = sm.step(obs)
                writer.writerow([
                    total_frames, t_ms, int(menu_vis), res.state.value, res.shadow_event.value,
                    res.candidate_direction, res.matched_path, res.duration_ms,
                    f"{res.delta_palm_dx_l:+.3f}", f"{res.delta_palm_dy_l:+.3f}",
                    f"{res.delta_mcp_ang_deg:+.1f}", f"{res.delta_tip_dx_l:+.3f}",
                    f"{res.delta_tip_ang_deg:+.1f}", f"{res.delta_3d_rot_deg:.1f}",
                    f"{res.delta_3d_nx:+.3f}", res.reject_reason,
                ])
                if res.shadow_event != PalmSwitchEvent.NONE:
                    if res.shadow_event == PalmSwitchEvent.ENABLE_CONTROL:
                        virtual_control_on = True
                        flash_color = (80, 235, 120)
                        flash_text = "SHADOW -> ENABLE_CONTROL (ON)"
                    else:
                        virtual_control_on = False
                        flash_color = (255, 190, 70)  # True sky-blue in OpenCV BGR!
                        flash_text = "SHADOW -> DISABLE_CONTROL (OFF)"
                    flash_until = time.perf_counter() + 0.65
                    ev = {
                        "t_s": t_ms / 1000.0,
                        "event": res.shadow_event.value,
                        "path": res.matched_path,
                        "dur_ms": res.duration_ms,
                        "dx_l": res.delta_palm_dx_l,
                        "dy_l": res.delta_palm_dy_l,
                        "mcp_ang": res.delta_mcp_ang_deg,
                        "tip_dx": res.delta_tip_dx_l,
                        "tip_ang": res.delta_tip_ang_deg,
                        "rot3d": res.delta_3d_rot_deg,
                        "dnx": res.delta_3d_nx,
                    }
                    events.append(ev)
                    banner = f"{ev['event']} ({ev['path']}) {ev['dur_ms']}ms mcp={ev['mcp_ang']:+.0f}d"
                    print(
                        f"[{ev['t_s']:6.2f}s] SHADOW {ev['event']:15s} ({ev['path']:13s}) "
                        f"dur={ev['dur_ms']:3d}ms | A:dx={ev['dx_l']:+.2f}L dy={ev['dy_l']:+.2f}L | "
                        f"B:mcp={ev['mcp_ang']:+.1f}d tip={ev['tip_dx']:+.2f}L | C:3d={ev['rot3d']:.0f}d "
                        f"| virtual={'ON' if virtual_control_on else 'OFF'}",
                        flush=True,
                    )

                vis = cv2.flip(pkt.frame_bgr, 1) if cfg.mirror_x else pkt.frame_bgr.copy()
                if hand is not None:
                    pts = hand.landmarks_px.copy()
                    if cfg.mirror_x:
                        pts[:, 0] = (w - 1) - pts[:, 0]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(vis, (int(pts[a, 0]), int(pts[a, 1])), (int(pts[b, 0]), int(pts[b, 1])), (80, 235, 180), 2)
                cv2.rectangle(vis, (0, 0), (w, 118), (18, 22, 30), -1)
                menu_col = (100, 240, 140) if menu_vis else (120, 130, 150)
                cv2.putText(
                    vis,
                    f"PalmSwitch SHADOW | Menu={'OPEN' if menu_vis else 'HIDDEN'}({'F' if force_menu_open else 'SAO'}) | {res.state.name}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.56, menu_col, 2,
                )
                cv2.putText(
                    vis,
                    f"A:dx={res.delta_palm_dx_l:+.2f}L dy={res.delta_palm_dy_l:+.2f}L | B:mcp={res.delta_mcp_ang_deg:+.0f}d tip={res.delta_tip_dx_l:+.2f}L | C:3D={res.delta_3d_rot_deg:.0f}d",
                    (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 235, 245), 1,
                )
                v_col = (80, 245, 130) if virtual_control_on else (120, 200, 255)
                cv2.putText(
                    vis,
                    f"VirtualAirTouch={'ON ' if virtual_control_on else 'OFF'} | EN={sm.shadow_enable_count} DIS={sm.shadow_disable_count} | rej={res.reject_reason[:18]}",
                    (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.50, v_col, 2,
                )
                cv2.putText(
                    vis,
                    f"Last: {banner[:58]}",
                    (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 205, 220), 1,
                )
                if time.perf_counter() < flash_until:
                    cv2.rectangle(vis, (0, h - 42), (w, h), flash_color, -1)
                    cv2.putText(
                        vis, flash_text, (16, h - 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, (15, 20, 25), 2,
                    )
                if rec_video_path is not None:
                    if video_writer is None:
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        video_writer = cv2.VideoWriter(str(rec_video_path), fourcc, 20.0, (w, h))
                    video_writer.write(vis)
                cv2.imshow("PalmSwitch Stage 1 - Shadow Mode", vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("f"), ord("F")):
                    force_menu_open = not force_menu_open
                    banner = f"ForceMenu -> {'ON' if force_menu_open else 'OFF (Real SAO Window)'}"
                elif key in (ord("i"), ord("I")):
                    cfg.invert_direction = not cfg.invert_direction
                    banner = f"InvertDirection -> {'ON' if cfg.invert_direction else 'OFF'}"
                elif key in (ord("r"), ord("R")):
                    sm.shadow_enable_count = 0
                    sm.shadow_disable_count = 0
                    sm.reject_counts.clear()
                    events.clear()
                    banner = "Counters reset"
        finally:
            if video_writer is not None:
                video_writer.release()
            camera.stop()
            tracker.close()
            cv2.destroyAllWindows()

    rpt = _write_shadow_report(
        source_desc="live_webcam",
        cfg=cfg,
        events=events,
        sm=sm,
        total_frames=total_frames,
        csv_path=csv_path,
    )
    print(f"Live Shadow Mode ended: frames={total_frames} | ENABLE={sm.shadow_enable_count} | DISABLE={sm.shadow_disable_count} | report={rpt}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="PalmSwitch Stage 1 Shadow Mode")
    parser.add_argument("--video", type=str, default="", help="Offline MP4 video path for Shadow Mode replay")
    parser.add_argument("--no-mirror", action="store_true", help="Disable X-mirroring (for behind-hand POV videos)")
    parser.add_argument("--invert", action="store_true", help="Invert left/right direction mapping")
    parser.add_argument("--force-menu-open", action="store_true", help="Simulate SAO menu visible in live mode")
    parser.add_argument("--live-menu", action="store_true", help="Gate live mode strictly by real SAO Launcher window")
    parser.add_argument("--cooldown-ms", type=int, default=650, help="Cooldown ms for replay/live testing")
    parser.add_argument("--record", action="store_true", help="Optionally record annotated diagnostic MP4 (default OFF)")
    args = parser.parse_args()

    cfg = PalmSwitchConfig(
        shadow_only=True,
        mirror_x=not args.no_mirror,
        invert_direction=args.invert,
        cooldown_ms=args.cooldown_ms,
    )
    if args.video:
        return run_video_replay(Path(args.video), cfg)
    return run_live_shadow(cfg, force_menu_open=args.force_menu_open and not args.live_menu, record_video=args.record)


if __name__ == "__main__":
    raise SystemExit(main())
