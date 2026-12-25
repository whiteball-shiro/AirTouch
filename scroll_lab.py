"""Phase 3.1 / 3.2 Shadow Mode & Shared Directional Arbiter Diagnostic Lab.

Default mode is SHADOW ONLY (zero real desktop wheel or hotkey events dispatched).
Optional `--live-pad` pairs with `scroll_test_pad.py` and strictly restricts real
SendInput vertical wheel dispatch to the Scroll Test Pad window (zero desktop bleed).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

import cv2
import numpy as np

from src.action import is_vk_pressed
from src.airtouch.controller import AirTouchObservation
from src.airtouch.mouse_action import (
    Win32MouseInjector,
    enable_per_monitor_dpi_awareness,
    get_cursor_pos,
    get_root_window_at_point,
)
from src.airtouch.palm_arbiter import ArbiterWinner, PalmArbiterConfig, PalmDirectionalArbiter
from src.airtouch.palm_scroll import ScrollDetectorConfig
from src.camera import FixedTimelinePacer, LatestFrameCamera
from src.config import PROJECT_ROOT, load_config
from src.hand_tracker import HAND_CONNECTIONS, HandTracker
from src.palm_switch import PalmSwitchConfig, PalmSwitchEvent, SAOMenuVisibilityMonitor
from src.single_instance import SingleInstanceGuard

WIN_TITLE = "AirTouch Phase 3 | Scroll + Shared Arbiter Lab"


def _modifiers_down() -> bool:
    return any(is_vk_pressed(vk) for vk in (16, 17, 18, 91, 92))


def _draw_hud(
    frame_bgr: np.ndarray,
    *,
    hand,
    arb: PalmDirectionalArbiter,
    arb_res,
    menu_vis: bool,
    airtouch_on: bool,
    live_wheel: bool,
    cursor_on_sao: bool,
    virtual_top: int,
    up_cnt: int,
    down_cnt: int,
    palm_en: int,
    palm_dis: int,
    status_msg: str,
) -> np.ndarray:
    view = frame_bgr.copy()
    if hand is not None:
        pts = np.asarray(hand.landmarks_px, dtype=int)
        for i, j in HAND_CONNECTIONS:
            cv2.line(view, tuple(pts[i, :2]), tuple(pts[j, :2]), (242, 228, 64), 2)
    canvas = np.full((680, 1140, 3), (26, 22, 18), dtype=np.uint8)
    canvas[62:542, 16:656] = cv2.resize(cv2.flip(view, 1), (640, 480))

    def put(x: int, y: int, text: str, scale: float = 0.54, color=(235, 238, 245)) -> None:
        cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)

    mode_col = (80, 220, 120) if not live_wheel else (80, 165, 255)
    mode_lbl = "SHADOW ONLY (NO OS INPUT)" if not live_wheel else "LIVE WHEEL (PAD ONLY)"
    put(16, 36, f"PHASE 3 ARB + SCROLL  |  {mode_lbl}", 0.72, mode_col)

    # Virtual scroll column on right
    put(680, 36, f"SCROLL  UP:{up_cnt:02d}  DN:{down_cnt:02d}  |  PALM  ON:{palm_en:02d} OFF:{palm_dis:02d}", 0.56, (240, 224, 96))
    for i in range(10):
        y0 = 62 + i * 44
        focus = i == 4
        cv2.rectangle(canvas, (680, y0), (1120, y0 + 38), (115, 88, 22) if focus else (48, 40, 34), -1)
        put(696, y0 + 25, ("> " if focus else "  ") + f"LINE {virtual_top + i:03d}", 0.56)

    # Diagnostic block below virtual list
    sr = arb_res.scroll_result
    sc_state = sr.state.value if sr is not None else arb.scroll.state.value
    l_fix = sr.l_fixed if sr is not None else arb.scroll._l_fixed
    spd = sr.speed_l_per_sec if sr is not None else 0.0
    rearm = sr.rearm_reason if sr is not None else ""
    ctx_ticks = arb.scroll.cfg.sao_menu_ticks if menu_vis else arb.scroll.cfg.desktop_ticks

    y_info = 516
    put(680, y_info, f"PERM: Menu={'VIS' if menu_vis else 'HID'}  AirTouch={'ON' if airtouch_on else 'OFF'}  -> Palm={arb_res.allow_palm_switch} Scroll={arb_res.allow_scroll} ({ctx_ticks}t)", 0.46, (180, 235, 255))
    put(680, y_info + 24, f"WINNER: {arb_res.winner.value:15s}  |  SCROLL: {sc_state:17s}  |  STRAT: {arb.scroll.cfg.recenter_strategy}", 0.46, (255, 220, 140))
    put(680, y_info + 48, f"L={l_fix:5.1f}px  dx={arb_res.dx_l:+.2f}L  dy={arb_res.dy_l:+.2f}L  h_prx={arb_res.horiz_proxy:.2f}  spd={spd:.1f}L/s", 0.46)
    put(680, y_info + 72, f"CD={arb_res.cooldown_remaining_ms:3d}ms  freeze={arb_res.freeze_cursor}  SAO_hit={cursor_on_sao}  inv={arb.scroll.cfg.invert_direction}", 0.46)
    put(680, y_info + 96, f"reason={arb_res.reject_reason or rearm or '-'}", 0.46, (255, 160, 130))
    put(680, y_info + 120, f"stats: palm_w={arb.palm_wins} scroll_w={arb.scroll_wins} ambig={arb.ambiguous_rejects}", 0.46, (170, 220, 190))

    put(16, 578, status_msg[:92], 0.52, (160, 240, 190))
    put(16, 612, "[A] Toggle AirTouch ON/OFF   [B] Strategy A/B   [I] Invert   [R] Reset   [Q/Esc] Quit", 0.50, (190, 210, 240))
    put(16, 644, "[L] Toggle Live Wheel (only active when paired --pad-hwnd)   |   Modifiers block wheel", 0.48, (160, 180, 200))
    return canvas


def main() -> None:
    enable_per_monitor_dpi_awareness()
    parser = argparse.ArgumentParser(description="AirTouch Phase 3 Scroll + Shared Arbiter Diagnostic Lab")
    parser.add_argument("--record", action="store_true", help="Save per-frame diagnostic CSV to reports/")
    parser.add_argument("--pad-hwnd", type=int, default=None, help="Restrict optional live wheel to Scroll Test Pad HWND")
    parser.add_argument("--live-pad", action="store_true", help="Auto-launch paired Scroll Test Pad window")
    parser.add_argument("--strategy", choices=["A", "B"], default="B", help="Recenter strategy: A=fixed CD, B=CD+settle")
    args = parser.parse_args()

    guard = SingleInstanceGuard()
    if not guard.acquire():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, "请先从托盘退出 AirTouch 或关闭其他测试窗口。", "AirTouch Phase 3", 64)
        return

    pad_proc = None
    pad_hwnd = args.pad_hwnd
    if args.live_pad and pad_hwnd is None:
        # Launch paired Scroll Test Pad as independent process
        pad_proc = subprocess.Popen(
            [sys.executable, "-B", "scroll_test_pad.py"],
            cwd=PROJECT_ROOT,
        )

    cfg = load_config()
    camera = LatestFrameCamera(cfg.camera)
    tracker = HandTracker(cfg.tracker, base_dir=PROJECT_ROOT)
    pacer = FixedTimelinePacer(cfg.camera.target_fps)
    menu_watch = SAOMenuVisibilityMonitor()
    injector = Win32MouseInjector()

    arb = PalmDirectionalArbiter(
        palm_cfg=PalmSwitchConfig(shadow_only=True, mirror_x=cfg.airtouch.mirror_x),
        scroll_cfg=ScrollDetectorConfig(
            shadow_only=True,
            mirror_x=cfg.airtouch.mirror_x,
            recenter_strategy=args.strategy,
        ),
        arbiter_cfg=PalmArbiterConfig(recenter_strategy=args.strategy),
    )

    csv_file = None
    csv_writer = None
    if args.record:
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = reports_dir / f"scroll_lab_{stamp}.csv"
        csv_file = csv_path.open("w", encoding="utf-8", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "t_sec", "ts_ms", "menu_vis", "airtouch_on", "cursor_on_sao",
                "winner", "scroll_state", "palm_state", "dx_l", "dy_l", "horiz_proxy",
                "l_fixed", "speed_l_s", "cd_rem_ms", "shadow_ticks", "real_ticks",
                "palm_shadow", "reject_reason",
            ]
        )

    airtouch_on = True
    live_wheel = False
    virtual_top = 135
    up_cnt = down_cnt = palm_en = palm_dis = 0
    last_seq = -1
    ts_ms = 0
    t0 = time.perf_counter()
    status_msg = "Ready (SHADOW ONLY): raise upright open palm (palm or back) & wave up/down or left/right."

    try:
        camera.start()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.imshow(WIN_TITLE, blank)
        while True:
            key = cv2.waitKey(5) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WIN_TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("a"), ord("A")):
                airtouch_on = not airtouch_on
                status_msg = f"Simulated AirTouch -> {'ON' if airtouch_on else 'OFF'}"
            elif key in (ord("b"), ord("B")):
                nxt = "A" if arb.scroll.cfg.recenter_strategy == "B" else "B"
                arb.scroll.cfg.recenter_strategy = nxt
                arb.cfg.recenter_strategy = nxt
                status_msg = f"Recenter strategy switched to {nxt}"
            elif key in (ord("i"), ord("I")):
                arb.scroll.cfg.invert_direction = not arb.scroll.cfg.invert_direction
                status_msg = f"Invert direction -> {arb.scroll.cfg.invert_direction}"
            elif key in (ord("l"), ord("L")):
                if pad_hwnd is not None:
                    live_wheel = not live_wheel
                    arb.scroll.cfg.shadow_only = not live_wheel
                    status_msg = f"Live Wheel (Pad HWND={pad_hwnd}) -> {'ON' if live_wheel else 'OFF'}"
                else:
                    status_msg = "Live wheel requires --pad-hwnd (stays SHADOW ONLY)"
            elif key in (ord("r"), ord("R")):
                arb.reset_candidates(keep_shared_lock=False)
                virtual_top, up_cnt, down_cnt, palm_en, palm_dis = 135, 0, 0, 0, 0
                status_msg = "Reset counters & state."

            if not pacer.should_run(time.perf_counter()):
                continue
            pkt = camera.get_latest(last_seen_seq=last_seq, timeout=0.03)
            if pkt is None:
                continue
            last_seq = pkt.seq
            ts_ms = max(ts_ms + 1, pkt.timestamp_ms)
            tr = tracker.process(pkt.frame_bgr, ts_ms)
            h = tr.target_hand
            obs = AirTouchObservation(
                timestamp_ms=ts_ms,
                landmarks_px=h.landmarks_px if h else None,
                frame_width=pkt.width,
                frame_height=pkt.height,
                world_landmarks=h.world_landmarks if h else None,
                track_id=tr.track_id,
                handedness=(tr.effective_handedness or h.handedness) if h else "",
                hand_swapped=tr.hand_swapped,
                identity_uncertain=tr.identity_uncertain,
                handedness_debouncing=tr.handedness_debouncing,
            )
            menu_vis = menu_watch.is_visible()
            cx, cy = get_cursor_pos()
            root_under = get_root_window_at_point(cx, cy)
            cursor_on_sao = bool(menu_vis and menu_watch.last_hwnd and root_under == menu_watch.last_hwnd)
            mods = _modifiers_down()

            arb_res = arb.step(
                obs,
                menu_visible=menu_vis,
                airtouch_active=airtouch_on,
                modifiers_pressed=mods,
            )

            # Virtual scroll & counters
            if arb_res.shadow_wheel_ticks != 0:
                if arb_res.shadow_wheel_ticks > 0:
                    up_cnt += 1
                    virtual_top = max(1, virtual_top - abs(arb_res.shadow_wheel_ticks) * 3)
                else:
                    down_cnt += 1
                    virtual_top = min(290, virtual_top + abs(arb_res.shadow_wheel_ticks) * 3)
                status_msg = f"SCROLL SHADOW {arb_res.shadow_wheel_ticks:+d}t (menu={menu_vis}, strat={arb.scroll.cfg.recenter_strategy})"

            if arb_res.palm_shadow_event == PalmSwitchEvent.ENABLE_CONTROL:
                palm_en += 1
                airtouch_on = True
                status_msg = "PALM_SWITCH SHADOW -> ENABLE_CONTROL (AirTouch simulated ON)"
            elif arb_res.palm_shadow_event == PalmSwitchEvent.DISABLE_CONTROL:
                palm_dis += 1
                airtouch_on = False
                status_msg = "PALM_SWITCH SHADOW -> DISABLE_CONTROL (AirTouch simulated OFF)"

            # Strictly gated optional live wheel (ONLY when hovering over paired Scroll Test Pad!)
            if live_wheel and arb_res.wheel_ticks != 0 and pad_hwnd is not None and not mods:
                if root_under == pad_hwnd:
                    res_w = injector.wheel(arb_res.wheel_ticks)
                    status_msg = f"LIVE WHEEL -> PAD ({arb_res.wheel_ticks:+d}t, ok={res_w.ok})"
                else:
                    status_msg = f"LIVE WHEEL BLOCKED (cursor outside pad HWND={pad_hwnd})"

            if csv_writer is not None:
                sr = arb_res.scroll_result
                csv_writer.writerow(
                    [
                        f"{time.perf_counter() - t0:.3f}",
                        ts_ms,
                        int(menu_vis),
                        int(airtouch_on),
                        int(cursor_on_sao),
                        arb_res.winner.value,
                        sr.state.value if sr else arb.scroll.state.value,
                        arb.palm.state.name,
                        f"{arb_res.dx_l:.3f}",
                        f"{arb_res.dy_l:.3f}",
                        f"{arb_res.horiz_proxy:.3f}",
                        f"{(sr.l_fixed if sr else arb.scroll._l_fixed):.1f}",
                        f"{(sr.speed_l_per_sec if sr else 0.0):.2f}",
                        arb_res.cooldown_remaining_ms,
                        arb_res.shadow_wheel_ticks,
                        arb_res.wheel_ticks,
                        arb_res.palm_shadow_event.value,
                        arb_res.reject_reason,
                    ]
                )

            hud = _draw_hud(
                pkt.frame_bgr,
                hand=h,
                arb=arb,
                arb_res=arb_res,
                menu_vis=menu_vis,
                airtouch_on=airtouch_on,
                live_wheel=live_wheel,
                cursor_on_sao=cursor_on_sao,
                virtual_top=virtual_top,
                up_cnt=up_cnt,
                down_cnt=down_cnt,
                palm_en=palm_en,
                palm_dis=palm_dis,
                status_msg=status_msg,
            )
            cv2.imshow(WIN_TITLE, hud)
    finally:
        if csv_file is not None:
            csv_file.close()
        if pad_proc is not None and pad_proc.poll() is None:
            pad_proc.terminate()
        camera.stop()
        tracker.close()
        cv2.destroyAllWindows()
        guard.release()


if __name__ == "__main__":
    main()
