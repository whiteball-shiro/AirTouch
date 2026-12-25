"""Interactive 4-Arm Ring-Finger Ablation Study Runner (Shadow Mode: A / B / C / D).

Runs Arms A, B, C, D in parallel on identical MediaPipe landmarks & trajectory rules.
Only ONE primary arm (default A, switchable via [P]) may send Alt+S when in LIVE mode.

Hotkeys in window:
  [1] 自然双指下划   [2] 快速下划   [3] 三指下划   [4] 张手下划   [5] 剪刀手下划
  [L] 切换 DRY RUN / LIVE (仅主臂发键)
  [P] 切换主臂 (A -> B -> C -> D)
  [E] 立即输出并保存汇总报告 (reports/ablation_report_*.md)
  [R] 重载 config.json
  [M] 切换镜像预览    [Space] 暂停/恢复    [Q/Esc] 保存报告并退出
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import math
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.ablation import (
    ABLATION_ARMS,
    ABLATION_SCENARIOS,
    AblationCoordinator,
    ActionEpisodeRecord,
)
from src.action import WinSendInputHotkeyAction, get_foreground_window_info
from src.camera import FixedTimelinePacer, LatestFrameCamera
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.debug_view import STATE_COLORS_BGR, _load_font
from src.hand_tracker import HAND_CONNECTIONS, HandTracker, TrackingResult
from src.single_instance import SingleInstanceGuard, show_already_running_dialog
from src.state_machine import FrameObservation, StepResult


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)


def _fmt_f(val: float) -> str:
    return f"{val:.2f}" if math.isfinite(val) else "N/A"


class AblationHUDRenderer:
    PANEL_WIDTH = 470

    def __init__(self) -> None:
        self._font_title = _load_font(16)
        self._font_md = _load_font(13)
        self._font_sm = _load_font(12)

    def _map_pt(self, x: float, y: float, width: int, mirror: bool) -> tuple[int, int]:
        px = (width - 1 - x) if mirror else x
        return int(round(px)), int(round(y))

    def render(
        self,
        frame_bgr: np.ndarray | None,
        tracking: TrackingResult | None,
        arm_results: dict[str, StepResult] | None,
        coord: AblationCoordinator,
        *,
        dry_run: bool,
        paused: bool,
        mirror_preview: bool,
        raw_fps: float,
        emit_fps: float,
        infer_fps: float,
        last_episode_text: str,
        toast_text: str,
        flash_until: float,
    ) -> np.ndarray:
        if frame_bgr is None:
            cam = np.zeros((480, 640, 3), dtype=np.uint8)
            cam[:] = (28, 30, 36)
        else:
            cam = cv2.flip(frame_bgr, 1) if mirror_preview else frame_bgr.copy()

        h, w = cam.shape[:2]

        # Draw target hand skeleton
        if tracking is not None and tracking.all_hands:
            for hand in tracking.all_hands:
                is_target = hand is tracking.target_hand
                bone_c = (0, 230, 255) if is_target else (110, 110, 120)
                pts = [
                    self._map_pt(hand.landmarks_px[i, 0], hand.landmarks_px[i, 1], w, mirror_preview)
                    for i in range(21)
                ]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(cam, pts[a], pts[b], bone_c, 2 if is_target else 1, cv2.LINE_AA)
                if is_target:
                    cv2.line(cam, pts[0], pts[9], (255, 200, 0), 2, cv2.LINE_AA)
                    # Highlight ring finger (13-14-15-16) in orange so occlusion is visible
                    for a, b in ((13, 14), (14, 15), (15, 16)):
                        cv2.line(cam, pts[a], pts[b], (0, 165, 255), 3, cv2.LINE_AA)
                    for idx in (8, 12, 16, 20):
                        c = (0, 255, 140) if idx in (8, 12) else (0, 165, 255)
                        cv2.circle(cam, pts[idx], 5, c, -1, cv2.LINE_AA)

        # Draw primary arm trajectory
        if arm_results is not None:
            p_res = arm_results[coord.primary_arm]
            sc = STATE_COLORS_BGR.get(p_res.state, (200, 200, 200))
            if len(p_res.trajectory) >= 2:
                mapped = [self._map_pt(x, y, w, mirror_preview) for x, y in p_res.trajectory[-45:]]
                for i in range(1, len(mapped)):
                    cv2.line(cam, mapped[i - 1], mapped[i], sc, 3, cv2.LINE_AA)
            if p_res.metrics is not None:
                p_pt = self._map_pt(float(p_res.metrics.point_p[0]), float(p_res.metrics.point_p[1]), w, mirror_preview)
                cv2.circle(cam, p_pt, 6, (0, 120, 255), -1, cv2.LINE_AA)

        if time.perf_counter() < flash_until:
            cv2.rectangle(cam, (3, 3), (w - 4, h - 4), (0, 255, 90), 5)

        panel = self._render_panel(
            h, arm_results, coord,
            dry_run=dry_run, paused=paused,
            raw_fps=raw_fps, emit_fps=emit_fps, infer_fps=infer_fps,
            last_episode_text=last_episode_text, toast_text=toast_text,
        )
        return np.hstack([cam, panel])

    def _render_panel(
        self,
        height: int,
        arm_results: dict[str, StepResult] | None,
        coord: AblationCoordinator,
        *,
        dry_run: bool,
        paused: bool,
        raw_fps: float,
        emit_fps: float,
        infer_fps: float,
        last_episode_text: str,
        toast_text: str,
    ) -> np.ndarray:
        pw = self.PANEL_WIDTH
        img = Image.new("RGB", (pw, height), (22, 25, 32))
        draw = ImageDraw.Draw(img)

        y = 8
        badge_bg = (45, 95, 155) if dry_run else (185, 50, 45)
        mode_s = "DRY RUN" if dry_run else f"LIVE (仅主臂 {coord.primary_arm} 发键)"
        draw.rectangle([(10, y), (pw - 10, y + 24)], fill=badge_bg)
        draw.text((16, y + 3), f"无名指四组消融实验 | {mode_s}", fill=(255, 255, 255), font=self._font_md)
        y += 30

        # Active scenario bar
        sc_stats = coord.stats[coord.current_scenario]
        n_ep = sc_stats["A"].episodes
        draw.text(
            (10, y),
            f"当前场景: 【{coord.current_scenario}】 (已记录 {n_ep} 次动作) | FPS {raw_fps:.0f}/{emit_fps:.0f}/{infer_fps:.0f}",
            fill=(255, 225, 110),
            font=self._font_sm,
        )
        y += 19

        # Live finger geometry metrics (same for all 4 arms)
        m = arm_results["A"].metrics if arm_results else None
        if m is not None:
            draw.text(
                (10, y),
                f"无名指: 投影比={_fmt_f(m.ring_proj_ratio)} | 夹角={m.ring_angle_deg:.0f}° | 距比={m.ring_tip_to_palm_ratio:.2f}",
                fill=(255, 185, 100),
                font=self._font_sm,
            )
            y += 17
            draw.text(
                (10, y),
                f"基准 e_ref={m.e_ref_ratio:.2f}L({'OK' if m.ref_proj_valid else 'NO'}) | 小指={_fmt_f(m.pinky_proj_ratio)} | 张开={m.spread_ratio:.2f}",
                fill=(165, 220, 255),
                font=self._font_sm,
            )
            y += 19
        else:
            draw.text((10, y), "等待举起右手（橙色骨骼 = 无名指）...", fill=(150, 155, 165), font=self._font_sm)
            y += 36

        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # 4-Arm live comparison table
        draw.text((10, y), "分组       当场景通过   仅环指败  当前状态 / 当帧判定", fill=(180, 190, 210), font=self._font_sm)
        y += 18

        for arm_id, _policy, desc in ABLATION_ARMS:
            st = sc_stats[arm_id]
            res = arm_results[arm_id] if arm_results else None
            is_pri = arm_id == coord.primary_arm
            prefix = f"*{arm_id}" if is_pri else f" {arm_id}"

            if res is None:
                live_s = "待机"
                row_color = (180, 185, 195)
            else:
                am = res.metrics
                if am is None:
                    live_s = f"{res.state.value} / 无手"
                    row_color = (160, 165, 175)
                elif am.pose_valid:
                    live_s = f"{res.state.value} / [OK]"
                    row_color = (115, 245, 150)
                else:
                    tag = "(仅环)" if am.ring_only_fail else ""
                    live_s = f"{res.state.value} / {am.rejection_reason}{tag}"
                    row_color = (255, 145, 125) if am.ring_only_fail else (235, 190, 130)

            rate_s = f"{st.passes}/{st.episodes}" if st.episodes > 0 else "0/0"
            line = f"{prefix} {desc[3:9]:<6} {rate_s:>6}     {st.ring_only_fails:>3}次    {live_s}"
            if len(line) > 54:
                line = line[:53] + "…"
            draw.text((10, y), line, fill=row_color, font=self._font_sm)
            y += 22

        y += 4
        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # Cumulative summary across all 5 scenarios
        draw.text((10, y), "各场景动作计数 (A / B / C / D 通过数):", fill=(185, 200, 225), font=self._font_sm)
        y += 17
        for key_num, sc_name, sc_type in ABLATION_SCENARIOS:
            sm_map = coord.stats[sc_name]
            n = sm_map["A"].episodes
            mark = "▶" if sc_name == coord.current_scenario else " "
            sc_c = (255, 235, 130) if sc_name == coord.current_scenario else (180, 190, 205)
            a, b, c, d = sm_map["A"].passes, sm_map["B"].passes, sm_map["C"].passes, sm_map["D"].passes
            draw.text(
                (10, y),
                f"{mark}[{key_num}] {sc_name:<6} (n={n:>2}): A={a:<2} B={b:<2} C={c:<2} D={d:<2}",
                fill=sc_c,
                font=self._font_sm,
            )
            y += 17

        y += 4
        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        if last_episode_text:
            txt = last_episode_text[:55]
            draw.text((10, y), txt, fill=(140, 235, 210), font=self._font_sm)
            y += 17
        if toast_text:
            draw.text((10, y), f"提示: {toast_text[:48]}", fill=(255, 235, 120), font=self._font_sm)
            y += 17

        # Footer hotkeys
        fy = max(y + 4, height - 56)
        draw.line([(10, fy - 3), (pw - 10, fy - 3)], fill=(55, 62, 76), width=1)
        for line in (
            "[1]自然双指 [2]快速 [3]三指 [4]张手 [5]剪刀手",
            "[P]切主臂(A/B/C/D) [L]DryRun/Live [E]导出报告",
            "[Space]暂停 [R]重载 [M]镜像 [Q/Esc]保存并退出",
        ):
            draw.text((10, fy), line, fill=(155, 165, 180), font=self._font_sm)
            fy += 17

        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def save_report(coord: AblationCoordinator) -> Path:
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = reports_dir / f"ablation_report_{ts}.md"
    report = coord.build_markdown_report()
    out_path.write_text(report, encoding="utf-8")
    print("\n" + "=" * 72 + "\n" + report + "\n" + "=" * 72 + "\n", flush=True)
    _log(f"已导出消融实验报告: {out_path}")
    return out_path


def run_ablation(config_path: Path, *, primary_arm: str = "A") -> int:
    guard = SingleInstanceGuard()
    if not guard.acquire():
        _log("检测到另一个 MenuCall 实例正在运行，请先退出后再启动消融实验。")
        show_already_running_dialog()
        return 0

    try:
        cfg = load_config(config_path)
        tracker = HandTracker(cfg.tracker, base_dir=PROJECT_ROOT)
        coord = AblationCoordinator(
            cfg.gesture,
            cfg.state_machine,
            same_hand_max_jump_scale=cfg.tracker.same_hand_max_jump_scale,
            primary_arm=primary_arm,
        )
        dispatcher = WinSendInputHotkeyAction(cfg.action)
        renderer = AblationHUDRenderer()
        infer_pacer = FixedTimelinePacer(cfg.camera.target_fps if cfg.camera.capture_pace_mode == "native" else 0)
        camera = LatestFrameCamera(cfg.camera)
        camera.start()

        window_name = "MenuCall v1.1 - 4-Arm Ring Ablation (A/B/C/D)"
        dry_run = True
        paused = False
        mirror = cfg.debug_view.mirror_preview
        last_seq = -1
        last_ts_ms = 0
        last_fg_hwnd, _ = get_foreground_window_info()
        infer_times: deque[float] = deque(maxlen=60)
        infer_fps = 0.0
        last_ep_text = ""
        toast_text = ""
        toast_until = 0.0
        flash_until = 0.0

        last_frame = None
        last_tracking = None
        last_arms = None

        _log(f"四组无名指消融实验已启动 | 主臂={coord.primary_arm} | 默认场景=【{coord.current_scenario}】 | DRY_RUN")

        def set_toast(msg: str) -> None:
            nonlocal toast_text, toast_until
            toast_text = msg
            toast_until = time.perf_counter() + 2.5
            _log(msg)

        try:
            while True:
                now_perf = time.perf_counter()
                if cfg.action.reset_on_foreground_change:
                    fg_hwnd, _ = get_foreground_window_info()
                    if fg_hwnd != last_fg_hwnd:
                        last_fg_hwnd = fg_hwnd
                        if not paused:
                            coord.reset_all("前台窗口切换", now_ms=last_ts_ms)
                            tracker.reset_tracking()

                if not paused:
                    pkt = camera.get_latest(last_seen_seq=last_seq, timeout=0.04)
                    if pkt is not None and infer_pacer.should_run(time.perf_counter()):
                        last_seq = pkt.seq
                        last_frame = pkt.frame_bgr
                        tr = tracker.process(pkt.frame_bgr, pkt.timestamp_ms)
                        last_tracking = tr
                        last_ts_ms = tr.timestamp_ms
                        target = tr.target_hand

                        obs = FrameObservation(
                            timestamp_ms=tr.timestamp_ms,
                            landmarks_px=target.landmarks_px if target is not None else None,
                            world_landmarks=target.world_landmarks if target is not None else None,
                            handedness=target.handedness if target is not None else "",
                            handedness_score=target.handedness_score if target is not None else 0.0,
                            track_id=tr.track_id,
                            hand_swapped=tr.hand_swapped,
                            identity_uncertain=tr.identity_uncertain,
                            tracker_note=tr.status_note,
                            capture_ns=pkt.capture_ns,
                        )
                        arm_res, pri_trig, ep_rec = coord.step(obs)
                        last_arms = arm_res

                        if any(r.trigger is not None for r in arm_res.values()):
                            flash_until = time.perf_counter() + 0.35

                        if pri_trig is not None:
                            d_res = dispatcher.dispatch(pri_trig.action_id, dry_run=dry_run)
                            if d_res.sent:
                                last_fg_hwnd, _ = get_foreground_window_info()
                            _log(f"PRIMARY[{coord.primary_arm}] TRIGGER id={pri_trig.action_id} sent={d_res.sent} {d_res.reason}")

                        if ep_rec is not None:
                            line = coord.format_episode_line(ep_rec)
                            last_ep_text = line
                            _log(line)

                        t_done = time.perf_counter()
                        infer_times.append(t_done)
                        if len(infer_times) >= 2:
                            span = infer_times[-1] - infer_times[0]
                            if span > 1e-6:
                                infer_fps = (len(infer_times) - 1) / span
                    elif pkt is not None:
                        time.sleep(0.004)
                else:
                    time.sleep(0.04)

                img = renderer.render(
                    last_frame,
                    last_tracking,
                    last_arms,
                    coord,
                    dry_run=dry_run,
                    paused=paused,
                    mirror_preview=mirror,
                    raw_fps=camera.raw_fps,
                    emit_fps=camera.emit_fps,
                    infer_fps=infer_fps,
                    last_episode_text=last_ep_text,
                    toast_text=toast_text if now_perf < toast_until else "",
                    flash_until=flash_until,
                )
                cv2.imshow(window_name, img)
                key = cv2.waitKey(1) & 0xFF
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                    k_str = chr(key)
                    for kn, sc_name, _ in ABLATION_SCENARIOS:
                        if kn == k_str:
                            coord.flush_open_episode()
                            coord.set_scenario(sc_name)
                            set_toast(f"切换测试场景: 【{sc_name}】")
                            break
                elif key in (ord("p"), ord("P")):
                    nxt = coord.cycle_primary_arm()
                    set_toast(f"主臂已切换为: {nxt}")
                elif key in (ord("l"), ord("L")):
                    dry_run = not dry_run
                    coord.reset_all("切换模式", now_ms=last_ts_ms)
                    set_toast(f"模式切换为: {'LIVE(仅主臂发键)' if not dry_run else 'DRY RUN'}")
                elif key in (ord("e"), ord("E")):
                    coord.flush_open_episode()
                    save_report(coord)
                    set_toast("报告已导出至 reports/ 与终端")
                elif key in (ord("r"), ord("R")):
                    new_cfg = load_config(config_path)
                    coord.reload_config(new_cfg.gesture, new_cfg.state_machine, last_ts_ms)
                    set_toast("已重载 config.json")
                elif key in (ord("m"), ord("M")):
                    mirror = not mirror
                    set_toast(f"镜像预览: {'开' if mirror else '关'}")
                elif key == ord(" "):
                    paused = not paused
                    if paused:
                        camera.stop()
                        coord.reset_all("已暂停", now_ms=last_ts_ms)
                        set_toast("已暂停并释放摄像头")
                    else:
                        last_seq = -1
                        camera.start()
                        coord.reset_all("恢复采集", now_ms=last_ts_ms)
                        set_toast("已恢复采集")
        finally:
            coord.flush_open_episode()
            if coord.episodes:
                save_report(coord)
            camera.stop()
            tracker.close()
            cv2.destroyAllWindows()
    finally:
        guard.release()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MenuCall v1.1 4-Arm Ring-Finger Ablation Study")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--primary", default="A", choices=("A", "B", "C", "D"))
    args = parser.parse_args()
    return run_ablation(Path(args.config), primary_arm=args.primary)


if __name__ == "__main__":
    sys.exit(main())
