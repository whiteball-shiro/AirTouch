"""MenuCall v1.2 Experiment 1 & 2 Shadow Runner: Arm A (v1.1) vs Arm B (严进随便出).

Implements Xilu's approved experimental plan:
- Both arms share identical MediaPipe landmarks, identical strict Arm-D entry stance,
  identical 30/30/24 FPS pipeline, and identical timing parameters in Round 1
  (only the tracking constraint differs: standard vs free_exit).
- Arm B (free_exit) releases fine finger pose constraints during TRACKING while keeping:
  same-hand continuity, locked L_fixed, time-aware single-frame anomaly freeze,
  cumulative 0.20L reversal tolerance, 0.70L down / <=60% lateral, timeout, cooldown & release.
- Observation-only multi-anchor & boundary telemetry (NEVER vetoes):
  P_tip = (P8+P12)/2, P_mcp = (P5+P9+P13+P17)/4, P_wrist = P0, L_fixed,
  start_bottom_margin_px, last_bottom_margin_px, near_edge_clip, anomaly_frames_frozen.
- Only ONE primary arm (default B, toggleable via [P]) may dispatch Alt+S in LIVE mode.
- Supports BOTH keyboard shortcuts AND direct mouse clicks on HUD scenario buttons (IME-safe!).
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw

from src.action import WinSendInputHotkeyAction, get_foreground_window_info
from src.camera import FixedTimelinePacer, LatestFrameCamera
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.debug_view import STATE_COLORS_BGR, _load_font
from src.hand_tracker import HAND_CONNECTIONS, HandTracker, TrackingResult
from src.single_instance import SingleInstanceGuard, show_already_running_dialog
from src.state_machine import (
    FrameObservation,
    MotionTelemetry,
    StepResult,
    SwipeState,
    SwipeStateMachine,
)


SCENARIOS: tuple[tuple[str, str], ...] = (
    ("1", "前倾近距"),
    ("2", "正常坐姿"),
    ("3", "靠背远距"),
    ("4", "负例/办公"),
)


@dataclass
class ArmScenarioStats:
    ready_entries: int = 0
    triggers: int = 0
    edge_clips: int = 0
    anomaly_freezes: int = 0
    cancel_reasons: Counter[str] = field(default_factory=Counter)
    l_fixed_samples: list[float] = field(default_factory=list)
    dy_tip_ratios: list[float] = field(default_factory=list)
    dy_mcp_ratios: list[float] = field(default_factory=list)
    dy_wrist_ratios: list[float] = field(default_factory=list)
    start_margins_px: list[float] = field(default_factory=list)

    @property
    def post_ready_rate(self) -> float:
        return (self.triggers / self.ready_entries) if self.ready_entries > 0 else 0.0


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)


def _med(vals: list[float]) -> str:
    return f"{float(np.median(vals)):.2f}" if vals else "-"


def build_report(
    stats: dict[str, dict[str, ArmScenarioStats]],
    *,
    timing_label: str,
) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        f"# MenuCall v1.2「严进随便出」A/B 对照实验报告 ({now_str})",
        "",
        f"- **A 组 (`standard`)**：v1.1 现行版本（严格起手 + 跟踪期保留手指姿态约束）",
        f"- **B 组 (`free_exit`)**：严进随便出（严格起手 + 跟踪期解除手指姿态约束 + 单帧异常暂冻）",
        f"- **时间窗口配置**：{timing_label}",
        "",
        "## 各坐姿 / 场景对照表（起手后触发率 = 触发数 / 进入就绪数）",
        "",
        "| 场景 | A 起手→触发 (触发率) | B 起手→触发 (触发率) | B 净增量 | 疑底边截断(A/B) | B 异常暂冻帧 | 中位 L(px) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for _, sc in SCENARIOS:
        sa = stats[sc]["A"]
        sb = stats[sc]["B"]
        if sa.ready_entries == 0 and sb.ready_entries == 0:
            lines.append(f"| {sc} | 0→0 (-) | 0→0 (-) | 0 | 0/0 | 0 | - |")
            continue
        delta = sb.triggers - sa.triggers
        delta_s = f"+{delta}" if delta > 0 else str(delta)
        l_med = f"{float(np.median(sb.l_fixed_samples)):.1f}" if sb.l_fixed_samples else "-"
        lines.append(
            f"| {sc} | {sa.ready_entries}→{sa.triggers} ({sa.post_ready_rate*100:.0f}%) | "
            f"{sb.ready_entries}→{sb.triggers} ({sb.post_ready_rate*100:.0f}%) | "
            f"{delta_s} | {sa.edge_clips}/{sb.edge_clips} | {sb.anomaly_freezes} | {l_med} |"
        )

    lines.extend(["", "## 三锚点纯观测分布（B 组触发样本中位数，单位 L_fixed）", ""])
    lines.append("| 场景 | 样本数 | dy_tip (双指尖) | dy_mcp (掌指关节) | dy_wrist (手腕) | 起手距底边中位(px) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for _, sc in SCENARIOS:
        sb = stats[sc]["B"]
        n = len(sb.dy_tip_ratios)
        if n == 0:
            continue
        lines.append(
            f"| {sc} | {n} | {_med(sb.dy_tip_ratios)}L | {_med(sb.dy_mcp_ratios)}L | "
            f"{_med(sb.dy_wrist_ratios)}L | {_med(sb.start_margins_px)} |"
        )

    lines.extend(["", "## 起手后取消原因分布", ""])
    for _, sc in SCENARIOS:
        sa = stats[sc]["A"]
        sb = stats[sc]["B"]
        if sa.ready_entries == 0 and sb.ready_entries == 0:
            continue
        ra = ", ".join(f"{k}×{v}" for k, v in sa.cancel_reasons.most_common(5)) or "无"
        rb = ", ".join(f"{k}×{v}" for k, v in sb.cancel_reasons.most_common(5)) or "无"
        lines.append(f"- **{sc}**：")
        lines.append(f"  - A 组取消：{ra}")
        lines.append(f"  - B 组取消：{rb}")

    return "\n".join(lines)


class V12HUDRenderer:
    PANEL_WIDTH = 470
    CAM_WIDTH = 640

    def __init__(self) -> None:
        self._font_md = _load_font(13)
        self._font_sm = _load_font(12)
        # Hitboxes in full combined-image coordinates: (x1, y1, x2, y2, action_tag)
        self.buttons: list[tuple[int, int, int, int, str]] = []

    def _map_pt(self, x: float, y: float, width: int, mirror: bool) -> tuple[int, int]:
        px = (width - 1 - x) if mirror else x
        return int(round(px)), int(round(y))

    def hit_test(self, x: int, y: int) -> str | None:
        for x1, y1, x2, y2, tag in self.buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                return tag
        return None

    def render(
        self,
        frame_bgr: np.ndarray | None,
        tracking: TrackingResult | None,
        res_a: StepResult | None,
        res_b: StepResult | None,
        stats: dict[str, dict[str, ArmScenarioStats]],
        *,
        scenario: str,
        primary_arm: str,
        dry_run: bool,
        paused: bool,
        mirror: bool,
        timing_label: str,
        raw_fps: float,
        emit_fps: float,
        infer_fps: float,
        last_telem_line: str,
        toast_text: str,
        flash_until: float,
    ) -> np.ndarray:
        if frame_bgr is None:
            cam = np.zeros((480, 640, 3), dtype=np.uint8)
            cam[:] = (28, 30, 36)
        else:
            cam = cv2.flip(frame_bgr, 1) if mirror else frame_bgr.copy()

        h, w = cam.shape[:2]

        # Draw target hand skeleton + 3 anchor dots (P_tip orange, P_mcp cyan, P_wrist yellow)
        if tracking is not None and tracking.all_hands:
            for hand in tracking.all_hands:
                is_target = hand is tracking.target_hand
                bone_c = (0, 230, 255) if is_target else (110, 110, 120)
                pts = [
                    self._map_pt(hand.landmarks_px[i, 0], hand.landmarks_px[i, 1], w, mirror)
                    for i in range(21)
                ]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(cam, pts[a], pts[b], bone_c, 2 if is_target else 1, cv2.LINE_AA)
                if is_target:
                    cv2.line(cam, pts[0], pts[9], (255, 200, 0), 2, cv2.LINE_AA)

        # Draw primary arm trajectory + 3 observation anchors
        pri_res = res_b if primary_arm == "B" else res_a
        if pri_res is not None:
            sc_c = STATE_COLORS_BGR.get(pri_res.state, (200, 200, 200))
            if len(pri_res.trajectory) >= 2:
                mapped = [self._map_pt(x, y, w, mirror) for x, y in pri_res.trajectory[-45:]]
                for i in range(1, len(mapped)):
                    cv2.line(cam, mapped[i - 1], mapped[i], sc_c, 3, cv2.LINE_AA)
            if pri_res.metrics is not None:
                m = pri_res.metrics
                p_tip = self._map_pt(float(m.point_p[0]), float(m.point_p[1]), w, mirror)
                p_mcp = self._map_pt(float(m.point_mcp[0]), float(m.point_mcp[1]), w, mirror)
                p_wri = self._map_pt(float(m.point_wrist[0]), float(m.point_wrist[1]), w, mirror)
                cv2.circle(cam, p_tip, 6, (0, 140, 255), -1, cv2.LINE_AA)
                cv2.circle(cam, p_mcp, 5, (255, 230, 60), -1, cv2.LINE_AA)
                cv2.circle(cam, p_wri, 5, (80, 255, 160), -1, cv2.LINE_AA)

        if time.perf_counter() < flash_until:
            cv2.rectangle(cam, (3, 3), (w - 4, h - 4), (0, 255, 90), 5)

        panel = self._render_panel(
            h, w, res_a, res_b, stats,
            scenario=scenario, primary_arm=primary_arm,
            dry_run=dry_run, paused=paused, timing_label=timing_label,
            raw_fps=raw_fps, emit_fps=emit_fps, infer_fps=infer_fps,
            last_telem_line=last_telem_line, toast_text=toast_text,
        )
        return np.hstack([cam, panel])

    def _render_panel(
        self,
        height: int,
        cam_w: int,
        res_a: StepResult | None,
        res_b: StepResult | None,
        stats: dict[str, dict[str, ArmScenarioStats]],
        *,
        scenario: str,
        primary_arm: str,
        dry_run: bool,
        paused: bool,
        timing_label: str,
        raw_fps: float,
        emit_fps: float,
        infer_fps: float,
        last_telem_line: str,
        toast_text: str,
    ) -> np.ndarray:
        pw = self.PANEL_WIDTH
        img = Image.new("RGB", (pw, height), (22, 25, 32))
        draw = ImageDraw.Draw(img)
        self.buttons.clear()

        y = 8
        bg = (45, 95, 155) if dry_run else (185, 50, 45)
        mode_s = f"DRY RUN | 主臂:{primary_arm}" if dry_run else f"LIVE (仅主臂 {primary_arm} 发 Alt+S)"
        draw.rectangle([(10, y), (pw - 10, y + 24)], fill=bg)
        draw.text((16, y + 3), f"v1.2 严进随便出 Shadow 对照 | {mode_s}", fill=(255, 255, 255), font=self._font_md)
        y += 30

        # Clickable scenario buttons (IME-proof!)
        bx = 10
        btn_w = 108
        for knum, sc_name in SCENARIOS:
            active = sc_name == scenario
            fill_c = (45, 130, 95) if active else (46, 52, 66)
            draw.rectangle([(bx, y), (bx + btn_w, y + 24)], fill=fill_c, outline=(120, 140, 175) if active else (70, 78, 95))
            draw.text((bx + 6, y + 4), f"[{knum}] {sc_name}", fill=(255, 255, 255), font=self._font_sm)
            self.buttons.append((cam_w + bx, y, cam_w + bx + btn_w, y + 24, f"sc:{sc_name}"))
            bx += btn_w + 6
        y += 30

        draw.text(
            (10, y),
            f"FPS 原始:{raw_fps:.0f} 发布:{emit_fps:.0f} 推理:{infer_fps:.0f} | 窗口:{timing_label}",
            fill=(175, 215, 245),
            font=self._font_sm,
        )
        y += 19
        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # Live A vs B comparison
        cur_sc = stats[scenario]
        for arm_id, title, res in (
            ("A", "A: v1.1 现行跟踪", res_a),
            ("B", "B: 严进随便出   ", res_b),
        ):
            st = cur_sc[arm_id]
            mark = "*" if arm_id == primary_arm else " "
            state_s = res.state.value if res else "待机"
            if res and res.frozen:
                state_s += "[冻]"
            rej = (res.last_rejection_reason if res else "") or "无"
            rate_s = f"{st.triggers}/{st.ready_entries} ({st.post_ready_rate*100:.0f}%)" if st.ready_entries else "0/0 (-)"
            color = (120, 245, 165) if arm_id == "B" else (180, 215, 255)
            draw.text((10, y), f"{mark}{title} | 本场景就绪→触发: {rate_s}", fill=color, font=self._font_md)
            y += 19
            draw.text(
                (16, y),
                f"状态:{state_s} | 截断:{st.edge_clips} | 暂冻:{st.anomaly_freezes} | 拒:{rej[:18]}",
                fill=(210, 215, 225),
                font=self._font_sm,
            )
            y += 20

        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # Live 3-anchor telemetry (observation only)
        ref_res = res_b or res_a
        if ref_res is not None:
            t = ref_res.telemetry
            l_val = ref_res.fixed_scale_l or (ref_res.metrics.palm_scale_px if ref_res.metrics else 0.0)
            draw.text(
                (10, y),
                f"三锚点观测 (L={l_val:.0f}px | 距底边 {t.last_bottom_margin_px:.0f}px):",
                fill=(255, 225, 120),
                font=self._font_sm,
            )
            y += 17
            draw.text(
                (10, y),
                f"  P_tip:{t.dy_tip_ratio:+.2f}L  P_mcp:{t.dy_mcp_ratio:+.2f}L  P_wrist:{t.dy_wrist_ratio:+.2f}L",
                fill=(235, 240, 248),
                font=self._font_sm,
            )
            y += 19

        # Summary across all 4 scenarios
        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6
        draw.text((10, y), "全场景累计 (就绪→触发):", fill=(185, 200, 225), font=self._font_sm)
        y += 17
        for _, sc_name in SCENARIOS:
            sa = stats[sc_name]["A"]
            sb = stats[sc_name]["B"]
            c = (255, 235, 130) if sc_name == scenario else (180, 190, 205)
            mark = "▶" if sc_name == scenario else " "
            draw.text(
                (10, y),
                f"{mark}{sc_name:<5} | A: {sa.ready_entries:>2}→{sa.triggers:<2} ({sa.post_ready_rate*100:3.0f}%) | B: {sb.ready_entries:>2}→{sb.triggers:<2} ({sb.post_ready_rate*100:3.0f}%)",
                fill=c,
                font=self._font_sm,
            )
            y += 17

        y += 4
        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        if last_telem_line:
            draw.text((10, y), last_telem_line[:56], fill=(140, 235, 210), font=self._font_sm)
            y += 17
        if toast_text:
            draw.text((10, y), f"提示: {toast_text[:50]}", fill=(255, 235, 120), font=self._font_sm)
            y += 17

        # Action buttons row (clickable, IME-proof!)
        by = height - 62
        ctrl_btns = [
            ("切LIVE/DRY", "toggle_live", 104),
            ("切主臂A/B", "toggle_pri", 94),
            ("切时间窗T", "toggle_timing", 94),
            ("导出报告E", "export", 86),
            ("退出Q", "quit", 56),
        ]
        bx = 10
        for label, tag, bw in ctrl_btns:
            draw.rectangle([(bx, by), (bx + bw, by + 24)], fill=(55, 64, 82), outline=(95, 110, 138))
            draw.text((bx + 6, by + 4), label, fill=(240, 245, 255), font=self._font_sm)
            self.buttons.append((cam_w + bx, by, cam_w + bx + bw, by + 24, tag))
            bx += bw + 4

        draw.text(
            (10, height - 30),
            "可直接鼠标点上方按钮切换场景与模式（不受中文输入法影响）| 橙=指尖 青=掌指 绿=手腕",
            fill=(150, 160, 178),
            font=self._font_sm,
        )
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def run_v12_experiment(config_path: Path, *, primary_arm: str = "B") -> int:
    guard = SingleInstanceGuard()
    if not guard.acquire():
        _log("检测到另一个 MenuCall 实例正在运行，请先退出后再启动实验。")
        show_already_running_dialog()
        return 0

    try:
        cfg = load_config(config_path)
        tracker = HandTracker(cfg.tracker, base_dir=PROJECT_ROOT)

        sm_a = SwipeStateMachine(
            cfg.gesture,
            cfg.state_machine,
            same_hand_max_jump_scale=cfg.tracker.same_hand_max_jump_scale,
            algorithm="dynamic",
            ring_policy=cfg.gesture.ring_policy,
            tracking_mode="standard",
        )
        sm_b = SwipeStateMachine(
            cfg.gesture,
            cfg.state_machine,
            same_hand_max_jump_scale=cfg.tracker.same_hand_max_jump_scale,
            algorithm="dynamic",
            ring_policy=cfg.gesture.ring_policy,
            tracking_mode="free_exit",
        )
        dispatcher = WinSendInputHotkeyAction(cfg.action)
        renderer = V12HUDRenderer()
        infer_pacer = FixedTimelinePacer(cfg.camera.target_fps if cfg.camera.capture_pace_mode == "native" else 0)
        camera = LatestFrameCamera(cfg.camera)
        camera.start()

        stats: dict[str, dict[str, ArmScenarioStats]] = {
            sc: {"A": ArmScenarioStats(), "B": ArmScenarioStats()}
            for _, sc in SCENARIOS
        }

        window_name = "MenuCall v1.2 - A(v1.1) vs B(FreeExit) Shadow Study"
        cv2.namedWindow(window_name)

        pending_clicks: deque[str] = deque()

        def on_mouse(event, x, y, _flags, _param):
            if event == cv2.EVENT_LBUTTONDOWN:
                hit = renderer.hit_test(x, y)
                if hit:
                    pending_clicks.append(hit)

        cv2.setMouseCallback(window_name, on_mouse)

        scenario = "正常坐姿"
        cur_primary = primary_arm if primary_arm in ("A", "B") else "B"
        dry_run = True
        paused = False
        mirror = cfg.debug_view.mirror_preview
        use_round2_timing = False  # False = Round 1 (700ms/2500ms); True = Round 2 (500ms/1500ms)
        base_ready_ms = cfg.state_machine.ready_timeout_ms
        base_track_ms = cfg.state_machine.track_max_ms

        last_seq = -1
        last_ts_ms = 0
        last_fg_hwnd, _ = get_foreground_window_info()
        infer_times: deque[float] = deque(maxlen=60)
        infer_fps = 0.0
        last_telem_line = ""
        toast_text = ""
        toast_until = 0.0
        flash_until = 0.0

        last_frame = None
        last_tracking = None
        last_res_a: StepResult | None = None
        last_res_b: StepResult | None = None

        def set_toast(msg: str) -> None:
            nonlocal toast_text, toast_until
            toast_text = msg
            toast_until = time.perf_counter() + 2.5
            _log(msg)

        def timing_label() -> str:
            return f"就绪{cfg.state_machine.ready_timeout_ms}ms/划动{cfg.state_machine.track_max_ms}ms"

        def save_now() -> Path:
            reports_dir = PROJECT_ROOT / "reports"
            reports_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = reports_dir / f"v12_sword_skill_report_{ts}.md"
            md = build_report(stats, timing_label=timing_label())
            out.write_text(md, encoding="utf-8")
            print("\n" + "=" * 74 + "\n" + md + "\n" + "=" * 74 + "\n", flush=True)
            _log(f"已导出 v1.2 对照报告: {out}")
            return out

        def record_arm_transition(arm_id: str, prev_state: SwipeState, res: StepResult, prev_l: float) -> None:
            nonlocal last_telem_line
            st = stats[scenario][arm_id]
            # Count entry into READY (or fast-start directly PREPARING -> TRACKING / TRIGGERED)
            if prev_state == SwipeState.PREPARING and res.state in (
                SwipeState.READY,
                SwipeState.TRACKING,
                SwipeState.TRIGGERED,
            ):
                st.ready_entries += 1
                if res.fixed_scale_l > 0:
                    st.l_fixed_samples.append(res.fixed_scale_l)

            if res.trigger is not None:
                st.triggers += 1
                tm: MotionTelemetry = res.trigger.telemetry
                st.anomaly_freezes += tm.anomaly_frames_frozen
                st.dy_tip_ratios.append(tm.dy_tip_ratio)
                st.dy_mcp_ratios.append(tm.dy_mcp_ratio)
                st.dy_wrist_ratios.append(tm.dy_wrist_ratio)
                st.start_margins_px.append(tm.start_bottom_margin_px)
                line = (
                    f"TRIG[{arm_id}][{scenario}] L={res.trigger.fixed_scale_l:.0f} "
                    f"tip={tm.dy_tip_ratio:.2f}L mcp={tm.dy_mcp_ratio:.2f}L wri={tm.dy_wrist_ratio:.2f}L "
                    f"dur={res.trigger.duration_ms}ms lat={res.trigger.lateral_ratio*100:.0f}% "
                    f"bot={tm.start_bottom_margin_px:.0f}px frz={tm.anomaly_frames_frozen}"
                )
                last_telem_line = line
                _log(line)
            elif prev_state in (SwipeState.READY, SwipeState.TRACKING) and res.state == SwipeState.WAIT_RELEASE:
                tm = res.telemetry
                st.anomaly_freezes += tm.anomaly_frames_frozen
                if tm.near_edge_clip:
                    st.edge_clips += 1
                reason = res.last_rejection_reason or "未知取消"
                st.cancel_reasons[reason] += 1
                _log(
                    f"CANCEL[{arm_id}][{scenario}] {prev_state.value}->{res.state.value} | "
                    f"reason={reason} | L={prev_l:.0f} tip={tm.dy_tip_ratio:.2f}L "
                    f"mcp={tm.dy_mcp_ratio:.2f}L wri={tm.dy_wrist_ratio:.2f}L "
                    f"last_bot={tm.last_bottom_margin_px:.0f}px clip={tm.near_edge_clip} frz={tm.anomaly_frames_frozen}"
                )

        _log(f"MenuCall v1.2 A/B Shadow 实验已启动 | 主臂={cur_primary} | 场景=【{scenario}】 | {timing_label()}")

        should_exit = False
        try:
            while not should_exit:
                now_perf = time.perf_counter()
                if cfg.action.reset_on_foreground_change:
                    fg_hwnd, _ = get_foreground_window_info()
                    if fg_hwnd != last_fg_hwnd:
                        last_fg_hwnd = fg_hwnd
                        if not paused:
                            sm_a.reset_and_wait_release("前台切换", now_ms=last_ts_ms)
                            sm_b.reset_and_wait_release("前台切换", now_ms=last_ts_ms)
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
                            frame_height=pkt.height,
                        )

                        prev_a, prev_la = sm_a.state, sm_a._fixed_l
                        prev_b, prev_lb = sm_b.state, sm_b._fixed_l

                        res_a = sm_a.step(obs)
                        res_b = sm_b.step(obs)
                        last_res_a = res_a
                        last_res_b = res_b

                        record_arm_transition("A", prev_a, res_a, prev_la)
                        record_arm_transition("B", prev_b, res_b, prev_lb)

                        pri_trig = res_b.trigger if cur_primary == "B" else res_a.trigger
                        if res_a.trigger or res_b.trigger:
                            flash_until = time.perf_counter() + 0.35

                        if pri_trig is not None:
                            d_res = dispatcher.dispatch(pri_trig.action_id, dry_run=dry_run)
                            if d_res.sent:
                                last_fg_hwnd, _ = get_foreground_window_info()
                            e2e = (time.perf_counter_ns() - pri_trig.capture_ns) / 1e6 if pri_trig.capture_ns else d_res.latency_ms
                            _log(f"DISPATCH[{cur_primary}] id={pri_trig.action_id} e2e={e2e:.1f}ms sent={d_res.sent} {d_res.reason}")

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
                    last_res_a,
                    last_res_b,
                    stats,
                    scenario=scenario,
                    primary_arm=cur_primary,
                    dry_run=dry_run,
                    paused=paused,
                    mirror=mirror,
                    timing_label=timing_label(),
                    raw_fps=camera.raw_fps,
                    emit_fps=camera.emit_fps,
                    infer_fps=infer_fps,
                    last_telem_line=last_telem_line,
                    toast_text=toast_text if now_perf < toast_until else "",
                    flash_until=flash_until,
                )
                cv2.imshow(window_name, img)
                key = cv2.waitKey(1) & 0xFF
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break

                # Convert keyboard input into unified action tags
                if key in (ord("q"), ord("Q"), 27):
                    pending_clicks.append("quit")
                elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
                    idx = int(chr(key)) - 1
                    pending_clicks.append(f"sc:{SCENARIOS[idx][1]}")
                elif key in (ord("l"), ord("L")):
                    pending_clicks.append("toggle_live")
                elif key in (ord("p"), ord("P")):
                    pending_clicks.append("toggle_pri")
                elif key in (ord("t"), ord("T")):
                    pending_clicks.append("toggle_timing")
                elif key in (ord("e"), ord("E")):
                    pending_clicks.append("export")
                elif key in (ord("m"), ord("M")):
                    mirror = not mirror
                    set_toast(f"镜像预览: {'开' if mirror else '关'}")
                elif key == ord(" "):
                    paused = not paused
                    if paused:
                        camera.stop()
                        sm_a.reset_and_wait_release("暂停", now_ms=last_ts_ms)
                        sm_b.reset_and_wait_release("暂停", now_ms=last_ts_ms)
                        set_toast("已暂停并释放摄像头")
                    else:
                        last_seq = -1
                        camera.start()
                        sm_a.reset_and_wait_release("恢复", now_ms=last_ts_ms)
                        sm_b.reset_and_wait_release("恢复", now_ms=last_ts_ms)
                        set_toast("已恢复采集")

                while pending_clicks:
                    act = pending_clicks.popleft()
                    if act == "quit":
                        should_exit = True
                        break
                    elif act.startswith("sc:"):
                        scenario = act[3:]
                        set_toast(f"当前场景切换为: 【{scenario}】")
                    elif act == "toggle_live":
                        dry_run = not dry_run
                        sm_a.reset_and_wait_release("切换模式", now_ms=last_ts_ms)
                        sm_b.reset_and_wait_release("切换模式", now_ms=last_ts_ms)
                        set_toast(f"已切换为: {'LIVE (仅主臂 ' + cur_primary + ' 发键)' if not dry_run else 'DRY RUN'}")
                    elif act == "toggle_pri":
                        cur_primary = "A" if cur_primary == "B" else "B"
                        set_toast(f"主臂已切换为: {cur_primary}")
                    elif act == "toggle_timing":
                        use_round2_timing = not use_round2_timing
                        if use_round2_timing:
                            cfg.state_machine.ready_timeout_ms = 1500
                            cfg.state_machine.track_max_ms = 500
                        else:
                            cfg.state_machine.ready_timeout_ms = base_ready_ms
                            cfg.state_machine.track_max_ms = base_track_ms
                        sm_a.reset_and_wait_release("切换时间窗", now_ms=last_ts_ms)
                        sm_b.reset_and_wait_release("切换时间窗", now_ms=last_ts_ms)
                        set_toast(f"时间窗切换为: {timing_label()}")
                    elif act == "export":
                        save_now()
                        set_toast("报告已导出至 reports/ 与终端")
        finally:
            total_ready = sum(
                stats[sc]["A"].ready_entries + stats[sc]["B"].ready_entries
                for _, sc in SCENARIOS
            )
            if total_ready > 0:
                save_now()
            camera.stop()
            tracker.close()
            cv2.destroyAllWindows()
    finally:
        guard.release()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MenuCall v1.2 Free-Exit A/B Shadow Experiment")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--primary", default="B", choices=("A", "B"))
    args = parser.parse_args()
    return run_v12_experiment(Path(args.config), primary_arm=args.primary)


if __name__ == "__main__":
    sys.exit(main())
