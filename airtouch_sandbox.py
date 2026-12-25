"""AirTouch Phase 1 — Standalone Target Practice Sandbox & 3-Tier Live Tester.

Safety-first 3-tier execution model (per Xilu review):
  [1] SANDBOX   (default): controls ONLY virtual cursor inside this window; zero OS mouse calls.
  [2] LIVE MOVE          : moves real Windows cursor, clicks STRICTLY DISABLED.
  [3] LIVE FULL          : moves real Windows cursor + single atomic left click.

Entering [2] or [3] requires a healthy WH_MOUSE_LL hook so any real physical mouse move/click
immediately terminates AirTouch control. Global Esc works even when this window loses focus.
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.airtouch import (
    AirTouchController,
    AirTouchState,
    PhysicalMouseAndEscMonitor,
    ScreenBounds,
    Win32MouseInjector,
)
from src.airtouch.controller import AirTouchObservation
from src.airtouch.mouse_action import (
    enable_per_monitor_dpi_awareness,
    get_cursor_pos,
    get_foreground_hwnd,
    get_os_double_click_time_ms,
    get_root_window_at_point,
    get_virtual_screen_bounds,
)
from src.airtouch.pinch import PinchState, compute_pinch_geometry
from src.camera import FixedTimelinePacer, LatestFrameCamera
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, AppConfig, load_config
from src.hand_tracker import HandTracker
from src.photon import PhotonIndicator, compute_click_pop_scale

WINDOW_NAME = "AirTouch Phase 1 - Target Practice Sandbox"
WIN_W = 1140
WIN_H = 720
ARENA_X = 16
ARENA_Y = 56
ARENA_W = 800
ARENA_H = 648
SIDEBAR_X = ARENA_X + ARENA_W + 16
SIDEBAR_W = WIN_W - SIDEBAR_X - 16

TARGET_SIZES = (80, 48, 32, 24)
# Normalized positions across center, edges, and corners
TARGET_SLOTS = (
    (0.50, 0.50),
    (0.16, 0.18),
    (0.84, 0.18),
    (0.84, 0.82),
    (0.16, 0.82),
    (0.50, 0.16),
    (0.50, 0.84),
    (0.16, 0.50),
    (0.84, 0.50),
)


@dataclass
class TargetCircle:
    cx: float
    cy: float
    diameter: int
    spawn_ms: int
    index: int


@dataclass
class TargetAttempt:
    diameter: int
    hit: bool
    time_to_click_ms: int
    click_error_px: float
    drift_px: float
    mapping_mode: str
    anchor_mode: str
    pinch_strategy: str
    target_index: int = 0
    stance_entries_for_target: int = 1
    move_ms: int = 0
    aim_ms: int = 0
    stance_ms: int = 0
    pinch_ms: int = 0
    recovery_ms: int = 0


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class TargetCourse:
    """Manages 80 / 48 / 32 / 24 px target practice & empirical metrics."""

    def __init__(self, arena: ScreenBounds) -> None:
        self.arena = arena
        self._rng = random.Random(42)
        self._size_idx = 0
        self._slot_idx = 0
        self._target_seq = 0
        self.attempts: list[TargetAttempt] = []
        self.miss_clicks: int = 0
        self.last_feedback: tuple[float, float, bool, int] | None = None  # (x, y, hit, ts_ms)
        self.current: TargetCircle = self._spawn_next(int(time.monotonic() * 1000))

    def reset(self, now_ms: int) -> None:
        self._size_idx = 0
        self._slot_idx = 0
        self._target_seq = 0
        self.attempts.clear()
        self.miss_clicks = 0
        self.last_feedback = None
        self.current = self._spawn_next(now_ms)

    def _spawn_next(self, now_ms: int) -> TargetCircle:
        d = TARGET_SIZES[self._size_idx % len(TARGET_SIZES)]
        sx, sy = TARGET_SLOTS[self._slot_idx % len(TARGET_SLOTS)]
        margin = d * 0.75 + 16.0
        cx = self.arena.x + margin + sx * max(1.0, self.arena.width - 2.0 * margin)
        cy = self.arena.y + margin + sy * max(1.0, self.arena.height - 2.0 * margin)
        self._target_seq += 1
        self._slot_idx += 1
        if self._slot_idx % 3 == 0:
            self._size_idx += 1
        return TargetCircle(cx=cx, cy=cy, diameter=d, spawn_ms=now_ms, index=self._target_seq)

    def on_click(
        self,
        px: float,
        py: float,
        now_ms: int,
        drift_px: float,
        *,
        mapping_mode: str,
        anchor_mode: str,
        pinch_strategy: str,
        stance_entries_for_target: int = 1,
        phase_ms: dict[str, int] | None = None,
    ) -> bool:
        t = self.current
        err = math.hypot(px - t.cx, py - t.cy)
        hit = err <= (t.diameter * 0.5)
        self.last_feedback = (px, py, hit, now_ms)
        pm = phase_ms or {}
        self.attempts.append(
            TargetAttempt(
                diameter=t.diameter,
                hit=hit,
                time_to_click_ms=max(0, now_ms - t.spawn_ms),
                click_error_px=err,
                drift_px=drift_px,
                mapping_mode=mapping_mode,
                anchor_mode=anchor_mode,
                pinch_strategy=pinch_strategy,
                target_index=t.index,
                stance_entries_for_target=max(1, int(stance_entries_for_target)),
                move_ms=int(pm.get("move_ms", 0)),
                aim_ms=int(pm.get("aim_ms", 0)),
                stance_ms=int(pm.get("stance_ms", 0)),
                pinch_ms=int(pm.get("pinch_ms", 0)),
                recovery_ms=int(pm.get("recovery_ms", 0)),
            )
        )
        if hit:
            self.current = self._spawn_next(now_ms)
        else:
            self.miss_clicks += 1
        return hit

    def summary(self) -> dict[str, float | int]:
        total = len(self.attempts)
        hits = sum(1 for a in self.attempts if a.hit)
        hit_times = [a.time_to_click_ms for a in self.attempts if a.hit]
        drifts = [a.drift_px for a in self.attempts]
        return {
            "total": total,
            "hits": hits,
            "misses": self.miss_clicks,
            "hit_rate": (100.0 * hits / total) if total > 0 else 0.0,
            "mean_ttc_ms": (sum(hit_times) / len(hit_times)) if hit_times else 0.0,
            "mean_drift_px": (sum(drifts) / len(drifts)) if drifts else 0.0,
        }


@dataclass
class ShadowArmMetrics:
    stance_entries: int = 0
    freeze_entries: int = 0
    freeze_total_ms: int = 0
    clicks: int = 0
    _prev_state: PinchState = PinchState.HOVER
    _prev_ts_ms: int | None = None

    def reset(self) -> None:
        self.stance_entries = 0
        self.freeze_entries = 0
        self.freeze_total_ms = 0
        self.clicks = 0
        self._prev_state = PinchState.HOVER
        self._prev_ts_ms = None

    def update(self, state: PinchState, clicked: bool, now_ms: int) -> None:
        dt = max(0, min(250, now_ms - self._prev_ts_ms)) if self._prev_ts_ms is not None else 0
        self._prev_ts_ms = now_ms
        in_frozen = state in (PinchState.PRE_PINCH, PinchState.PINCHED)
        was_frozen = self._prev_state in (PinchState.PRE_PINCH, PinchState.PINCHED)
        if state == PinchState.PRE_PINCH and self._prev_state != PinchState.PRE_PINCH:
            self.stance_entries += 1
        if in_frozen and not was_frozen:
            self.freeze_entries += 1
        if in_frozen:
            self.freeze_total_ms += dt
        if clicked:
            self.clicks += 1
        self._prev_state = state


def _save_report(
    course: TargetCourse,
    controller: AirTouchController,
    jitter_rms_px: float,
    cfg: AppConfig,
    *,
    no_click_mode: bool = False,
    arm_a_stats: ShadowArmMetrics | None = None,
    arm_b_stats: ShadowArmMetrics | None = None,
    arm_c_stats: ShadowArmMetrics | None = None,
    effective_move_ms: int = 0,
    active_session_ms: int = 0,
    hand_loss_freeze_ms: int = 0,
) -> Path | None:
    if not no_click_mode and not course.attempts and controller.click_count == 0 and effective_move_ms < 1000:
        return None
    if no_click_mode and effective_move_ms < 1000 and (arm_a_stats is None or arm_a_stats.stance_entries == 0):
        return None
    reports_dir = Path(__file__).resolve().parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "airtouch_noclick" if no_click_mode else "airtouch_sandbox"
    out_path = reports_dir / f"{prefix}_{ts_str}.md"

    s = course.summary()
    at = cfg.airtouch
    title = "AirTouch No-Click 负样本实测报告" if no_click_mode else "AirTouch Phase 1 靶场实测报告"
    lines = [
        f"# {title} ({ts_str})",
        "",
        "## 配置快照",
        f"- 测试模式: `{'NO-CLICK 负样本' if no_click_mode else 'TARGET 靶场'}` | 主臂: `Arm {at.stance_arm}` ({'C3:+lx' if at.stance_use_thumb_lx_gate else 'C1:perp+abd3d'})",
        f"- Arm C 3D 参数: `perp>={at.stance_min_thumb_perp:.2f}`, `abd3d>={at.stance_min_thumb_abd_3d:.2f}` (exit `<{at.stance_cancel_thumb_abd_3d:.2f}`), `lx_gate={at.stance_use_thumb_lx_gate}`, `pinch3d<={at.pinch_enter_3d_ratio:.2f}`, `confirm={at.stance_confirm_min_frames}f/{at.stance_confirm_ms}ms`",
        f"- 映射模式: `{at.mapping_mode}` | 锚点: `{at.anchor_mode}` | 镜像X: `{at.mirror_x}`",
        f"- One Euro Filter: `{at.one_euro_enabled}` (min_cutoff={at.one_euro_min_cutoff}, beta={at.one_euro_beta}) | 静止死区: `{at.deadzone_enabled}` ({at.deadzone_px} px)",
        f"- 离合(Clutch): `{at.clutch_enabled}` | 捏合策略: `{at.pinch_strategy}` | 丢手取消: `{at.hand_loss_cancel_ms} ms`",
        "",
        "## Shadow Mode A / B / C 独立对照统计",
        "| 算法组 | 架势进入次数 (⊙) | 冻结次数 | 累计冻结时长 | 点击/误点击次数 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    if arm_c_stats is not None:
        lines.append(
            f"| **Arm C (`perp + 3D abd/lx`)** | {arm_c_stats.stance_entries} | {arm_c_stats.freeze_entries} | {arm_c_stats.freeze_total_ms} ms | {arm_c_stats.clicks} |"
        )
    if arm_a_stats is not None:
        lines.append(
            f"| **Arm A (`t_lat` 基线)** | {arm_a_stats.stance_entries} | {arm_a_stats.freeze_entries} | {arm_a_stats.freeze_total_ms} ms | {arm_a_stats.clicks} |"
        )
    if arm_b_stats is not None:
        lines.append(
            f"| Arm B (`thumb_perp` 离线对照) | {arm_b_stats.stance_entries} | {arm_b_stats.freeze_entries} | {arm_b_stats.freeze_total_ms} ms | {arm_b_stats.clicks} |"
        )
    lines.extend(
        [
            "",
            "## 总体运行指标",
            f"- 活跃会话时长: **{active_session_ms / 1000.0:.1f} s** | 有效移动时长: **{effective_move_ms / 1000.0:.1f} s**",
            f"- 丢手冻结次数: **{controller.hand_loss_freeze_count}** | 丢手累计冻结: **{hand_loss_freeze_ms} ms** (占活跃时长 **{(100.0 * hand_loss_freeze_ms / max(1, active_session_ms)):.1f}%**) | P0 重绑定: **{controller.rebind_count}** 次 | 异常骨架稳住: **{controller.glitch_hold_count}** 帧",
            f"- 静止抖动 RMS (近20帧): **{jitter_rms_px:.2f} px**",
            f"- 离合重定位次数(Clutch): **{controller.clutch_count}** | 实体鼠标接管次数: **{controller.yield_count}**",
        ]
    )
    # Phase 2 Double-Click & Single-Click Resume Telemetry
    os_dbl_ms = get_os_double_click_time_ms()
    lines.extend(
        [
            "",
            "## Phase 2 短程连续捏合双击指标",
            f"- 双击开关: `{'ON' if controller.cfg.double_click_enabled else 'OFF'}` | OS `GetDoubleClickTime()`: **{os_dbl_ms} ms** | 有效窗口上限: **{controller.pinch.effective_dclick_window_ms()} ms** | 平移逃逸: `{'ON' if controller.cfg.dclick_move_escape_enabled else 'OFF'}` ({controller.cfg.dclick_move_escape_palm_l:.2f}L)",
            f"- 总单击/首击派发: **{controller.click_count - controller.double_click_count}** | 触发双击次数 (Click #2): **{controller.double_click_count}**",
        ]
    )
    if controller.dclick_gaps_ms:
        gaps = sorted(controller.dclick_gaps_ms)
        p95_idx = min(len(gaps) - 1, int(round(0.95 * (len(gaps) - 1))))
        med = gaps[len(gaps) // 2]
        lines.append(
            f"- 双击间隔 (`t_click2 - t_click1`): min=**{gaps[0]} ms** | median=**{med} ms** | P95=**{gaps[p95_idx]} ms** | max=**{gaps[-1]} ms**"
        )
    if controller.single_click_resume_ms:
        res_ms = sorted(controller.single_click_resume_ms)
        p95_r = res_ms[min(len(res_ms) - 1, int(round(0.95 * (len(res_ms) - 1))))]
        med_r = res_ms[len(res_ms) // 2]
        lines.append(
            f"- 单击后恢复移动耗时 (`n={len(res_ms)}`): median=**{med_r} ms** | P95=**{p95_r} ms** | max=**{res_ms[-1]} ms**"
        )
    if controller.dclick_end_reasons:
        reason_str = ", ".join(f"`{k}`={v}" for k, v in sorted(controller.dclick_end_reasons.items()))
        lines.append(f"- 双击窗口结束原因分类: {reason_str}")
    if not no_click_mode:
        lines.extend(
            [
                f"- 总点击次数: **{s['total']}** | 命中: **{s['hits']}** | 误点/未命中: **{s['misses']}** | 命中率: **{s['hit_rate']:.1f}%**",
                f"- 平均命中耗时: **{s['mean_ttc_ms']:.0f} ms** | 平均捏合偏移(Drift): **{s['mean_drift_px']:.2f} px**",
                "",
                "## 分尺寸靶标命中统计",
                "| 靶标尺寸 | 尝试次数 | 命中次数 | 命中率 | 平均耗时 | 平均偏移 |",
                "| :--- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for d in TARGET_SIZES:
            sub = [a for a in course.attempts if a.diameter == d]
            if not sub:
                lines.append(f"| {d} px | 0 | 0 | - | - | - |")
                continue
            h = sum(1 for a in sub if a.hit)
            ht = [a.time_to_click_ms for a in sub if a.hit]
            dr = [a.drift_px for a in sub]
            mean_ht = f"{sum(ht) / len(ht):.0f} ms" if ht else "-"
            mean_dr = f"{sum(dr) / len(dr):.1f} px"
            lines.append(f"| {d} px | {len(sub)} | {h} | {100.0 * h / len(sub):.1f}% | {mean_ht} | {mean_dr} |")
        if course.attempts:
            first_ok = sum(1 for a in course.attempts if a.hit and a.stance_entries_for_target == 1)
            hit_total = sum(1 for a in course.attempts if a.hit)
            lines.extend(
                [
                    "",
                    "## 逐靶标明细（含首次架势成功率与耗时拆分）",
                    f"- 首次架势即命中率: **{first_ok}/{hit_total}**" + (f" ({100.0 * first_ok / hit_total:.1f}%)" if hit_total else ""),
                    "| 序号 | 尺寸 | 结果 | 总耗时 | 移动/瞄准/架势/捏合/恢复 (ms) | 误差 | 架势数 |",
                    "| ---: | ---: | :---: | ---: | :---: | ---: | ---: |",
                ]
            )
            for a in course.attempts:
                lines.append(
                    f"| #{a.target_index} | {a.diameter} px | {'HIT' if a.hit else 'MISS'} | {a.time_to_click_ms} ms | {a.move_ms}/{a.aim_ms}/{a.stance_ms}/{a.pinch_ms}/{a.recovery_ms} | {a.click_error_px:.1f} px | {a.stance_entries_for_target} |"
                )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _draw_pip_camera(
    frame_bgr: np.ndarray | None,
    landmarks_px: np.ndarray | None,
    cfg: AppConfig,
    pip_w: int = 280,
    pip_h: int = 210,
) -> np.ndarray:
    if frame_bgr is None:
        blank = np.full((pip_h, pip_w, 3), 26, dtype=np.uint8)
        return blank

    vis = frame_bgr.copy()
    fh, fw = vis.shape[:2]
    at = cfg.airtouch

    # Draw Active Box in unmirrored camera space (then mirror together with frame for natural preview)
    if at.mapping_mode == "absolute":
        x0 = int(fw * at.abs_margin_left)
        x1 = int(fw * (1.0 - at.abs_margin_right))
        y0 = int(fh * at.abs_margin_top)
        y1 = int(fh * (1.0 - at.abs_margin_bottom))
        cv2.rectangle(vis, (x0, y0), (x1, y1), (80, 210, 255), 2)

    if landmarks_px is not None:
        pts = landmarks_px.astype(np.int32)
        for a, b in (
            (0, 5), (0, 9), (0, 17), (5, 9), (9, 13), (13, 17),
            (0, 1), (1, 2), (2, 3), (3, 4),
            (5, 6), (6, 7), (7, 8),
            (9, 10), (10, 11), (11, 12),
            (13, 14), (14, 15), (15, 16),
            (17, 18), (18, 19), (19, 20),
        ):
            cv2.line(vis, tuple(pts[a]), tuple(pts[b]), (110, 220, 140), 2, cv2.LINE_AA)
        # Pinch segment P4-P8
        cv2.line(vis, tuple(pts[4]), tuple(pts[8]), (255, 220, 90), 2, cv2.LINE_AA)
        cv2.circle(vis, tuple(pts[4]), 5, (255, 190, 60), -1)
        cv2.circle(vis, tuple(pts[8]), 6, (80, 235, 255), -1)
        cv2.circle(vis, tuple(pts[5]), 5, (255, 110, 210), -1)

    if at.mirror_x:
        vis = cv2.flip(vis, 1)
    return cv2.resize(vis, (pip_w, pip_h), interpolation=cv2.INTER_AREA)


def main() -> None:
    enable_per_monitor_dpi_awareness()
    parser = argparse.ArgumentParser(description="AirTouch Phase 1 Target Practice & No-Click Sandbox")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Opt-in diagnostic recording: saves sandbox+camera MP4 video and per-frame telemetry CSV to reports/",
    )
    parser.add_argument(
        "--no-click",
        action="store_true",
        help="Start directly in No-Click negative-sample test mode (measures false stance/freeze with zero intended clicks)",
    )
    parser.add_argument(
        "--allow-live-full",
        action="store_true",
        help="Explicitly unlock tier 3 LIVE FULL desktop clicking (disabled by default per Phase 1 safety gate)",
    )
    parser.add_argument("--pad-hwnd", type=int, default=None, help="Restrict clicks to the test canvas")
    parser.add_argument("--quick-tap", action="store_true", help="Pad only: two frames and 30 ms for both contacts")
    parser.add_argument("--rebound", action="store_true", help="Pad only: strong single-frame contact followed by release")
    parser.add_argument(
        "--dclick-rebound",
        action="store_true",
        help="Pad only: opt-in Click #2 single-frame strong-contact rebound (requires --quick-tap)",
    )
    parser.add_argument(
        "--entry-reopen-3d",
        type=float,
        default=0.0,
        help="Pad only: opt-in Group D 3D reopen threshold for PINCHED -> DOUBLE_CLICK_WINDOW entry only (requires --quick-tap)",
    )
    args = parser.parse_args()
    if args.rebound and not args.quick_tap:
        parser.error("--rebound requires --quick-tap")
    if args.dclick_rebound and not args.quick_tap:
        parser.error("--dclick-rebound requires --quick-tap")
    if args.entry_reopen_3d > 0.0 and not args.quick_tap:
        parser.error("--entry-reopen-3d requires --quick-tap")
    if args.quick_tap and not args.pad_hwnd:
        parser.error("--quick-tap requires the test pad")
    if args.pad_hwnd is not None:
        import ctypes
        from ctypes import wintypes
        from src.single_instance import SingleInstanceGuard
        pad_guard = SingleInstanceGuard()
        if not pad_guard.acquire():
            ctypes.windll.user32.MessageBoxW(None, "请先从托盘退出 AirTouch 或 MenuCall，再启动验收。", "AirTouch", 64)
            return
        pad_user = ctypes.WinDLL("user32")
        pad_user.WindowFromPoint.argtypes = [wintypes.POINT]
        pad_user.WindowFromPoint.restype = wintypes.HWND
        def on_pad(x, y):
            return bool(args.pad_hwnd and pad_user.WindowFromPoint(wintypes.POINT(x, y)) == args.pad_hwnd)

    cfg = load_config(DEFAULT_CONFIG_PATH)
    cfg.airtouch.quick_rebound = args.rebound
    cfg.airtouch.dclick_rebound = args.dclick_rebound
    if args.entry_reopen_3d > 0.0:
        cfg.airtouch.dclick_entry_reopen_3d_ratio = float(args.entry_reopen_3d)
    if args.rebound:
        print("PAD rebound trial enabled (Click #1)", flush=True)
    if args.dclick_rebound:
        print("PAD dclick-rebound trial enabled (Click #2)", flush=True)
    if args.entry_reopen_3d > 0.0:
        print(f"PAD Group D entry reopen_3d={cfg.airtouch.dclick_entry_reopen_3d_ratio:.2f} (rebound release stays 0.42)", flush=True)
    if args.quick_tap:
        cfg.airtouch.pinch_confirm_ms = cfg.airtouch.dclick_confirm_ms = 30
        cfg.airtouch.dclick_pair_limit = .33
        print("PAD quick-tap trial: 30/30 ms, pair 0.31/0.33", flush=True)
    # Hard safety invariant: ALWAYS boot in SANDBOX mode regardless of config file
    live_level = "sandbox"
    no_click_mode = bool(args.no_click)
    allow_live_full = bool(args.allow_live_full)

    rec_video_path: Path | None = None
    rec_csv_path: Path | None = None
    video_writer: cv2.VideoWriter | None = None
    csv_file = None
    csv_writer = None
    rec_start_mono = time.perf_counter()
    last_video_write_mono = 0.0

    if args.record:
        reports_dir = Path(__file__).resolve().parent / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        rec_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = "noclick" if no_click_mode else "rec"
        rec_video_path = reports_dir / f"airtouch_{tag}_{rec_ts}.mp4"
        rec_csv_path = reports_dir / f"airtouch_{tag}_{rec_ts}.csv"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(rec_video_path), fourcc, 20.0, (WIN_W, WIN_H))
        if not video_writer.isOpened():
            video_writer = None
        csv_file = rec_csv_path.open("w", encoding="utf-8", newline="")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "t_sec",
                "mode",
                "state",
                "hand_ok",
                "mapping_mode",
                "anchor_mode",
                "active_arm",
                "arm_a_state",
                "arm_b_state",
                "arm_c_state",
                "stance_reason",
                "pre_freeze_ms",
                "L_px",
                "d48",
                "d45",
                "t_lat",
                "thumb_perp",
                "ang_deg",
                "thumb_straight",
                "has_3d",
                "d48_3d",
                "thumb_lx",
                "thumb_ly",
                "thumb_lz",
                "thumb_abd_3d",
                "thumb_mot_3d",
                "cursor_x",
                "cursor_y",
                "target_id",
                "target_x",
                "target_y",
                "target_d",
                "dist_to_target",
                "clicked",
                "hit",
                "hand_cx",
                "hand_cy",
                "click_index", "dclick_reason", "has_depth", "live_level", "capture_ms",
            ]
        )

    arena_bounds = ScreenBounds(float(ARENA_X), float(ARENA_Y), float(ARENA_W), float(ARENA_H))
    controller = AirTouchController(copy.deepcopy(cfg.airtouch))
    os_dblclk_ms = get_os_double_click_time_ms()
    controller.set_os_double_click_time_ms(os_dblclk_ms)
    course = TargetCourse(arena_bounds)
    injector = Win32MouseInjector()
    monitor = PhysicalMouseAndEscMonitor(move_threshold_px=cfg.airtouch.physical_mouse_move_threshold_px)
    hook_ok = monitor.start()
    fg_before_click1: int = 0
    fg_expected_after_click1: int = 0

    photon = PhotonIndicator(cfg.photon)
    photon_enabled = cfg.photon.enabled

    camera = LatestFrameCamera(cfg.camera)
    tracker = HandTracker(cfg.tracker, base_dir=PROJECT_ROOT)
    pacer = FixedTimelinePacer(cfg.camera.target_fps)

    camera.start()
    last_seq = -1
    last_frame_bgr = None
    last_landmarks_px = None

    font_title = _load_font(18)
    font_md = _load_font(15)
    font_sm = _load_font(13)

    recent_cursor: deque[tuple[float, float]] = deque(maxlen=20)
    jitter_rms_px = 0.0
    click_pop_start_ms: int = -10_000
    last_logged_state: AirTouchState | None = None
    last_d48: float = 0.0
    last_d45: float = 0.0
    last_t_lat: float = 0.0
    last_t_perp: float = 0.0
    last_t_ang: float = 0.0
    last_t_straight: float = 0.0
    last_abd_3d: float = 0.0
    last_lx_3d: float = 0.0
    last_scale_l: float = 0.0
    sandbox_cursor_pos: tuple[float, float] = arena_bounds.center
    arm_a_stats = ShadowArmMetrics()
    arm_b_stats = ShadowArmMetrics()
    arm_c_stats = ShadowArmMetrics()
    target_stance_entries: int = 0
    target_phase_ms: dict[str, int] = {"move_ms": 0, "aim_ms": 0, "stance_ms": 0, "pinch_ms": 0, "recovery_ms": 0}
    last_phase_tick_ms: int | None = None
    prev_primary_pinch_state: PinchState = PinchState.HOVER
    effective_move_ms: int = 0
    active_session_ms: int = 0
    hand_loss_freeze_ms: int = 0
    last_active_tick_ms: int | None = None
    last_move_tick_ms: int | None = None
    cal_mode: str = ""
    cal_until_mono: float = 0.0
    cal_samples: list[tuple[float, float, float, float]] = []
    status_banner = (
        "NO-CLICK 负样本 | 主臂:Arm C(3D) | Space激活 | B切C/A | 2:LiveMove"
        if no_click_mode
        else "SANDBOX 靶场 | 主臂:Arm C(3D) | Space激活 | N切NoClick | B切C/A"
    )
    last_infer_ts_ms = 0
    infer_times: deque[float] = deque(maxlen=30)

    def _log(msg: str) -> None:
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{ts}] {msg}", flush=True)

    _log(
        f"AirTouch 启动完成 | level={live_level} | arm={controller.active_arm} | strategy={controller.cfg.pinch_strategy} "
        f"| anchor={controller.cfg.anchor_mode} | ArmC(perp>={controller.cfg.stance_min_thumb_perp:.2f} "
        f"abd3d>={controller.cfg.stance_min_thumb_abd_3d:.2f} lx>={controller.cfg.stance_min_thumb_lx:.2f} "
        f"confirm={controller.cfg.stance_confirm_min_frames}f/{controller.cfg.stance_confirm_ms}ms) "
        f"| pinch_enter={controller.cfg.pinch_enter_ratio:.2f}L "
        f"| WH_MOUSE_LL={'OK' if hook_ok else 'FAIL:' + monitor.hook_error}"
        + (f" | REC=ON ({rec_video_path.name})" if rec_video_path is not None else " | REC=OFF")
    )

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WIN_W, WIN_H)
    if args.pad_hwnd is not None:
        width = pad_user.GetSystemMetrics(0)
        if width > 1450:
            cv2.resizeWindow(WINDOW_NAME, min(WIN_W, width-1120), WIN_H)
            cv2.moveWindow(WINDOW_NAME, 1090, 65)

    def _active_bounds() -> ScreenBounds:
        return arena_bounds if live_level == "sandbox" else get_virtual_screen_bounds()

    def _activate_now() -> None:
        nonlocal last_move_tick_ms
        last_move_tick_ms = None
        if live_level != "sandbox":
            if not monitor.is_healthy:
                return
            cx, cy = get_cursor_pos()
            injector.sync_baseline(cx, cy)
            monitor.arm((cx, cy))
            controller.activate((float(cx), float(cy)), note=f"激活 ({live_level})")
        else:
            monitor.disarm()
            injector.reset_tracking()
            # Never auto-reset cursor back to screen center on re-activation!
            controller.activate(sandbox_cursor_pos, note="激活 (SANDBOX)")

    def _deactivate_now(reason: str) -> None:
        nonlocal sandbox_cursor_pos, last_move_tick_ms
        if live_level == "sandbox" and controller.is_active:
            sandbox_cursor_pos = controller.cursor_pos
        last_move_tick_ms = None
        controller.deactivate(reason)
        monitor.disarm()
        injector.reset_tracking()
        injector.ensure_left_button_released()
        photon.hide()

    def _switch_live_level(target: str) -> None:
        nonlocal live_level, status_banner
        if target == "live_full" and not allow_live_full:
            status_banner = "LIVE FULL 已按阶段安全要求锁定（先完成 No-Click 与 LIVE MOVE 验证）"
            return
        if target != "sandbox" and not monitor.is_healthy:
            status_banner = f"拒绝进入 {target}: 实体鼠标监听不可用 ({monitor.hook_error})"
            return
        if live_level != target:
            _deactivate_now(f"切换至 {target.upper()}（需按 Space 重新激活）")
            live_level = target
            status_banner = f"已切至 {target.upper()} | 按 Space 激活"

    try:
        while True:
            now_mono = time.perf_counter()
            now_ms = int(now_mono * 1000)

            # 1. Global Esc emergency exit (works even when window lost focus!)
            if monitor.consume_esc():
                if controller.is_active:
                    _deactivate_now("Esc 全局紧急退出")
                    status_banner = "已触发 Esc 全局紧急退出 -> 回到待机"

            # 2. Runtime hook health guard + physical mouse takeover check (only active in Live Move / Live Full)
            if live_level != "sandbox" and not monitor.is_healthy:
                _deactivate_now("WH_MOUSE_LL 监听异常，强制退回 SANDBOX")
                live_level = "sandbox"
                status_banner = "安全拦截：监听钩子异常，已强制退回 SANDBOX 禁止真实点击"
            if live_level != "sandbox" and controller.is_active:
                took_over, reason = monitor.consume_takeover()
                if (
                    not took_over
                    and injector.last_injected_pos is not None
                    and (now_mono - injector.last_inject_mono) >= 0.035
                ):
                    # Settled fallback cross-check against GetCursorPos (after async SendInput delivery)
                    rx, ry = get_cursor_pos()
                    lx, ly = injector.last_injected_pos
                    if math.hypot(rx - lx, ry - ly) >= max(16, cfg.airtouch.physical_mouse_move_threshold_px * 4):
                        took_over = True
                        reason = "外部光标位移接管(兜底)"
                if took_over:
                    controller.on_physical_mouse_takeover(reason)
                    monitor.disarm()
                    injector.reset_tracking()
                    injector.ensure_left_button_released()
                    photon.set_visible(False)
                    status_banner = f"{reason} -> AirTouch 已结束本轮控制（按 Space 重新激活）"

            # 3. Camera + MediaPipe inference on fixed 24 FPS timeline
            pkt = camera.get_latest(last_seen_seq=last_seq, timeout=0.01)
            if pkt is not None and pacer.should_run(now_mono):
                last_seq = pkt.seq
                last_frame_bgr = pkt.frame_bgr
                t_ms = max(last_infer_ts_ms + 1, pkt.timestamp_ms)
                last_infer_ts_ms = t_ms
                infer_times.append(now_mono)
                tr = tracker.process(pkt.frame_bgr, t_ms)
                target = tr.target_hand
                last_landmarks_px = target.landmarks_px if target is not None else None
                last_world_lm = target.world_landmarks if target is not None else None
                fh, fw = pkt.frame_bgr.shape[:2]
                tracked_obs = AirTouchObservation(
                    timestamp_ms=t_ms,
                    landmarks_px=last_landmarks_px,
                    world_landmarks=last_world_lm,
                    frame_width=fw,
                    frame_height=fh,
                    track_id=tr.track_id,
                    handedness=(tr.effective_handedness or target.handedness) if target is not None else "",
                    hand_swapped=tr.hand_swapped,
                    identity_uncertain=tr.identity_uncertain,
                    handedness_debouncing=tr.handedness_debouncing,
                )

                # Foreground-window guard for pending DOUBLE_CLICK_WINDOW in Live mode (Xilu Req #5):
                # Allow expected focus activation of the window under Click #1, cancel on unrelated switch!
                if live_level != "sandbox" and controller.state == AirTouchState.DOUBLE_CLICK_WINDOW:
                    cur_fg = get_foreground_hwnd()
                    allowed_fgs = {h for h in (fg_before_click1, fg_expected_after_click1) if h}
                    if cur_fg and allowed_fgs and cur_fg not in allowed_fgs:
                        controller.cancel_double_click_window("foreground_changed", t_ms)
                        status_banner = "检测到前台窗口异常切换 -> 已取消双击等待窗"

                step_res = controller.step(tracked_obs, _active_bounds())
                if live_level == "sandbox" and controller.is_active:
                    sandbox_cursor_pos = step_res.cursor_pos

                # Track Shadow A / B / C metrics & effective moving time while active
                if controller.is_active:
                    arm_a_stats.update(step_res.arm_a_state, step_res.arm_a_clicked, t_ms)
                    arm_b_stats.update(step_res.arm_b_state, step_res.arm_b_clicked, t_ms)
                    arm_c_stats.update(step_res.arm_c_state, step_res.arm_c_clicked, t_ms)
                    prim_ps = (
                        step_res.arm_a_state
                        if controller.active_arm == "A"
                        else (step_res.arm_b_state if controller.active_arm == "B" else step_res.arm_c_state)
                    )
                    if prim_ps == PinchState.PRE_PINCH and prev_primary_pinch_state != PinchState.PRE_PINCH:
                        target_stance_entries += 1
                    prev_primary_pinch_state = prim_ps
                    if last_active_tick_ms is not None:
                        dt_act = max(0, min(250, t_ms - last_active_tick_ms))
                        active_session_ms += dt_act
                        if step_res.state == AirTouchState.FROZEN_HAND_LOSS:
                            hand_loss_freeze_ms += dt_act
                    last_active_tick_ms = t_ms
                    if step_res.state == AirTouchState.ACTIVE_MOVE:
                        if last_move_tick_ms is not None:
                            effective_move_ms += max(0, min(250, t_ms - last_move_tick_ms))
                        last_move_tick_ms = t_ms
                    else:
                        last_move_tick_ms = None
                    # Per-target phase timing breakdown (move / fine aim / stance confirm / pinch close / recovery)
                    if not no_click_mode:
                        dt_p = max(0, min(250, t_ms - last_phase_tick_ms)) if last_phase_tick_ms is not None else 0
                        last_phase_tick_ms = t_ms
                        if step_res.state in (AirTouchState.FROZEN_HAND_LOSS, AirTouchState.CLUTCH_PAUSED):
                            target_phase_ms["recovery_ms"] += dt_p
                        elif step_res.state == AirTouchState.PRE_PINCH:
                            target_phase_ms["pinch_ms"] += dt_p
                        elif step_res.stance_reason.startswith("cand:"):
                            target_phase_ms["stance_ms"] += dt_p
                        elif step_res.state == AirTouchState.ACTIVE_MOVE:
                            cur_t = course.current
                            d_cur = math.hypot(step_res.cursor_pos[0] - cur_t.cx, step_res.cursor_pos[1] - cur_t.cy)
                            if d_cur <= max(45.0, cur_t.diameter * 1.5):
                                target_phase_ms["aim_ms"] += dt_p
                            else:
                                target_phase_ms["move_ms"] += dt_p
                else:
                    last_active_tick_ms = None
                    last_move_tick_ms = None
                    last_phase_tick_ms = None
                    prev_primary_pinch_state = PinchState.HOVER

                # Compute live 2D + 3D palm-frame telemetry for HUD, stdout log, and 7/8/9 calibration
                geom_now = step_res.geom
                if geom_now is None and last_landmarks_px is not None:
                    pts_now = np.asarray(last_landmarks_px, dtype=np.float64)
                    raw_l = float(np.linalg.norm(pts_now[9] - pts_now[0]))
                    eff_l = step_res.scale_smooth if step_res.scale_smooth > 1e-6 else raw_l
                    if eff_l > 1e-6:
                        last_scale_l = eff_l
                        geom_now = compute_pinch_geometry(pts_now, eff_l, last_world_lm)
                if geom_now is not None:
                    if step_res.scale_smooth > 1e-6:
                        last_scale_l = step_res.scale_smooth
                    last_d48 = geom_now.d48
                    last_d45 = geom_now.d45
                    last_t_lat = geom_now.thumb_lat
                    last_t_perp = geom_now.thumb_perp
                    last_t_ang = geom_now.aperture_deg
                    last_t_straight = geom_now.thumb_straightness
                    last_abd_3d = geom_now.thumb_abduct_3d
                    last_lx_3d = geom_now.thumb_local_x
                    if cal_mode:
                        if now_mono <= cal_until_mono:
                            cal_samples.append((last_d48, last_d45, last_t_perp, last_t_ang))
                        else:
                            if cal_samples:
                                d48s = np.array([x[0] for x in cal_samples], dtype=np.float64)
                                d45s = np.array([x[1] for x in cal_samples], dtype=np.float64)
                                prps = np.array([x[2] for x in cal_samples], dtype=np.float64)
                                angs = np.array([x[3] for x in cal_samples], dtype=np.float64)
                                _log(
                                    f"CAL[{cal_mode}] n={len(cal_samples)} | "
                                    f"d48={np.percentile(d48s,10):.2f}/{np.median(d48s):.2f}/{np.percentile(d48s,90):.2f} | "
                                    f"d45={np.percentile(d45s,10):.2f}/{np.median(d45s):.2f}/{np.percentile(d45s,90):.2f} | "
                                    f"perp={np.percentile(prps,10):.2f}/{np.median(prps):.2f}/{np.percentile(prps,90):.2f} | "
                                    f"ang={np.percentile(angs,10):.0f}/{np.median(angs):.0f}/{np.percentile(angs,90):.0f}deg"
                                )
                                status_banner = (
                                    f"采样[{cal_mode}]: perp={np.median(prps):.2f} d45={np.median(d45s):.2f} "
                                    f"ang={np.median(angs):.0f}° d48={np.median(d48s):.2f}"
                                )
                            else:
                                status_banner = f"采样[{cal_mode}]未检测到目标手"
                            cal_mode = ""
                            cal_samples.clear()

                if step_res.state != last_logged_state:
                    _log(
                        f"STATE {last_logged_state.value if last_logged_state else 'NONE'} -> {step_res.state.value} "
                        f"| arm={controller.active_arm} A={step_res.arm_a_state.value} C={step_res.arm_c_state.value} "
                        f"| d48={last_d48:.2f} d45={last_d45:.2f} t_lat={last_t_lat:.2f} perp={last_t_perp:.2f} "
                        f"ang={last_t_ang:.0f}deg abd3d={last_abd_3d:+.2f} lx={last_lx_3d:+.2f} L={last_scale_l:.1f}px "
                        f"| reason={step_res.stance_reason or step_res.note}"
                    )
                    last_logged_state = step_res.state

                # Stationary jitter RMS estimate (only while hovering without rapid sweep)
                if controller.state == AirTouchState.ACTIVE_MOVE:
                    recent_cursor.append(step_res.cursor_pos)
                    if len(recent_cursor) >= 10:
                        arr = np.asarray(recent_cursor, dtype=np.float64)
                        span = float(np.max(np.linalg.norm(arr - arr.mean(axis=0), axis=1)))
                        if span < 20.0:  # stationary hold window
                            diffs = arr - arr.mean(axis=0)
                            jitter_rms_px = float(np.sqrt(np.mean(np.sum(diffs * diffs, axis=1))))
                else:
                    recent_cursor.clear()

                # Snapshot target coordinates BEFORE course.on_click() advances to the next target!
                snap_t = course.current
                snap_target_id = 0 if no_click_mode else snap_t.index
                snap_tx = 0.0 if no_click_mode else snap_t.cx
                snap_ty = 0.0 if no_click_mode else snap_t.cy
                snap_td = 0 if no_click_mode else snap_t.diameter
                snap_dist = (
                    0.0
                    if no_click_mode
                    else math.hypot(step_res.cursor_pos[0] - snap_t.cx, step_res.cursor_pos[1] - snap_t.cy)
                )

                # Apply outputs strictly per 3-tier Live level
                frame_hit_flag = -1
                actual_now_cam_ms = t_ms + max(0, (time.perf_counter_ns() - pkt.capture_ns) // 1_000_000)
                if live_level == "sandbox":
                    photon.hide()
                    if step_res.clicked and step_res.click_pos is not None:
                        if step_res.click_index == 2:
                            if not controller.can_dispatch_click2(actual_now_cam_ms):
                                controller.abort_expired_click2(actual_now_cam_ms)
                                status_banner = "双击第二击派发前校验超时 -> 已安全放弃"
                            else:
                                click_pop_start_ms = now_ms
                                _log(
                                    f"DOUBLE-CLICK #{controller.double_click_count} | gap={step_res.dclick_gap_ms}ms "
                                    f"| pos=({step_res.click_pos[0]:.0f},{step_res.click_pos[1]:.0f})"
                                )
                                status_banner = f"沙盒双击成功! 间隔={step_res.dclick_gap_ms}ms"
                        else:
                            controller.note_click1_dispatched(actual_now_cam_ms)
                            click_pop_start_ms = now_ms
                            if no_click_mode:
                                frame_hit_flag = 0
                                _log(
                                    f"NO-CLICK FALSE CLICK! arm={controller.active_arm} "
                                    f"| pos=({step_res.click_pos[0]:.0f},{step_res.click_pos[1]:.0f}) "
                                    f"| d48={last_d48:.2f} d45={last_d45:.2f} t_lat={last_t_lat:.2f} perp={last_t_perp:.2f}"
                                )
                                status_banner = "NO-CLICK 警告：发生误点击！"
                            else:
                                hit = course.on_click(
                                    step_res.click_pos[0],
                                    step_res.click_pos[1],
                                    now_ms,
                                    step_res.drift_px,
                                    mapping_mode=controller.cfg.mapping_mode,
                                    anchor_mode=controller.cfg.anchor_mode,
                                    pinch_strategy=controller.cfg.pinch_strategy,
                                    stance_entries_for_target=max(1, target_stance_entries),
                                    phase_ms=dict(target_phase_ms),
                                )
                                if hit:
                                    target_stance_entries = 0
                                    for _k in target_phase_ms:
                                        target_phase_ms[_k] = 0
                                frame_hit_flag = 1 if hit else 0
                                last_att = course.attempts[-1]
                                _log(
                                    f"CLICK #{len(course.attempts)} {'HIT' if hit else 'MISS'} "
                                    f"| target=#{snap_target_id}({last_att.diameter}px) err={last_att.click_error_px:.1f}px "
                                    f"| drift={step_res.drift_px:.1f}px d48={last_d48:.2f}L d45={last_d45:.2f}L"
                                )
                                status_banner = (
                                    f"命中靶标! 偏移={step_res.drift_px:.1f}px"
                                    if hit
                                    else f"未命中（误点） 偏移={step_res.drift_px:.1f}px"
                                )
                else:
                    # Live Move or Live Full -> sync Photon overlay on real desktop
                    if photon_enabled and step_res.photon_visible:
                        ix = int(round(step_res.cursor_pos[0]))
                        iy = int(round(step_res.cursor_pos[1]))
                        # In the practice pad, hide the dot until a verified release.
                        dot = step_res.photon_active
                        if args.pad_hwnd and controller.cfg.double_click_enabled:
                            if controller.state == AirTouchState.PINCHED:
                                dot = False
                            elif controller.state == AirTouchState.DOUBLE_CLICK_WINDOW:
                                dot = True
                        photon.set_state(visible=True, active=dot, x=ix, y=iy)
                    else:
                        photon.hide()

                    if step_res.should_move and controller.is_active:
                        ix = int(round(step_res.cursor_pos[0]))
                        iy = int(round(step_res.cursor_pos[1]))
                        monitor.note_airtouch_position(ix, iy)
                        injector.move_to(ix, iy)

                    if live_level == "live_full" and allow_live_full and step_res.clicked and step_res.click_pos is not None:
                        ix = int(round(step_res.click_pos[0]))
                        iy = int(round(step_res.click_pos[1]))
                        second = step_res.click_index == 2
                        if not second:
                            fg_before_click1 = get_foreground_hwnd()
                            fg_expected_after_click1 = get_root_window_at_point(ix, iy)
                        def dispatch_clock():
                            return t_ms + max(0, (time.perf_counter_ns() - pkt.capture_ns) // 1_000_000)
                        interrupted = (not controller.is_active or not monitor.is_healthy
                                       or monitor.consume_esc() or monitor.consume_takeover()[0])
                        if interrupted:
                            reason = "input_interrupted"
                        elif args.pad_hwnd is not None and not on_pad(ix, iy):
                            reason = "outside_pad"
                        elif second and (not fg_expected_after_click1 or
                                get_root_window_at_point(ix, iy) != fg_expected_after_click1 or
                                get_foreground_hwnd() not in (fg_before_click1, fg_expected_after_click1)):
                            reason = "target_changed"
                        else:
                            reason = ""
                        if not reason and second and not controller.can_dispatch_click2(dispatch_clock()):
                            reason = "window_timeout_predispatch"
                        if not reason:
                            monitor.note_airtouch_position(ix, iy)
                            res_click = injector.left_click(ix, iy)
                            if not res_click.ok:
                                reason = "click2_send_failed" if second else "click1_send_failed"
                        if reason:
                            if second:
                                controller.abort_expired_click2(dispatch_clock(), reason)
                            else:
                                controller.abort_click1()
                            step_res.clicked = False
                            status_banner = f"LIVE 点击取消 ({ix},{iy}) {reason}"
                            if interrupted or reason.endswith("send_failed"):
                                _deactivate_now(reason)
                        else:
                            if not second:
                                controller.note_click1_dispatched(dispatch_clock())
                            if photon_enabled:
                                photon.click_feedback()
                            status_banner = f"LIVE {'第二击' if second else '单击'} 已发送 ({ix},{iy})"
                        _log(status_banner)
                    elif live_level == "live_move" and step_res.clicked:
                        if photon_enabled:
                            photon.click_feedback()
                        status_banner = "LIVE MOVE 模式下已拦截左键单击（仅允许移动）"

                if csv_writer is not None:
                    if last_landmarks_px is not None:
                        palm_pt = 0.25 * (
                            last_landmarks_px[0]
                            + last_landmarks_px[5]
                            + last_landmarks_px[9]
                            + last_landmarks_px[13]
                        )
                        hcx, hcy = float(palm_pt[0]), float(palm_pt[1])
                    else:
                        hcx, hcy = -1.0, -1.0
                    g_csv = geom_now
                    csv_writer.writerow(
                        [
                            f"{now_mono - rec_start_mono:.3f}",
                            "no_click" if no_click_mode else live_level,
                            step_res.state.value,
                            1 if last_landmarks_px is not None else 0,
                            controller.cfg.mapping_mode,
                            controller.cfg.anchor_mode,
                            controller.active_arm,
                            step_res.arm_a_state.value,
                            step_res.arm_b_state.value,
                            step_res.arm_c_state.value,
                            step_res.stance_reason,
                            step_res.pre_freeze_ms,
                            f"{last_scale_l:.1f}",
                            f"{last_d48:.3f}",
                            f"{last_d45:.3f}",
                            f"{last_t_lat:.3f}",
                            f"{last_t_perp:.3f}",
                            f"{last_t_ang:.1f}",
                            f"{last_t_straight:.3f}",
                            1 if (g_csv is not None and g_csv.has_3d) else 0,
                            f"{g_csv.d48_3d:.3f}" if g_csv is not None else "0.000",
                            f"{g_csv.thumb_local_x:.3f}" if g_csv is not None else "0.000",
                            f"{g_csv.thumb_local_y:.3f}" if g_csv is not None else "0.000",
                            f"{g_csv.thumb_local_z:.3f}" if g_csv is not None else "0.000",
                            f"{g_csv.thumb_abduct_3d:.3f}" if g_csv is not None else "0.000",
                            f"{step_res.thumb_palm_motion_3d:.3f}",
                            f"{step_res.cursor_pos[0]:.1f}",
                            f"{step_res.cursor_pos[1]:.1f}",
                            snap_target_id,
                            f"{snap_tx:.1f}",
                            f"{snap_ty:.1f}",
                            snap_td,
                            f"{snap_dist:.1f}",
                            1 if step_res.clicked else 0,
                            frame_hit_flag,
                            f"{hcx:.1f}",
                            f"{hcy:.1f}",
                            step_res.click_index if step_res.clicked else 0,
                            step_res.stance_reason, int(bool(g_csv and g_csv.has_3d)), live_level, t_ms,
                        ]
                    )
                    if csv_file is not None and (last_seq % 24 == 0):
                        csv_file.flush()

            # 4. Render Sandbox UI
            canvas = np.full((WIN_H, WIN_W, 3), (24, 27, 34), dtype=np.uint8)
            # Arena background
            cv2.rectangle(
                canvas,
                (ARENA_X, ARENA_Y),
                (ARENA_X + ARENA_W, ARENA_Y + ARENA_H),
                (32, 37, 46),
                -1,
            )
            cv2.rectangle(
                canvas,
                (ARENA_X, ARENA_Y),
                (ARENA_X + ARENA_W, ARENA_Y + ARENA_H),
                (68, 78, 96),
                1,
            )

            # Subtle grid in arena
            for gx in range(ARENA_X + 80, ARENA_X + ARENA_W, 80):
                cv2.line(canvas, (gx, ARENA_Y), (gx, ARENA_Y + ARENA_H), (40, 46, 56), 1)
            for gy in range(ARENA_Y + 80, ARENA_Y + ARENA_H, 80):
                cv2.line(canvas, (ARENA_X, gy), (ARENA_X + ARENA_W, gy), (40, 46, 56), 1)

            # Current target circle (hidden in NO-CLICK negative-sample mode; replaced by sweep guides)
            tgt = course.current
            tcx, tcy = int(round(tgt.cx)), int(round(tgt.cy))
            rad = max(6, tgt.diameter // 2)
            if not no_click_mode:
                cv2.circle(canvas, (tcx, tcy), rad, (56, 150, 235), -1, cv2.LINE_AA)
                cv2.circle(canvas, (tcx, tcy), rad, (220, 245, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (tcx, tcy), 2, (255, 255, 255), -1, cv2.LINE_AA)
            else:
                # 4-corner + center guide rings for No-Click sweep & wrist rotation test
                for gx_n, gy_n in ((0.14, 0.16), (0.86, 0.16), (0.86, 0.84), (0.14, 0.84), (0.50, 0.50)):
                    px = int(ARENA_X + gx_n * ARENA_W)
                    py = int(ARENA_Y + gy_n * ARENA_H)
                    cv2.circle(canvas, (px, py), 24, (75, 95, 125), 1, cv2.LINE_AA)
                    cv2.drawMarker(canvas, (px, py), (95, 125, 165), cv2.MARKER_CROSS, 12, 1)

            # Brief click feedback flash
            if course.last_feedback is not None:
                fx, fy, f_hit, f_ts = course.last_feedback
                if now_ms - f_ts < 450:
                    col = (80, 235, 130) if f_hit else (70, 130, 255)
                    cv2.circle(canvas, (int(round(fx)), int(round(fy))), 14, col, 2, cv2.LINE_AA)

            # Virtual Photon cursor inside sandbox arena:
            # ◯ moving -> ⊙ pinch stance ready (locked) -> subtle expand-shrink pop on click!
            if live_level == "sandbox" and controller.is_active:
                vx, vy = int(round(controller.cursor_pos[0])), int(round(controller.cursor_pos[1]))
                is_dot = controller.state in (AirTouchState.PRE_PINCH, AirTouchState.DOUBLE_CLICK_WINDOW)
                pop_scale = compute_click_pop_scale(float(now_ms - click_pop_start_ms))
                r_outer = max(10, int(round(13.0 * pop_scale)))
                r_dot = max(3, int(round(3.5 * pop_scale)))
                ring_col = (240, 248, 255) if controller.state != AirTouchState.CLUTCH_PAUSED else (180, 200, 130)
                cv2.circle(canvas, (vx, vy), r_outer + 1, (20, 20, 20), 4, cv2.LINE_AA)
                cv2.circle(canvas, (vx, vy), r_outer, ring_col, 2, cv2.LINE_AA)
                if is_dot:
                    cv2.circle(canvas, (vx, vy), r_dot + 1, (20, 20, 20), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (vx, vy), r_dot, (255, 255, 255), -1, cv2.LINE_AA)

            # PiP Camera preview in right sidebar
            pip = _draw_pip_camera(
                last_frame_bgr,
                last_landmarks_px,
                cfg,
                pip_w=SIDEBAR_W,
                pip_h=210,
            )
            canvas[ARENA_Y : ARENA_Y + 210, SIDEBAR_X : SIDEBAR_X + SIDEBAR_W] = pip
            cv2.rectangle(
                canvas,
                (SIDEBAR_X, ARENA_Y),
                (SIDEBAR_X + SIDEBAR_W, ARENA_Y + 210),
                (85, 95, 115),
                1,
            )

            # Draw crisp Chinese HUD text via Pillow
            pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)

            # Top header bar
            level_color = {
                "sandbox": (100, 225, 175),
                "live_move": (255, 205, 90),
                "live_full": (255, 115, 115),
            }[live_level]
            rec_tag = "  ● REC" if video_writer is not None else ""
            draw.text(
                (ARENA_X, 16),
                f"AirTouch Phase 1 靶场  |  [{live_level.upper()}]  |  状态: {controller.state.value}{rec_tag}",
                fill=(255, 95, 95) if (video_writer is not None and int(now_mono * 2) % 2 == 0) else level_color,
                font=font_title,
            )
            cue = status_banner[:44]
            if controller.cfg.double_click_enabled and live_level != "live_move":
                if controller.state == AirTouchState.PINCHED:
                    cue = "首击完成 · 稍微松开"
                elif controller.state == AirTouchState.DOUBLE_CLICK_WINDOW:
                    cue = "已松开 · 可以再捏"
            draw.text((ARENA_X + 520, 18), cue, fill=(215, 225, 240), font=font_sm)

            # Target size label or No-Click checklist banner
            if not no_click_mode:
                draw.text(
                    (tcx - 16, tcy - rad - 20),
                    f"{tgt.diameter}px",
                    fill=(210, 235, 255),
                    font=font_sm,
                )
            else:
                draw.text(
                    (ARENA_X + 18, ARENA_Y + 14),
                    "NO-CLICK 负样本测试（全程收起拇指、不主动点击）：左右扫 / 上下移 / 画圆 / 指四角 / 转手腕 / 快速反向 / 远近 / 握拳离合",
                    fill=(255, 225, 140),
                    font=font_sm,
                )

            # Sidebar telemetry
            sy = ARENA_Y + 220
            at = controller.cfg
            infer_fps = 0.0
            if len(infer_times) >= 2:
                span_s = infer_times[-1] - infer_times[0]
                if span_s > 0.05:
                    infer_fps = (len(infer_times) - 1) / span_s
            s = course.summary()

            info_lines = [
                (f"FPS: Raw {camera.raw_fps:.1f} / Infer {infer_fps:.1f} | L={last_scale_l:.0f}px", (185, 210, 235)),
                (
                    f"d48:{last_d48:.2f} d45:{last_d45:.2f} 角:{last_t_ang:.0f}° 直:{last_t_straight:.2f}",
                    (225, 235, 245),
                ),
                (
                    f"A(lat):{last_t_lat:+.2f} perp:{last_t_perp:.2f} | 3D:{last_abd_3d:+.2f}/{last_lx_3d:+.2f}",
                    (120, 240, 255),
                ),
                (
                    f"WH_MOUSE_LL: {'正常' if monitor.is_healthy else '异常'} | 主臂:[B]Arm {controller.active_arm}",
                    (110, 230, 150) if monitor.is_healthy else (255, 110, 110),
                ),
                ("--- Shadow C(3D) vs A(基线) ---", (150, 165, 190)),
                (
                    f"Arm C(3D): ⊙={arm_c_stats.stance_entries} 冻={arm_c_stats.freeze_total_ms}ms 点={arm_c_stats.clicks}",
                    (255, 225, 130) if controller.active_arm == "C" else (200, 210, 225),
                ),
                (
                    f"Arm A(基): ⊙={arm_a_stats.stance_entries} 冻={arm_a_stats.freeze_total_ms}ms 点={arm_a_stats.clicks}",
                    (255, 225, 130) if controller.active_arm == "A" else (200, 210, 225),
                ),
                ("--- 操控与靶场指标 ---", (150, 165, 190)),
                (
                    f"有效移动: {effective_move_ms/1000.0:.1f}s | 丢手:{controller.hand_loss_freeze_count} 稳住:{controller.glitch_hold_count} 离合:{controller.clutch_count}",
                    (130, 235, 180),
                ),
                (
                    f"命中:{s['hits']}/{s['total']} 双击:{controller.double_click_count} | 抖动:{jitter_rms_px:.1f}px",
                    (225, 235, 245),
                ),
                (f"[M]{at.mapping_mode} [P]{at.anchor_mode} [W]双击:{'ON' if at.double_click_enabled else 'OFF'} [F]{'ON' if at.one_euro_enabled else 'OFF'}", (220, 230, 245)),
                ("--- 快捷键 ---", (150, 165, 190)),
                ("Space: 激活/暂停 | Esc: 全局急停", (190, 200, 220)),
                ("1:Sandbox 2:LiveMove 3:LiveFull", (190, 200, 220)) if allow_live_full else ("1:Sandbox  2:LiveMove  N:切NoClick", (190, 200, 220)),
                ("B:切主臂 | W:双击开关 | S:存报", (160, 235, 210)),
                ("M/P/F/D/K/C: 算法 | R:重载 | Q:退出", (190, 200, 220)),
            ]
            for text, col in info_lines:
                draw.text((SIDEBAR_X, sy), text, fill=col, font=font_sm)
                sy += 24

            out_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            if video_writer is not None and (now_mono - last_video_write_mono) >= 0.048:
                video_writer.write(out_bgr)
                last_video_write_mono = now_mono
            cv2.imshow(WINDOW_NAME, out_bgr)

            key = cv2.waitKey(10) & 0xFF
            if key == ord("q") or key == ord("Q"):
                break
            elif key == 27:  # Esc
                _deactivate_now("Esc 退出控制")
                status_banner = "Esc -> 已停止 AirTouch 控制"
            elif key == ord(" "):
                if controller.is_active:
                    _deactivate_now("Space 暂停")
                    status_banner = "已暂停 AirTouch（按 Space 重新激活）"
                else:
                    _activate_now()
                    status_banner = f"AirTouch 已激活 [{live_level.upper()}]"
            elif key == ord("1"):
                _switch_live_level("sandbox")
            elif key == ord("2"):
                _switch_live_level("live_move")
            elif key == ord("3"):
                _switch_live_level("live_full")
            elif key in (ord("m"), ord("M")):
                new_cfg = copy.deepcopy(controller.cfg)
                new_cfg.mapping_mode = "absolute" if new_cfg.mapping_mode == "relative" else "relative"
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"映射模式 -> {new_cfg.mapping_mode}"
            elif key in (ord("p"), ord("P")):
                order = ("palm4", "p5", "p8")
                new_cfg = copy.deepcopy(controller.cfg)
                idx = order.index(new_cfg.anchor_mode) if new_cfg.anchor_mode in order else 0
                new_cfg.anchor_mode = order[(idx + 1) % len(order)]
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"追踪锚点 -> {new_cfg.anchor_mode}"
            elif key in (ord("f"), ord("F")):
                new_cfg = copy.deepcopy(controller.cfg)
                new_cfg.one_euro_enabled = not new_cfg.one_euro_enabled
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"One Euro Filter -> {'ON' if new_cfg.one_euro_enabled else 'OFF'}"
            elif key in (ord("d"), ord("D")):
                new_cfg = copy.deepcopy(controller.cfg)
                new_cfg.deadzone_enabled = not new_cfg.deadzone_enabled
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"静止微死区 -> {'ON' if new_cfg.deadzone_enabled else 'OFF'}"
            elif key in (ord("k"), ord("K")):
                new_cfg = copy.deepcopy(controller.cfg)
                new_cfg.clutch_enabled = not new_cfg.clutch_enabled
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"离合(Clutch) -> {'ON' if new_cfg.clutch_enabled else 'OFF'}"
            elif key in (ord("c"), ord("C")):
                order = ("open_stance", "pre_pinch_freeze", "dynamic_rewind", "basic")
                new_cfg = copy.deepcopy(controller.cfg)
                idx = order.index(new_cfg.pinch_strategy) if new_cfg.pinch_strategy in order else 0
                new_cfg.pinch_strategy = order[(idx + 1) % len(order)]
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"捏合策略 -> {new_cfg.pinch_strategy}"
            elif key in (ord("7"), ord("8"), ord("9")):
                label = {"7": "正常移动", "8": "张开架势", "9": "捏紧点击"}[chr(key)]
                cal_mode = label
                cal_until_mono = now_mono + 2.0
                cal_samples.clear()
                status_banner = f"正在采样 2 秒 [{label}]，请保持该手型..."
            elif key in (ord("w"), ord("W")):
                new_cfg = copy.deepcopy(controller.cfg)
                new_cfg.double_click_enabled = not new_cfg.double_click_enabled
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"短程连续捏合双击 -> {'ON' if new_cfg.double_click_enabled else 'OFF (回退Phase 1)'}"
            elif key in (ord("v"), ord("V")):
                photon_enabled = not photon_enabled
                photon.set_enabled(photon_enabled)
                status_banner = f"Photon 桌面指示器 -> {'ON' if photon_enabled else 'OFF'}"
            elif key in (ord("b"), ord("B")):
                new_cfg = copy.deepcopy(controller.cfg)
                new_cfg.stance_arm = "A" if controller.active_arm == "C" else "C"
                cfg.airtouch = new_cfg
                controller.apply_config(new_cfg)
                status_banner = f"主臂切换 -> Arm {new_cfg.stance_arm} ({'3D palm-local' if new_cfg.stance_arm == 'C' else '2D t_lat 基线'})"
            elif key in (ord("n"), ord("N")):
                _deactivate_now("切换测试模式（清理状态并重置计时）")
                no_click_mode = not no_click_mode
                course.reset(now_ms)
                arm_a_stats.reset()
                arm_b_stats.reset()
                arm_c_stats.reset()
                target_stance_entries = 0
                for _k in target_phase_ms:
                    target_phase_ms[_k] = 0
                effective_move_ms = 0
                active_session_ms = 0
                hand_loss_freeze_ms = 0
                last_active_tick_ms = None
                status_banner = f"测试模式 -> {'NO-CLICK 负样本测试' if no_click_mode else 'TARGET 靶场测试'}（已重置计时，按 Space 激活）"
            elif key in (ord("r"), ord("R")):
                reloaded = load_config(DEFAULT_CONFIG_PATH)
                cfg = reloaded
                controller.apply_config(copy.deepcopy(cfg.airtouch))
                course.reset(now_ms)
                sandbox_cursor_pos = arena_bounds.center
                arm_a_stats.reset()
                arm_b_stats.reset()
                arm_c_stats.reset()
                target_stance_entries = 0
                for _k in target_phase_ms:
                    target_phase_ms[_k] = 0
                effective_move_ms = 0
                active_session_ms = 0
                hand_loss_freeze_ms = 0
                last_active_tick_ms = None
                status_banner = "已热重载 config.json 并清零统计"
            elif key in (ord("s"), ord("S")):
                rpt = _save_report(
                    course,
                    controller,
                    jitter_rms_px,
                    cfg,
                    no_click_mode=no_click_mode,
                    arm_a_stats=arm_a_stats,
                    arm_b_stats=arm_b_stats,
                    arm_c_stats=arm_c_stats,
                    effective_move_ms=effective_move_ms,
                    active_session_ms=active_session_ms,
                    hand_loss_freeze_ms=hand_loss_freeze_ms,
                )
                status_banner = f"已保存报告: {rpt.name}" if rpt else "暂无足够记录可保存"

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        _deactivate_now("退出清理")
        rpt = _save_report(
            course,
            controller,
            jitter_rms_px,
            cfg,
            no_click_mode=no_click_mode,
            arm_a_stats=arm_a_stats,
            arm_b_stats=arm_b_stats,
            arm_c_stats=arm_c_stats,
            effective_move_ms=effective_move_ms,
            active_session_ms=active_session_ms,
            hand_loss_freeze_ms=hand_loss_freeze_ms,
        )
        if video_writer is not None:
            video_writer.release()
        if csv_file is not None:
            csv_file.close()
        monitor.stop()
        photon.shutdown()
        tracker.close()
        camera.stop()
        cv2.destroyAllWindows()
        if rec_video_path is not None:
            print(f"[AirTouch] 诊断录屏已保存: {rec_video_path}", flush=True)
        if rec_csv_path is not None:
            print(f"[AirTouch] 逐帧遥测已保存: {rec_csv_path}", flush=True)
        if rpt is not None:
            print(f"[AirTouch] 实测报告已保存: {rpt}", flush=True)
        print("[AirTouch] 已干净退出（钩子、Photon、摄像头全部释放）", flush=True)


if __name__ == "__main__":
    main()
