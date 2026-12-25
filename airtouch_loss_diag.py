"""AirTouch Hand-Tracking Stability & Skin-Background Loss Diagnostic Tool.

Non-invasive diagnostic harness (does NOT alter C1 stance, pinch thresholds, or movement mapping):
1. Classifies every hand-loss frame across 6 distinct layers:
   - mp_no_hands             : MediaPipe returned 0 hands
   - handedness_flip         : MediaPipe returned hand(s), but label flipped away from target
   - handedness_low_score    : MediaPipe returned target label, but score < min_handedness_score
   - continuity_jump         : HandTracker continuity check triggered hand_swapped (jump > max_jump*L)
   - identity_uncertain      : Multi-hand ambiguity or handedness track conflict
   - ctrl_track_id_mismatch  : HandTracker has valid hand, but AirTouchController froze due to track_id/handedness lock
   - ctrl_freeze_other       : Other AirTouchController internal freeze
   - cam_or_infer_error      : Camera stall/disconnect or MediaPipe inference exception
2. Guides 5 controlled background conditions (keys 1-5, Space to start/stop repeatable trials):
   [1] 白墙背景前移动
   [2] 深色衣服背景前移动
   [3] 脸部前方移动
   [4] 脖子附近移动
   [5] 同空间位置移开身体皮肤背景
3. Records per-episode & per-frame diagnostics + optional opt-in video (--record) and generates
   a structured Markdown comparison report in reports/.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.airtouch import AirTouchController, AirTouchState, ScreenBounds
from src.airtouch.controller import AirTouchObservation
from src.camera import FixedTimelinePacer, LatestFrameCamera
from src.config import DEFAULT_CONFIG_PATH, AppConfig, load_config
from src.hand_tracker import HAND_CONNECTIONS, HandTracker, TrackingResult

WINDOW_NAME = "AirTouch Hand-Loss Stability Diagnostics (6-Layer)"
WIN_W = 1180
WIN_H = 680
CAM_W = 720
CAM_H = 540

CONDITIONS: tuple[tuple[str, str], ...] = (
    ("1_white_wall", "1: 白墙背景前移动"),
    ("2_dark_cloth", "2: 深色衣服背景前移动"),
    ("3_face_front", "3: 脸部前方移动"),
    ("4_neck_skin", "4: 脖子附近移动"),
    ("5_same_pos_no_skin", "5: 同空间位置(移开皮肤背景)"),
)


def classify_loss_layer(
    tr: TrackingResult | None,
    *,
    ctrl_state: AirTouchState,
    ctrl_active_track_id: int,
    ctrl_active_handedness: str,
    cam_or_infer_error: str = "",
) -> tuple[str, str]:
    """Return (layer_code, human_reason) pinpointing the exact layer causing loss/freeze."""
    if cam_or_infer_error:
        return "cam_or_infer_error", cam_or_infer_error
    if tr is None:
        return "cam_or_infer_error", "无新摄像头帧"

    # Layer 1-4: HandTracker / MediaPipe layer
    if tr.loss_layer == "mp_no_hands":
        return "mp_no_hands", "MediaPipe 未输出任何手部关键点"
    if tr.loss_layer == "handedness_flip":
        return "handedness_flip", f"左右手分类翻转 ({tr.raw_hands_summary})"
    if tr.loss_layer == "handedness_low_score":
        return "handedness_low_score", f"左右手置信度不足 ({tr.raw_hands_summary})"
    if tr.loss_layer in ("identity_uncertain_multi", "handedness_changed_track"):
        return "identity_uncertain", f"{tr.status_note} ({tr.raw_hands_summary})"
    if tr.loss_layer == "continuity_jump":
        return "continuity_jump", f"关键点跳变 {tr.jump_dist_l:.2f}L > 阈值 ({tr.status_note})"

    # Layer 5: HandTracker returned valid target_hand, check if AirTouchController still froze!
    if ctrl_state in (AirTouchState.FROZEN_HAND_LOSS, AirTouchState.IDLE):
        if tr.target_hand is not None:
            if ctrl_active_track_id != 0 and tr.track_id != 0 and tr.track_id != ctrl_active_track_id:
                return (
                    "ctrl_track_id_mismatch",
                    f"Controller 锁定旧 track_id={ctrl_active_track_id} != 新 track_id={tr.track_id}",
                )
            if (
                ctrl_active_handedness
                and tr.target_hand.handedness
                and tr.target_hand.handedness != ctrl_active_handedness
            ):
                return (
                    "ctrl_handedness_mismatch",
                    f"Controller 锁定旧手别={ctrl_active_handedness} != {tr.target_hand.handedness}",
                )
            if tr.target_hand.palm_scale_px < 1e-6:
                return "ctrl_freeze_other", "掌尺 L 无效"
            return "ctrl_freeze_other", f"Controller 处于 {ctrl_state.value}"

    return "ok", ""


@dataclass
class LossEpisode:
    condition_id: str
    trial_num: int
    start_sec: float
    end_sec: float
    duration_ms: int
    recovery_ms: int  # -1 if ended by timeout/stop without recovering
    primary_layer: str
    all_layers: str
    pre_x: float
    pre_y: float
    pre_l_px: float
    pre_handedness: str
    pre_score: float
    pre_track_id: int
    trigger_raw_hands: str
    trigger_jump_l: float
    trigger_scale_ratio: float
    trigger_reason: str
    post_x: float = -1.0
    post_y: float = -1.0
    post_l_px: float = 0.0
    post_track_id: int = 0
    timed_out_to_idle: bool = False


@dataclass
class TrialSummary:
    condition_id: str
    trial_num: int
    duration_ms: int
    valid_frames: int
    loss_frames: int
    raw_miss_frames: int = 0
    ctrl_extra_freeze_ms: int = 0
    total_freeze_ms: int = 0
    false_timeouts: int = 0
    rebinds: int = 0
    recovery_jumps: int = 0
    recovery_clicks: int = 0
    valid_to_recover_ms: list[int] = field(default_factory=list)
    episodes: list[LossEpisode] = field(default_factory=list)
    layer_frame_counts: Counter = field(default_factory=Counter)


class LossEpisodeTracker:
    """Tracks continuous hand-loss episodes with pre-loss & post-recovery telemetry."""

    def __init__(self) -> None:
        self.active_ep: LossEpisode | None = None
        self._ep_start_ms: int = 0
        self._ep_layers: list[str] = []
        self.last_ok_x: float = -1.0
        self.last_ok_y: float = -1.0
        self.last_ok_l: float = 0.0
        self.last_ok_hand: str = ""
        self.last_ok_score: float = 0.0
        self.last_ok_track_id: int = 0

    def reset(self) -> None:
        self.active_ep = None
        self._ep_start_ms = 0
        self._ep_layers.clear()
        self.last_ok_x = -1.0
        self.last_ok_y = -1.0
        self.last_ok_l = 0.0
        self.last_ok_hand = ""
        self.last_ok_score = 0.0
        self.last_ok_track_id = 0

    def update(
        self,
        *,
        condition_id: str,
        trial_num: int,
        t_sec: float,
        t_ms: int,
        layer: str,
        reason: str,
        tr: TrackingResult | None,
        ctrl_state: AirTouchState,
    ) -> LossEpisode | None:
        """Feed one active-trial frame; returns completed LossEpisode when recovered or timed out."""
        if layer == "ok" and tr is not None and tr.target_hand is not None:
            th = tr.target_hand
            cx, cy = float(th.palm_center_px[0]), float(th.palm_center_px[1])
            completed: LossEpisode | None = None
            if self.active_ep is not None:
                dur = max(1, t_ms - self._ep_start_ms)
                self.active_ep.end_sec = t_sec
                self.active_ep.duration_ms = dur
                self.active_ep.recovery_ms = dur
                self.active_ep.all_layers = ">".join(self._ep_layers)
                self.active_ep.post_x = cx
                self.active_ep.post_y = cy
                self.active_ep.post_l_px = float(th.palm_scale_px)
                self.active_ep.post_track_id = int(tr.track_id)
                completed = self.active_ep
                self.active_ep = None
                self._ep_layers.clear()
            self.last_ok_x = cx
            self.last_ok_y = cy
            self.last_ok_l = float(th.palm_scale_px)
            self.last_ok_hand = th.handedness
            self.last_ok_score = float(th.handedness_score)
            self.last_ok_track_id = int(tr.track_id)
            return completed

        # Loss / freeze frame
        if self.active_ep is None:
            self._ep_start_ms = t_ms
            self._ep_layers = [layer]
            self.active_ep = LossEpisode(
                condition_id=condition_id,
                trial_num=trial_num,
                start_sec=t_sec,
                end_sec=t_sec,
                duration_ms=0,
                recovery_ms=-1,
                primary_layer=layer,
                all_layers=layer,
                pre_x=self.last_ok_x,
                pre_y=self.last_ok_y,
                pre_l_px=self.last_ok_l,
                pre_handedness=self.last_ok_hand,
                pre_score=self.last_ok_score,
                pre_track_id=self.last_ok_track_id,
                trigger_raw_hands=tr.raw_hands_summary if tr is not None else "",
                trigger_jump_l=float(tr.jump_dist_l) if tr is not None else 0.0,
                trigger_scale_ratio=float(tr.scale_ratio) if tr is not None else 1.0,
                trigger_reason=reason,
            )
        else:
            if not self._ep_layers or self._ep_layers[-1] != layer:
                self._ep_layers.append(layer)
            self.active_ep.end_sec = t_sec
            self.active_ep.duration_ms = max(0, t_ms - self._ep_start_ms)
            self.active_ep.all_layers = ">".join(self._ep_layers)
            if ctrl_state == AirTouchState.IDLE:
                self.active_ep.timed_out_to_idle = True
        return None

    def flush_open(self, t_sec: float, t_ms: int) -> LossEpisode | None:
        if self.active_ep is None:
            return None
        self.active_ep.end_sec = t_sec
        self.active_ep.duration_ms = max(1, t_ms - self._ep_start_ms)
        self.active_ep.all_layers = ">".join(self._ep_layers)
        ep = self.active_ep
        self.active_ep = None
        self._ep_layers.clear()
        return ep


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


def _draw_camera_overlay(
    frame_bgr: np.ndarray | None,
    tr: TrackingResult | None,
    *,
    layer: str,
    mirror_x: bool,
    out_w: int,
    out_h: int,
) -> np.ndarray:
    if frame_bgr is None:
        blank = np.full((out_h, out_w, 3), (28, 32, 40), dtype=np.uint8)
        return blank
    vis = frame_bgr.copy()
    fh, fw = vis.shape[:2]

    if tr is not None and tr.all_hands:
        for h in tr.all_hands:
            is_target = tr.target_hand is not None and h is tr.target_hand and layer == "ok"
            col = (90, 235, 130) if is_target else (45, 140, 255)
            pts = np.round(h.landmarks_px).astype(np.int32)
            for a, b in HAND_CONNECTIONS:
                cv2.line(vis, tuple(pts[a]), tuple(pts[b]), col, 2, cv2.LINE_AA)
            for i in range(21):
                cv2.circle(vis, tuple(pts[i]), 3, col, -1)
            # Draw raw handedness + score near wrist (in unmirrored frame first, then flip cleanly)
            wx, wy = int(pts[0][0]), int(pts[0][1])
            cv2.circle(vis, (wx, wy), 6, (255, 255, 255), 2)

    if mirror_x:
        vis = cv2.flip(vis, 1)

    vis = cv2.resize(vis, (out_w, out_h), interpolation=cv2.INTER_AREA)

    # Draw readable labels AFTER mirroring/resizing so text isn't reversed
    sx = out_w / max(1, fw)
    sy = out_h / max(1, fh)
    if tr is not None and tr.all_hands:
        for h in tr.all_hands:
            is_target = tr.target_hand is not None and h is tr.target_hand and layer == "ok"
            col = (90, 235, 130) if is_target else (60, 165, 255)
            cx = float(h.palm_center_px[0])
            cy = float(h.palm_center_px[1])
            dx = int((fw - cx) * sx) if mirror_x else int(cx * sx)
            dy = int(cy * sy)
            tag = f"{h.handedness}:{h.handedness_score:.2f} L={h.palm_scale_px:.0f}"
            cv2.putText(vis, tag, (max(8, dx - 60), max(22, dy - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 15, 15), 3, cv2.LINE_AA)
            cv2.putText(vis, tag, (max(8, dx - 60), max(22, dy - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)

    if layer != "ok":
        cv2.rectangle(vis, (0, 0), (out_w - 1, out_h - 1), (60, 75, 255), 4)
    return vis


def _save_diag_report(
    trials: list[TrialSummary],
    cfg: AppConfig,
    *,
    ts_str: str,
    episodes_csv_path: Path,
    frames_csv_path: Path | None,
    video_path: Path | None,
) -> Path | None:
    if not trials:
        return None
    reports_dir = Path(__file__).resolve().parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_md = reports_dir / f"airtouch_loss_diag_{ts_str}.md"

    all_eps = [ep for t in trials for ep in t.episodes]
    with episodes_csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "condition_id",
                "trial_num",
                "start_sec",
                "end_sec",
                "duration_ms",
                "recovery_ms",
                "timed_out_to_idle",
                "primary_layer",
                "all_layers",
                "pre_x",
                "pre_y",
                "pre_L_px",
                "pre_handedness",
                "pre_score",
                "pre_track_id",
                "trigger_raw_hands",
                "trigger_jump_l",
                "trigger_scale_ratio",
                "trigger_reason",
                "post_x",
                "post_y",
                "post_L_px",
                "post_track_id",
            ]
        )
        for ep in all_eps:
            w.writerow(
                [
                    ep.condition_id,
                    ep.trial_num,
                    f"{ep.start_sec:.3f}",
                    f"{ep.end_sec:.3f}",
                    ep.duration_ms,
                    ep.recovery_ms,
                    1 if ep.timed_out_to_idle else 0,
                    ep.primary_layer,
                    ep.all_layers,
                    f"{ep.pre_x:.1f}",
                    f"{ep.pre_y:.1f}",
                    f"{ep.pre_l_px:.1f}",
                    ep.pre_handedness,
                    f"{ep.pre_score:.3f}",
                    ep.pre_track_id,
                    ep.trigger_raw_hands,
                    f"{ep.trigger_jump_l:.2f}",
                    f"{ep.trigger_scale_ratio:.2f}",
                    ep.trigger_reason,
                    f"{ep.post_x:.1f}",
                    f"{ep.post_y:.1f}",
                    f"{ep.post_l_px:.1f}",
                    ep.post_track_id,
                ]
            )

    tk = cfg.tracker
    lines = [
        f"# AirTouch 手部追踪稳定性与丢手分层诊断报告 ({ts_str})",
        "",
        "## 配置快照（未改动 C1 / 捏合 / 映射基线）",
        f"- 摄像头: `{cfg.camera.width}x{cfg.camera.height}` | 采集 `{cfg.camera.capture_fps} FPS` | 推理 `{cfg.camera.target_fps} FPS`",
        f"- MediaPipe HandLandmarker: `num_hands={tk.num_hands}`, `det={tk.min_hand_detection_confidence}`, `pres={tk.min_hand_presence_confidence}`, `track={tk.min_tracking_confidence}`",
        f"- HandTracker 连续性: `target={tk.target_handedness}`, `min_handedness_score={tk.min_handedness_score}`, `max_jump={tk.same_hand_max_jump_scale}L`",
        f"- AirTouch 丢手超时: `hand_loss_cancel_ms={cfg.airtouch.hand_loss_cancel_ms} ms`",
        f"- 关联数据: `{episodes_csv_path.name}`"
        + (f" | `{frames_csv_path.name}`" if frames_csv_path else "")
        + (f" | `{video_path.name}`" if video_path else ""),
        "",
        "## 一、五组背景对照实验汇总",
        "| 实验组 | 试次数 | 总时长 | 有效帧 / 丢手帧 | 丢手次数 | 累计丢手时长 | 平均恢复耗时 | 超时退回待机 | 首要触发层分布 |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for cid, cname in CONDITIONS:
        sub = [t for t in trials if t.condition_id == cid]
        if not sub:
            lines.append(f"| {cname} | 0 | - | - | - | - | - | - | 未测 |")
            continue
        tot_ms = sum(t.duration_ms for t in sub)
        v_f = sum(t.valid_frames for t in sub)
        l_f = sum(t.loss_frames for t in sub)
        eps = [ep for t in sub for ep in t.episodes]
        tot_loss_ms = sum(ep.duration_ms for ep in eps)
        recs = [ep.recovery_ms for ep in eps if ep.recovery_ms >= 0]
        mean_rec = f"{sum(recs) / len(recs):.0f} ms" if recs else "-"
        timeouts = sum(1 for ep in eps if ep.timed_out_to_idle)
        prim_cnt = Counter(ep.primary_layer for ep in eps)
        prim_str = ", ".join(f"{k}:{v}" for k, v in prim_cnt.most_common()) or "无"
        lines.append(
            f"| {cname} | {len(sub)} | {tot_ms / 1000.0:.1f} s | {v_f} / {l_f} | {len(eps)} | {tot_loss_ms} ms | {mean_rec} | {timeouts} | {prim_str} |"
        )

    lines.extend(
        [
            "",
            "## 二、全部丢手事件按触发层汇总",
            "| 触发层 | 首次触发次数 | 占比 | 总持续帧数 | 说明 |",
            "| :--- | ---: | ---: | ---: | :--- |",
        ]
    )
    all_prim = Counter(ep.primary_layer for ep in all_eps)
    all_frame_layers = Counter()
    for t in trials:
        all_frame_layers.update(t.layer_frame_counts)
    layer_desc = {
        "mp_no_hands": "MediaPipe detect_for_video 完全未输出手部关键点",
        "handedness_flip": "MediaPipe 输出关键点但左右手标签翻转为非目标手",
        "handedness_low_score": "目标手左右手分类置信度低于 min_handedness_score",
        "continuity_jump": "HandTracker 判定单帧位移跳变超阈值 (hand_swapped)",
        "identity_uncertain": "多手歧义或手别跳变触发 identity_uncertain",
        "ctrl_track_id_mismatch": "HandTracker 有有效手，但 AirTouchController 锁定旧 track_id 持续冻结",
        "ctrl_handedness_mismatch": "AirTouchController 锁定旧手别持续冻结",
        "ctrl_freeze_other": "AirTouchController 其他内部冻结",
        "cam_or_infer_error": "摄像头断帧/超时或推理异常",
    }
    total_ep_n = max(1, len(all_eps))
    for k, cnt in all_prim.most_common():
        lines.append(
            f"| `{k}` | {cnt} | {100.0 * cnt / total_ep_n:.1f}% | {all_frame_layers.get(k, 0)} | {layer_desc.get(k, '')} |"
        )
    if not all_prim:
        lines.append("| (无丢手事件) | 0 | 0% | 0 | 全程追踪稳定 |")

    # Also highlight cascading ctrl_track_id_mismatch frames even when triggered by continuity_jump
    if all_frame_layers.get("ctrl_track_id_mismatch", 0) > 0:
        lines.extend(
            [
                "",
                f"> **重点发现**：检测到 **`{all_frame_layers['ctrl_track_id_mismatch']}` 帧** `ctrl_track_id_mismatch`（HandTracker 已输出有效手，但 `AirTouchController` 因 `track_id` 递增未同步而持续冻结直至 2500 ms 超时）。",
            ]
        )

    # Section 3: Xilu's 6 formal acceptance metrics across all completed trials
    tot_f = sum(t.valid_frames + t.loss_frames for t in trials)
    tot_raw_miss = sum(t.raw_miss_frames for t in trials)
    tot_extra_ms = sum(t.ctrl_extra_freeze_ms for t in trials)
    tot_frz_ms = sum(t.total_freeze_ms for t in trials)
    tot_fto = sum(t.false_timeouts for t in trials)
    tot_rebinds = sum(t.rebinds for t in trials)
    tot_jumps = sum(t.recovery_jumps for t in trials)
    tot_rclicks = sum(t.recovery_clicks for t in trials)
    all_rec_lat = [ms for t in trials for ms in t.valid_to_recover_ms]
    med_lat = f"{float(np.median(all_rec_lat)):.0f} ms" if all_rec_lat else "-"
    p95_lat = f"{float(np.percentile(all_rec_lat, 95)):.0f} ms" if all_rec_lat else "-"
    lines.extend(
        [
            "",
            "## 三、稳定性六项核心验收指标汇总",
            "| 验收指标 | 实测值 |",
            "| :--- | :--- |",
            f"| 原始模型/Tracker 漏检率 | **{tot_raw_miss} / {tot_f}** ({(100.0 * tot_raw_miss / max(1, tot_f)):.1f}%) |",
            f"| 控制器额外冻结时长 | **{tot_extra_ms} ms** ({tot_extra_ms / 1000.0:.2f} s) |",
            f"| 有效目标手重现 → 恢复控制耗时 (中位 / P95) | **{med_lat} / {p95_lat}** (n={len(all_rec_lat)}) |",
            f"| `track_id` 不匹配导致的假超时次数 | **{tot_fto}** 次 |",
            f"| 全部丢手累计冻结时长（含超时） | **{tot_frz_ms} ms** ({tot_frz_ms / 1000.0:.2f} s) |",
            f"| P0 成功重绑定次数 / 恢复跳变 / 恢复误点击 | **{tot_rebinds}** 次 / **{tot_jumps}** / **{tot_rclicks}** |",
        ]
    )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="AirTouch 6-Layer Hand-Loss Stability Diagnostic Tool")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Opt-in diagnostic recording: save camera+HUD MP4 and per-frame CSV into reports/",
    )
    args = parser.parse_args()

    cfg = load_config(DEFAULT_CONFIG_PATH)
    camera = LatestFrameCamera(cfg.camera)
    camera.start()
    tracker = HandTracker(cfg.tracker)
    controller = AirTouchController(cfg.airtouch)
    pacer = FixedTimelinePacer(cfg.camera.target_fps)
    arena_bounds = ScreenBounds(0.0, 0.0, 1280.0, 720.0)

    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    reports_dir = Path(__file__).resolve().parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    episodes_csv_path = reports_dir / f"airtouch_loss_episodes_{ts_str}.csv"
    frames_csv_path: Path | None = None
    video_path: Path | None = None
    frames_csv_file = None
    frames_csv_writer = None
    video_writer: cv2.VideoWriter | None = None

    if args.record:
        frames_csv_path = reports_dir / f"airtouch_loss_frames_{ts_str}.csv"
        video_path = reports_dir / f"airtouch_loss_video_{ts_str}.mp4"
        frames_csv_file = frames_csv_path.open("w", encoding="utf-8", newline="")
        frames_csv_writer = csv.writer(frames_csv_file)
        frames_csv_writer.writerow(
            [
                "t_sec",
                "condition_id",
                "trial_num",
                "trial_active",
                "loss_layer",
                "ctrl_state",
                "raw_hand_count",
                "raw_hands_summary",
                "best_handedness",
                "best_score",
                "tracker_track_id",
                "ctrl_track_id",
                "hand_x",
                "hand_y",
                "L_px",
                "jump_dist_l",
                "scale_ratio",
                "infer_ms",
                "reason",
            ]
        )
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_path), fourcc, 20.0, (WIN_W, WIN_H))
        if not video_writer.isOpened():
            video_writer = None

    cond_idx = 0
    trial_active = False
    trial_start_mono = 0.0
    trial_start_ms = 0
    trial_counts: Counter = Counter()
    current_trial: TrialSummary | None = None
    completed_trials: list[TrialSummary] = []
    ep_tracker = LossEpisodeTracker()
    trial_in_loss = False
    trial_first_valid_reappear_ms: int | None = None
    trial_prev_t_ms: int | None = None
    trial_saved_pos: tuple[float, float] = arena_bounds.center
    trial_rebind_base: int = 0

    font_title = _load_font(17)
    font_sm = _load_font(13)
    start_mono = time.perf_counter()
    last_seq = 0
    last_frame_bgr = None
    last_tr: TrackingResult | None = None
    last_layer = "ok"
    last_reason = ""
    last_infer_ts_ms = 0
    last_pkt_mono = time.perf_counter()
    last_video_mono = 0.0
    infer_times: deque[float] = deque(maxlen=30)
    status_banner = "按 1~5 选背景组 | 按 Space 开始/结束单次试次 | S 保存报告 | Q 退出"

    def _start_trial(now_mono: float, rel_ms: int) -> None:
        nonlocal trial_active, trial_start_mono, trial_start_ms, current_trial, status_banner
        nonlocal trial_in_loss, trial_first_valid_reappear_ms, trial_prev_t_ms, trial_saved_pos, trial_rebind_base
        cid, cname = CONDITIONS[cond_idx]
        trial_counts[cid] += 1
        tnum = trial_counts[cid]
        tracker.reset_tracking()
        controller.activate(arena_bounds.center, note=f"诊断试次 {cid}#{tnum}")
        ep_tracker.reset()
        trial_in_loss = False
        trial_first_valid_reappear_ms = None
        trial_prev_t_ms = None
        trial_saved_pos = controller.cursor_pos
        trial_rebind_base = controller.rebind_count
        trial_active = True
        trial_start_mono = now_mono
        trial_start_ms = rel_ms
        current_trial = TrialSummary(
            condition_id=cid,
            trial_num=tnum,
            duration_ms=0,
            valid_frames=0,
            loss_frames=0,
        )
        status_banner = f"试次进行中: [{cname}] 第 {tnum} 轮（按 Space 结束并记录）"
        print(f"[DIAG] START {cid} #{tnum}", flush=True)

    def _stop_trial(now_mono: float, rel_ms: int) -> None:
        nonlocal trial_active, current_trial, status_banner
        if not trial_active or current_trial is None:
            return
        ep = ep_tracker.flush_open(now_mono - start_mono, rel_ms)
        if ep is not None:
            current_trial.episodes.append(ep)
        current_trial.rebinds = max(0, controller.rebind_count - trial_rebind_base)
        current_trial.duration_ms = max(1, rel_ms - trial_start_ms)
        completed_trials.append(current_trial)
        ep_cnt = len(current_trial.episodes)
        loss_ms = sum(e.duration_ms for e in current_trial.episodes)
        print(
            f"[DIAG] END {current_trial.condition_id} #{current_trial.trial_num} "
            f"| dur={current_trial.duration_ms/1000:.1f}s valid={current_trial.valid_frames} "
            f"loss_f={current_trial.loss_frames} episodes={ep_cnt} loss_ms={loss_ms}",
            flush=True,
        )
        status_banner = (
            f"已记录 {current_trial.condition_id}#{current_trial.trial_num}: "
            f"丢手={ep_cnt}次({loss_ms}ms) | 可按 Space 再测一轮或切 1~5"
        )
        controller.deactivate("试次结束")
        trial_active = False
        current_trial = None

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, WIN_W, WIN_H)
    print(
        f"[DIAG] 启动完成 | 6层丢手诊断 | REC={'ON' if args.record else 'OFF'} | "
        f"det={cfg.tracker.min_hand_detection_confidence} pres={cfg.tracker.min_hand_presence_confidence} "
        f"track={cfg.tracker.min_tracking_confidence} hand_score={cfg.tracker.min_handedness_score}",
        flush=True,
    )

    cam_ready_logged = False
    try:
        while True:
            now_mono = time.perf_counter()
            t_sec = now_mono - start_mono
            now_ms = int(t_sec * 1000)

            pkt = camera.get_latest(last_seen_seq=last_seq, timeout=0.01)
            cam_err = ""
            if pkt is not None and pacer.should_run(now_mono):
                last_seq = pkt.seq
                last_frame_bgr = pkt.frame_bgr
                last_pkt_mono = now_mono
                if not cam_ready_logged:
                    cam_ready_logged = True
                    fmt = camera.format_info
                    print(
                        f"[DIAG] 摄像头 #{cfg.camera.index} 已出图 | {fmt.width}x{fmt.height} @ {fmt.fps:.1f}fps {fmt.fourcc} | mean={pkt.frame_bgr.mean():.1f}",
                        flush=True,
                    )
                t_ms = max(last_infer_ts_ms + 1, now_ms)
                last_infer_ts_ms = t_ms
                infer_times.append(now_mono)

                tr: TrackingResult | None = None
                try:
                    tr = tracker.process(pkt.frame_bgr, t_ms)
                except Exception as exc:
                    cam_err = f"MediaPipe 推理异常: {exc}"
                last_tr = tr

                fh, fw = pkt.frame_bgr.shape[:2]
                if trial_active and current_trial is not None:
                    th = tr.target_hand if tr is not None else None
                    # Snapshot controller's locked track_id / handedness BEFORE step so we detect mismatch cleanly
                    ctrl_tid_before = controller._active_track_id
                    ctrl_hand_before = controller._active_handedness
                    obs = AirTouchObservation(
                        timestamp_ms=t_ms,
                        landmarks_px=th.landmarks_px if th is not None else None,
                        world_landmarks=th.world_landmarks if th is not None else None,
                        frame_width=fw,
                        frame_height=fh,
                        track_id=tr.track_id if tr is not None else 0,
                        handedness=(tr.effective_handedness or th.handedness) if (tr is not None and th is not None) else "",
                        hand_swapped=tr.hand_swapped if tr is not None else False,
                        identity_uncertain=tr.identity_uncertain if tr is not None else False,
                        handedness_debouncing=tr.handedness_debouncing if tr is not None else False,
                    )
                    step_res = controller.step(obs, arena_bounds)
                    layer, reason = classify_loss_layer(
                        tr,
                        ctrl_state=step_res.state,
                        ctrl_active_track_id=ctrl_tid_before,
                        ctrl_active_handedness=ctrl_hand_before,
                        cam_or_infer_error=cam_err,
                    )
                    last_layer, last_reason = layer, reason
                    if layer == "ok":
                        current_trial.valid_frames += 1
                    else:
                        current_trial.loss_frames += 1
                        current_trial.layer_frame_counts[layer] += 1
                    # Track Xilu's 6 formal acceptance metrics
                    dt_t = max(0, min(250, t_ms - trial_prev_t_ms)) if trial_prev_t_ms is not None else 0
                    trial_prev_t_ms = t_ms
                    raw_target_ok = (
                        tr is not None
                        and tr.target_hand is not None
                        and not tr.identity_uncertain
                        and not tr.hand_swapped
                    )
                    if not raw_target_ok:
                        current_trial.raw_miss_frames += 1
                    if step_res.state in (AirTouchState.FROZEN_HAND_LOSS, AirTouchState.IDLE):
                        if not trial_in_loss:
                            trial_in_loss = True
                            trial_saved_pos = step_res.cursor_pos
                            trial_first_valid_reappear_ms = t_ms if raw_target_ok else None
                        elif trial_first_valid_reappear_ms is None and raw_target_ok:
                            trial_first_valid_reappear_ms = t_ms
                        current_trial.total_freeze_ms += dt_t
                        if raw_target_ok:
                            current_trial.ctrl_extra_freeze_ms += dt_t
                        if step_res.state == AirTouchState.IDLE and trial_first_valid_reappear_ms is not None:
                            current_trial.false_timeouts += 1
                    else:
                        if trial_in_loss:
                            lat_ms = (
                                max(0, t_ms - trial_first_valid_reappear_ms)
                                if trial_first_valid_reappear_ms is not None
                                else 0
                            )
                            current_trial.valid_to_recover_ms.append(lat_ms)
                            if math.hypot(
                                step_res.cursor_pos[0] - trial_saved_pos[0],
                                step_res.cursor_pos[1] - trial_saved_pos[1],
                            ) > 1e-3:
                                current_trial.recovery_jumps += 1
                            if step_res.clicked:
                                current_trial.recovery_clicks += 1
                            trial_in_loss = False
                            trial_first_valid_reappear_ms = None
                    done_ep = ep_tracker.update(
                        condition_id=current_trial.condition_id,
                        trial_num=current_trial.trial_num,
                        t_sec=t_sec,
                        t_ms=t_ms,
                        layer=layer,
                        reason=reason,
                        tr=tr,
                        ctrl_state=step_res.state,
                    )
                    if done_ep is not None:
                        current_trial.episodes.append(done_ep)
                        print(
                            f"[DIAG] LOSS RECOVERED {done_ep.condition_id}#{done_ep.trial_num} "
                            f"| layer={done_ep.all_layers} dur={done_ep.duration_ms}ms "
                            f"| preL={done_ep.pre_l_px:.0f}px raw={done_ep.trigger_raw_hands} | {done_ep.trigger_reason}",
                            flush=True,
                        )
                    # If controller timed out to IDLE during trial, log & auto re-arm so trial can observe further losses
                    if step_res.state == AirTouchState.IDLE:
                        flushed = ep_tracker.flush_open(t_sec, t_ms)
                        if flushed is not None:
                            flushed.timed_out_to_idle = True
                            current_trial.episodes.append(flushed)
                            print(
                                f"[DIAG] LOSS TIMEOUT->IDLE {flushed.condition_id}#{flushed.trial_num} "
                                f"| layer={flushed.all_layers} dur={flushed.duration_ms}ms | {flushed.trigger_reason}",
                                flush=True,
                            )
                        controller.activate(arena_bounds.center, note="超时后自动续测")
                        trial_in_loss = False
                        trial_first_valid_reappear_ms = None
                else:
                    layer, reason = classify_loss_layer(
                        tr,
                        ctrl_state=AirTouchState.ACTIVE_MOVE,
                        ctrl_active_track_id=0,
                        ctrl_active_handedness="",
                        cam_or_infer_error=cam_err,
                    )
                    last_layer, last_reason = layer, reason

                if frames_csv_writer is not None:
                    th = tr.target_hand if tr is not None else None
                    hx = float(th.palm_center_px[0]) if th is not None else -1.0
                    hy = float(th.palm_center_px[1]) if th is not None else -1.0
                    hl = float(th.palm_scale_px) if th is not None else 0.0
                    frames_csv_writer.writerow(
                        [
                            f"{t_sec:.3f}",
                            CONDITIONS[cond_idx][0],
                            current_trial.trial_num if current_trial else 0,
                            1 if trial_active else 0,
                            last_layer,
                            controller.state.value,
                            tr.raw_hand_count if tr else 0,
                            tr.raw_hands_summary if tr else "",
                            tr.best_handedness if tr else "",
                            f"{tr.best_handedness_score:.3f}" if tr else "0.000",
                            tr.track_id if tr else 0,
                            controller._active_track_id,
                            f"{hx:.1f}",
                            f"{hy:.1f}",
                            f"{hl:.1f}",
                            f"{tr.jump_dist_l:.2f}" if tr else "0.00",
                            f"{tr.scale_ratio:.2f}" if tr else "1.00",
                            f"{tr.infer_ms:.1f}" if tr else "0.0",
                            last_reason,
                        ]
                    )
                    if frames_csv_file is not None and (last_seq % 24 == 0):
                        frames_csv_file.flush()
            elif trial_active and (now_mono - last_pkt_mono) >= 0.40:
                last_layer = "cam_or_infer_error"
                last_reason = f"摄像头停帧 {(now_mono - last_pkt_mono)*1000:.0f}ms ({camera.last_error})"

            # Render UI
            canvas = np.full((WIN_H, WIN_W, 3), (22, 26, 33), dtype=np.uint8)
            cam_vis = _draw_camera_overlay(
                last_frame_bgr,
                last_tr,
                layer=last_layer,
                mirror_x=cfg.airtouch.mirror_x,
                out_w=CAM_W,
                out_h=CAM_H,
            )
            canvas[58 : 58 + CAM_H, 16 : 16 + CAM_W] = cam_vis
            cv2.rectangle(canvas, (16, 58), (16 + CAM_W, 58 + CAM_H), (70, 82, 102), 1)

            pil_img = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)

            cid, cname = CONDITIONS[cond_idx]
            trial_dur = (now_mono - trial_start_mono) if trial_active else 0.0
            rec_tag = "  ● REC" if video_writer is not None else ""
            draw.text(
                (16, 16),
                f"AirTouch 6层丢手诊断  |  当前组: [{cname}]  |  {'● 试次计时 ' + f'{trial_dur:.1f}s' if trial_active else '未开始'}{rec_tag}",
                fill=(255, 115, 115) if trial_active else (115, 225, 185),
                font=font_title,
            )
            draw.text((16, 612), status_banner, fill=(215, 228, 245), font=font_sm)

            # Right sidebar diagnostics
            sx = 16 + CAM_W + 18
            sy = 58
            infer_fps = 0.0
            if len(infer_times) >= 2 and (infer_times[-1] - infer_times[0]) > 0.05:
                infer_fps = (len(infer_times) - 1) / (infer_times[-1] - infer_times[0])
            th = last_tr.target_hand if last_tr is not None else None
            info = [
                (f"FPS: Raw {camera.raw_fps:.1f} / Infer {infer_fps:.1f} ({last_tr.infer_ms if last_tr else 0:.1f}ms)", (180, 210, 235)),
                (f"当前判定层: {last_layer}", (110, 240, 155) if last_layer == "ok" else (255, 110, 110)),
                (f"原因: {last_reason[:34] if last_reason else '正常追踪'}", (235, 225, 165)),
                (f"MediaPipe 原始输出: {last_tr.raw_hands_summary if last_tr and last_tr.raw_hands_summary else '无手'}", (145, 230, 255)),
                (
                    f"TrackID: Tracker={last_tr.track_id if last_tr else 0} | Ctrl={controller._active_track_id} | L={th.palm_scale_px if th else 0:.0f}px",
                    (220, 230, 240),
                ),
                (
                    f"连续性: jump={last_tr.jump_dist_l if last_tr else 0:.2f}L | scale_r={last_tr.scale_ratio if last_tr else 1:.2f} | Ctrl={controller.state.value}",
                    (220, 230, 240),
                ),
                ("--- 5组背景实验累计 ---", (150, 165, 190)),
            ]
            for c_id, c_label in CONDITIONS:
                sub = [t for t in completed_trials if t.condition_id == c_id]
                eps = [e for t in sub for e in t.episodes]
                lms = sum(e.duration_ms for e in eps)
                mark = "▶ " if c_id == cid else "  "
                col = (255, 228, 130) if c_id == cid else (200, 210, 225)
                info.append((f"{mark}{c_label[:12]} | 轮:{len(sub)} 丢:{len(eps)}次({lms}ms)", col))

            info.extend(
                [
                    ("--- 操作说明 ---", (150, 165, 190)),
                    ("1~5: 切换背景组（先按 Space 结束当前轮）", (185, 200, 220)),
                    ("Space: 开始 / 结束本轮试次（建议15~20s）", (160, 235, 200)),
                    ("C: 切换摄像头索引(0/1/2) | S: 存报 | Q: 退出", (185, 200, 220)),
                ]
            )
            for txt, col in info:
                draw.text((sx, sy), txt, fill=col, font=font_sm)
                sy += 26

            out_bgr = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            if video_writer is not None and (now_mono - last_video_mono) >= 0.048:
                video_writer.write(out_bgr)
                last_video_mono = now_mono
            cv2.imshow(WINDOW_NAME, out_bgr)

            key = cv2.waitKey(10) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                if trial_active:
                    _stop_trial(now_mono, now_ms)
                else:
                    _start_trial(now_mono, now_ms)
            elif key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                if trial_active:
                    _stop_trial(now_mono, now_ms)
                cond_idx = key - ord("1")
                status_banner = f"已切换至 [{CONDITIONS[cond_idx][1]}] | 按 Space 开始计时试次"
            elif key in (ord("c"), ord("C")):
                new_idx = (cfg.camera.index + 1) % 3
                cfg.camera.index = new_idx
                cam_ready_logged = False
                last_seq = 0
                camera.switch_camera(new_idx)
                status_banner = f"正在切换至摄像头 #{new_idx}..."
            elif key in (ord("s"), ord("S")):
                if trial_active:
                    _stop_trial(now_mono, now_ms)
                rpt = _save_diag_report(
                    completed_trials,
                    cfg,
                    ts_str=ts_str,
                    episodes_csv_path=episodes_csv_path,
                    frames_csv_path=frames_csv_path,
                    video_path=video_path,
                )
                status_banner = f"已保存报告: {rpt.name}" if rpt else "尚无已完成试次（请按 Space 跑完至少 1 轮）"

            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if trial_active:
            _stop_trial(time.perf_counter(), int((time.perf_counter() - start_mono) * 1000))
        rpt = _save_diag_report(
            completed_trials,
            cfg,
            ts_str=ts_str,
            episodes_csv_path=episodes_csv_path,
            frames_csv_path=frames_csv_path,
            video_path=video_path,
        )
        if video_writer is not None:
            video_writer.release()
        if frames_csv_file is not None:
            frames_csv_file.close()
        tracker.close()
        camera.stop()
        cv2.destroyAllWindows()
        if rpt is not None:
            print(f"[DIAG] 6层丢手对照报告已保存: {rpt}", flush=True)
            print(f"[DIAG] 丢手事件明细已保存: {episodes_csv_path}", flush=True)
        if frames_csv_path is not None:
            print(f"[DIAG] 逐帧日志已保存: {frames_csv_path}", flush=True)
        if video_path is not None:
            print(f"[DIAG] 调试录像已保存: {video_path}", flush=True)
        print("[DIAG] 已干净退出", flush=True)


if __name__ == "__main__":
    main()
