"""Real-time OpenCV + Pillow debug overlay for MenuCall v1.1 (Dynamic + Shadow Mode).

Renders:
- Optional mirrored preview (inference always runs on unmirrored frames).
- Hand skeleton (21 landmarks + connections) for all hands, highlighting tracked target hand.
- Anchor point P (midpoint of tips 8 & 12), start point P0, palm ruler L (0->9), and trajectory.
- Crisp Chinese HUD via Pillow showing:
  - Mode badge: DRY RUN vs LIVE
  - Active algorithm (`dynamic` vs `legacy`) + Shadow Mode side-by-side comparison & diff
  - Dynamic projection telemetry: e_ref/L validity, ring/pinky proj ratios, hysteresis latch,
    auxiliary tip_to_palm guard, spread ratio, Input Buffer length
  - Current FSM state, handedness label, FPS, latency (last / median / p95), trigger counts
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .action import DispatchResult
from .config import DebugViewConfig, GestureConfig
from .hand_tracker import HAND_CONNECTIONS, TrackingResult
from .state_machine import StepResult, SwipeState


FONT_CANDIDATES = (
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
)

STATE_COLORS_BGR: dict[SwipeState, tuple[int, int, int]] = {
    SwipeState.IDLE: (190, 190, 190),
    SwipeState.PREPARING: (0, 215, 255),
    SwipeState.READY: (0, 255, 255),
    SwipeState.TRACKING: (80, 255, 120),
    SwipeState.TRIGGERED: (0, 255, 0),
    SwipeState.WAIT_RELEASE: (255, 175, 70),
}


@dataclass
class DebugOverlayState:
    dry_run: bool = True
    paused: bool = False
    mirror_preview: bool = True
    target_handedness: str = "Right"
    primary_algorithm: str = "dynamic"
    shadow_enabled: bool = True
    shadow_algorithm: str = "legacy"
    shadow_trigger_count: int = 0
    shadow_last_diff: str = ""
    camera_index: int = 0
    camera_connected: bool = False
    camera_error: str = ""
    camera_format_text: str = ""
    raw_fps: float = 0.0
    emit_fps: float = 0.0
    infer_fps: float = 0.0
    trigger_count: int = 0
    last_dispatch: DispatchResult | None = None
    last_trigger_flash_until: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    calibration_banner: str = ""
    status_toast: str = ""
    status_toast_until: float = 0.0


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _fmt_ratio(val: float) -> str:
    return f"{val:.2f}" if math.isfinite(val) else "N/A"


def _algo_cn(algo: str) -> str:
    return "动态投影" if algo == "dynamic" else "旧2D静态"


class DebugRenderer:
    """Renders annotated camera frame + side telemetry panel in a single OpenCV window."""

    PANEL_WIDTH = 420

    def __init__(self, view_cfg: DebugViewConfig, gesture_cfg: GestureConfig) -> None:
        self.view_cfg = view_cfg
        self.gesture_cfg = gesture_cfg
        self._font_title = _load_font(17)
        self._font_md = _load_font(13)
        self._font_sm = _load_font(12)

    def _map_pt(self, x: float, y: float, width: int, mirror: bool) -> tuple[int, int]:
        px = (width - 1 - x) if mirror else x
        return int(round(px)), int(round(y))

    def render(
        self,
        frame_bgr: np.ndarray | None,
        tracking: TrackingResult | None,
        step_res: StepResult | None,
        hud: DebugOverlayState,
        shadow_res: StepResult | None = None,
    ) -> np.ndarray:
        if frame_bgr is None:
            canvas_cam = np.zeros((480, 640, 3), dtype=np.uint8)
            canvas_cam[:] = (28, 30, 36)
        else:
            canvas_cam = cv2.flip(frame_bgr, 1) if hud.mirror_preview else frame_bgr.copy()

        h, w = canvas_cam.shape[:2]

        # 1. Draw skeletons for all detected hands
        if tracking is not None and tracking.all_hands:
            for hand in tracking.all_hands:
                is_target = hand is tracking.target_hand
                bone_color = (0, 230, 255) if is_target else (110, 110, 120)
                joint_color = (255, 255, 255) if is_target else (140, 140, 150)
                thickness = 2 if is_target else 1

                pts = [
                    self._map_pt(hand.landmarks_px[i, 0], hand.landmarks_px[i, 1], w, hud.mirror_preview)
                    for i in range(21)
                ]
                for a, b in HAND_CONNECTIONS:
                    cv2.line(canvas_cam, pts[a], pts[b], bone_color, thickness, cv2.LINE_AA)

                for idx, pt in enumerate(pts):
                    r = 4 if (is_target and idx in (0, 8, 9, 12)) else (3 if is_target else 2)
                    color = (0, 255, 140) if (is_target and idx in (8, 12)) else joint_color
                    cv2.circle(canvas_cam, pt, r, color, -1, cv2.LINE_AA)

                # Highlight palm axis L (0 -> 9) for target hand
                if is_target:
                    cv2.line(canvas_cam, pts[0], pts[9], (255, 200, 0), 2, cv2.LINE_AA)

                wrist_pt = pts[0]
                tag = f"{hand.handedness} {hand.handedness_score:.2f}"
                if is_target:
                    tag = f"[TARGET] {tag}"
                cv2.putText(
                    canvas_cam,
                    tag,
                    (max(6, wrist_pt[0] - 40), min(h - 10, wrist_pt[1] + 22)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 220) if is_target else (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )

        # 2. Draw midpoint P, start point P0, and trajectory
        if step_res is not None:
            state_color = STATE_COLORS_BGR.get(step_res.state, (200, 200, 200))

            if len(step_res.trajectory) >= 2:
                mapped = [
                    self._map_pt(x, y, w, hud.mirror_preview)
                    for x, y in step_res.trajectory[-self.view_cfg.trajectory_max_points :]
                ]
                for i in range(1, len(mapped)):
                    cv2.line(canvas_cam, mapped[i - 1], mapped[i], state_color, 3, cv2.LINE_AA)

            if step_res.p0 is not None:
                p0_pt = self._map_pt(float(step_res.p0[0]), float(step_res.p0[1]), w, hud.mirror_preview)
                cv2.circle(canvas_cam, p0_pt, 7, (0, 210, 255), 2, cv2.LINE_AA)
                if step_res.fixed_scale_l > 0:
                    target_y = int(round(p0_pt[1] + 0.70 * step_res.fixed_scale_l))
                    if 0 <= target_y < h:
                        x1 = max(0, p0_pt[0] - 55)
                        x2 = min(w - 1, p0_pt[0] + 55)
                        cv2.line(canvas_cam, (x1, target_y), (x2, target_y), (80, 255, 120), 1, cv2.LINE_AA)

            if step_res.metrics is not None:
                p_pt = self._map_pt(
                    float(step_res.metrics.point_p[0]),
                    float(step_res.metrics.point_p[1]),
                    w,
                    hud.mirror_preview,
                )
                cv2.circle(canvas_cam, p_pt, 6, (0, 120, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas_cam, p_pt, 8, (255, 255, 255), 1, cv2.LINE_AA)

        # 3. Trigger flash border
        now = time.perf_counter()
        if now < hud.last_trigger_flash_until:
            cv2.rectangle(canvas_cam, (3, 3), (w - 4, h - 4), (0, 255, 90), 6)

        # 4. Build right-side telemetry panel
        panel = self._render_panel(h, tracking, step_res, shadow_res, hud, now)
        combined = np.hstack([canvas_cam, panel])

        if hud.paused or not hud.camera_connected or hud.calibration_banner:
            combined = self._overlay_camera_banners(combined, w, h, hud)

        return combined

    def _overlay_camera_banners(
        self,
        combined_bgr: np.ndarray,
        cam_w: int,
        cam_h: int,
        hud: DebugOverlayState,
    ) -> np.ndarray:
        pil_img = Image.fromarray(cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img, "RGBA")

        if hud.paused:
            draw.rectangle([(0, cam_h // 2 - 42), (cam_w, cam_h // 2 + 42)], fill=(15, 18, 25, 210))
            draw.text(
                (cam_w // 2 - 140, cam_h // 2 - 22),
                "已暂停（摄像头已释放）\n按 Space 恢复，恢复后需先释放手势",
                fill=(255, 215, 80, 255),
                font=self._font_md,
            )
        elif not hud.camera_connected:
            draw.rectangle([(0, cam_h // 2 - 42), (cam_w, cam_h // 2 + 42)], fill=(45, 15, 15, 215))
            msg = hud.camera_error or f"正在连接摄像头 #{hud.camera_index}..."
            draw.text((24, cam_h // 2 - 14), msg, fill=(255, 140, 140, 255), font=self._font_md)

        if hud.calibration_banner:
            draw.rectangle([(10, 10), (cam_w - 10, 44)], fill=(20, 60, 120, 220))
            draw.text((20, 17), hud.calibration_banner, fill=(255, 255, 255, 255), font=self._font_md)

        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    def _render_panel(
        self,
        height: int,
        tracking: TrackingResult | None,
        step_res: StepResult | None,
        shadow_res: StepResult | None,
        hud: DebugOverlayState,
        now: float,
    ) -> np.ndarray:
        pw = self.PANEL_WIDTH
        panel_img = Image.new("RGB", (pw, height), (24, 27, 34))
        draw = ImageDraw.Draw(panel_img)

        y = 8
        # Mode + Active Algorithm header
        mode_bg = (45, 95, 155) if hud.dry_run else (185, 50, 45)
        mode_txt = (
            f"DRY RUN | 主算法: {_algo_cn(hud.primary_algorithm)}"
            if hud.dry_run
            else f"LIVE (Alt+S) | 主算法: {_algo_cn(hud.primary_algorithm)}"
        )
        draw.rectangle([(10, y), (pw - 10, y + 24)], fill=mode_bg)
        draw.text((16, y + 3), mode_txt, fill=(255, 255, 255), font=self._font_md)
        y += 30

        # FSM State + Hysteresis + Input Buffer + Trigger count
        state = step_res.state if step_res else SwipeState.IDLE
        state_bgr = STATE_COLORS_BGR.get(state, (200, 200, 200))
        state_rgb = (state_bgr[2], state_bgr[1], state_bgr[0])
        tags: list[str] = []
        if step_res and step_res.hysteresis_latched:
            tags.append("迟滞锁定")
        if step_res and step_res.frozen:
            tags.append("丢失冻结")
        tag_str = f" [{'/'.join(tags)}]" if tags else ""
        buf_len = step_res.input_buffer_len if step_res else 0
        draw.text(
            (10, y),
            f"状态: {state.value}{tag_str} | 缓冲:{buf_len}帧 | 触发:{hud.trigger_count}",
            fill=state_rgb,
            font=self._font_md,
        )
        y += 20

        detected_labels = (
            ", ".join(f"{h.handedness}({h.handedness_score:.2f})" for h in tracking.all_hands)
            if (tracking and tracking.all_hands)
            else "无"
        )
        fmt_tag = f" | {hud.camera_format_text}" if hud.camera_format_text else ""
        draw.text(
            (10, y),
            f"FPS 原始:{hud.raw_fps:.1f} 发布:{hud.emit_fps:.1f} 推理:{hud.infer_fps:.1f}{fmt_tag}",
            fill=(185, 210, 235),
            font=self._font_sm,
        )
        y += 17
        draw.text(
            (10, y),
            f"目标:{hud.target_handedness} | 当前检测:{detected_labels}",
            fill=(170, 215, 250),
            font=self._font_sm,
        )
        y += 17

        # Displacement & scale
        if step_res is not None:
            l_val = step_res.fixed_scale_l or (step_res.metrics.palm_scale_px if step_res.metrics else 0.0)
            draw.text(
                (10, y),
                f"掌尺 L:{l_val:.0f}px | dy:{step_res.dy_px:+.0f}px({step_res.dy_ratio:.2f}L) | 横移:{step_res.lateral_ratio * 100:.0f}%",
                fill=(230, 235, 245),
                font=self._font_sm,
            )
            y += 18

        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # Pose metrics breakdown (Dynamic projection + Auxiliary guard + Spread)
        m = step_res.metrics if step_res else None
        gc = self.gesture_cfg
        if m is not None:
            latched = m.hysteresis_latched
            r_lim = gc.ring_exit_proj_ratio if latched else gc.ring_enter_proj_ratio
            p_lim = gc.pinky_exit_proj_ratio if latched else gc.pinky_enter_proj_ratio
            s_lim = gc.spread_exit_ratio if latched else gc.max_finger_spread_ratio
            aux_tag = f"<= {gc.aux_ring_max_tip_to_palm_ratio:.2f}" if gc.aux_tip_to_palm_guard_enabled else "关"

            rows = [
                (
                    f"参考投影 e_ref: {m.e_ref_ratio:.2f}L (>= {gc.min_ref_proj_ratio:.2f}L)",
                    m.ref_proj_valid,
                ),
                (
                    f"食指/中指角: {m.index_angle_deg:.0f}° / {m.middle_angle_deg:.0f}°",
                    m.index_ok and m.middle_ok,
                ),
                (
                    f"无名指投影比: {_fmt_ratio(m.ring_proj_ratio)} (<={r_lim:.2f}) | 辅助距:{m.ring_tip_to_palm_ratio:.2f}({aux_tag})",
                    m.ring_ok,
                ),
                (
                    f"小指投影比:   {_fmt_ratio(m.pinky_proj_ratio)} (<={p_lim:.2f}) | 辅助距:{m.pinky_tip_to_palm_ratio:.2f}({aux_tag})",
                    m.pinky_ok,
                ),
                (
                    f"两指张开比:   {m.spread_ratio:.2f} (<= {s_lim:.2f}) | 掌尺:{m.palm_scale_px:.0f}px",
                    m.spread_ok and m.scale_ok,
                ),
            ]
            for text, ok in rows:
                color = (110, 245, 145) if ok else (255, 125, 125)
                prefix = "[OK]" if ok else "[NO]"
                draw.text((10, y), f"{prefix} {text}", fill=color, font=self._font_sm)
                y += 17
        else:
            draw.text((10, y), "未锁定目标手，等待举手...", fill=(145, 152, 165), font=self._font_sm)
            y += 85

        y += 4
        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # Shadow Mode comparison block
        if hud.shadow_enabled:
            sh_state = shadow_res.state.value if shadow_res else "待机"
            p_ok = bool(m and m.pose_valid)
            s_ok = bool(shadow_res and shadow_res.metrics and shadow_res.metrics.pose_valid)
            if m is None:
                diff_txt = "无手"
                diff_color = (150, 155, 165)
            elif p_ok == s_ok:
                diff_txt = "帧判定一致"
                diff_color = (140, 225, 165)
            elif p_ok and not s_ok:
                diff_txt = f"仅主算法过 (旧拒:{shadow_res.metrics.rejection_reason if shadow_res and shadow_res.metrics else ''})"
                diff_color = (120, 215, 255)
            else:
                diff_txt = f"仅Shadow过 (主拒:{m.rejection_reason})"
                diff_color = (255, 185, 100)

            draw.text(
                (10, y),
                f"Shadow[{_algo_cn(hud.shadow_algorithm)}]: 触发:{hud.shadow_trigger_count} | 状态:{sh_state}",
                fill=(195, 185, 255),
                font=self._font_sm,
            )
            y += 17
            if len(diff_txt) > 38:
                diff_txt = diff_txt[:37] + "…"
            draw.text((10, y), f"对照差异: {diff_txt}", fill=diff_color, font=self._font_sm)
            y += 18
            if hud.shadow_last_diff:
                last_d = hud.shadow_last_diff[:38]
                draw.text((10, y), f"最近动作差: {last_d}", fill=(255, 210, 130), font=self._font_sm)
                y += 17
        else:
            draw.text((10, y), "Shadow Mode: 已关闭 (按 S 开启对照)", fill=(135, 140, 150), font=self._font_sm)
            y += 20

        draw.line([(10, y), (pw - 10, y)], fill=(55, 62, 76), width=1)
        y += 6

        # Primary rejection reason & Latency
        rej = (step_res.last_rejection_reason if step_res else "") or "无"
        draw.text((10, y), f"主算法拒绝: {rej}", fill=(255, 195, 110), font=self._font_sm)
        y += 17

        if hud.latencies_ms:
            arr = np.array(hud.latencies_ms, dtype=np.float64)
            med = float(np.median(arr))
            p95 = float(np.percentile(arr, 95))
            draw.text(
                (10, y),
                f"耗时: 最近 {arr[-1]:.1f}ms | 中位 {med:.1f}ms | P95 {p95:.1f}ms",
                fill=(155, 225, 255),
                font=self._font_sm,
            )
        else:
            draw.text((10, y), "耗时: 尚无触发样本 (目标中位 < 100ms)", fill=(140, 150, 165), font=self._font_sm)
        y += 17

        if hud.last_dispatch is not None:
            d = hud.last_dispatch
            c = (120, 240, 150) if d.ok else (255, 110, 110)
            msg = f"派发[{d.action_id[-6:]}]: {d.reason}"
            if len(msg) > 40:
                msg = msg[:39] + "…"
            draw.text((10, y), msg, fill=c, font=self._font_sm)
            y += 17

        if hud.status_toast and now < hud.status_toast_until:
            draw.text((10, y), f"提示: {hud.status_toast}", fill=(255, 240, 130), font=self._font_sm)
            y += 17

        # Footer hotkeys
        footer_y = max(y + 4, height - 74)
        draw.line([(10, footer_y - 3), (pw - 10, footer_y - 3)], fill=(55, 62, 76), width=1)
        help_lines = [
            "[L] DryRun/Live  [A] 切主算法/回滚  [S] 开关Shadow",
            "[Space] 暂停释放  [H] 目标手  [M] 镜像  [R] 重载配置",
            "[1]自然并指 [2]剪刀手 [3]握拳  [Q/Esc] 退出",
            "Shadow 仅记录对照，绝不发送快捷键",
        ]
        for line in help_lines:
            draw.text((10, footer_y), line, fill=(155, 165, 180), font=self._font_sm)
            footer_y += 17

        return cv2.cvtColor(np.array(panel_img), cv2.COLOR_RGB2BGR)
