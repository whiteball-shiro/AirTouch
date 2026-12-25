"""Pure-NumPy hand geometry, self-normalized dynamic pose evaluator, hysteresis & calibration.

Supports two algorithms (for Shadow Mode side-by-side comparison and instant rollback):
1. "dynamic" (recommended):
   - Per-frame self-normalized projection along palm axis u = (mcp9 - wrist0) / ||mcp9 - wrist0||.
   - Denominator validity check: e_idx > 0, e_mid > 0, e_ref / L >= min_ref_proj_ratio (0.35).
   - Independent ring & pinky normalized ratios with Ultraleap-style Hysteresis:
     - enter: ring <= 0.65, pinky <= 0.55, spread <= 0.44
     - exit (when pose_latched=True): ring <= 0.75, pinky <= 0.65, spread <= spread_exit_ratio
   - Configurable loose auxiliary tip_to_palm / L guard (<= 1.25) to reject sideways-extended fingers.
   - Lenient tracking stage (60-700 ms) with explicit fist-cancel, V-sign, open-palm & distortion guards.
2. "legacy":
   - Verified baseline static 2D threshold evaluator, preserved intact for Shadow Mode & rollback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

from .config import GestureConfig


@dataclass
class PoseMetrics:
    point_p: np.ndarray           # (2,) P_tip = midpoint of tips 8 & 12 in px
    palm_center: np.ndarray       # (2,) true geometric palm center 0.5*(lm[0]+lm[9]) in px
    palm_scale_px: float          # L = ||lm[9] - lm[0]||
    palm_width_px: float          # W = ||lm[17] - lm[5]||
    index_angle_deg: float        # angle 5-6-7
    middle_angle_deg: float       # angle 9-10-11
    ring_angle_deg: float         # angle 13-14-15
    pinky_angle_deg: float        # angle 17-18-19
    index_tip_to_palm_ratio: float
    middle_tip_to_palm_ratio: float
    ring_tip_to_palm_ratio: float
    pinky_tip_to_palm_ratio: float
    spread_ratio: float           # ||lm[12] - lm[8]|| / ||lm[17] - lm[5]||
    point_mcp: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))    # (P5+P9+P13+P17)/4
    point_wrist: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))  # P0

    # Dynamic self-normalized projection metrics (always computed for HUD & Shadow diagnostics)
    e_ref_ratio: float = 0.0      # 0.5*(e_idx + e_mid) / L along palm axis
    ref_proj_valid: bool = False  # e_idx > 0 and e_mid > 0 and e_ref_ratio >= min_ref_proj_ratio
    ring_proj_ratio: float = float("inf")   # e_ring / e_ref
    pinky_proj_ratio: float = float("inf")  # e_pinky / e_ref

    algorithm: str = "dynamic"
    ring_policy: str = "strict"
    using_3d_pose: bool = False
    hysteresis_latched: bool = False
    fist_detected: bool = False
    distortion_detected: bool = False
    ring_only_fail: bool = False

    # Individual check flags for debug display
    scale_ok: bool = False
    index_ok: bool = False
    middle_ok: bool = False
    ring_ok: bool = False
    pinky_ok: bool = False
    spread_ok: bool = False
    pose_valid: bool = False
    rejection_reason: str = ""


def joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC in degrees [0, 180], where 180 is fully straight."""
    ba = a - b
    bc = c - b
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cos_val = float(np.dot(ba, bc) / (norm_ba * norm_bc))
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def evaluate_pose(
    landmarks_px: np.ndarray,
    config: GestureConfig,
    *,
    world_landmarks: np.ndarray | None = None,
    algorithm: str | None = None,
    ring_policy: str | None = None,
    tracking_mode: str | None = None,
    pose_latched: bool = False,
    in_tracking: bool = False,
    fixed_scale_l: float = 0.0,
) -> PoseMetrics:
    """Evaluate 21-point landmarks with either 'dynamic' or 'legacy' pose rules."""
    pts = np.asarray(landmarks_px, dtype=np.float64)
    if pts.shape != (21, 2):
        raise ValueError(f"Expected landmarks shape (21, 2), got {pts.shape}")

    algo = (algorithm or config.pose_algorithm).strip().lower()
    if algo not in ("dynamic", "legacy"):
        algo = "dynamic"

    r_policy = (ring_policy or config.ring_policy).strip().lower()
    if r_policy not in ("strict", "relaxed", "ignore", "veto_straight_3f"):
        r_policy = "strict"

    t_mode = (tracking_mode or config.tracking_mode).strip().lower()
    if t_mode not in ("standard", "free_exit"):
        t_mode = "standard"

    point_p = 0.5 * (pts[8] + pts[12])
    point_mcp = np.mean(pts[[5, 9, 13, 17]], axis=0)
    point_wrist = pts[0].copy()
    palm_center = 0.5 * (pts[0] + pts[9])
    palm_scale_px = float(np.linalg.norm(pts[9] - pts[0]))
    palm_width_px = float(np.linalg.norm(pts[17] - pts[5]))

    use_3d = (
        config.use_3d_pose
        and world_landmarks is not None
        and np.asarray(world_landmarks).shape == (21, 3)
    )
    geom = np.asarray(world_landmarks, dtype=np.float64) if use_3d else pts

    geom_palm_center = 0.5 * (geom[0] + geom[9])
    v_palm = geom[9] - geom[0]
    geom_scale = float(np.linalg.norm(v_palm))
    geom_width = float(np.linalg.norm(geom[17] - geom[5]))

    index_angle = joint_angle_deg(geom[5], geom[6], geom[7])
    middle_angle = joint_angle_deg(geom[9], geom[10], geom[11])
    ring_angle = joint_angle_deg(geom[13], geom[14], geom[15])
    pinky_angle = joint_angle_deg(geom[17], geom[18], geom[19])

    safe_scale = max(geom_scale, 1e-6)
    index_tip_ratio = float(np.linalg.norm(geom[8] - geom_palm_center)) / safe_scale
    middle_tip_ratio = float(np.linalg.norm(geom[12] - geom_palm_center)) / safe_scale
    ring_tip_ratio = float(np.linalg.norm(geom[16] - geom_palm_center)) / safe_scale
    pinky_tip_ratio = float(np.linalg.norm(geom[20] - geom_palm_center)) / safe_scale

    eff_width = max(geom_width, 0.55 * fixed_scale_l) if (in_tracking and fixed_scale_l > 1e-6) else geom_width
    if eff_width > 1e-6:
        spread_ratio = float(np.linalg.norm(geom[12] - geom[8])) / eff_width
    else:
        spread_ratio = float("inf")

    # ---- Compute per-frame palm-axis projections (always populated for HUD & Shadow Mode) ----
    if geom_scale > 1e-6:
        u_axis = v_palm / geom_scale
        e_idx = float(np.dot(geom[8] - geom[5], u_axis))
        e_mid = float(np.dot(geom[12] - geom[9], u_axis))
        e_ring = float(np.dot(geom[16] - geom[13], u_axis))
        e_pinky = float(np.dot(geom[20] - geom[17], u_axis))
        e_ref = 0.5 * (e_idx + e_mid)
        e_ref_ratio = e_ref / geom_scale
        ref_proj_valid = (
            e_idx > 0.0
            and e_mid > 0.0
            and e_ref_ratio >= config.min_ref_proj_ratio
        )
        if ref_proj_valid and e_ref > 1e-6:
            ring_proj_ratio = e_ring / e_ref
            pinky_proj_ratio = e_pinky / e_ref
        else:
            ring_proj_ratio = float("inf")
            pinky_proj_ratio = float("inf")
    else:
        e_idx = e_mid = e_ref_ratio = 0.0
        ref_proj_valid = False
        ring_proj_ratio = float("inf")
        pinky_proj_ratio = float("inf")

    # ---- Scale & distortion checks ----
    min_scale = (0.5 * config.min_palm_scale_px) if in_tracking else config.min_palm_scale_px
    scale_ok = min_scale <= palm_scale_px <= config.max_palm_scale_px

    distortion_detected = False
    if in_tracking and fixed_scale_l > 1e-6:
        scale_ratio = palm_scale_px / fixed_scale_l
        if (
            scale_ratio < config.tracking_distortion_min_scale_ratio
            or scale_ratio > config.tracking_distortion_max_scale_ratio
        ):
            distortion_detected = True

    # ---- Fist detection for tracking-stage intentional cancel ----
    fist_detected = (
        config.tracking_fist_cancel_enabled
        and index_angle <= config.tracking_fist_max_angle_deg
        and middle_angle <= config.tracking_fist_max_angle_deg
        and index_tip_ratio <= config.tracking_fist_max_tip_ratio
        and middle_tip_ratio <= config.tracking_fist_max_tip_ratio
    )

    rejection = ""

    # ---- Tracking stage ----
    if in_tracking and t_mode == "free_exit":
        # v1.2 严进随便出 (Sword-Skill Free Exit):
        # Once strict entry stance is confirmed, release all fine finger pose checks during
        # the short downward stroke; keep only scale explosion distortion guard.
        distortion_detected = (
            fixed_scale_l > 1e-6
            and (palm_scale_px / fixed_scale_l) > config.tracking_distortion_max_scale_ratio
        )
        scale_ok = palm_scale_px <= config.max_palm_scale_px
        index_ok = True
        middle_ok = True
        ring_ok = True
        pinky_ok = True
        spread_ok = True
        fist_detected = False
        ring_only_fail = False

        if distortion_detected:
            rejection = "关键点严重失真"
        elif not scale_ok:
            rejection = "手部过近"

        pose_valid = scale_ok and not distortion_detected

    elif in_tracking:
        index_ok = not fist_detected
        middle_ok = not fist_detected

        # Use locked fixed_scale_l during tracking so downward wrist pitch (which foreshortens
        # instantaneous 2D L to 3-12px) never blows up tip_to_palm ratios or falsely trips distortion.
        track_scale = fixed_scale_l if fixed_scale_l > 1e-6 else safe_scale
        ring_tip_track = float(np.linalg.norm(geom[16] - geom_palm_center)) / track_scale
        pinky_tip_track = float(np.linalg.norm(geom[20] - geom_palm_center)) / track_scale

        # Only treat extreme scale expansion (> max_scale_ratio) as distortion; downward wrist
        # foreshortening of L is physically expected during a wrist-flick swipe.
        distortion_detected = (
            fixed_scale_l > 1e-6
            and (palm_scale_px / fixed_scale_l) > config.tracking_distortion_max_scale_ratio
        )
        scale_ok = palm_scale_px <= config.max_palm_scale_px

        if algo == "dynamic":
            pinky_open_lim = config.aux_pinky_max_tip_to_palm_ratio + 0.25
            if r_policy == "ignore":
                ring_ok = True
                ring_fail_msg = ""
            elif r_policy == "relaxed":
                ring_ok = ring_tip_track <= (config.ring_relaxed_aux_max_tip_ratio + 0.25)
                ring_fail_msg = "无名指未收拢(放宽)"
            elif r_policy == "veto_straight_3f":
                ring_ok = not (
                    ring_tip_track > (config.ring_veto_sideways_tip_ratio + 0.25)
                    and ring_angle >= config.ring_veto_exit_angle_deg
                )
                ring_fail_msg = "三指伸直否决"
            else:
                ring_ok = ring_tip_track <= (config.aux_ring_max_tip_to_palm_ratio + 0.25)
                ring_fail_msg = "无名指未收拢"
        else:
            ring_open_lim = config.ring_max_tip_to_palm_ratio + config.tracking_curl_ratio_hysteresis + 0.25
            pinky_open_lim = config.pinky_max_tip_to_palm_ratio + config.tracking_curl_ratio_hysteresis + 0.25
            ring_ok = ring_tip_track <= ring_open_lim
            ring_fail_msg = "无名指未收拢"

        pinky_ok = pinky_tip_track <= pinky_open_lim

        # V-signs are already strictly blocked at PREPARING/READY (<= 0.44). During a fast wrist
        # whip (e_ref < 0.35L), 1-frame motion blur spikes 2D spread_ratio; only cancel on spread
        # during tracking when the hand is clearly upright (ref_proj_valid) and widely split.
        spread_track_lim = max(0.75, config.max_finger_spread_ratio + config.tracking_spread_margin)
        spread_ok = (not ref_proj_valid) or (spread_ratio <= spread_track_lim)

        if distortion_detected:
            rejection = "关键点严重失真"
        elif palm_scale_px > config.max_palm_scale_px:
            rejection = "手部过近"
        elif fist_detected:
            rejection = "主动握拳取消"
        elif not ring_ok:
            rejection = ring_fail_msg
        elif not pinky_ok:
            rejection = "小指未收拢"
        elif not spread_ok:
            rejection = "两指分开"

        ring_only_fail = (
            scale_ok
            and not distortion_detected
            and not fist_detected
            and pinky_ok
            and spread_ok
            and not ring_ok
        )
        pose_valid = (
            scale_ok
            and not distortion_detected
            and not fist_detected
            and ring_ok
            and pinky_ok
            and spread_ok
        )

    # ---- Entry / Hold stage: Dynamic self-normalized projection + Hysteresis ----
    elif algo == "dynamic":
        ang_hyst = config.extension_exit_hysteresis_deg if pose_latched else 0.0
        idx_min = max(0.0, config.index_min_angle_deg - ang_hyst)
        mid_min = max(0.0, config.middle_min_angle_deg - ang_hyst)
        tip_min = config.extended_min_tip_to_palm_ratio - (0.05 if pose_latched else 0.0)

        pinky_lim = config.pinky_exit_proj_ratio if pose_latched else config.pinky_enter_proj_ratio
        spread_lim = config.spread_exit_ratio if pose_latched else config.max_finger_spread_ratio

        index_ok = index_angle >= idx_min and index_tip_ratio >= tip_min and e_idx > 0.0
        middle_ok = middle_angle >= mid_min and middle_tip_ratio >= tip_min and e_mid > 0.0

        aux_pinky_ok = (not config.aux_tip_to_palm_guard_enabled) or (
            pinky_tip_ratio <= config.aux_pinky_max_tip_to_palm_ratio
        )
        pinky_ok = ref_proj_valid and (pinky_proj_ratio <= pinky_lim) and aux_pinky_ok
        spread_ok = spread_ratio <= spread_lim

        # ---- Ring policy ablation arms: A(strict), B(relaxed), C(ignore), D(veto_straight_3f) ----
        ring_fail_msg = ""
        if r_policy == "ignore":
            ring_ok = True
        elif r_policy == "relaxed":
            r_lim = config.ring_relaxed_exit_proj_ratio if pose_latched else config.ring_relaxed_enter_proj_ratio
            aux_r_ok = (not config.aux_tip_to_palm_guard_enabled) or (
                ring_tip_ratio <= config.ring_relaxed_aux_max_tip_ratio
            )
            ring_ok = ref_proj_valid and (ring_proj_ratio <= r_lim) and aux_r_ok
            if not ring_ok:
                ring_fail_msg = "无名指未收拢(放宽)" if not (ring_proj_ratio <= r_lim) else "无名指侧向伸出(放宽)"
        elif r_policy == "veto_straight_3f":
            v_proj = config.ring_veto_exit_proj_ratio if pose_latched else config.ring_veto_enter_proj_ratio
            v_ang = config.ring_veto_exit_angle_deg if pose_latched else config.ring_veto_enter_angle_deg
            straight_up_veto = ref_proj_valid and (ring_proj_ratio >= v_proj) and (ring_angle >= v_ang)
            straight_side_veto = (
                config.aux_tip_to_palm_guard_enabled
                and (ring_tip_ratio > config.ring_veto_sideways_tip_ratio)
                and (ring_angle >= v_ang)
            )
            ring_ok = not (straight_up_veto or straight_side_veto)
            if straight_up_veto:
                ring_fail_msg = "三指伸直否决"
            elif straight_side_veto:
                ring_fail_msg = "无名指侧向伸直否决"
        else:
            r_lim = config.ring_exit_proj_ratio if pose_latched else config.ring_enter_proj_ratio
            aux_r_ok = (not config.aux_tip_to_palm_guard_enabled) or (
                ring_tip_ratio <= config.aux_ring_max_tip_to_palm_ratio
            )
            ring_ok = ref_proj_valid and (ring_proj_ratio <= r_lim) and aux_r_ok
            if not ring_ok:
                ring_fail_msg = "无名指未收拢" if not (ring_proj_ratio <= r_lim) else "无名指侧向伸出"

        if palm_scale_px < min_scale:
            rejection = "手掌过小（请调整机位）"
        elif palm_scale_px > config.max_palm_scale_px:
            rejection = "手部过近"
        elif not index_ok:
            rejection = "食指未伸直"
        elif not middle_ok:
            rejection = "中指未伸直"
        elif not ref_proj_valid:
            rejection = f"参考投影过小 (e_ref={e_ref_ratio:.2f}L)"
        elif not ring_ok:
            rejection = ring_fail_msg
        elif not (pinky_proj_ratio <= pinky_lim):
            rejection = "小指未收拢"
        elif not aux_pinky_ok:
            rejection = "小指侧向伸出"
        elif not spread_ok:
            rejection = "两指分开"

        ring_only_fail = (
            scale_ok
            and index_ok
            and middle_ok
            and ref_proj_valid
            and pinky_ok
            and spread_ok
            and not ring_ok
        )
        pose_valid = (
            scale_ok
            and index_ok
            and middle_ok
            and ref_proj_valid
            and ring_ok
            and pinky_ok
            and spread_ok
        )

    # ---- Entry / Hold stage: Legacy static 2D baseline (unchanged for Shadow Mode & rollback) ----
    else:
        index_ok = index_angle >= config.index_min_angle_deg and index_tip_ratio >= config.extended_min_tip_to_palm_ratio
        middle_ok = middle_angle >= config.middle_min_angle_deg and middle_tip_ratio >= config.extended_min_tip_to_palm_ratio
        ring_ok = (ring_tip_ratio <= 0.98) or (
            ring_angle <= config.ring_max_angle_deg
            and ring_tip_ratio <= config.ring_max_tip_to_palm_ratio
        )
        pinky_ok = (pinky_tip_ratio <= 0.90) or (
            pinky_angle <= config.pinky_max_angle_deg
            and pinky_tip_ratio <= config.pinky_max_tip_to_palm_ratio
        )
        spread_ok = spread_ratio <= config.max_finger_spread_ratio

        if palm_scale_px < min_scale:
            rejection = "手掌过小（请调整机位）"
        elif palm_scale_px > config.max_palm_scale_px:
            rejection = "手部过近"
        elif not index_ok:
            rejection = "食指未伸直"
        elif not middle_ok:
            rejection = "中指未伸直"
        elif not ring_ok:
            rejection = "无名指未收拢"
        elif not pinky_ok:
            rejection = "小指未收拢"
        elif not spread_ok:
            rejection = "两指分开"

        ring_only_fail = (
            scale_ok
            and index_ok
            and middle_ok
            and pinky_ok
            and spread_ok
            and not ring_ok
        )
        pose_valid = scale_ok and index_ok and middle_ok and ring_ok and pinky_ok and spread_ok

    return PoseMetrics(
        point_p=point_p,
        palm_center=palm_center,
        palm_scale_px=palm_scale_px,
        palm_width_px=palm_width_px,
        index_angle_deg=index_angle,
        middle_angle_deg=middle_angle,
        ring_angle_deg=ring_angle,
        pinky_angle_deg=pinky_angle,
        index_tip_to_palm_ratio=index_tip_ratio,
        middle_tip_to_palm_ratio=middle_tip_ratio,
        ring_tip_to_palm_ratio=ring_tip_ratio,
        pinky_tip_to_palm_ratio=pinky_tip_ratio,
        spread_ratio=spread_ratio,
        point_mcp=point_mcp,
        point_wrist=point_wrist,
        e_ref_ratio=e_ref_ratio,
        ref_proj_valid=ref_proj_valid,
        ring_proj_ratio=ring_proj_ratio,
        pinky_proj_ratio=pinky_proj_ratio,
        algorithm=algo,
        ring_policy=r_policy,
        using_3d_pose=use_3d,
        hysteresis_latched=pose_latched,
        fist_detected=fist_detected,
        distortion_detected=distortion_detected,
        ring_only_fail=ring_only_fail,
        scale_ok=scale_ok,
        index_ok=index_ok,
        middle_ok=middle_ok,
        ring_ok=ring_ok,
        pinky_ok=pinky_ok,
        spread_ok=spread_ok,
        pose_valid=pose_valid,
        rejection_reason=rejection,
    )


@dataclass
class CalibrationCollector:
    """In-memory collector for calibration poses: 自然并指 / 剪刀手 / 握拳."""

    samples: dict[str, list[PoseMetrics]] = field(
        default_factory=lambda: {"自然并指": [], "剪刀手": [], "握拳": []}
    )
    active_pose: str | None = None
    end_time_sec: float = 0.0

    def start_capture(self, pose_name: str, now_sec: float, duration_sec: float = 2.0) -> None:
        if pose_name not in self.samples:
            self.samples[pose_name] = []
        self.samples[pose_name].clear()
        self.active_pose = pose_name
        self.end_time_sec = now_sec + duration_sec

    def update(self, now_sec: float, metrics: PoseMetrics | None) -> str | None:
        """Record a sample if active; returns summary text when a capture window finishes."""
        if self.active_pose is None:
            return None
        if metrics is not None:
            self.samples[self.active_pose].append(metrics)
        if now_sec >= self.end_time_sec:
            finished = self.active_pose
            self.active_pose = None
            return self.format_pose_summary(finished)
        return None

    def format_pose_summary(self, pose_name: str) -> str:
        items = self.samples.get(pose_name, [])
        if not items:
            return f"[校准] {pose_name}: 未采集到有效手部样本"

        def rng(vals: list[float]) -> str:
            arr = np.array(vals, dtype=np.float64)
            return f"{np.percentile(arr, 10):.1f}~{np.percentile(arr, 90):.1f} (中位 {np.median(arr):.1f})"

        def rng2(vals: list[float]) -> str:
            finite = [v for v in vals if math.isfinite(v)]
            if not finite:
                return "N/A"
            arr = np.array(finite, dtype=np.float64)
            return f"{np.percentile(arr, 10):.2f}~{np.percentile(arr, 90):.2f} (中位 {np.median(arr):.2f})"

        return (
            f"[校准完成] {pose_name} (n={len(items)}):\n"
            f"  掌尺 L(px):     {rng([m.palm_scale_px for m in items])}\n"
            f"  参考投影 e_ref: {rng2([m.e_ref_ratio for m in items])} L\n"
            f"  食指/中指角(°): {rng([m.index_angle_deg for m in items])} | {rng([m.middle_angle_deg for m in items])}\n"
            f"  无名指投影/距:  {rng2([m.ring_proj_ratio for m in items])} | {rng2([m.ring_tip_to_palm_ratio for m in items])}\n"
            f"  小指投影/距:    {rng2([m.pinky_proj_ratio for m in items])} | {rng2([m.pinky_tip_to_palm_ratio for m in items])}\n"
            f"  两指张开比:     {rng2([m.spread_ratio for m in items])}"
        )
