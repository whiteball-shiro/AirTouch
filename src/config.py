"""Configuration loading and structured dataclasses for MenuCall v1.1."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"


@dataclass
class CameraConfig:
    index: int = 0
    width: int = 640
    height: int = 480
    target_fps: int = 24
    capture_fps: int = 30
    capture_pace_mode: str = "native"  # "native" (capture native, pace inference) or "fixed_timeline"
    standby_fps: int = 0
    backend: str = "dshow"
    reconnect_interval_sec: float = 1.5
    read_timeout_sec: float = 2.0


@dataclass
class TrackerConfig:
    model_path: str = "models/hand_landmarker.task"
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.55
    min_hand_presence_confidence: float = 0.55
    min_tracking_confidence: float = 0.55
    target_handedness: str = "Right"
    min_handedness_score: float = 0.65
    same_hand_max_jump_scale: float = 1.8
    # P1 tracking stability (rollback-safe; keeps num_hands=2 and model thresholds untouched)
    handedness_debounce_enabled: bool = True
    handedness_debounce_max_frames: int = 3
    handedness_debounce_max_dist_scale: float = 1.5
    handedness_debounce_min_score: float = 0.45
    duplicate_box_dedup_enabled: bool = True
    duplicate_box_iou_threshold: float = 0.25
    duplicate_box_center_dist_scale: float = 0.85

    def resolved_model_path(self, base_dir: Path = PROJECT_ROOT) -> Path:
        path = Path(self.model_path)
        if path.is_absolute():
            return path
        return (base_dir / path).resolve()


@dataclass
class GestureConfig:
    pose_algorithm: str = "dynamic"  # "dynamic" (self-normalized projection) or "legacy" (static 2D)
    tracking_mode: str = "free_exit"  # "standard" (v1.1) or "free_exit" (v1.2 严进随便出)
    shadow_mode: bool = True
    use_3d_pose: bool = False
    min_palm_scale_px: float = 35.0
    max_palm_scale_px: float = 320.0
    index_min_angle_deg: float = 105.0
    middle_min_angle_deg: float = 105.0
    extension_exit_hysteresis_deg: float = 20.0
    extended_min_tip_to_palm_ratio: float = 0.65

    # Dynamic self-normalized projection & Ultraleap-style hysteresis
    ring_policy: str = "veto_straight_3f"  # "strict" (A), "relaxed" (B), "ignore" (C), "veto_straight_3f" (D)
    min_ref_proj_ratio: float = 0.22
    ring_enter_proj_ratio: float = 0.70
    ring_exit_proj_ratio: float = 0.82
    ring_relaxed_enter_proj_ratio: float = 0.85
    ring_relaxed_exit_proj_ratio: float = 0.95
    ring_relaxed_aux_max_tip_ratio: float = 1.35
    ring_veto_enter_proj_ratio: float = 0.85
    ring_veto_exit_proj_ratio: float = 0.92
    ring_veto_enter_angle_deg: float = 158.0
    ring_veto_exit_angle_deg: float = 162.0
    ring_veto_sideways_tip_ratio: float = 1.35
    pinky_enter_proj_ratio: float = 0.55
    pinky_exit_proj_ratio: float = 0.65

    # Loose auxiliary tip_to_palm / L guard (blocks sideways-extended fingers with ~0 axial proj)
    aux_tip_to_palm_guard_enabled: bool = True
    aux_ring_max_tip_to_palm_ratio: float = 1.25
    aux_pinky_max_tip_to_palm_ratio: float = 1.25

    # Spread ratio (V-sign rejection)
    max_finger_spread_ratio: float = 0.44
    spread_exit_ratio: float = 0.44
    tracking_spread_margin: float = 0.04

    # Tracking-stage safety guards (fist cancel & severe distortion)
    tracking_fist_cancel_enabled: bool = False
    tracking_fist_max_angle_deg: float = 75.0
    tracking_fist_max_tip_ratio: float = 0.55
    tracking_distortion_min_scale_ratio: float = 0.20
    tracking_distortion_max_scale_ratio: float = 2.20
    tracking_max_single_frame_jump_ratio: float = 2.80
    tracking_anomaly_max_speed_l_per_sec: float = 65.0

    # Legacy static 2D thresholds (kept intact for Shadow Mode & rollback)
    ring_max_angle_deg: float = 165.0
    ring_max_tip_to_palm_ratio: float = 1.00
    pinky_max_angle_deg: float = 165.0
    pinky_max_tip_to_palm_ratio: float = 0.95
    tracking_extension_hysteresis_deg: float = 30.0
    tracking_curl_angle_hysteresis_deg: float = 15.0
    tracking_curl_ratio_hysteresis: float = 0.15


@dataclass
class StateMachineConfig:
    prepare_stable_ms: int = 100
    pre_buffer_ms: int = 150
    ready_start_move_ratio: float = 0.12
    ready_pose_grace_ms: int = 80  # Coyote grace in free_exit READY for early downward finger-bend onset
    ready_timeout_ms: int = 0  # <= 0 disables ready timeout (never kicks user out while holding stance)
    track_min_ms: int = 60
    track_max_ms: int = 0  # <= 0 disables tracking timeout (slow downward swipe still triggers)
    track_min_down_ratio: float = 0.70
    track_max_lateral_to_down_ratio: float = 0.45  # ~±24.2 deg (total cone ~48.5 deg)
    track_max_upward_reversal_ratio: float = 0.20
    brief_loss_freeze_ms: int = 120
    cooldown_ms: int = 150
    release_stable_ms: int = 150


@dataclass
class HotkeyConfig:
    modifiers: list[str] = field(default_factory=lambda: ["alt"])
    key: str = "s"


@dataclass
class ActionConfig:
    dry_run: bool = True
    hotkey: HotkeyConfig = field(default_factory=HotkeyConfig)
    key_press_delay_ms: int = 15
    key_hold_ms: int = 35
    require_sao_running: bool = True
    sao_process_names: list[str] = field(
        default_factory=lambda: [
            "SAO Utils 2.exe",
            "SAOUtils2.exe",
            "SAO Utils.exe",
        ]
    )
    sao_path_keywords: list[str] = field(default_factory=lambda: ["sao utils"])
    require_no_modifiers_pressed: bool = True
    require_normal_desktop: bool = True
    reset_on_foreground_change: bool = True


@dataclass
class DebugViewConfig:
    show_preview: bool = True
    mirror_preview: bool = True
    window_name: str = "MenuCall v1.1 - Debug View"
    trajectory_max_points: int = 45


@dataclass
class PhotonConfig:
    enabled: bool = True
    ring_diameter_px: float = 26.0
    ring_stroke_px: float = 2.0
    dot_diameter_px: float = 7.0
    offset_x: int = 0
    offset_y: int = 0
    dpi_aware: bool = True


@dataclass
class AirTouchConfig:
    # Three-tier safety level: "sandbox" (default), "live_move", "live_full"
    live_level: str = "sandbox"

    # Mapping & anchor switches (all independently toggleable for incremental experiments)
    mapping_mode: str = "relative"  # "relative" | "absolute"
    anchor_mode: str = "palm4"      # "palm4" (4-point rigid palm, lowest noise) | "p5" | "p8"
    mirror_x: bool = True

    # Relative touchpad mapping — PRISM 3-zone velocity scaling (Frees et al.)
    # Slow hand -> precision magnifying lens; fast flick -> ballistic cross-screen glide
    scale_ema_alpha: float = 0.12
    min_palm_scale_px: float = 35.0
    max_palm_scale_px: float = 320.0
    rel_precision_min_gain_px_per_l: float = 65.0
    rel_base_gain_px_per_l: float = 380.0
    rel_precision_v_min_l_per_sec: float = 0.12
    rel_precision_v_cruise_l_per_sec: float = 1.20
    rel_accel_gain: float = 1.6
    rel_accel_ref_speed_l_per_sec: float = 2.0
    rel_accel_power: float = 1.5
    rel_max_gain_mult: float = 4.2
    rel_max_step_l: float = 0.65  # biomechanical single-frame outlier clamp

    # Absolute active box mapping (normalized margins inside camera frame)
    abs_margin_left: float = 0.16
    abs_margin_right: float = 0.16
    abs_margin_top: float = 0.16
    abs_margin_bottom: float = 0.22

    # Camera-space anti-tremor pre-filter (kills raw MediaPipe sensor jitter BEFORE gain multiplication!)
    cam_one_euro_min_cutoff: float = 0.85
    cam_one_euro_beta: float = 0.025
    cam_deadzone_px: float = 0.85

    # Screen-space smoothing & deadzone (independently toggleable)
    one_euro_enabled: bool = True
    one_euro_min_cutoff: float = 0.65
    one_euro_beta: float = 0.0045
    one_euro_d_cutoff: float = 1.0
    deadzone_enabled: bool = True
    deadzone_px: float = 3.0

    # Clutching (pause relative move ONLY on deliberate full fist so hand tilt never false-triggers)
    clutch_enabled: bool = True
    clutch_index_max_angle_deg: float = 80.0
    clutch_index_max_tip_ratio: float = 0.68
    clutch_min_pinch_sep_ratio: float = 0.48
    clutch_fist_middle_max_angle_deg: float = 85.0
    clutch_fist_ring_max_angle_deg: float = 95.0
    clutch_confirm_ms: int = 120
    clutch_confirm_min_frames: int = 3
    clutch_resume_index_min_angle_deg: float = 115.0

    # Pinch-to-click & anti-drift strategies:
    # "open_stance" (palm-frame vector thumb-abduction stance -> lock ⊙ -> snap closed to click) | "pre_pinch_freeze" | "dynamic_rewind" | "basic"
    pinch_enabled: bool = True
    pinch_strategy: str = "open_stance"
    stance_arm: str = "C"  # "C" (3D palm-local abduction primary) | "A" (t_lat baseline) | "B" (2D thumb_perp offline ref)
    stance_open_ratio: float = 1.05
    stance_min_d45: float = 0.52
    stance_min_thumb_lat: float = 0.36
    stance_min_thumb_perp: float = 0.36
    stance_min_thumb_abd_3d: float = 0.20
    stance_min_thumb_lx: float = 0.50
    stance_cancel_thumb_abd_3d: float = 0.08
    stance_cancel_thumb_lx: float = 0.32
    stance_use_thumb_lx_gate: bool = False  # False = C1 (perp + abd3d); True = C3 rollback (+ thumb_lx)
    stance_closing_speed_min: float = 0.60
    stance_min_angle_deg: float = 35.0
    stance_confirm_ms: int = 80
    stance_confirm_min_frames: int = 3
    stance_cancel_ratio: float = 0.85
    stance_cancel_d45: float = 0.40
    stance_cancel_hold_ms: int = 320
    pinch_enter_ratio: float = 0.34
    pinch_enter_3d_ratio: float = 0.31  # 3D real finger contact guard (blocks 2D depth-overlap false click on wrist roll)
    pinch_exit_ratio: float = 0.45
    pre_pinch_ratio: float = 0.55
    pre_pinch_exit_ratio: float = 0.62
    pinch_approach_max_ratio: float = 0.72
    pinch_approach_speed_per_sec: float = 1.2
    pinch_confirm_ms: int = 40
    pinch_confirm_min_frames: int = 2
    pinch_cooldown_ms: int = 380
    pinch_post_release_guard_ms: int = 280
    # Phase 2: Short-Range Continuous Pinch Double-Click (rollback-safe, 0 ms Click #1 delay)
    double_click_enabled: bool = True
    dclick_reopen_ratio: float = 0.48
    dclick_reopen_3d_ratio: float = 0.42
    dclick_entry_reopen_3d_ratio: float = 0.0  # 0.0 -> use dclick_reopen_3d_ratio (0.42); Group D entry-only trial uses 0.35
    dclick_reopen_min_frames: int = 1
    dclick_min_gap_ms: int = 100
    dclick_max_window_ms: int = 470
    dclick_respect_os_time: bool = True
    quick_rebound: bool = False
    dclick_rebound: bool = False  # opt-in Click #2 single-frame strong-contact rebound (pad trial)
    dclick_pair_limit: float = 0.0  # opt-in for pad only
    dclick_confirm_ms: int = 35
    dclick_confirm_min_frames: int = 2
    dclick_move_escape_enabled: bool = True
    dclick_move_escape_palm_l: float = 0.35
    pre_pinch_unfreeze_blend_ms: int = 80
    rewind_window_ms: int = 120
    rewind_max_speed_px_per_sec: float = 450.0

    # Safety & hand-loss protection (transient freeze vs exiting control mode cleanly separated)
    hand_loss_freeze_ms: int = 150
    hand_loss_cancel_ms: int = 2500
    hand_loss_auto_exit_enabled: bool = True  # False = persistent-control mode (stay frozen, never auto-exit to IDLE)
    rebind_enabled: bool = True               # P0: allow safe track_id rebind within recovery window
    rebind_confirm_frames: int = 2            # consecutive clean frames required when spatially continuous
    rebind_strict_confirm_frames: int = 5     # stricter confirmation when spatially discontinuous (prevents deadlock)
    rebind_max_jump_l_base: float = 1.8
    rebind_max_speed_l_per_sec: float = 6.0
    rebind_min_scale_ratio: float = 0.45
    rebind_max_scale_ratio: float = 2.20
    # Skin-overlap / bare-arm single-frame landmark glitch guard (rollback-safe, keeps PRISM/C1 untouched)
    glitch_guard_enabled: bool = True
    glitch_hold_on_debounce: bool = True
    glitch_min_palm_scale_px: float = 14.0
    glitch_min_scale_ratio: float = 0.62
    glitch_max_scale_ratio: float = 1.60
    glitch_max_single_frame_jump_l: float = 0.78
    physical_mouse_move_threshold_px: int = 4


@dataclass
class AppConfig:
    camera: CameraConfig = field(default_factory=CameraConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    state_machine: StateMachineConfig = field(default_factory=StateMachineConfig)
    action: ActionConfig = field(default_factory=ActionConfig)
    debug_view: DebugViewConfig = field(default_factory=DebugViewConfig)
    photon: PhotonConfig = field(default_factory=PhotonConfig)
    airtouch: AirTouchConfig = field(default_factory=AirTouchConfig)


def _filter_fields(cls: type, data: dict[str, Any]) -> dict[str, Any]:
    valid = set(cls.__dataclass_fields__.keys())
    return {k: v for k, v in data.items() if k in valid}


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> AppConfig:
    """Load AppConfig from a JSON file, applying defaults for missing keys."""
    cfg_path = Path(path)
    if not cfg_path.exists():
        return AppConfig()

    with cfg_path.open("r", encoding="utf-8") as f:
        raw: dict[str, Any] = json.load(f)

    action_raw = dict(raw.get("action", {}))
    hotkey_raw = action_raw.pop("hotkey", {})
    hotkey_cfg = HotkeyConfig(**_filter_fields(HotkeyConfig, hotkey_raw))
    action_cfg = ActionConfig(
        hotkey=hotkey_cfg,
        **_filter_fields(ActionConfig, action_raw),
    )

    return AppConfig(
        camera=CameraConfig(**_filter_fields(CameraConfig, raw.get("camera", {}))),
        tracker=TrackerConfig(**_filter_fields(TrackerConfig, raw.get("tracker", {}))),
        gesture=GestureConfig(**_filter_fields(GestureConfig, raw.get("gesture", {}))),
        state_machine=StateMachineConfig(
            **_filter_fields(StateMachineConfig, raw.get("state_machine", {}))
        ),
        action=action_cfg,
        debug_view=DebugViewConfig(
            **_filter_fields(DebugViewConfig, raw.get("debug_view", {}))
        ),
        photon=PhotonConfig(
            **_filter_fields(PhotonConfig, raw.get("photon", {}))
        ),
        airtouch=AirTouchConfig(
            **_filter_fields(AirTouchConfig, raw.get("airtouch", {}))
        ),
    )
