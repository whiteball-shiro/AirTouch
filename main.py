"""MenuCall v1.1 main runner (Phase 1-3: Dynamic Pose, Shadow Mode, FixedTimelinePacer & Tray).

Key features:
- Single-instance Windows named mutex prevents duplicate MenuCall processes.
- System tray (pystray): Pause/Resume (releases camera), Live/DryRun toggle, Show/Hide Debug
  Preview dynamically, Camera selector + rescan + retry, Algorithm switch/rollback, Reload, Exit.
- Lock-screen / non-Default desktop protection: releases camera hardware immediately and never
  sends keys while locked; resumes cleanly waiting for gesture release on unlock.
- Native webcam capture (latest frame only) + independent inference FixedTimelinePacer so
  Raw FPS, Emit FPS, and Infer FPS are tracked separately without 30->15 FPS aliasing.
- Never saves camera frames or persists landmark coordinates.
"""

from __future__ import annotations

import argparse
from collections import deque
from datetime import datetime
import math
from pathlib import Path
import queue
import sys
import time
import cv2

from src.action import (
    WinSendInputHotkeyAction,
    get_foreground_window_info,
    is_normal_desktop,
)
from src.camera import (
    FixedTimelinePacer,
    LatestFrameCamera,
    list_available_cameras,
)
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, AppConfig, load_config
from src.debug_view import DebugOverlayState, DebugRenderer
from src.gesture import CalibrationCollector
from src.hand_tracker import HandTracker
from src.photon import PhotonIndicator, get_cursor_pos
from src.single_instance import SingleInstanceGuard, show_already_running_dialog
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine
from src.tray import TrayCommand, TrayController, TraySnapshot


HANDEDNESS_CYCLE = ("Left", "Right", "Any")


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}", flush=True)


def _opposite_algo(algo: str) -> str:
    return "legacy" if algo == "dynamic" else "dynamic"


def _fmt_f(val: float) -> str:
    return f"{val:.2f}" if math.isfinite(val) else "N/A"


def run_app(
    config_path: Path,
    *,
    force_live: bool = False,
    headless: bool = False,
    enable_tray: bool = True,
    allow_multiple: bool = False,
    camera_index_override: int | None = None,
) -> int:
    guard: SingleInstanceGuard | None = None
    if not allow_multiple:
        guard = SingleInstanceGuard()
        if not guard.acquire():
            _log("检测到另一个 MenuCall 实例正在运行，已退出以避免摄像头冲突。")
            show_already_running_dialog()
            return 0

    try:
        return _run_app_inner(
            config_path,
            force_live=force_live,
            headless=headless,
            enable_tray=enable_tray,
            camera_index_override=camera_index_override,
        )
    finally:
        if guard is not None:
            guard.release()


def _run_app_inner(
    config_path: Path,
    *,
    force_live: bool,
    headless: bool,
    enable_tray: bool,
    camera_index_override: int | None,
) -> int:
    cfg: AppConfig = load_config(config_path)
    if camera_index_override is not None:
        cfg.camera.index = camera_index_override

    dry_run = False if force_live else cfg.action.dry_run
    show_preview = False if headless else cfg.debug_view.show_preview
    primary_algo = cfg.gesture.pose_algorithm.strip().lower()
    if primary_algo not in ("dynamic", "legacy"):
        primary_algo = "dynamic"
    shadow_algo = _opposite_algo(primary_algo)

    _log("MenuCall v1.1 启动中...")
    _log(
        f"配置: camera=#{cfg.camera.index} ({cfg.camera.width}x{cfg.camera.height} "
        f"capture={cfg.camera.capture_pace_mode} infer_target={cfg.camera.target_fps}fps) | "
        f"target_handedness={cfg.tracker.target_handedness} | primary={primary_algo} | "
        f"shadow={'ON(' + shadow_algo + ')' if cfg.gesture.shadow_mode else 'OFF'} | "
        f"mode={'LIVE' if not dry_run else 'DRY_RUN'} | tray={'ON' if enable_tray else 'OFF'} | "
        f"preview={'ON' if show_preview else 'OFF'}"
    )

    tracker = HandTracker(cfg.tracker, base_dir=PROJECT_ROOT)
    primary_sm = SwipeStateMachine(
        cfg.gesture,
        cfg.state_machine,
        same_hand_max_jump_scale=cfg.tracker.same_hand_max_jump_scale,
        algorithm=primary_algo,
    )
    shadow_sm = SwipeStateMachine(
        cfg.gesture,
        cfg.state_machine,
        same_hand_max_jump_scale=cfg.tracker.same_hand_max_jump_scale,
        algorithm=shadow_algo,
    )
    dispatcher = WinSendInputHotkeyAction(cfg.action)
    renderer = DebugRenderer(cfg.debug_view, cfg.gesture)
    calibration = CalibrationCollector()
    photon = PhotonIndicator(cfg.photon)
    photon_enabled = cfg.photon.enabled
    photon_armed_pos: tuple[int, int] | None = None

    # Inference-side fixed-timeline pacer (used when camera captures at native FPS)
    infer_target = cfg.camera.target_fps if cfg.camera.capture_pace_mode == "native" else 0
    infer_pacer = FixedTimelinePacer(infer_target)

    camera = LatestFrameCamera(cfg.camera)
    camera.start()

    available_cams = [cfg.camera.index]
    hud = DebugOverlayState(
        dry_run=dry_run,
        paused=False,
        mirror_preview=cfg.debug_view.mirror_preview,
        target_handedness=cfg.tracker.target_handedness,
        primary_algorithm=primary_algo,
        shadow_enabled=cfg.gesture.shadow_mode,
        shadow_algorithm=shadow_algo,
        camera_index=cfg.camera.index,
    )

    tray_queue: queue.Queue[TrayCommand] = queue.Queue()
    tray: TrayController | None = None
    if enable_tray:
        tray = TrayController(
            tray_queue,
            TraySnapshot(
                dry_run=hud.dry_run,
                paused=hud.paused,
                locked=False,
                show_preview=show_preview,
                photon_enabled=photon_enabled,
                camera_index=cfg.camera.index,
                available_cameras=tuple(available_cams),
                camera_connected=False,
                primary_algorithm=primary_algo,
                trigger_count=0,
            ),
        )
        tray.start()

    preview_window_open = False
    last_seq = -1
    last_frame_ts_ms = 0
    last_reconnect_count = 0
    last_fg_hwnd, _ = get_foreground_window_info()
    desktop_locked = False
    desktop_check_at = 0.0
    tray_sync_at = 0.0
    cam_error_notified = False
    infer_times: deque[float] = deque(maxlen=60)
    last_primary_trig_ms = -10_000
    last_shadow_trig_ms = -10_000

    last_frame_bgr = None
    last_tracking_res = None
    last_step_res = None
    last_shadow_res = None

    def toast(text: str, duration: float = 2.5, *, notify_tray: bool = False) -> None:
        hud.status_toast = text
        hud.status_toast_until = time.perf_counter() + duration
        _log(text)
        if notify_tray and tray is not None:
            tray.notify(text)

    def reset_both(reason: str) -> None:
        nonlocal photon_armed_pos
        primary_sm.reset_and_wait_release(reason, now_ms=last_frame_ts_ms)
        shadow_sm.reset_and_wait_release(reason, now_ms=last_frame_ts_ms)
        tracker.reset_tracking()
        infer_pacer.reset()
        photon_armed_pos = None
        photon.hide()

    def sync_tray(force: bool = False) -> None:
        nonlocal tray_sync_at
        if tray is None:
            return
        now_t = time.perf_counter()
        if not force and now_t < tray_sync_at:
            return
        tray_sync_at = now_t + 0.5
        tray.update(
            TraySnapshot(
                dry_run=hud.dry_run,
                paused=hud.paused,
                locked=desktop_locked,
                show_preview=show_preview,
                photon_enabled=photon_enabled,
                camera_index=cfg.camera.index,
                available_cameras=tuple(available_cams),
                camera_connected=hud.camera_connected,
                camera_error=hud.camera_error,
                primary_algorithm=hud.primary_algorithm,
                trigger_count=hud.trigger_count,
            )
        )

    def close_preview_window() -> None:
        nonlocal preview_window_open
        if preview_window_open:
            try:
                cv2.destroyWindow(cfg.debug_view.window_name)
            except Exception:
                cv2.destroyAllWindows()
            preview_window_open = False

    def set_paused(paused: bool, reason: str) -> None:
        nonlocal last_seq
        if hud.paused == paused:
            return
        hud.paused = paused
        if paused:
            camera.stop()
            reset_both(reason)
            toast("已暂停并释放摄像头")
        else:
            last_seq = -1
            if not desktop_locked:
                camera.start()
            reset_both(reason)
            toast("已恢复识别，等待手势释放")
        sync_tray(force=True)

    def reload_all_config() -> None:
        nonlocal photon_enabled
        new_cfg = load_config(config_path)
        cfg.gesture = new_cfg.gesture
        cfg.state_machine = new_cfg.state_machine
        cfg.action = new_cfg.action
        cfg.photon = new_cfg.photon
        cfg.camera.target_fps = new_cfg.camera.target_fps
        cfg.camera.capture_pace_mode = new_cfg.camera.capture_pace_mode
        primary_sm.gesture_cfg = new_cfg.gesture
        primary_sm.sm_cfg = new_cfg.state_machine
        shadow_sm.gesture_cfg = new_cfg.gesture
        shadow_sm.sm_cfg = new_cfg.state_machine
        dispatcher.config = new_cfg.action
        renderer.gesture_cfg = new_cfg.gesture
        photon_enabled = new_cfg.photon.enabled
        photon.reload_config(new_cfg.photon)
        new_infer_target = new_cfg.camera.target_fps if new_cfg.camera.capture_pace_mode == "native" else 0
        infer_pacer.set_target_fps(new_infer_target)
        reset_both("配置已重载，等待手势释放")
        toast("已重载 config.json 参数", notify_tray=True)
        sync_tray(force=True)

    should_exit = False

    try:
        while not should_exit:
            now_perf = time.perf_counter()

            # ---- Process tray commands safely on the main thread ----
            while True:
                try:
                    cmd = tray_queue.get_nowait()
                except queue.Empty:
                    break

                if cmd.kind == "quit":
                    should_exit = True
                    break
                elif cmd.kind == "toggle_pause":
                    set_paused(not hud.paused, "托盘切换暂停/恢复")
                elif cmd.kind == "toggle_live":
                    hud.dry_run = not hud.dry_run
                    reset_both("切换运行模式，等待手势释放")
                    toast(
                        "已切换至 LIVE 模式（达标发送 Alt+S）"
                        if not hud.dry_run
                        else "已切换至 DRY RUN 模式（仅识别）",
                        notify_tray=True,
                    )
                    sync_tray(force=True)
                elif cmd.kind == "toggle_preview":
                    show_preview = not show_preview
                    if not show_preview:
                        close_preview_window()
                    toast(f"调试预览已{'打开' if show_preview else '隐藏'}")
                    sync_tray(force=True)
                elif cmd.kind == "toggle_photon":
                    photon_enabled = not photon_enabled
                    photon.set_enabled(photon_enabled)
                    toast(f"Photon 视觉指示器: {'开启' if photon_enabled else '关闭'}")
                    sync_tray(force=True)
                elif cmd.kind == "toggle_algorithm":
                    hud.primary_algorithm, hud.shadow_algorithm = hud.shadow_algorithm, hud.primary_algorithm
                    primary_sm.algorithm = hud.primary_algorithm
                    shadow_sm.algorithm = hud.shadow_algorithm
                    reset_both(f"切换主算法为 {hud.primary_algorithm}")
                    toast(f"主算法已切换为: {hud.primary_algorithm}", notify_tray=True)
                    sync_tray(force=True)
                elif cmd.kind == "reload_config":
                    reload_all_config()
                elif cmd.kind == "select_camera":
                    new_idx = int(cmd.value)
                    if new_idx != cfg.camera.index:
                        cfg.camera.index = new_idx
                        hud.camera_index = new_idx
                        last_seq = -1
                        cam_error_notified = False
                        camera.switch_camera(new_idx)
                        reset_both(f"切换至摄像头 #{new_idx}")
                        toast(f"已切换至摄像头 #{new_idx}", notify_tray=True)
                        sync_tray(force=True)
                elif cmd.kind == "retry_camera":
                    last_seq = -1
                    cam_error_notified = False
                    if not hud.paused and not desktop_locked:
                        camera.retry_now()
                    reset_both("手动重试连接摄像头")
                    toast(f"正在重试连接摄像头 #{cfg.camera.index}...")
                    sync_tray(force=True)
                elif cmd.kind == "rescan_cameras":
                    was_active = camera.is_running
                    if was_active:
                        camera.stop()
                    found = list_available_cameras(5, cfg.camera.backend)
                    available_cams = found or [cfg.camera.index]
                    if was_active and not hud.paused and not desktop_locked:
                        last_seq = -1
                        camera.start()
                    reset_both("重新扫描摄像头完成")
                    toast(f"扫描到可用摄像头: {available_cams}", notify_tray=True)
                    sync_tray(force=True)

            if should_exit:
                break

            # ---- Phase 2 & 3 protection: foreground change & lock-screen camera release ----
            if cfg.action.reset_on_foreground_change:
                fg_hwnd, _ = get_foreground_window_info()
                if fg_hwnd != last_fg_hwnd:
                    last_fg_hwnd = fg_hwnd
                    if not hud.paused and not desktop_locked:
                        reset_both("前台窗口切换，已清空轨迹")

            if now_perf >= desktop_check_at:
                desktop_check_at = now_perf + 0.5
                desk_ok, desk_name = is_normal_desktop()
                if not desk_ok and not desktop_locked:
                    desktop_locked = True
                    camera.stop()  # Immediately release camera hardware while locked!
                    reset_both(f"锁屏/安全桌面保护 ({desk_name})")
                    _log(f"检测到非普通桌面 ({desk_name})，已释放摄像头并暂停发键")
                    sync_tray(force=True)
                elif desk_ok and desktop_locked:
                    desktop_locked = False
                    reset_both("解锁恢复，等待手势释放")
                    if not hud.paused:
                        last_seq = -1
                        camera.start()
                    _log("已恢复普通桌面，摄像头重新就绪（等待手势释放）")
                    sync_tray(force=True)

            # ---- Detect camera reconnect ----
            if camera.reconnect_count != last_reconnect_count:
                last_reconnect_count = camera.reconnect_count
                reset_both("摄像头重连，已清空轨迹")
                toast("摄像头已重连，等待手势释放", notify_tray=True)

            hud.camera_connected = camera.is_connected
            hud.camera_error = camera.last_error
            hud.raw_fps = camera.raw_fps
            hud.emit_fps = camera.emit_fps
            fmt = camera.format_info
            hud.camera_format_text = f"{fmt.fourcc} {fmt.width}x{fmt.height}" if fmt.width > 0 else ""

            # Notify user once if camera is occupied / disconnected
            if not hud.paused and not desktop_locked:
                if not hud.camera_connected and hud.camera_error:
                    if not cam_error_notified:
                        cam_error_notified = True
                        if tray is not None:
                            tray.notify(
                                f"{hud.camera_error}。可在托盘「选择摄像头」重试或切换。",
                                "MenuCall 摄像头提示",
                            )
                        sync_tray(force=True)
                elif hud.camera_connected and cam_error_notified:
                    cam_error_notified = False
                    sync_tray(force=True)

            # ---- Acquire latest frame & pace inference on fixed timeline ----
            if not hud.paused and not desktop_locked:
                pkt = camera.get_latest(last_seen_seq=last_seq, timeout=0.04)
                if pkt is not None:
                    now_infer = time.perf_counter()
                    if infer_pacer.should_run(now_infer):
                        last_seq = pkt.seq
                        last_frame_bgr = pkt.frame_bgr

                        tracking_res = tracker.process(pkt.frame_bgr, pkt.timestamp_ms)
                        last_tracking_res = tracking_res
                        last_frame_ts_ms = tracking_res.timestamp_ms
                        target = tracking_res.target_hand

                        obs = FrameObservation(
                            timestamp_ms=tracking_res.timestamp_ms,
                            landmarks_px=target.landmarks_px if target is not None else None,
                            world_landmarks=target.world_landmarks if target is not None else None,
                            handedness=target.handedness if target is not None else "",
                            handedness_score=target.handedness_score if target is not None else 0.0,
                            track_id=tracking_res.track_id,
                            hand_swapped=tracking_res.hand_swapped,
                            identity_uncertain=tracking_res.identity_uncertain,
                            tracker_note=tracking_res.status_note,
                            capture_ns=pkt.capture_ns,
                            frame_height=pkt.height,
                        )

                        prev_state = primary_sm.state
                        prev_dy = primary_sm._dy_px
                        prev_dx = primary_sm._max_abs_dx_seen
                        prev_l = primary_sm._fixed_l

                        step_res = primary_sm.step(obs)
                        last_step_res = step_res
                        shadow_res = shadow_sm.step(obs) if hud.shadow_enabled else None
                        last_shadow_res = shadow_res

                        # ---- Update Photon circular indicator (non-blocking, zero latency impact) ----
                        if photon_enabled:
                            st_now = step_res.state
                            if st_now == SwipeState.PREPARING:
                                cx, cy = get_cursor_pos()
                                photon_armed_pos = None
                                photon.set_state(visible=True, active=False, x=cx, y=cy)
                            elif st_now in (SwipeState.READY, SwipeState.TRACKING):
                                if photon_armed_pos is None:
                                    photon_armed_pos = get_cursor_pos()
                                photon.set_state(
                                    visible=True,
                                    active=True,
                                    x=photon_armed_pos[0],
                                    y=photon_armed_pos[1],
                                )
                            else:
                                photon_armed_pos = None
                                photon.hide()

                        if (
                            step_res.trigger is None
                            and prev_state.name in ("PREPARING", "READY", "TRACKING")
                            and step_res.state.name in ("IDLE", "WAIT_RELEASE")
                        ):
                            m = step_res.metrics
                            sh_note = ""
                            if shadow_res is not None and shadow_res.metrics is not None:
                                sh_note = f" | shadow({hud.shadow_algorithm})={shadow_res.state.value}/{'OK' if shadow_res.metrics.pose_valid else shadow_res.metrics.rejection_reason}"
                            if m is not None:
                                _log(
                                    f"CANCEL[{hud.primary_algorithm}] {prev_state.value}->{step_res.state.value} | "
                                    f"reason={step_res.last_rejection_reason} | "
                                    f"L={prev_l or m.palm_scale_px:.1f} dy={prev_dy:.1f} dx={prev_dx:.1f} | "
                                    f"e_ref={m.e_ref_ratio:.2f}L({'OK' if m.ref_proj_valid else 'NO'}) "
                                    f"ring_p={_fmt_f(m.ring_proj_ratio)}/d={m.ring_tip_to_palm_ratio:.2f} "
                                    f"pinky_p={_fmt_f(m.pinky_proj_ratio)}/d={m.pinky_tip_to_palm_ratio:.2f} "
                                    f"spread={m.spread_ratio:.2f}{sh_note}"
                                )
                            else:
                                _log(
                                    f"CANCEL[{hud.primary_algorithm}] {prev_state.value}->{step_res.state.value} | "
                                    f"reason={step_res.last_rejection_reason} | "
                                    f"L={prev_l:.1f} dy={prev_dy:.1f} dx={prev_dx:.1f} | hand=None{sh_note}"
                                )

                        cal_summary = calibration.update(now_perf, step_res.metrics)
                        if calibration.active_pose is not None:
                            rem = max(0.0, calibration.end_time_sec - now_perf)
                            hud.calibration_banner = f"正在采集【{calibration.active_pose}】请保持姿态... ({rem:.1f}s)"
                        else:
                            hud.calibration_banner = ""
                        if cal_summary is not None:
                            print("\n" + cal_summary + "\n", flush=True)
                            toast(f"已完成【{cal_summary.splitlines()[0]}】采样，详见终端")

                        if shadow_res is not None and shadow_res.trigger is not None:
                            st = shadow_res.trigger
                            hud.shadow_trigger_count = shadow_sm.trigger_count
                            last_shadow_trig_ms = st.timestamp_ms
                            matched = abs(last_shadow_trig_ms - last_primary_trig_ms) <= 450
                            if not matched and step_res.trigger is None:
                                hud.shadow_last_diff = f"Shadow({hud.shadow_algorithm})触发，主未触发({step_res.last_rejection_reason or step_res.state.value})"
                            _log(
                                f"SHADOW_TRIGGER[{hud.shadow_algorithm}] #{shadow_sm.trigger_count} | "
                                f"dy={st.net_dy_px:.1f}px ({st.net_dy_ratio:.2f}L) | "
                                f"lat={st.lateral_ratio * 100:.0f}% | dur={st.duration_ms}ms | "
                                f"primary_state={step_res.state.value}"
                            )

                        if step_res.trigger is not None:
                            trig = step_res.trigger
                            last_primary_trig_ms = trig.timestamp_ms
                            hud.trigger_count = primary_sm.trigger_count
                            hud.last_trigger_flash_until = time.perf_counter() + 0.45

                            if hud.shadow_enabled:
                                shadow_matched = (
                                    (shadow_res is not None and shadow_res.trigger is not None)
                                    or abs(last_primary_trig_ms - last_shadow_trig_ms) <= 450
                                )
                                if shadow_matched:
                                    hud.shadow_last_diff = "双算法同步触发一致"
                                else:
                                    sh_rej = shadow_res.last_rejection_reason if shadow_res else ""
                                    hud.shadow_last_diff = f"主({hud.primary_algorithm})触发，Shadow未触发({sh_rej or (shadow_res.state.value if shadow_res else '')})"

                            dispatch_res = dispatcher.dispatch(trig.action_id, dry_run=hud.dry_run)
                            if dispatch_res.sent:
                                last_fg_hwnd, _ = get_foreground_window_info()
                            end_ns = time.perf_counter_ns()
                            e2e_ms = (end_ns - trig.capture_ns) / 1_000_000.0 if trig.capture_ns else dispatch_res.latency_ms
                            hud.latencies_ms.append(e2e_ms)
                            hud.last_dispatch = dispatch_res

                            _log(
                                f"TRIGGER[{hud.primary_algorithm}] #{primary_sm.trigger_count} id={trig.action_id} | "
                                f"dy={trig.net_dy_px:.1f}px ({trig.net_dy_ratio:.2f}L) | "
                                f"lat={trig.lateral_ratio * 100:.0f}% | dur={trig.duration_ms}ms | "
                                f"e2e={e2e_ms:.1f}ms | sent={dispatch_res.sent} | {dispatch_res.reason}"
                            )
                            sync_tray(force=True)

                        t_done = time.perf_counter()
                        infer_times.append(t_done)
                        if len(infer_times) >= 2:
                            span = infer_times[-1] - infer_times[0]
                            if span > 1e-6:
                                hud.infer_fps = (len(infer_times) - 1) / span
                    else:
                        # Not yet due for inference; sleep briefly to avoid busy spin
                        time.sleep(0.004)
            else:
                hud.infer_fps = 0.0
                time.sleep(0.05)

            sync_tray()

            # ---- Render debug preview window if visible ----
            if show_preview:
                img = renderer.render(
                    last_frame_bgr,
                    last_tracking_res,
                    last_step_res,
                    hud,
                    shadow_res=last_shadow_res,
                )
                cv2.imshow(cfg.debug_view.window_name, img)
                preview_window_open = True
                key = cv2.waitKey(1) & 0xFF

                if cv2.getWindowProperty(cfg.debug_view.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    preview_window_open = False
                    if tray is not None:
                        show_preview = False
                        toast("调试窗口已隐藏，MenuCall 继续在系统托盘运行", notify_tray=True)
                        sync_tray(force=True)
                    else:
                        break

                if key in (ord("q"), ord("Q"), 27):  # Q or Esc -> quit app cleanly
                    break
                elif key in (ord("l"), ord("L")):
                    hud.dry_run = not hud.dry_run
                    reset_both("切换运行模式，等待手势释放")
                    toast(
                        "已切换至 LIVE 模式（仅主算法发送 Alt+S）"
                        if not hud.dry_run
                        else "已切换至 DRY RUN 模式（仅识别）"
                    )
                    sync_tray(force=True)
                elif key in (ord("a"), ord("A")):
                    hud.primary_algorithm, hud.shadow_algorithm = hud.shadow_algorithm, hud.primary_algorithm
                    primary_sm.algorithm = hud.primary_algorithm
                    shadow_sm.algorithm = hud.shadow_algorithm
                    reset_both(f"切换主算法为 {hud.primary_algorithm}，等待手势释放")
                    toast(f"主算法已切换为: {hud.primary_algorithm} (Shadow: {hud.shadow_algorithm})")
                    sync_tray(force=True)
                elif key in (ord("s"), ord("S")):
                    hud.shadow_enabled = not hud.shadow_enabled
                    shadow_sm.reset_and_wait_release("切换 Shadow 开关", now_ms=last_frame_ts_ms)
                    toast(f"Shadow Mode: {'开启' if hud.shadow_enabled else '关闭'}")
                elif key in (ord("v"), ord("V")):
                    photon_enabled = not photon_enabled
                    photon.set_enabled(photon_enabled)
                    toast(f"Photon 视觉指示器: {'开启' if photon_enabled else '关闭'}")
                    sync_tray(force=True)
                elif key == ord(" "):
                    set_paused(not hud.paused, "快捷键切换暂停/恢复")
                elif key in (ord("m"), ord("M")):
                    hud.mirror_preview = not hud.mirror_preview
                    toast(f"预览镜像: {'开' if hud.mirror_preview else '关'}")
                elif key in (ord("h"), ord("H")):
                    cur = hud.target_handedness
                    idx = HANDEDNESS_CYCLE.index(cur) if cur in HANDEDNESS_CYCLE else 0
                    nxt = HANDEDNESS_CYCLE[(idx + 1) % len(HANDEDNESS_CYCLE)]
                    hud.target_handedness = nxt
                    tracker.set_target_handedness(nxt)
                    reset_both(f"目标手切换为 {nxt}")
                    toast(f"目标手已切换为: {nxt}")
                elif key in (ord("r"), ord("R")):
                    reload_all_config()
                elif key == ord("1"):
                    calibration.start_capture("自然并指", now_perf, duration_sec=2.5)
                    toast("开始采集【自然并指】2.5 秒")
                elif key == ord("2"):
                    calibration.start_capture("剪刀手", now_perf, duration_sec=2.5)
                    toast("开始采集【剪刀手】2.5 秒")
                elif key == ord("3"):
                    calibration.start_capture("握拳", now_perf, duration_sec=2.5)
                    toast("开始采集【握拳】2.5 秒")
            elif preview_window_open:
                close_preview_window()
    except KeyboardInterrupt:
        _log("收到 Ctrl+C，正在退出...")
    finally:
        photon.shutdown()
        if tray is not None:
            tray.stop()
        camera.stop()
        tracker.close()
        close_preview_window()
        cv2.destroyAllWindows()
        _log(
            f"MenuCall 已干净退出（摄像头与托盘已释放）| "
            f"主算法[{hud.primary_algorithm}]触发={primary_sm.trigger_count} | "
            f"Shadow[{hud.shadow_algorithm}]触发={shadow_sm.trigger_count}"
        )

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="MenuCall v1.1 - Two-finger swipe launcher")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="Path to config.json")
    parser.add_argument("--live", action="store_true", help="Start directly in Live mode (sends Alt+S)")
    parser.add_argument("--headless", action="store_true", help="Start hidden in system tray without OpenCV preview")
    parser.add_argument("--no-tray", action="store_true", help="Disable system tray icon")
    parser.add_argument("--allow-multiple", action="store_true", help="Bypass single-instance mutex check")
    parser.add_argument("--camera", type=int, default=None, help="Override camera index")
    parser.add_argument("--list-cameras", action="store_true", help="List available camera indices and exit")
    args = parser.parse_args()

    if args.list_cameras:
        cams = list_available_cameras()
        print("可用摄像头索引:", cams if cams else "未检测到可用摄像头")
        return 0

    return run_app(
        Path(args.config),
        force_live=args.live,
        headless=args.headless,
        enable_tray=not args.no_tray,
        allow_multiple=args.allow_multiple,
        camera_index_override=args.camera,
    )


if __name__ == "__main__":
    sys.exit(main())
