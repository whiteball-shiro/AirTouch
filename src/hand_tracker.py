"""MediaPipe Hand Landmarker (VIDEO mode) wrapper with same-hand identity tracking.

Design notes (MenuCall v1.1):
- Runs inference on UNMIRRORED frames; converts normalized coords to pixel coords (x*w, y*h).
- Enforces strictly increasing integer millisecond timestamps for VIDEO mode.
- Loads model bytes into memory (model_asset_buffer) so non-ASCII Windows paths work cleanly.
- Tracks only ONE target hand matching configured handedness; flags identity uncertainty or
  hand swap instead of silently jumping to another hand.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import numpy as np

from .config import PROJECT_ROOT, TrackerConfig


# Standard 21-point MediaPipe hand skeleton connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),                                 # Palm base
)


@dataclass
class DetectedHand:
    landmarks_px: np.ndarray          # shape (21, 2), float64
    handedness: str                   # "Left" or "Right" (raw MediaPipe label on unmirrored frame)
    handedness_score: float
    wrist_px: np.ndarray              # shape (2,)
    palm_center_px: np.ndarray        # shape (2,)
    palm_scale_px: float              # ||lm[9] - lm[0]||
    world_landmarks: np.ndarray | None = None  # shape (21, 3), metric 3D coords (perspective-invariant)


@dataclass
class TrackingResult:
    timestamp_ms: int
    all_hands: list[DetectedHand] = field(default_factory=list)
    target_hand: DetectedHand | None = None
    track_id: int = 0
    hand_swapped: bool = False
    identity_uncertain: bool = False
    status_note: str = ""
    # P1 tracking continuity flags (uncertain debounce frames allow smooth hover but MUST forbid clicks)
    handedness_debouncing: bool = False
    effective_handedness: str = ""
    dedup_applied: bool = False
    # Additive diagnostics for hand-loss root-cause layering
    loss_layer: str = "ok"
    raw_hand_count: int = 0
    raw_hands_summary: str = ""
    best_handedness: str = ""
    best_handedness_score: float = 0.0
    jump_dist_px: float = 0.0
    jump_dist_l: float = 0.0
    scale_ratio: float = 1.0
    infer_ms: float = 0.0


def _hand_bbox_iou(a: DetectedHand, b: DetectedHand) -> float:
    """Compute 2D axis-aligned bounding-box IoU between two detected hands."""
    ax0, ay0 = np.min(a.landmarks_px, axis=0)
    ax1, ay1 = np.max(a.landmarks_px, axis=0)
    bx0, by0 = np.min(b.landmarks_px, axis=0)
    bx1, by1 = np.max(b.landmarks_px, axis=0)
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw = max(0.0, float(ix1 - ix0))
    ih = max(0.0, float(iy1 - iy0))
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float((ax1 - ax0) * (ay1 - ay0)))
    area_b = max(0.0, float((bx1 - bx0) * (by1 - by0)))
    denom = area_a + area_b - inter
    return (inter / denom) if denom > 1e-6 else 0.0


class HandTracker:
    """CPU-first MediaPipe Hand Landmarker in VIDEO mode with single-hand continuity."""

    def __init__(self, config: TrackerConfig, base_dir: Path = PROJECT_ROOT) -> None:
        self.config = config
        model_path = config.resolved_model_path(base_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                f"找不到 MediaPipe 模型文件: {model_path}\n"
                "请运行 install.bat 或按 README.md 下载 hand_landmarker.task 到 models/ 目录。"
            )

        model_bytes = model_path.read_bytes()
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=RunningMode.VIDEO,
            num_hands=config.num_hands,
            min_hand_detection_confidence=config.min_hand_detection_confidence,
            min_hand_presence_confidence=config.min_hand_presence_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._last_ts_ms: int = -1

        # Identity continuity state
        self._active_track_id: int = 0
        self._last_center: np.ndarray | None = None
        self._last_scale: float = 0.0
        self._last_handedness: str = ""
        self._last_ok_ts_ms: int | None = None
        self._debounce_streak: int = 0

    def reset_tracking(self) -> None:
        self._last_center = None
        self._last_scale = 0.0
        self._last_handedness = ""
        self._last_ok_ts_ms = None
        self._debounce_streak = 0

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def set_target_handedness(self, label: str) -> None:
        self.config.target_handedness = label
        self.reset_tracking()

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> TrackingResult:
        """Run HandLandmarker on an UNMIRRORED BGR frame with strict monotonic timestamp."""
        if self._landmarker is None:
            raise RuntimeError("HandTracker has been closed.")

        # Enforce strictly increasing integer ms timestamps required by VIDEO mode
        ts_ms = int(timestamp_ms)
        if ts_ms <= self._last_ts_ms:
            ts_ms = self._last_ts_ms + 1
        self._last_ts_ms = ts_ms

        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        t0 = time.perf_counter()
        mp_result = self._landmarker.detect_for_video(mp_image, ts_ms)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        all_hands: list[DetectedHand] = []
        if mp_result.hand_landmarks:
            for idx, lm_list in enumerate(mp_result.hand_landmarks):
                pts = np.array(
                    [[lm.x * w, lm.y * h] for lm in lm_list],
                    dtype=np.float64,
                )
                label = "Unknown"
                score = 0.0
                if mp_result.handedness and idx < len(mp_result.handedness):
                    cats = mp_result.handedness[idx]
                    if cats:
                        label = cats[0].category_name or "Unknown"
                        score = float(cats[0].score)

                world_pts: np.ndarray | None = None
                if mp_result.hand_world_landmarks and idx < len(mp_result.hand_world_landmarks):
                    wlm_list = mp_result.hand_world_landmarks[idx]
                    if len(wlm_list) == 21:
                        world_pts = np.array(
                            [[lm.x, lm.y, lm.z] for lm in wlm_list],
                            dtype=np.float64,
                        )

                wrist = pts[0]
                palm_center = np.mean(pts[[0, 5, 9, 13, 17]], axis=0)
                palm_scale = float(np.linalg.norm(pts[9] - pts[0]))
                all_hands.append(
                    DetectedHand(
                        landmarks_px=pts,
                        handedness=label,
                        handedness_score=score,
                        wrist_px=wrist,
                        palm_center_px=palm_center,
                        palm_scale_px=palm_scale,
                        world_landmarks=world_pts,
                    )
                )

        res = self._select_target_hand(ts_ms, all_hands)
        res.infer_ms = infer_ms
        return res

    def _select_target_hand(
        self,
        ts_ms: int,
        all_hands: list[DetectedHand],
    ) -> TrackingResult:
        raw_count = len(all_hands)
        raw_summary = ";".join(
            f"{h.handedness}:{h.handedness_score:.2f}(L={h.palm_scale_px:.0f})"
            for h in all_hands
        )
        if not all_hands:
            return TrackingResult(
                timestamp_ms=ts_ms,
                all_hands=[],
                target_hand=None,
                track_id=self._active_track_id,
                status_note="未检测到手部",
                loss_layer="mp_no_hands",
                raw_hand_count=0,
                raw_hands_summary="",
            )

        target_label = self.config.target_handedness.strip().lower()
        min_score = self.config.min_handedness_score

        matching: list[DetectedHand] = []
        uncertain_candidates = False
        best_any = max(all_hands, key=lambda h: h.palm_scale_px)

        for hand in all_hands:
            if target_label == "any":
                matching.append(hand)
            else:
                if hand.handedness.lower() == target_label:
                    if hand.handedness_score >= min_score:
                        matching.append(hand)
                    else:
                        uncertain_candidates = True

        if not matching:
            # P1: Spatial-continuity-first short-window handedness debounce.
            # NEVER re-interprets a distant real opposite hand as target; only bridges 1..N blurred frames
            # at the exact locked trajectory position while flagging handedness_debouncing=True (forbids clicks!).
            if (
                self.config.handedness_debounce_enabled
                and target_label != "any"
                and self._last_center is not None
                and self._last_handedness
                and self._debounce_streak < max(0, int(self.config.handedness_debounce_max_frames))
                and (self._last_ok_ts_ms is None or (ts_ms - self._last_ok_ts_ms) <= 260)
            ):
                ref_scale = max(self._last_scale, 30.0)
                max_deb_dist = self.config.handedness_debounce_max_dist_scale * ref_scale
                near_cands: list[tuple[float, float, DetectedHand]] = []
                for h in all_hands:
                    d_px = float(np.linalg.norm(h.palm_center_px - self._last_center))
                    s_r = h.palm_scale_px / max(self._last_scale, 1e-6) if self._last_scale > 1e-6 else 1.0
                    if (
                        d_px <= max_deb_dist
                        and 0.55 <= s_r <= 1.85
                        and h.handedness_score >= self.config.handedness_debounce_min_score
                    ):
                        near_cands.append((d_px, s_r, h))
                # Only debounce if there is a SINGLE unambiguous spatially continuous hand (blocks 2-hand crossing!)
                if len(near_cands) == 1:
                    d_px, s_r, cand = near_cands[0]
                    self._debounce_streak += 1
                    # Keep debounce window alive, but NEVER drag locked center/scale onto a wildly
                    # distorted skin-overlap frame (only follow tight, consistent candidates).
                    if d_px <= 0.65 * ref_scale and 0.75 <= s_r <= 1.35:
                        self._last_center = cand.palm_center_px.copy()
                        self._last_scale = cand.palm_scale_px
                    self._last_ok_ts_ms = ts_ms
                    return TrackingResult(
                        timestamp_ms=ts_ms,
                        all_hands=all_hands,
                        target_hand=cand,
                        track_id=self._active_track_id,
                        hand_swapped=False,
                        identity_uncertain=False,
                        handedness_debouncing=True,
                        effective_handedness=self._last_handedness,
                        status_note=f"手别防抖中({self._debounce_streak}/{self.config.handedness_debounce_max_frames})，禁点",
                        loss_layer="ok",
                        raw_hand_count=raw_count,
                        raw_hands_summary=raw_summary,
                        best_handedness=cand.handedness,
                        best_handedness_score=cand.handedness_score,
                        jump_dist_px=d_px,
                        jump_dist_l=d_px / ref_scale,
                        scale_ratio=s_r,
                    )

            self._debounce_streak = 0
            note = (
                "左右手置信度不足"
                if uncertain_candidates
                else f"非目标手（当前目标: {self.config.target_handedness}）"
            )
            layer = "handedness_low_score" if uncertain_candidates else "handedness_flip"
            cand_for_diag = best_any
            if uncertain_candidates:
                same_lbl = [h for h in all_hands if h.handedness.lower() == target_label]
                if same_lbl:
                    cand_for_diag = max(same_lbl, key=lambda h: h.handedness_score)
            return TrackingResult(
                timestamp_ms=ts_ms,
                all_hands=all_hands,
                target_hand=None,
                track_id=self._active_track_id,
                identity_uncertain=uncertain_candidates,
                status_note=note,
                loss_layer=layer,
                raw_hand_count=raw_count,
                raw_hands_summary=raw_summary,
                best_handedness=cand_for_diag.handedness,
                best_handedness_score=cand_for_diag.handedness_score,
            )

        # Valid target-handedness match arrived -> reset debounce streak
        self._debounce_streak = 0

        # If we already had a previous tracked hand, check continuity
        if self._last_center is not None:
            ref_scale = max(self._last_scale, 30.0)
            dt_ms = (ts_ms - self._last_ok_ts_ms) if self._last_ok_ts_ms is not None else 42
            dt_mult = min(2.0, max(1.0, dt_ms / 45.0)) if self.config.handedness_debounce_enabled else 1.0
            max_jump = self.config.same_hand_max_jump_scale * ref_scale * dt_mult

            scored = sorted(
                matching,
                key=lambda h: float(np.linalg.norm(h.palm_center_px - self._last_center)),
            )
            best = scored[0]
            dist = float(np.linalg.norm(best.palm_center_px - self._last_center))
            dist_l = dist / ref_scale
            scale_ratio = best.palm_scale_px / max(self._last_scale, 1e-6) if self._last_scale > 1e-6 else 1.0
            dedup_applied = False

            # Deduplicate overlapping same-hand boxes OR flag true two-hand ambiguity
            if len(scored) >= 2:
                dist2 = float(np.linalg.norm(scored[1].palm_center_px - self._last_center))
                if dist2 < max_jump:
                    pair_iou = _hand_bbox_iou(scored[0], scored[1])
                    pair_center_l = float(
                        np.linalg.norm(scored[0].palm_center_px - scored[1].palm_center_px)
                    ) / ref_scale
                    is_duplicate_same_hand = self.config.duplicate_box_dedup_enabled and (
                        pair_iou >= self.config.duplicate_box_iou_threshold
                        or pair_center_l <= self.config.duplicate_box_center_dist_scale
                    )
                    if is_duplicate_same_hand:
                        # Always pick the duplicate whose position AND scale best match the locked hand
                        best = min(
                            scored[:2],
                            key=lambda h: (
                                float(np.linalg.norm(h.palm_center_px - self._last_center)) / ref_scale
                                + abs(math.log(max(h.palm_scale_px, 1.0) / max(self._last_scale, 1.0)))
                            ),
                        )
                        dist = float(np.linalg.norm(best.palm_center_px - self._last_center))
                        dist_l = dist / ref_scale
                        scale_ratio = (
                            best.palm_scale_px / max(self._last_scale, 1e-6)
                            if self._last_scale > 1e-6
                            else 1.0
                        )
                        dedup_applied = True
                    elif abs(dist2 - dist) < 0.35 * ref_scale:
                        self.reset_tracking()
                        return TrackingResult(
                            timestamp_ms=ts_ms,
                            all_hands=all_hands,
                            target_hand=None,
                            track_id=self._active_track_id,
                            identity_uncertain=True,
                            status_note="同侧多手身份不确定",
                            loss_layer="identity_uncertain_multi",
                            raw_hand_count=raw_count,
                            raw_hands_summary=raw_summary,
                            best_handedness=best.handedness,
                            best_handedness_score=best.handedness_score,
                            jump_dist_px=dist,
                            jump_dist_l=dist_l,
                            scale_ratio=scale_ratio,
                        )

            jump_exceeded = dist > max_jump
            handedness_changed = bool(
                target_label != "any"
                and self._last_handedness
                and best.handedness != self._last_handedness
            )
            swapped = jump_exceeded or handedness_changed
            layer = (
                "continuity_jump"
                if jump_exceeded
                else ("handedness_changed_track" if handedness_changed else "ok")
            )
            if swapped:
                self._active_track_id += 1
            self._last_center = best.palm_center_px.copy()
            self._last_scale = best.palm_scale_px
            self._last_handedness = best.handedness
            self._last_ok_ts_ms = ts_ms
            return TrackingResult(
                timestamp_ms=ts_ms,
                all_hands=all_hands,
                target_hand=best,
                track_id=self._active_track_id,
                hand_swapped=swapped,
                effective_handedness=best.handedness,
                dedup_applied=dedup_applied,
                status_note="检测到换手/大幅跳变" if swapped else "",
                loss_layer=layer,
                raw_hand_count=raw_count,
                raw_hands_summary=raw_summary,
                best_handedness=best.handedness,
                best_handedness_score=best.handedness_score,
                jump_dist_px=dist,
                jump_dist_l=dist_l,
                scale_ratio=scale_ratio,
            )

        # Fresh lock onto the largest (most prominent) matching hand
        best = max(matching, key=lambda h: h.palm_scale_px)
        self._active_track_id += 1
        self._last_center = best.palm_center_px.copy()
        self._last_scale = best.palm_scale_px
        self._last_handedness = best.handedness
        self._last_ok_ts_ms = ts_ms
        return TrackingResult(
            timestamp_ms=ts_ms,
            all_hands=all_hands,
            target_hand=best,
            track_id=self._active_track_id,
            effective_handedness=best.handedness,
            loss_layer="ok",
            raw_hand_count=raw_count,
            raw_hands_summary=raw_summary,
            best_handedness=best.handedness,
            best_handedness_score=best.handedness_score,
        )
