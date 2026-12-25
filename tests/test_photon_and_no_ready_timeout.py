"""Unit tests for Photon Win32 Layered Window indicator (◯ / ⊙) and ready_timeout_ms=0."""

from __future__ import annotations

import numpy as np

from src.config import GestureConfig, PhotonConfig, StateMachineConfig, load_config
from src.photon import (
    PhotonIndicator,
    render_indicator_rgba,
    rgba_to_premultiplied_bgra_bytes,
)
from src.state_machine import FrameObservation, SwipeState, SwipeStateMachine
from tests.test_dynamic_hysteresis_buffer import make_custom_hand


def test_photon_sprite_renders_hollow_ring_and_center_dot_with_dpi_scaling() -> None:
    img_hollow = render_indicator_rgba(
        active=False,
        ring_diameter_px=26.0,
        ring_stroke_px=2.0,
        dot_diameter_px=7.0,
        dpi_scale=1.0,
    )
    img_active = render_indicator_rgba(
        active=True,
        ring_diameter_px=26.0,
        ring_stroke_px=2.0,
        dot_diameter_px=7.0,
        dpi_scale=1.0,
    )
    img_hidpi = render_indicator_rgba(
        active=True,
        ring_diameter_px=26.0,
        ring_stroke_px=2.0,
        dot_diameter_px=7.0,
        dpi_scale=1.5,
    )

    assert img_hollow.size == img_active.size
    assert img_hidpi.width > img_active.width

    # Center pixel must be fully transparent in hollow ring ◯ and opaque white in active dot ⊙
    cx, cy = img_hollow.width // 2, img_hollow.height // 2
    assert img_hollow.getpixel((cx, cy))[3] == 0
    r, g, b, a = img_active.getpixel((cx, cy))
    assert (r, g, b) == (255, 255, 255) and a == 255

    # Corner pixel must remain fully transparent
    assert img_active.getpixel((0, 0))[3] == 0

    bgra = rgba_to_premultiplied_bgra_bytes(img_active)
    assert len(bgra) == img_active.width * img_active.height * 4


def test_photon_indicator_lifecycle_thread_safe_and_clean_shutdown() -> None:
    ind = PhotonIndicator(PhotonConfig(enabled=True))
    try:
        ind.set_position(200, 200)
        ind.set_visible(True)
        ind.set_active(False)
        ind.set_active(True)
        ind.set_state(visible=True, active=True, x=-100, y=150)  # negative multi-monitor coord
        ind.hide()
    finally:
        ind.shutdown()
    assert ind._hwnd == 0


def test_no_ready_timeout_holds_30s_zero_triggers_then_triggers_on_swipe() -> None:
    cfg = load_config()
    assert cfg.state_machine.ready_timeout_ms == 0

    sm = SwipeStateMachine(GestureConfig(), StateMachineConfig(ready_timeout_ms=0))
    t = 0
    # Hold static two-finger stance for 30 full seconds (750 frames @ 25 FPS) -> stays READY, 0 triggers!
    for _ in range(750):
        res = sm.step(
            FrameObservation(
                timestamp_ms=t,
                landmarks_px=make_custom_hand((320.0, 200.0), scale_l=80.0, ring_proj_frac=0.35),
                handedness="Right",
                handedness_score=0.96,
                track_id=1,
            )
        )
        assert res.trigger is None
        t += 40

    assert sm.state == SwipeState.READY

    # Swipe down after 30s -> triggers immediately on the first swipe!
    triggers = []
    for i in range(1, 7):
        res = sm.step(
            FrameObservation(
                timestamp_ms=t,
                landmarks_px=make_custom_hand((320.0, 200.0 + i * 15.0), scale_l=80.0, ring_proj_frac=0.35),
                handedness="Right",
                handedness_score=0.96,
                track_id=1,
            )
        )
        if res.trigger:
            triggers.append(res.trigger)
        t += 40

    assert len(triggers) == 1
