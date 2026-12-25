"""AirTouch — Independent Windows global air-mouse module (peer to MenuCall).

Shares camera, MediaPipe hand tracking, and Photon visual indicator with MenuCall.
Phase 1 covers:
- Index tracking (P8 / P5 / hybrid anchor comparison)
- Relative touchpad (with clutching + smoothed L + timestamp ballistics) & Absolute active box
- One Euro Filter + continuous-safe leash deadzone
- Thumb-index pinch single left click (basic / pre-pinch freeze / dynamic rewind)
- Win32 SendInput + WH_MOUSE_LL physical mouse priority + global Esc emergency exit
"""

from .controller import AirTouchController, AirTouchState, AirTouchStepResult
from .filters import AdaptiveDeadzone2D, OneEuroFilter2D, PositionRingBuffer
from .mapper import AbsoluteBoxMapper, RelativeMapper, ScreenBounds, extract_anchor
from .mouse_action import (
    AIRTOUCH_EXTRA_INFO,
    PhysicalMouseAndEscMonitor,
    Win32MouseInjector,
)
from .pinch import ClutchDetector, PinchDetector, PinchState, PinchStepResult

__all__ = [
    "AIRTOUCH_EXTRA_INFO",
    "AbsoluteBoxMapper",
    "AdaptiveDeadzone2D",
    "AirTouchController",
    "AirTouchState",
    "AirTouchStepResult",
    "ClutchDetector",
    "OneEuroFilter2D",
    "PhysicalMouseAndEscMonitor",
    "PinchDetector",
    "PinchState",
    "PinchStepResult",
    "PositionRingBuffer",
    "RelativeMapper",
    "ScreenBounds",
    "Win32MouseInjector",
    "extract_anchor",
]
