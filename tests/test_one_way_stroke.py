"""DSH-009 offline regression for route_c/stroke.py::Stroke.update.

Pure synthetic palm-center trajectories (x right, y down; scale fixed 100 px,
track id normally 1). No camera, Qt, host, service, network, desktop input or
Win32 path is imported or started. Times are monotonic synthetic milliseconds.

The first group asserts the one-way contract and currently passes. The tests
named "defect" keep failing expected assertions with their reproduction
parameters for the two observed problems (short-loss stale candidate and
upward preparation after a DOWN).
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "route_c"))

from stroke import Stroke  # noqa: E402


SCALE = 100.0
DT = 42


def run_points(points, *, dt=DT, track=1):
    """Return [(t_ms,name),...], Stroke for constant-cadence points."""
    stroke = Stroke()
    events = []
    for i, (x, y) in enumerate(points):
        name = stroke.update(i * dt, track, x, y, SCALE)
        if name:
            events.append((i * dt, name))
    return events, stroke


def run_updates(updates):
    """updates: iterable of (t_ms, track_id, x, y); omitted frames = hand absent."""
    stroke = Stroke()
    events = []
    for t, track, x, y in updates:
        name = stroke.update(t, track, x, y, SCALE)
        if name:
            events.append((t, name))
    return events, stroke


HOME = [(0.0, 0.0)]


def test_right_swipe_hold_and_return_emits_nothing():
    # Right (+x) is deliberately not an action in the one-way LEFT/DOWN stroke.
    events, stroke = run_points(HOME * 5 + [(60.0, 5.0)] * 30 + [(0.0, 0.0)] * 12)
    assert events == []
    assert stroke.axis is None


def test_left_swipe_pause_far_end_and_return_emits_left_only_once():
    # Fires at t=252 ms. Pausing 20 frames at the far-left end must not rearm;
    # returning to origin must dissolve the axis lock without a second LEFT.
    points = HOME * 5 + [(-60.0, 5.0)] * 23 + [(0.0, 0.0)] * 15
    events, stroke = run_points(points)
    assert events == [(252, "LEFT")]
    assert stroke.axis is None and stroke.candidate is None


def test_two_consecutive_down_strokes_each_emit_once():
    points = HOME * 5 + [(18.0, 55.0)] * 5 + [(0.0, 0.0)] * 5 + [(18.0, 55.0)] * 5 + [(0.0, 0.0)] * 5
    events, stroke = run_points(points)
    assert events == [(252, "DOWN"), (672, "DOWN")]
    assert stroke.axis is None


def test_fresh_upward_preparation_then_down_emits_single_down():
    # From neutral, upward motion only re-anchors at the raised palm; it is not
    # an action itself. Coming down from that anchor yields exactly one DOWN.
    points = HOME * 5 + [(3.0, -70.0)] * 8 + [(3.0, 55.0)] * 8
    events, stroke = run_points(points)
    assert events == [(588, "DOWN")]


def test_up_after_down_should_rearm_and_allow_another_down_DEFECT():
    # Repro parameters: home(0,0)x5 -> DOWN target(18,55)x4 -> upward(18,-70)x12
    # -> DOWN target(18,55)x10, every 42 ms, track=1, scale=100.
    # Expected: first DOWN t=252; strong upward preparation (dy<-.30) re-anchors
    # the one-way stroke so the later down is independent and fires at t=924.
    # Actual (current Stroke): only [(252,"DOWN")]; axis stays "y" at old anchor
    # (dy=-.70 is ignored while axis=="y", then returning +.55 is outside the
    # +/- .29 rearm window forever), so the second down is swallowed.
    points = HOME * 5 + [(18.0, 55.0)] * 4 + [(18.0, -70.0)] * 12 + [(18.0, 55.0)] * 10
    events, stroke = run_points(points)
    assert events == [(252, "DOWN"), (924, "DOWN")], (
        "raise-up after DOWN failed to rearm: observed %r, final axis=%r dx=%.2f dy=%.2f"
        % (events, stroke.axis, stroke.dx, stroke.dy)
    )


def test_left_partial_return_then_upward_prep_allows_independent_down():
    # LEFT fires t252. Partial return to x=-30 leaves dx=-.30, just outside the
    # +/- .29 rearm band, so axis remains "x". A fresh upward preparation to
    # y=-40 is allowed to re-anchor even though horizontal never recentered;
    # the following down from that raised anchor must fire DOWN once (t714).
    points = (
        HOME * 5
        + [(-60.0, 5.0)] * 3
        + [(-30.0, 5.0)] * 4       # incomplete horizontal return, axis still x
        + [(-30.0, -40.0)] * 4     # fresh upward preparation
        + [(-30.0, 30.0)] * 6      # independent down
    )
    events, stroke = run_points(points)
    assert events == [(252, "LEFT"), (714, "DOWN")]
    assert stroke.axis == "y"


def test_right_partial_return_then_down_is_independent_down():
    # A right swipe never locks an axis. Even while x is still +30 (not fully
    # returned), a dominant downward move from the original anchor fires DOWN.
    points = HOME * 5 + [(60.0, 5.0)] * 4 + [(30.0, 5.0)] * 3 + [(30.0, 55.0)] * 8
    events, _ = run_points(points)
    assert events == [(546, "DOWN")]


def test_left_lock_rejects_direct_cross_axis_down_without_upward_prep():
    # With an x-locked stroke, returning only to x=-30 (outside rearm band) and
    # then moving down directly is still the same stroke: no DOWN is emitted.
    # This documents the intentional axis-lock boundary; upward prep above is
    # the supported independent-down entry.
    points = HOME * 5 + [(-60.0, 5.0)] * 3 + [(-30.0, 5.0)] * 4 + [(-30.0, 55.0)] * 8
    events, stroke = run_points(points)
    assert events == [(252, "LEFT")]
    assert stroke.axis == "x"


@pytest.mark.parametrize(
    "name,dx,dy",
    [
        ("down_right_45", 50.0, 50.0),
        ("down_left_45", -50.0, 50.0),
        ("down_left_56_45", -55.0, 45.0),
        ("up_left_45", -60.0, -50.0),
        ("up_right_45", 60.0, -50.0),
    ],
)
def test_diagonal_strokes_never_trigger(name, dx, dy):
    points = HOME * 5 + [(dx, dy)] * 8 + [(0.0, 0.0)] * 3
    events, _ = run_points(points)
    assert events == [], (name, dx, dy, events)


# ---------------------------------------------------------------------------
# Hand loss / hand swap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gesture,target",
    [("LEFT", (-60.0, 5.0)), ("DOWN", (18.0, 55.0))],
    ids=["stale_left_candidate", "stale_down_candidate"],
)
def test_short_hand_loss_must_not_confirm_stale_candidate_DEFECT(gesture, target):
    """Repro parameters: track=1, scale=100 throughout.

    t=0,42,84,126,168 home(0,0); t=210 target coordinate => only arms
    ``candidate=gesture`` (one qualifying frame is not yet an action).
    Hand is absent for t=252,294 (no update calls, as gesture_trial only calls
    Stroke.update on valid open palms); t=336 same track returns to the same
    target coordinate (gap 126 ms, which is <= Stroke's 350 ms reset cutoff).
    Expected: a brief loss invalidates the pending candidate, so the first
    frame after return cannot be the second confirming vote; no trigger yet
    (or at minimum not before a fresh uninterrupted candidate completes).
    Actual: Stroke compares name to the stale candidate and returns LEFT/DOWN
    immediately at t=336.
    """
    updates = [(t, 1, 0.0, 0.0) for t in (0, 42, 84, 126, 168)]
    updates += [(210, 1, target[0], target[1]), (336, 1, target[0], target[1])]
    events, stroke = run_updates(updates)
    assert events == [], (
        "gap=126ms<=350 retained stale %s candidate; observed %r, candidate_after=%r"
        % (gesture, events, stroke.candidate)
    )


def test_long_gap_over_reset_threshold_does_not_fire_old_candidate():
    # Same geometry as stale-candidate LEFT above but t=561 is 351 ms after
    # t=210, exceeding the existing 350 ms reset cutoff, so it is safe.
    updates = [(t, 1, 0.0, 0.0) for t in (0, 42, 84, 126, 168)]
    updates += [(210, 1, -60.0, 5.0), (561, 1, -60.0, 5.0), (603, 1, -60.0, 5.0)]
    events, stroke = run_updates(updates)
    assert events == []
    assert stroke.axis is None


def test_hand_swap_via_new_track_clears_stale_candidate_and_new_hand_works():
    # Track 1 arms a LEFT candidate at t=210. At t=252 a different track (hand
    # swapped) appears at origin; the old LEFT candidate must be gone. The new
    # hand rests, then performs its own DOWN stroke, which fires exactly once.
    updates = [(t, 1, 0.0, 0.0) for t in (0, 42, 84, 126, 168)]
    updates += [(210, 1, -60.0, 5.0)]
    updates += [(t, 2, 0.0, 0.0) for t in (252, 294, 336)]
    updates += [(378, 2, 18.0, 55.0), (420, 2, 18.0, 55.0)]
    events, stroke = run_updates(updates)
    assert events == [(420, "DOWN")]
    assert stroke.track == 2


def test_return_to_origin_two_frames_rearms_down_again():
    # Boundary companion to continuous down: a full return to the original
    # anchor for two frames clears the y lock; only afterward can a new DOWN arm.
    points = HOME * 5 + [(18.0, 55.0)] * 4 + [(0.0, 0.0)] * 2
    events, stroke = run_points(points)
    assert events == [(252, "DOWN")]
    # At the end of those two return frames axis/anchor were cleared.
    assert stroke.axis is None and stroke.anchor is None
