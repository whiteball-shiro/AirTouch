"""DSH-008 offline regression for the real MenuNavGestureRouter used by route C.

Only synthetic hand landmarks in memory; no camera, real menu/service, desktop
input, Win32 dispatch, network or file writes. Router settings mirror
route_c/gesture_trial.py::router(cfg): live config plus
MenuNavGestureConfig(mirror_x=cfg.airtouch.mirror_x, allow_menucall_toggle=False)
with the other defaults (down_only, invert false, strategy B).
"""

from __future__ import annotations

import pytest

from src.config import load_config
from src.airtouch.controller import AirTouchObservation
from src.airtouch.menunav_gestures import MenuNavGestureConfig, MenuNavGestureRouter
from test_phase3_scroll_and_arbiter import _make_obs
from test_menunav_v2 import _make_habit_a_pinch_hand


CFG = load_config()
DT = 42  # synthetic 24 fps-ish cadence, same order as existing gesture tests
Z = (0.0, 0.0)
BASE = [Z] * 13  # t=0..504 ms: passes the 450 ms post-open guard, settles ready


def _router() -> MenuNavGestureRouter:
    # Must stay identical to route_c/gesture_trial.py::router.
    assert CFG.airtouch.mirror_x is True
    return MenuNavGestureRouter(
        gesture_cfg=CFG.gesture,
        sm_cfg=CFG.state_machine,
        airtouch_cfg=CFG.airtouch,
        nav_gesture_cfg=MenuNavGestureConfig(
            mirror_x=CFG.airtouch.mirror_x,
            allow_menucall_toggle=False,
        ),
    )


def _run(router, points, *, modifiers_pressed=False, hidden=()):
    """Feed (x_l,y_l[,missing_hand]) points at DT ms; return (actions,steps).

    actions rows: (t_ms, action.value, candidate_source, state_label)
    """
    actions = []
    steps = []
    for i, p in enumerate(points):
        x, y = p[0], p[1]
        missing = bool(p[2]) if len(p) > 2 else False
        obs = _make_obs(i * DT, x_l=x, y_l=y, missing_hand=missing)
        step = router.step(
            obs,
            menu_visible=i not in hidden,
            modifiers_pressed=modifiers_pressed,
            executor_busy=False,
        )
        steps.append(step)
        if step.action is not None:
            actions.append((i * DT, step.action.value, step.candidate_source, step.state_label))
    return actions, steps


def _pinch_obs(t_ms: int, lm, wl) -> AirTouchObservation:
    return AirTouchObservation(
        timestamp_ms=t_ms,
        landmarks_px=lm,
        frame_width=640,
        frame_height=480,
        world_landmarks=wl,
        track_id=1,
        handedness="Right",
    )


def test_trial_settings_are_route_c_safe_defaults():
    r = _router()
    assert r.cfg.scroll_mode == "down_only"
    assert r.cfg.invert_menu_scroll is False
    assert r.cfg.allow_menucall_toggle is False
    assert r.pinch.cfg.double_click_enabled is False
    assert r.pinch.cfg.quick_rebound is True
    assert r.pinch.cfg.pinch_strategy == "open_stance"
    assert r.pinch.cfg.stance_arm == "C"


def test_down_wave_emits_only_down():
    r = _router()
    actions, steps = _run(r, BASE + [(0, .20), (0, .48), (0, .78)])
    assert actions == [(630, "DOWN", "SCROLL", "FIRED:DOWN")]
    assert steps[-1].arbiter_result.wheel_ticks == 1
    assert steps[-1].arbiter_result.palm_event.value == "NONE"
    assert steps[-1].arbiter_result.scroll_result.direction == 1
    assert not any(a[1] == "UP" for a in actions)


def test_upward_is_reset_only_never_up():
    r = _router()
    actions, steps = _run(r, BASE + [(0, -.20), (0, -.48), (0, -.78)])
    assert actions == []
    ignored = [s for s in steps if s.state_label == "UP_IGNORED(DOWN_ONLY)"]
    assert len(ignored) == 1
    assert ignored[0].action is None
    assert ignored[0].candidate_source == "SCROLL"
    assert ignored[0].arbiter_result.wheel_ticks == -1
    assert not any(s.action is not None and s.action.value == "UP" for s in steps)


def test_two_down_strokes_with_upward_return_emit_two_down_only():
    r = _router()
    # First DOWN at 672 ms; natural upward return during shared recenter/settle
    # produces no UP or other action; second deliberate DOWN at 1512 ms.
    points = (
        BASE
        + [Z]
        + [(0, .20), (0, .48), (0, .78)]
        + [(0, .62), (0, .42), (0, .22), (0, .08), Z]
        + [Z] * 12
        + [(0, .20), (0, .48), (0, .78)]
    )
    actions, steps = _run(r, points)
    assert [a[:2] for a in actions] == [(672, "DOWN"), (1512, "DOWN")]
    assert all(a[2:] == ("SCROLL", "FIRED:DOWN") for a in actions)
    # The downward-return/upward hand motion after the first shot is not UP.
    assert all(a[1] != "UP" for a in actions)
    recenter = [s for s in steps if s.candidate_source == "SHARED_RECENTER"]
    assert recenter, "expected post-fire shared recenter lock during return stroke"
    assert all(s.action is None for s in recenter)
    # Between the two shots no stray palm/confirm action is allowed.
    assert [a for a in actions if a[0] not in (672, 1512)] == []


def test_right_then_left_palm_waves_emit_right_then_left():
    r = _router()
    right = [(.20, 0), (.48, 0), (.78, 0)]
    return_center = [(.62, 0), (.42, 0), (.20, 0), (.07, 0), Z]
    left = [(-.20, 0), (-.48, 0), (-.78, 0)]
    actions, steps = _run(r, BASE + right + return_center + [Z] * 12 + left)
    assert actions == [
        (630, "RIGHT", "PALM_SWITCH", "FIRED:RIGHT"),
        (1470, "LEFT", "PALM_SWITCH", "FIRED:LEFT"),
    ]
    fired = [s for s in steps if s.action is not None]
    assert [s.arbiter_result.palm_event.value for s in fired] == [
        "ENABLE_CONTROL",
        "DISABLE_CONTROL",
    ]
    assert all(s.arbiter_result.wheel_ticks == 0 for s in fired)
    assert not any(a[1] in ("DOWN", "UP", "CONFIRM") for a in actions)


@pytest.mark.parametrize("sign", [1, -1], ids=["down_right_diagonal", "up_right_diagonal"])
def test_diagonal_is_ambiguous_and_never_emits_any_action(sign):
    r = _router()
    # Exact equal-magnitude 45-degree series, both diagonal orientations.
    diag = [(v, -sign * v) for v in (.22, .42, .65, .85)]
    actions, steps = _run(r, BASE + diag)
    assert actions == []
    evaluated = [s for s in steps if s.arbiter_result is not None]
    assert any(s.arbiter_winner.value == "AMBIGUOUS" for s in evaluated)
    assert any("diagonal" in (s.reject_reason or "") for s in evaluated)
    assert all(s.arbiter_result.wheel_ticks == 0 for s in evaluated)
    assert all(s.arbiter_result.palm_event.value == "NONE" for s in evaluated)


@pytest.mark.parametrize(
    "points,expected,must_be_zero",
    [
        # Vertical strokes with small horizontal drift: only DOWN, never palm.
        (BASE + [(.02, .20), (.04, .48), (.06, .78)], (630, "DOWN", "SCROLL", "FIRED:DOWN"), "palm"),
        (BASE + [(-.02, .20), (-.04, .48), (-.06, .78)], (630, "DOWN", "SCROLL", "FIRED:DOWN"), "palm"),
        # Horizontal sweeps with small vertical droop: only palm, never wheel.
        (BASE + [(.20, .04), (.48, .08), (.78, .12)], (630, "RIGHT", "PALM_SWITCH", "FIRED:RIGHT"), "wheel"),
        (BASE + [(-.20, -.04), (-.48, -.08), (-.78, -.12)], (630, "LEFT", "PALM_SWITCH", "FIRED:LEFT"), "wheel"),
    ],
    ids=["down_drift_right", "down_drift_left", "right_drift_down", "left_drift_down"],
)
def test_axis_dominance_keeps_primary_direction_mutually_exclusive(points, expected, must_be_zero):
    r = _router()
    actions, steps = _run(r, points)
    assert actions == [expected]
    evaluated = [s.arbiter_result for s in steps if s.arbiter_result is not None]
    if must_be_zero == "palm":
        assert all(ar.palm_event.value == "NONE" for ar in evaluated)
        assert all(ar.wheel_ticks >= 0 for ar in evaluated)
    else:
        assert all(ar.wheel_ticks == 0 for ar in evaluated)
        fired = [ar.palm_event.value for ar in evaluated if ar.palm_event.value != "NONE"]
        # Fired palm event is exactly the expected side; no scroll tick exists.
        assert fired == ["ENABLE_CONTROL" if expected[1] == "RIGHT" else "DISABLE_CONTROL"]


def test_pinch_confirms_once_then_hold_and_release_are_guarded():
    r = _router()
    actions = []
    states = []

    def feed(t_ms, obs, tag):
        s = r.step(obs, menu_visible=True, modifiers_pressed=False, executor_busy=False)
        states.append((tag, t_ms, s))
        if s.action is not None:
            actions.append((t_ms, s.action.value, s.candidate_source, s.state_label))
        return s

    for t in range(0, 505, DT):
        feed(t, _make_obs(t), "warm")

    lm_open, wl_open = _make_habit_a_pinch_hand(d48_2d=1.25, d48_3d=1.15, thumb_abd_3d=.55)
    lm_pinch, wl_pinch = _make_habit_a_pinch_hand(d48_2d=.14, d48_3d=.14, thumb_abd_3d=.05)
    t = 1000
    for _ in range(5):
        s = feed(t, _pinch_obs(t, lm_open, wl_open), "open_stance")
        assert s.action is None
        t += 40
    for _ in range(4):
        s = feed(t, _pinch_obs(t, lm_pinch, wl_pinch), "pinch_held")
        t += 40

    assert len(actions) == 1
    t_hit, name, source, label = actions[0]
    assert t_hit == 1240 and name == "CONFIRM" and source == "PINCH"
    assert label.startswith("CONFIRM(") and "click:" in label
    # Pinch held after firing must not repeat CONFIRM; release to open palm may
    # not turn into UP/RIGHT/DOWN while post-confirm palm guard is active.
    for _ in range(12):
        s = feed(t, _pinch_obs(t, lm_open, wl_open), "release_open")
        t += 40
    assert len(actions) == 1
    guard = [s for tag, _, s in states if tag == "release_open" and s.reject_reason == "post_confirm_palm_guard"]
    assert guard, "expected post-confirm palm guard on finger spread/release"
    assert all(s.action is None for s in guard)
    held = [s for tag, _, s in states if tag == "pinch_held" and s.action is None]
    assert any(s.state_label == "PINCH_WAIT_RELEASE" for s in held)
    assert all(a[1] == "CONFIRM" for a in actions)


def test_hand_loss_cancels_partial_right_stroke_and_recovers():
    r = _router()
    missing = (0.0, 0.0, True)
    points = (
        BASE
        + [(.20, 0), (.48, 0)]            # right stroke building
        + [missing, missing]              # hand lost mid-stroke
        + [(.78, 0), (.95, 0)]           # old stroke would complete here if leaked
        + [(.95, 0)] * 18                 # stationary recovery/re-anchor
        + [(.75, 0), (.47, 0), (.17, 0)] # fresh intentional left sweep
    )
    actions, steps = _run(r, points)
    assert actions == [(1638, "LEFT", "PALM_SWITCH", "FIRED:LEFT")]
    lost = steps[15:17]
    assert [s.state_label for s in lost] == ["HAND_UNAVAILABLE", "HAND_UNAVAILABLE"]
    assert [s.reject_reason for s in lost] == ["hand_lost", "hand_lost"]
    assert all(s.action is None for s in lost)
    # Neither the resumed old trajectory nor stationary frames emitted anything.
    assert steps[14].candidate_source == "PALM_SWITCH"  # had been tracking
    assert all(s.action is None for s in steps[:39])


def test_hand_loss_cancels_partial_down_stroke_and_recovers():
    r = _router()
    missing = (0.0, 0.0, True)
    points = (
        BASE
        + [(0, .20), (0, .48)]              # downward stroke building
        + [missing, missing]
        + [(0, .78), (0, .95)]              # old completion point / overshoot
        + [(0, .95)] * 18
        + [(0, 1.15), (0, 1.43), (0, 1.73)] # fresh downward wave
    )
    actions, steps = _run(r, points)
    assert actions == [(1638, "DOWN", "SCROLL", "FIRED:DOWN")]
    assert [s.reject_reason for s in steps[15:17]] == ["hand_lost", "hand_lost"]
    assert all(s.action is None for s in steps[:39])


def test_same_router_close_reopen_drops_stale_and_guards_new_session():
    r = _router()
    # Old right stroke is tracking at t588. Menu closes t630; reopened t672,
    # old continuation at .78 is inside new post-open guard (till 1122 ms).
    frames = []
    frames += [(Z, True)] * 13
    frames += [((.20, 0), True), ((.48, 0), True)]
    frames += [((0, 0), False)]                  # t630 closed
    frames += [((.78, 0), True)]                 # t672 reopened, stale continuation
    for t in range(714, 1093, DT):               # stationary during guard
        frames.append(((0, 0), True))
    for _ in range(4):                           # t1134..1260 armed/ready
        frames.append(((0, 0), True))
    for x in (.20, .48, .78):                   # fresh right wave t1302..1386
        frames.append(((x, 0), True))

    actions = []
    steps = []
    for i, ((x, y), visible) in enumerate(frames):
        s = r.step(
            _make_obs(i * DT, x_l=x, y_l=y),
            menu_visible=visible,
            modifiers_pressed=False,
            executor_busy=False,
        )
        steps.append(s)
        if s.action is not None:
            actions.append((i * DT, s.action.value, s.candidate_source, s.state_label))

    assert actions == [(1386, "RIGHT", "PALM_SWITCH", "FIRED:RIGHT")]
    # Close edge reset old tracking and did not fire.
    assert steps[15].action is None and steps[15].reject_reason == "menu_hidden"
    # Reopened stale continuation and following guard frames never acted.
    opened = [s for i, s in enumerate(steps) if i >= 16 and i * DT < 1122]
    assert opened and all(s.action is None for s in opened)
    assert all(s.state_label == "POST_OPEN_GUARD" for s in opened)
    # No stale RIGHT while guard was active; only fresh sweep after guard.
    assert all(a[0] >= 1302 for a in actions)


@pytest.mark.parametrize(
    "curl_mask",
    [(True, True, True, True), (False, True, True, True), (False, False, True, True)],
    ids=["fist", "one_finger_point", "two_finger_menucall_pose"],
)
@pytest.mark.parametrize("direction", ["right", "down"], ids=["horizontal", "vertical"])
def test_non_open_palm_poses_never_trigger_any_action(curl_mask, direction):
    r = _router()
    steps = []
    for i, (x, y) in enumerate(BASE + ([(.20, 0), (.48, 0), (.78, 0)] if direction == "right" else [(0, .20), (0, .48), (0, .78)])):
        s = r.step(_make_obs(i * DT, x_l=x, y_l=y, curl_mask=curl_mask), menu_visible=True, modifiers_pressed=False, executor_busy=False)
        steps.append(s)
    assert all(s.action is None for s in steps)
    evaluated = [s for s in steps if s.arbiter_result is not None]
    assert any(s.arbiter_result.reject_reason == "not_open_palm" for s in evaluated)
    assert all(s.arbiter_result.wheel_ticks == 0 for s in evaluated)
    assert all(s.arbiter_result.palm_event.value == "NONE" for s in evaluated)


def test_modifier_blocks_down_real_ticks_and_emits_no_action():
    r = _router()
    actions, steps = _run(r, BASE + [(0, .20), (0, .48), (0, .78)], modifiers_pressed=True)
    assert actions == []
    ars = [s.arbiter_result for s in steps if s.arbiter_result is not None]
    assert all(ar.wheel_ticks == 0 for ar in ars)
    assert any(ar.shadow_wheel_ticks == 1 for ar in ars), "gesture should be seen but only as shadow tick"
    assert all(ar.palm_event.value == "NONE" for ar in ars)
