"""Replay the same trajectory with three different tracking histories."""
from synthetic import make_hand
from src.config import GestureConfig, StateMachineConfig
from src.state_machine import FrameObservation, SwipeStateMachine

def run(case):
    sm = SwipeStateMachine(GestureConfig(), StateMachineConfig())
    history = []
    for i in range(12):
        step = max(i - 3, 0)
        sign = -1 if case == "upward" else 1
        xy = (320 + step * 2, 220 + sign * step * 15)
        swapped = case == "hand swap" and i == 6
        track = 2 if case == "hand swap" and i >= 6 else 1
        result = sm.step(FrameObservation(i * 40, make_hand(xy), handedness="Left",
                         handedness_score=.95, track_id=track, hand_swapped=swapped))
        if not history or history[-1][1] != sm.state.name:
            history.append((40*i, sm.state.name))
    print(f"{case:10} {sm.trigger_count} event(s) | " +
          " > ".join(f"{ms} {state}" for ms,state in history))
    return sm.trigger_count

if __name__ == "__main__":
    for case in ("downward", "upward", "hand swap"):
        count = run(case)
        assert count == int(case == "downward")
