"""Optional skeleton-only preview. No mouse, keyboard or desktop integration."""
import argparse
from pathlib import Path
import time
import cv2
import numpy as np
from src.config import load_config
from src.hand_tracker import HandTracker, HAND_CONNECTIONS
from src.state_machine import FrameObservation, SwipeStateMachine

def observe(sm, result, height):
    h = result.target_hand
    return sm.step(FrameObservation(
        timestamp_ms=result.timestamp_ms, landmarks_px=h.landmarks_px if h else None,
        world_landmarks=h.world_landmarks if h else None, frame_height=height,
        handedness=h.handedness if h else "", handedness_score=h.handedness_score if h else 0.,
        hand_swapped=result.hand_swapped, track_id=result.track_id,
        identity_uncertain=result.identity_uncertain))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config()
    root = Path(__file__).resolve().parent
    if not (root / cfg.tracker.model_path).is_file():
        raise SystemExit("Download hand_landmarker.task first. See README.md.")
    tracker = HandTracker(cfg.tracker)
    sm = SwipeStateMachine(cfg.gesture, cfg.state_machine)
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    last = -1
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise SystemExit("No frame. Check camera index and other apps.")
            now = max(last+1, time.monotonic_ns()//1_000_000)
            if last >= 0 and now-last > 250:
                tracker.reset_tracking()
                sm.reset_and_wait_release("gap", now_ms=now)
            last = now
            result = tracker.process(frame, now)
            observe(sm, result, frame.shape[0])
            canvas = np.full_like(frame, (36,25,16))
            if result.target_hand:
                pts = result.target_hand.landmarks_px.astype(int).copy()
                pts[:,0] = frame.shape[1]-1-pts[:,0]
                for a,b in HAND_CONNECTIONS:
                    cv2.line(canvas,tuple(pts[a]),tuple(pts[b]),(221,197,65),3,cv2.LINE_AA)
            cv2.putText(canvas,f"{sm.state.name}   Events: {sm.trigger_count}",(15,32),
                        cv2.FONT_HERSHEY_SIMPLEX,.68,(245,245,245),2)
            cv2.imshow("AirTouch",canvas)
            if cv2.waitKey(1) & 255 in (27,113) or cv2.getWindowProperty("AirTouch",cv2.WND_PROP_VISIBLE)<1:
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
