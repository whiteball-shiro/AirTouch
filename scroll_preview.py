"""Local-only scroll rehearsal. No desktop input or recording."""
import time
import cv2
import numpy as np
from src.airtouch.controller import AirTouchObservation
from src.airtouch.palm_scroll import PalmScroll, ScrollConfig
from src.camera import LatestFrameCamera, FixedTimelinePacer
from src.config import load_config, PROJECT_ROOT
from src.hand_tracker import HandTracker, HAND_CONNECTIONS
from src.palm_switch import SAOMenuVisibilityMonitor
from src.single_instance import SingleInstanceGuard

TITLE = "AirTouch | Palm Scroll | Preview only"


def draw(frame, scroll, top, up, down, hand=None):
    view = frame.copy()
    if hand is not None:
        pts = np.asarray(hand.landmarks_px, dtype=int)
        for i,j in HAND_CONNECTIONS:
            cv2.line(view, tuple(pts[i,:2]), tuple(pts[j,:2]), (242,228,64), 2)
    img = np.full((624,1040,3), (34,27,20), np.uint8)
    img[66:546,16:656] = cv2.resize(cv2.flip(view,1),(640,480))
    def text(x,y,s,size=.56,color=(239,235,225)):
        cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    cyan = (238,224,76)
    text(18,40,"PALM SCROLL    /    " + scroll.state,.77,cyan)
    text(680,40,f"UP {up:02}      DOWN {down:02}",.66,cyan)
    for i in range(10):
        y=66+i*48
        focus=i==4
        cv2.rectangle(img,(680,y),(1015,y+43),(124,96,12) if focus else (59,47,35),-1)
        text(700,y+29,(" >   " if focus else "     ")+f"LINE   {top+i:03}",.62)
    text(18,575,f"dy {scroll.dy:+.2f} L    {scroll.reason}   |   {'inverted' if scroll.cfg.invert else 'normal'}")
    text(18,606,"Open palm / back   |   I invert    R reset    Q exit   |   LOCAL ONLY",.58,cyan)
    return img


def main(lab=False):
    guard = SingleInstanceGuard()
    if not guard.acquire():
        import ctypes
        ctypes.windll.user32.MessageBoxW(None,"请先从托盘退出 AirTouch 或关闭其他测试窗口。","AirTouch",64)
        return
    cfg = load_config()
    camera = LatestFrameCamera(cfg.camera)
    tracker = HandTracker(cfg.tracker,base_dir=PROJECT_ROOT)
    pacer = FixedTimelinePacer(cfg.camera.target_fps)
    menu = SAOMenuVisibilityMonitor()
    scroll = PalmScroll()
    last = -1
    timestamp = up = down = 0
    top = 496
    clip = trial = None
    if lab:
        from src.airtouch.rehearsal import LABELS, Clip, Trial, PalmTrial, PALM_LABELS
        from src.airtouch.mouse_action import get_os_double_click_time_ms
        os_ms=get_os_double_click_time_ms()
        banner="0 idle   1 single   2 double   3 right   4 up   5 down   6 ON  7 OFF  8 neutral"
        detail="Press a number to start one attempt. SPACE saves. Q exits."
    image = np.zeros((480,640,3),np.uint8)
    try:
        camera.start()
        cv2.imshow(TITLE, draw(image,scroll,top,up,down))
        while True:
            key=cv2.waitKey(5)&255
            if key in (27,81,113) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                break
            if lab and key in range(48,57) and clip is None:
                label=LABELS[key-48]
                clip=Clip(PROJECT_ROOT/"reports"/"gestures",label,cfg.airtouch,os_ms)
                if label in PALM_LABELS:
                    trial=PalmTrial()
                    scroll=PalmScroll()
                else:
                    trial=Trial(cfg.airtouch,os_ms)
                    scroll=trial.scroll
                top,up,down=496,0,0
            if lab and clip and (key==32 or clip.count>=360):
                clip.finish()
                detail=f"Saved {label} ({clip.count} frames)   "+str([e[1] for e in trial.events])[:42]
                clip=trial=None
                scroll=PalmScroll()
            if not lab and key in (73,105):
                scroll=PalmScroll(ScrollConfig(invert=not scroll.cfg.invert))
            if not lab and key in (82,114):
                top,up,down=496,0,0
                scroll.reset()
            if not pacer.should_run(time.perf_counter()):
                continue
            pkt=camera.get_latest(last_seen_seq=last,timeout=.03)
            if pkt is None:
                continue
            last=pkt.seq
            timestamp=max(timestamp+1,pkt.timestamp_ms)
            tr=tracker.process(pkt.frame_bgr,timestamp)
            h=tr.target_hand
            obs=AirTouchObservation(timestamp,h.landmarks_px if h else None,pkt.width,pkt.height,
                world_landmarks=h.world_landmarks if h else None,track_id=tr.track_id,
                handedness=(tr.effective_handedness or h.handedness) if h else "",
                hand_swapped=tr.hand_swapped,identity_uncertain=tr.identity_uncertain,
                handedness_debouncing=tr.handedness_debouncing)
            blocked=menu.is_visible() or time.perf_counter_ns()-pkt.capture_ns>250000000
            if clip:
                clip.add(obs,blocked)
                n=len(trial.events)
                trial.step(obs,blocked)
                action=trial.events[-1][1] if len(trial.events)>n else ""
                delta={"up":3,"down":-3}.get(action,0)
            else:
                delta=scroll.step(obs,blocked=blocked)
            top=max(1,min(990,top-delta))
            up+=int(delta>0)
            down+=int(delta<0)
            view=draw(pkt.frame_bgr,scroll,top,up,down,h)
            if lab:
                view[550:]=[34,27,20]
                lines=(banner,detail)
                if clip:
                    lines=(f"REC  {label}  {clip.count}/360   SPACE save   "+(trial.sm.state.name if label in PALM_LABELS else trial.ctrl.state.name),
                           "Events: "+str([e[1] for e in trial.events])[-78:])
                for i,line in enumerate(lines):
                    cv2.putText(view,line,(18,575+i*30),cv2.FONT_HERSHEY_SIMPLEX,.62,
                                (70,150,255) if clip else (238,224,76),1,cv2.LINE_AA)
            cv2.imshow(TITLE,view)
    finally:
        if clip:
            clip.finish()
        camera.stop()
        tracker.close()
        cv2.destroyAllWindows()
        guard.release()


if __name__=="__main__":
    main()
