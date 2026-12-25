"""Offline gesture evaluation. No camera, window access or input dispatch."""
from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
import numpy as np
from src.config import AirTouchConfig
from src.airtouch.controller import AirTouchController, AirTouchObservation
from src.airtouch.mapper import ScreenBounds
from src.airtouch.palm_scroll import PalmScroll, ScrollConfig
from src.gesture import joint_angle_deg

PALM_LABELS = ("enable","disable","return_only")
LABELS = ("idle", "single", "double", "right", "up", "down") + PALM_LABELS
EXPECTED = dict(idle=[], single=["left"], double=["left","second"],
                right=["right"], up=["up"], down=["down"],
                enable=["enable"], disable=["disable"], return_only=[])


class Clip:
    """One labelled attempt per file. Only closed attempts count in comparisons."""
    def __init__(self, folder, label, cfg, os_ms):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / (datetime.now().strftime("%Y%m%d_%H%M%S_%f_")+label+".jsonl")
        self.file = self.path.open("x",encoding="utf8")
        self.count = 0
        self.write(dict(version=1,label=label,config=asdict(cfg),os_ms=os_ms))

    def write(self, row):
        self.file.write(json.dumps(row, separators=(",",":"),allow_nan=False)+"\n")

    def add(self, obs, blocked=False):
        row = vars_from_obs(obs)
        self.write(dict(obs=row,blocked=bool(blocked)))
        self.count += 1

    def finish(self):
        if not self.file.closed:
            self.write(dict(end=self.count))
            self.file.close()


def vars_from_obs(obs):
    row = {name: getattr(obs,name) for name in AirTouchObservation.__dataclass_fields__}
    for key in ("landmarks_px","world_landmarks"):
        if row[key] is not None:
            points = np.asarray(row[key],dtype=float)
            row[key] = points.tolist() if np.isfinite(points).all() else None
    return row


def load_clip(path):
    with Path(path).open(encoding="utf8") as f:
        meta = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    if (meta["version"] != 1 or meta["label"] not in EXPECTED or len(rows)<2
            or rows.pop().get("end") != len(rows)):
        raise ValueError("Incomplete or incompatible clip")
    frames = []
    for row in rows:
        obs = AirTouchObservation(**row["obs"])
        for name in ("landmarks_px","world_landmarks"):
            pts = getattr(obs,name)
            if pts is not None:
                pts = np.asarray(pts,float)
                if pts.shape != (21,3 if name=="world_landmarks" else 2) or not np.isfinite(pts).all():
                    raise ValueError("Invalid landmark array")
                setattr(obs,name,pts)
        if frames and obs.timestamp_ms <= frames[-1][0].timestamp_ms:
            raise ValueError("Non-monotonic timestamps")
        frames.append((obs,row["blocked"]))
    return meta,frames


def straight(w, base, scale, angle):
    return (joint_angle_deg(w[base],w[base+1],w[base+2]) >= angle
            and np.linalg.norm(w[base+3]-w[base]) > .58*scale)


class RightIntent:
    """Experimental only. Require a sustained middle finger before first contact."""
    def __init__(self, angle=155):
        self.angle = angle
        self.reset()

    def reset(self):
        self.track = self.last = None
        self.run = 0

    def observe(self,o):
        w = o.world_landmarks
        if (w is None or o.landmarks_px is None or o.handedness != "Right"
                or o.hand_swapped or o.identity_uncertain or o.handedness_debouncing):
            self.reset()
            return False
        if self.track != o.track_id or self.last is None or not 0 < o.timestamp_ms-self.last <= 130:
            self.reset()
        self.track,self.last = o.track_id,o.timestamp_ms
        scale = np.linalg.norm(w[9]-w[0])
        ok = (scale>1e-6 and straight(w,9,scale,self.angle)
              and not straight(w,13,scale,145) and not straight(w,17,scale,145))
        self.run = self.run+1 if ok else 0
        return self.run>=3


class Trial:
    def __init__(self, cfg, os_ms, scroll_cfg=ScrollConfig(), angle=155):
        self.ctrl = AirTouchController(cfg)
        self.ctrl.set_os_double_click_time_ms(os_ms)
        self.bounds = ScreenBounds(0,0,2560,1440)
        self.ctrl.activate((1280,720))
        self.scroll = PalmScroll(scroll_cfg)
        self.intent = RightIntent(angle)
        self.events = []
        self.right = False
        self.blocked = False

    def step(self,obs,blocked=False):
        now = obs.timestamp_ms
        delta = self.scroll.step(obs,blocked=blocked)
        if blocked or self.scroll.claiming:
            if not self.blocked:
                self.ctrl.deactivate()
            self.blocked = True
            self.intent.reset()
            self.right = False
            if delta:
                self.events.append((now,"up" if delta>0 else "down"))
            return
        if self.blocked:
            self.ctrl.activate((1280,720))
            self.blocked = False
        candidate = self.intent.observe(obs)
        result = self.ctrl.step(obs,self.bounds)
        if result.clicked:
            if result.click_index==2:
                kind="second"
            elif self.right and candidate:
                kind="right"
                self.ctrl.deactivate()
                self.blocked=True
            else:
                kind="left"
                self.ctrl.note_click1_dispatched(now)
            self.events.append((now,kind))
            self.right=False
        else:
            self.right = candidate and result.state.name=="PRE_PINCH"


class PalmTrial:
    """Isolated menu simulation. Never dispatch a command."""
    def __init__(self, dx=.50, angle=22., tip=.62):
        from src.palm_switch import PalmSwitchStateMachine, PalmSwitchConfig
        self.sm=PalmSwitchStateMachine(PalmSwitchConfig(shadow_only=True,
            path_a_min_dx_l=dx,path_b_min_mcp_ang_deg=angle,path_b_min_tip_dx_l=tip))
        self.events=[]

    def step(self,obs,blocked=False):
        from src.palm_switch import PalmSwitchObservation, PalmSwitchEvent
        data={k:getattr(obs,k) for k in AirTouchObservation.__dataclass_fields__}
        result=self.sm.step(PalmSwitchObservation(**data,menu_visible=not blocked))
        if result.shadow_event!=PalmSwitchEvent.NONE:
            self.events.append((obs.timestamp_ms,"enable" if result.shadow_event==PalmSwitchEvent.ENABLE_CONTROL else "disable"))


def replay(meta,frames,*,travel=.68,angle=155,reopen=None):
    if meta["label"] in PALM_LABELS:
        trial=PalmTrial()
        for obs,blocked in frames:
            trial.step(obs,blocked)
        return trial.events
    cfg=AirTouchConfig(**meta["config"])
    if reopen is not None:
        cfg=replace(cfg,dclick_reopen_ratio=reopen)
    trial=Trial(cfg,meta["os_ms"],ScrollConfig(travel=travel),angle)
    for obs,blocked in frames:
        trial.step(obs,blocked)
    return trial.events
