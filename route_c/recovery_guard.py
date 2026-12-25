"""AirLab-only recovery filtering. Units are palm lengths and milliseconds."""
from collections import deque
from math import hypot

class RecoveryGuard:
    def __init__(self):
        self.points = deque(maxlen=12)
        self.track = None
        self.after_left = 0
        self.after_swipe = 0

    def observe(self, ts, track, p):
        if track != self.track or p is None or (self.points and ts-self.points[-1][0]>110):
            self.points.clear()
            self.track = track
        if p is not None:
            self.points.append((ts,p[9,0],p[9,1],p[0,1],max(28.,hypot(*(p[9]-p[0])))))
        while self.points and ts-self.points[0][0]>175:
            self.points.popleft()

    def swipe(self, ts):
        # Do not let the trailing palm movement scroll after a finger swipe.
        self.after_swipe = ts+1000

    def accept(self, action, ts):
        if action=='LEFT':
            self.after_left=ts+1000
            return True
        if action=='DOWN' and ts<max(self.after_left,self.after_swipe):
            return False
        if action not in ('DOWN','CONFIRM') or len(self.points)<2:
            return True
        _,x,y,w,size=self.points[-1]
        t,x0,y0,w0,s0=self.points[0]
        unit=max(s0,size)
        if action=='CONFIRM':
            # A closing hand that is already dropping out of view is not a click.
            return hypot(x-x0,y-y0)<.35*unit
        # Distinguish a directed flick from drift or lowering the whole arm.
        light = (y-y0)>=.30*unit and abs(w-w0)<=.12*unit and abs(x-x0)<.24*unit
        return light or ((y-y0)>=.40*unit and (w-w0)<.90*unit)

class ThreeShadow:
    """Observe downward motion for a short interval after a verified three-finger pose."""
    def __init__(self):
        self.anchor=None
        self.cool=0

    def step(self,obs,result):
        from src.state_machine import SwipeState
        p=obs.landmarks_px
        ts=obs.timestamp_ms
        if result.trigger:
            self.anchor=None
            self.cool=ts+700
            return True
        if ts<self.cool or p is None or obs.hand_swapped or obs.identity_uncertain:
            self.anchor=None
            return False
        if self.anchor and (ts-self.anchor[0]>280 or obs.track_id!=self.anchor[1]):
            self.anchor=None
        if (result.state==SwipeState.READY or (self.anchor and p[9,1]<=self.anchor[3]+.08*self.anchor[4])) and result.metrics and result.metrics.pose_valid:
            self.anchor=(ts,obs.track_id,*p[9],max(28.,float(((p[9]-p[0])**2).sum()**.5)))
        if not self.anchor:return False
        start,track,x,y,size=self.anchor
        if ts-start>280 or track!=obs.track_id or abs(p[9,0]-x)>.55*size:
            self.anchor=None
            return False
        dy=p[9,1]-y
        if ts-start>=55 and dy>.75*size and abs(p[9,0]-x)<dy*.5:
            self.cool=ts+700
            self.anchor=None
            return True
        return False


class PalmFlip:
    # A rapidly rotating open hand can appear foreshortened for several frames.
    def __init__(self):
        self.anchor=None

    def step(self,ts,track,f):
        if f.valid and f.is_open_palm and f.extended_fingers==4 and f.mcp_dy_l<-.65:
            self.anchor=(ts,track,f.wrist_x_u,f.wrist_y_u,f.scale_l)
        if self.anchor is None:return False
        start,key,x,y,size=self.anchor
        if ts-start>230 or key!=track:
            self.anchor=None
            return False
        if (ts-start>=60 and f.valid and f.extended_fingers==4 and f.mcp_dy_l>.45
            and hypot(x-f.wrist_x_u,y-f.wrist_y_u)<.45*size and not f.is_pinch):
            self.anchor=None
            return True
        return False

