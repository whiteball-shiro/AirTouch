"""Menu-only palm displacement. A pause at the far end cannot re-arm."""
from math import hypot
from collections import deque


class Stroke:
    def __init__(self):
        self.anchor = self.axis = self.track = None
        self.last = self.since = self.votes = 0
        self.candidate = None
        self.dx = self.dy = 0.
        self.last_open = -1000
        self.bottom = 0.
        self.flick = deque(maxlen=12)

    def interrupt(self):
        self.flick.clear()
        self.candidate = None
        self.votes = 0
        self.last_open = -1000

    def observe(self, t, track, f):
        if f.valid and f.is_open_palm:
            result = self.update(t,track,f.palm_x_u,f.palm_y_u,f.scale_l)
            # Keep a short independent baseline for a light wrist flick after idle.
            while self.flick and t-self.flick[0][0] > 175:
                self.flick.popleft()
            if self.flick and not result and self.axis is None:
                start,x,y,w,size = self.flick[0]
                if (60 <= t-start <= 175 and abs(f.wrist_y_u-w) <= .12*size
                        and abs(f.palm_x_u-x) <= .18*size and f.palm_y_u-y >= .24*size):
                    self.flick.clear()
                    self.last_open = t
                    return "DOWN"
            self.flick.append((t,f.palm_x_u,f.palm_y_u,f.wrist_y_u,max(28.,f.scale_l)))
            self.last_open = t
            return result
        # Palm-centre tracking can survive transient finger foreshortening.
        if (f.valid and self.track == track and t-self.last <= 95 and
                t-self.last_open <= 300 and self.anchor and self.axis != "x" and
                not (f.is_fist or f.is_two_finger_menucall) and
                .55 <= f.scale_l/self.anchor[2] <= 1.65):
            return self.update(t,track,f.palm_x_u,f.palm_y_u,f.scale_l,
                               vertical_only=True, min_down=.52 if f.is_pinch else .27)
        self.interrupt()

    def update(self, t, track, x, y, scale, vertical_only=False, min_down=.27):
        if track != self.track or t-self.last > 350:
            self.__init__()
        if t-self.last > 95:
            self.interrupt()
        self.track, self.last = track, t
        if self.anchor is None:
            self.anchor = (x,y,max(28.,scale))
            self.since = t
            return
        ax,ay,size = self.anchor
        dx,dy = (x-ax)/size,(y-ay)/size
        self.dx,self.dy = dx,dy
        # A fresh upward preparation can start a downstroke independently.
        if self.axis == "y":
            self.bottom = max(self.bottom,dy)
        if dy < -.30 or (self.axis == "y" and dy > .29 and self.bottom-dy >= .45):
            self.anchor = (x,y,size)
            self.candidate = None
            self.since = t
            self.axis = None
            self.votes = 0
            return
        if self.axis in ("x","y"):
            offset = dx if self.axis == "x" else dy
            if abs(offset) <= .29:
                self.votes += 1
                if self.votes >= 2:
                    self.axis = self.anchor = None
                    self.votes = 0
            else:
                self.votes = 0
            return
        if t-self.since < 85 and dy < .27:
            return
        name = None
        if dy >= min_down and dy > 1.12*abs(dx):
            name = "DOWN"
        elif t-self.since >= 85 and not vertical_only and dx <= -.51 and abs(dx) > 1.36*abs(dy):
            name = "LEFT"
        if not name or name != self.candidate:
            self.candidate = name
            if not name and t-self.since > 800 and hypot(dx,dy) < .22:
                self.anchor = (x,y,max(28.,scale))
            return
        self.bottom = dy
        self.axis = "y" if name == "DOWN" else "x"
        self.candidate = None
        return name
