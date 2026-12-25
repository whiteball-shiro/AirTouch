"""One local SAO connection. No camera, inference, desktop input or queued retries."""
import json
import threading
import time
from websockets.sync.server import serve
from websockets.exceptions import ConnectionClosed
from src.airtouch.menunav_gestures import MenuNavGestureConfig, MenuNavGestureRouter
from src.palm_switch import extract_palm_switch_features
from stroke import Stroke


import ctypes
user = ctypes.WinDLL('user32')
user.GetForegroundWindow.restype = ctypes.c_void_p
apps = {name+' | AirTouch Lab': (name, user.RegisterWindowMessageW('AirTouch.'+name+'.v1'))
        for name in ('AirDemo','AirLive','AirControl','AirWindow','AirBili')}

def foreground():
    hwnd = user.GetForegroundWindow()
    title = ctypes.create_unicode_buffer(128)
    if hwnd and user.GetWindowTextW(ctypes.c_void_p(hwnd), title, 128) and title.value in apps:
        return (hwnd, *apps[title.value])

class MenuNav:
    app = None
    def __init__(self, cfg, root):
        from recovery_guard import RecoveryGuard, PalmFlip
        self.recovery = RecoveryGuard()
        self.flip = PalmFlip()
        self.cfg = cfg
        self.root = root
        self.enabled = False
        self.ready = None
        self.seen = None
        self.generation = 0
        self.command = None
        self.cursor = None
        self.lock = threading.RLock()
        self.client = threading.Lock()
        self.wake = threading.Event()
        self.done = False
        self.launch_request = None
        self.launch_guard = None
        self.server = None
        self.reset()
        if not (root / "link.json").is_file():
            return
        try:
            self.link = json.loads((root/'link.json').read_text())
            self.server = serve(self.handle,'127.0.0.1',self.link['port'],origins=[None,''],
                                max_size=4096,close_timeout=.4)
            threading.Thread(target=self.server.serve_forever,daemon=True).start()
        except (OSError,ValueError,KeyError) as exc:
            self.note(type(exc).__name__)

    def note(self, event):
        try:
            with (self.root/'navigation.log').open('a',encoding='utf8') as f:
                print(time.strftime('%H:%M:%S'),event,file=f)
        except OSError:
            pass

    def reset(self):
        with self.lock:
            self.command = None
            self.generation += 1
            self.stroke = Stroke()
            self.flip.anchor = None
            self.detector = None
            self.guard = time.monotonic()+.42
            self.pinch_guard = 0

    def enable(self, value):
        if self.enabled == value:
            return
        with self.lock:
            self.enabled = value
            self.ready = None
            self.reset()
            self.note('gesture' if value else 'navigation disabled')
            self.wake.set()

    def handle(self, ws):
        if ws.request.path != self.link['path'] or not self.client.acquire(False):
            return
        seq = 0
        def call(action,epoch=None):
            nonlocal seq
            seq += 1
            ws.send(json.dumps(dict(id=seq,action=action,key=self.link['key'],
                                    epoch=epoch,statusId=seq-1)))
            row = json.loads(ws.recv(timeout=.75))
            if row['id'] != seq:
                raise ValueError('sequence')
            return row
        self.note('attached')
        try:
            last_state = None
            mode = None
            while not self.done:
                request = self.launch_request
                if request:
                    self.launch_request = None
                    ctx, expiry = request
                    if time.monotonic()<expiry and self.launch_guard and self.launch_guard.valid(ctx):
                        self.note(('show-only',call('SHOW_ONLY')['result']))
                active = self.enabled
                if mode != active:
                    call('GESTURE' if active else 'CURSOR')
                    mode = active
                if active:
                    row = call('STATUS')
                    state = (row['result'],row['epoch'],row['depth'],row['index'])
                    if state != last_state:
                        self.note(state)
                        last_state = state
                    target = (row['epoch'],row['depth'],row['index']) if row['result']=='ready' else None
                    with self.lock:
                        self.ready = target if self.enabled else None
                        cmd,self.command = self.command,None
                    if cmd and target:
                        action,expected,g,expiry = cmd
                        if expected == target and self.enabled and self.generation == g and time.monotonic()<expiry:
                            r = call(action,target[0])
                            self.note((action,r['result'],r['depth'],r['index']))
                            if r['result'] in ('pending','requested','entered','back','selected'):
                                self.ready = None
                self.wake.wait(.10 if active else .5)
                self.wake.clear()
        except (ConnectionClosed,TimeoutError,ValueError,KeyError,OSError) as exc:
            self.note(type(exc).__name__)
        finally:
            with self.lock:
                self.ready = self.command = None
                self.generation += 1
            self.client.release()

    def step(self, obs, cursor, blocked):
        with self.lock:
            target = self.ready
            app = foreground() if self.enabled and not target else None
            if app != self.app:
                self.app = app
                self.seen = None
                self.reset()
            if app:
                target = (app[1], app[0], 0)
            if not self.enabled or not target or blocked or self.cursor != cursor:
                moved = self.cursor != cursor
                self.cursor = cursor
                if blocked or moved or not self.enabled:
                    self.reset()
                return
            if self.seen != target[:2]:
                self.seen = target[:2]
                self.reset()
            if time.monotonic()<self.guard:
                return
            if self.detector is None:
                c = self.cfg
                self.detector = MenuNavGestureRouter(gesture_cfg=c.gesture,sm_cfg=c.state_machine,
                    airtouch_cfg=c.airtouch,nav_gesture_cfg=MenuNavGestureConfig(
                    mirror_x=c.airtouch.mirror_x,allow_menucall_toggle=False))
                # Only the router's private config changes, never desktop clicks.
                pinch = self.detector.pinch.cfg
                pinch.pinch_enter_ratio = min(pinch.pinch_enter_ratio + .02, pinch.pinch_exit_ratio - .05)
                if pinch.pinch_enter_3d_ratio > 0:
                    pinch.pinch_enter_3d_ratio += .02
            d = self.detector
            step = d.step(obs,menu_visible=True,modifiers_pressed=False,executor_busy=False)
            ts = obs.timestamp_ms
            name = None
            if (obs.landmarks_px is not None and obs.handedness in ('Right','') and not
                    (obs.hand_swapped or obs.identity_uncertain or obs.handedness_debouncing)):
                f = extract_palm_switch_features(obs.landmarks_px,obs.frame_width,
                                                 d.arbiter.palm.cfg,obs.world_landmarks)
                name = self.stroke.observe(ts,obs.track_id,f)
                if self.flip.step(ts,obs.track_id,f) and not name:
                    name='DOWN'
            else:
                self.stroke.interrupt()
            if name == 'DOWN' and not self.recovery.accept(name,ts):
                name = None
            if name == 'DOWN':
                self.pinch_guard = ts+350
            if step.action and step.action.value=='CONFIRM' and ts>self.pinch_guard and self.recovery.accept('CONFIRM',ts):
                name = 'CONFIRM'
                self.stroke = Stroke()
                self.guard = time.monotonic()+.45
            if app:
                if name:
                    hwnd, label, signal = app
                    if foreground()==app and signal:
                        code = {'DOWN':2,'CONFIRM':3,'LEFT':4}[name]
                        ok = user.PostMessageW(ctypes.c_void_p(hwnd),signal,code,0)
                        self.note((label,name,ok))
                    self.reset()
                return
            if name and self.command is None:
                self.note(("candidate",name,target))
                self.command = ('NEXT' if name=='DOWN' else name,target,self.generation,time.monotonic()+.2)
                self.wake.set()

    def close(self):
        self.done = True
        self.wake.set()
        if self.server:
            self.server.shutdown()
