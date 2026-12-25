"""Observe only launcher shortcuts. One show-only recovery, never a toggle."""
import ctypes as c
import threading
import time
from ctypes import wintypes as w

u=c.WinDLL('user32')
u.GetForegroundWindow.restype=w.HWND
u.MonitorFromWindow.argtypes=[w.HWND,w.DWORD]
u.MonitorFromWindow.restype=w.HANDLE
u.GetMonitorInfoW.argtypes=[w.HANDLE,c.c_void_p]
u.GetWindowRect.argtypes=[w.HWND,c.POINTER(w.RECT)]
u.GetClassNameW.argtypes=[w.HWND,w.LPWSTR,c.c_int]
u.GetWindowThreadProcessId.argtypes=[w.HWND,c.POINTER(w.DWORD)]
class Monitor(c.Structure):
    _fields_=[('size',w.DWORD),('bounds',w.RECT),('work',w.RECT),('flags',w.DWORD)]

def context():
    h=u.GetForegroundWindow()
    if not h:return None
    r=w.RECT();m=Monitor();m.size=c.sizeof(m)
    pid=w.DWORD();u.GetWindowThreadProcessId(h,c.byref(pid))
    name=c.create_unicode_buffer(100)
    if not (u.GetClassNameW(h,name,100) and u.GetWindowRect(h,c.byref(r)) and
            u.GetMonitorInfoW(u.MonitorFromWindow(h,2),c.byref(m))):return None
    b=m.bounds
    full=(r.left<=b.left and r.top<=b.top and r.right>=b.right and r.bottom>=b.bottom
          and name.value not in ('Progman','WorkerW'))
    return h,pid.value,name.value,full

def down(k):
    return bool(u.GetAsyncKeyState(k)&0x8000)

def shell(ctx):
    return bool(ctx and not ctx[-1] and ctx[2] in
                ('Progman','WorkerW','Shell_TrayWnd','Shell_SecondaryTrayWnd'))

def same_target(before,after):
    return bool(before and after and not before[-1] and not after[-1] and
                (before==after or (shell(before) and shell(after) and before[1]==after[1])))

class LaunchGuard:
    def __init__(self,nav,blocked):
        from src.palm_switch import SAOMenuVisibilityMonitor
        self.watch=SAOMenuVisibilityMonitor()
        self.nav=nav
        self.blocked=blocked
        self.pending=None
        self.cool=0
        self.lock=threading.RLock()
        self.previous=False
        self.next_check=0
        self.full=None
        self.alt=False
        self.drag=None
        threading.Thread(target=self.run,daemon=True).start()

    def note(self,*event):
        if event and isinstance(event[-1],tuple):
            pid=event[-1][1]
            k=c.WinDLL('kernel32')
            k.OpenProcess.restype=w.HANDLE
            k.QueryFullProcessImageNameW.argtypes=[w.HANDLE,w.DWORD,w.LPWSTR,c.POINTER(w.DWORD)]
            k.CloseHandle.argtypes=[w.HANDLE]
            h=k.OpenProcess(0x1000,False,pid)
            if h:
                try:
                    buf=c.create_unicode_buffer(512);n=w.DWORD(512)
                    if k.QueryFullProcessImageNameW(h,0,buf,c.byref(n)):
                        event+= (buf.value.split('\\')[-1],)
                finally:k.CloseHandle(h)
        self.nav.note(('launcher',round(time.monotonic(),3),*event))

    def desktop_swipe(self,action):
        ctx=context()
        if not shell(ctx) or not self.nav.client.locked() or self.watch.is_visible(force_refresh=True):
            return False
        if not action.check_preflight().ok:
            return False
        with self.lock:
            if not self.valid(ctx):
                return True  # Focus changed during preflight: don't toggle the new target.
            self.pending=None
            self.nav.launch_request=(ctx,time.monotonic()+.5)
            self.note('desktop-direct',ctx)
            self.nav.wake.set()
            return True

    def arm(self,source):
        with self.lock:
            now=time.monotonic()
            visible=self.watch.is_visible(force_refresh=True)
            ctx=context()
            self.note(source,visible,ctx)
            if visible or self.previous or not ctx or ctx[-1] or self.blocked():
                self.pending=None
            elif not self.pending and now>=self.cool:
                self.pending=(now,ctx,source)

    def valid(self,ctx):
        return not self.blocked() and not self.watch.is_visible(force_refresh=True) and same_target(ctx,context())

    def sample(self):
        now=time.monotonic()
        alt=down(18) and down(83) and not any(down(k) for k in (16,17,91,92))
        buttons=down(1) and down(2)
        if alt and not self.alt:self.arm('alt-s')
        self.alt=alt
        if not buttons:self.drag=None
        elif self.drag is None:
            p=w.POINT()
            if u.GetCursorPos(c.byref(p)):self.drag=(now,p.x,p.y,context())
        elif self.drag:
            t,x,y,ctx=self.drag
            p=w.POINT()
            if now-t>1:self.drag=False
            elif u.GetCursorPos(c.byref(p)) and p.y-y>=100 and abs(p.x-x)<(p.y-y)*.55:
                self.drag=False
                if same_target(ctx,context()) and not self.previous:self.arm('mouse-down')
        visible=self.watch.is_visible(force_refresh=True)
        if visible!=self.previous:
            self.note('shown' if visible else 'hidden',context())
            self.previous=visible
        if now>=self.next_check:
            self.next_check=now+.2
            cur=context()
            full=cur if cur and cur[-1] and not visible else None
            if full!=self.full:
                self.note('fullscreen-candidate' if full else 'left-fullscreen',full or self.full)
                self.full=full
        if not self.pending:return
        start,ctx,source=self.pending
        if visible or not self.valid(ctx) or now-start>1.1:
            self.pending=None
        elif now-start>=(.22 if shell(ctx) else .55) and not alt and not buttons:
            self.pending=None
            self.cool=now+1.5
            self.note('miss',source,ctx)
            self.nav.launch_request=(ctx,now+.35)
            self.nav.wake.set()

    def run(self):
        while not self.nav.done:
            try:
                with self.lock:
                    if self.blocked():
                        self.pending=self.drag=None
                        self.alt=False
                    else:self.sample()
            except Exception as exc:
                self.note(type(exc).__name__)
                time.sleep(1)
            time.sleep(.015)

