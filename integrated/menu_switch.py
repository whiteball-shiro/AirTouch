from ctypes import byref, wintypes as w, WinDLL
from PIL import Image, ImageDraw, ImageFont
from src.photon import PhotonIndicator, rgba_to_premultiplied_bgra_bytes, get_dpi_scale_at
import time

user=WinDLL('user32')
user.FindWindowW.restype=w.HWND
user.FindWindowW.argtypes=[w.LPCWSTR,w.LPCWSTR]

class MenuSwitch(PhotonIndicator):
    title='SAO Utils - Launcher'
    def __init__(self,q):
        self.q=q
        self.next_poll=0
        self.pressed=None
        self.last_toggle=0
        self.launcher=None
        super().__init__()
        if self._hwnd:
            user.SetWindowLongW(self._hwnd,-20,user.GetWindowLongW(self._hwnd,-20)&~32)

    def on_message(self,hwnd,msg):
        if msg==0x21:
            return 3
        if msg in (0x201,0x202) and user.GetMessageExtraInfo()==0x41545243:return 0
        if msg==0x201:
            self.pressed=self._desired.active
            user.SetCapture(hwnd)
            return 0
        if msg==0x202:
            pressed,self.pressed=self.pressed,None
            user.ReleaseCapture()
            p=w.POINT()
            user.GetCursorPos(byref(p))
            r=w.RECT()
            user.GetWindowRect(hwnd,byref(r))
            if (pressed is not None and pressed==self._desired.active and
                r.left<=p.x<r.right and r.top<=p.y<r.bottom and
                self.launcher and user.IsWindowVisible(self.launcher) and self._desired.visible
                and time.monotonic()-self.last_toggle>.4):
                self.last_toggle=time.monotonic()
                self.q.put('end' if pressed else 'click')
            return 0
        if msg==0x215:
            self.pressed=None

    def poll(self,active,blocked,watch=None):
        now=time.monotonic()
        if now<self.next_poll:return
        self.next_poll=now+.06
        if watch is None:
            h=user.FindWindowW('Qt5QWindowOwnDCIcon',self.title)
        else:
            h=watch.last_hwnd if watch.is_visible(force_refresh=True) else None
        self.launcher=h
        r=w.RECT()
        if blocked or not h or not user.IsWindowVisible(h) or user.IsIconic(h) or not user.GetWindowRect(h,byref(r)):
            self.hide()
            return
        x=(r.left+r.right)//2
        y=r.top+int(83*get_dpi_scale_at(x,r.top+10))
        # A launcher animation can bring the full-screen window above our button.
        behind=False
        if self._desired.visible:
            k=user.GetWindow(self._hwnd,3)
            for _ in range(80):
                if not k:break
                if k==h:
                    behind=True
                    break
                k=user.GetWindow(k,3)
        if behind or not self._desired.visible:
            user.SetWindowPos(self._hwnd,-1,0,0,0,0,19)
        self.set_state(visible=True,active=active,x=x,y=y)

    def _get_sprite(self,active,dpi_scale,pop_scale=1):
        key=(active,dpi_scale)
        if key in self._sprite_cache:return self._sprite_cache[key]
        im=Image.new('RGBA',(800,200))
        d=ImageDraw.Draw(im)
        accent='#e89420' if active else '#2685ac'
        d.rounded_rectangle((8,12,791,197),radius=92,fill=(9,23,43,80))
        d.rounded_rectangle((6,4,793,188),radius=92,fill=(245,249,252,250),outline='white',width=5)
        d.ellipse((24,21,174,171),fill=accent)
        d.arc((60,59,138,137),-55,235,fill='white',width=10)
        d.line((99,48,99,97),fill='white',width=11)
        def label(x,y,t,n,color):
            d.text((x,y),t,font=ImageFont.truetype('C:/Windows/Fonts/msyhbd.ttc',n),anchor='lm',fill=color)
        label(207,62,'AIR TOUCH  /  MODE',28,accent)
        label(204,123,'手势光标' if active else '纯手势',52,'#314454')
        d.rounded_rectangle((542,47,749,145),radius=49,fill=accent if active else '#778796')
        x=698 if active else 593
        d.ellipse((x-39,57,x+39,135),fill='white')
        label(567 if active else 647,94,'鼠标' if active else '手势',32,'white')
        size=(round(400*dpi_scale),round(100*dpi_scale))
        im=im.resize(size,Image.Resampling.LANCZOS)
        self._sprite_cache[key]=(*size,rgba_to_premultiplied_bgra_bytes(im))
        return self._sprite_cache[key]
