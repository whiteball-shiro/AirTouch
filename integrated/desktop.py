import sys,os,json,time,math,queue,ctypes,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
if not (root/'src').is_dir():
 if __name__=='__main__':
  raise SystemExit('Run python prepare.py first, then python build/desktop/desktop.py --enable-input')
 root=root.parent
 sys.path[:0]=[str(root/'integrated'),str(root/'route_c')]
if __name__=='__main__' and '--enable-input' not in sys.argv and '--check' not in sys.argv:
 raise SystemExit('Real mouse and keyboard input requires --enable-input. Use preview.py for a passive preview.')
sys.path.insert(0,str(root))
if __name__=='__main__':os.chdir(root)

u=ctypes.windll.user32
def alert(s):u.MessageBoxW(None,s,'AirTouch',0x40)
try:
 import login_start
 import pystray as tray
 from PIL import Image,ImageDraw
 from src.config import load_config
 from src.camera import LatestFrameCamera,FixedTimelinePacer
 from src.hand_tracker import HandTracker
 from src.photon import PhotonIndicator
 from src.action import WinSendInputHotkeyAction,get_foreground_window_info,is_normal_desktop,is_vk_pressed
 from src.single_instance import SingleInstanceGuard
 from src.state_machine import FrameObservation,SwipeState,SwipeStateMachine
 from src.airtouch.controller import AirTouchController,AirTouchObservation
 from src.airtouch.pinch import PinchState
 from src.airtouch.mouse_action import (
  PhysicalMouseAndEscMonitor,
  Win32MouseInjector,
  get_cursor_pos,
  get_foreground_hwnd,
  get_os_double_click_time_ms,
  get_root_window_at_point,
  get_virtual_screen_bounds,
  enable_per_monitor_dpi_awareness,
 )
except Exception:
 if __name__=='__main__':alert(traceback.format_exc())
 raise

VERSION='0.9.0'

def picture(color):
 im=Image.new('RGBA',(64,64));d=ImageDraw.Draw(im)
 d.ellipse((1,1,62,62),fill='#142335')
 d.ellipse((7,7,56,56),outline=color,width=6);d.ellipse((23,23,40,40),fill=color)
 return im

class App:
 def __init__(self):
  c=self.c=load_config(root/'config.json')
  self.cam=LatestFrameCamera(c.camera)
  self.tr=HandTracker(c.tracker,base_dir=root)
  self.sm=SwipeStateMachine(c.gesture,c.state_machine,same_hand_max_jump_scale=c.tracker.same_hand_max_jump_scale,algorithm=c.gesture.pose_algorithm)
  self.act=WinSendInputHotkeyAction(c.action)
  self.air=AirTouchController(c.airtouch)
  self.air.set_os_double_click_time_ms(get_os_double_click_time_ms())
  self.mouse=Win32MouseInjector()
  self.mon=PhysicalMouseAndEscMonitor(move_threshold_px=c.airtouch.physical_mouse_move_threshold_px)
  self.ph=PhotonIndicator(c.photon)
  self.q=queue.Queue()
  from menu_switch import MenuSwitch
  self.panel=MenuSwitch(self.q)
  from src.palm_switch import SAOMenuVisibilityMonitor
  from menu_nav import MenuNav
  self.menu_watch=SAOMenuVisibilityMonitor()
  self.nav=MenuNav(c,root)
  from three_swipe import ThreeSwipe
  from recovery_guard import ThreeShadow
  self.shadow=ThreeShadow()
  self.mode_guard_until=self.mode_settle_until=0
  self.make_three=lambda:ThreeSwipe(c.gesture,c.state_machine,same_hand_max_jump_scale=c.tracker.same_hand_max_jump_scale,algorithm=c.gesture.pose_algorithm)
  self.three=None
  self.three_window=None
  self.paused=self.full=self.locked=False
  from launch_guard import LaunchGuard
  self.nav.launch_guard=LaunchGuard(self.nav,lambda:self.paused or self.locked)
  self.switch_resume=False
  self.cursor_mode=False
  self.selected=False;self.pending=0
  self.switching=False;self.handoff=0;self.ts=0;self.fg=0;self.last=0;self.seq=-1;self.label=''
  self._fg_before_c1=0;self._fg_expected_c1=0;self._dclick_pending_c1=False
  self.pacer=FixedTimelinePacer(c.camera.target_fps)
  self.c.airtouch.hand_loss_auto_exit_enabled=False
  self.rest=None;self.report_at=0;self.sent=0;self.frames=0
  def cmd(name):
   return lambda icon,item:self.q.put(name)
  I=tray.MenuItem
  self.icon=tray.Icon('AirTouch',picture('cyan'),'AirTouch',tray.Menu(
   I(lambda i:self.label or '正在启动',None,enabled=False),
   I('纯手势 · MenuNav',cmd('end'),checked=lambda i:not self.cursor_mode),
   I('手势光标 · Cursor',cmd('click'),checked=lambda i:self.cursor_mode),
   I('启用双击',cmd('dclick'),checked=lambda i:bool(self.c.airtouch.double_click_enabled)),
   I('Source build · startup disabled',None,enabled=False),
   I('暂停 / 恢复',cmd('pause'),checked=lambda i:self.paused),
   I('退出',cmd('quit'))))

 def _dispatch_clock_ms(self,p):
  return self.ts+max(0,(time.perf_counter_ns()-p.capture_ns)//1_000_000)

 def _clear_dclick_ctx(self,reason=None):
  self._fg_before_c1=0
  self._fg_expected_c1=0
  self._dclick_pending_c1=False
  if reason:
   self.air.cancel_double_click_window(reason,self.ts)

 def _abort_unfired_click(self,r,reason,now_ms):
  if not r.clicked:
   return
  if r.click_index==2:
   self.air.abort_expired_click2(now_ms,reason)
  else:
   self.air.abort_click1(reason)
  self._clear_dclick_ctx()

 def _persist_double_click_flag(self,enabled):
  cfg_path=root/'config.json'
  try:
   data=json.loads(cfg_path.read_text(encoding='utf-8'))
   air_sec=data.setdefault('airtouch',{})
   air_sec['double_click_enabled']=bool(enabled)
   tmp=cfg_path.with_suffix('.json.tmp')
   tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
   os.replace(tmp,cfg_path)
  except Exception:
   pass

 def toggle_double_click(self):
  enabled=not bool(self.c.airtouch.double_click_enabled)
  self.c.airtouch.double_click_enabled=enabled
  if not enabled:
   self._clear_dclick_ctx('user_disabled_dclick')
  self._persist_double_click_flag(enabled)
  self.icon.update_menu()

 def status(self):
  name,color=('已暂停','gray') if self.paused or self.locked else ('等待摄像头','yellow') if not self.cam.is_connected else ('实体鼠标优先 · 等待静止','#facc15') if self.pending else ('手势光标 · 双击' if self.c.airtouch.double_click_enabled else '手势光标 · 单击','#ff9148') if self.full else ('隔空移动 · Esc 退出','#72ff95') if self.air.is_active else ('光标已停止 · 托盘重新启用' if self.cursor_mode else '纯手势 · MenuNav','#60d9ff')
  if name!=self.label:
   self.label=name;self.icon.title='AirTouch | '+name;self.icon.icon=picture(color);self.icon.update_menu()
 def cancel_palm_candidate(self):
  self.nav.reset()
 def stopair(self):
  self.nav.enable(False)
  self.cancel_palm_candidate()
  self._clear_dclick_ctx()
  self.switching=False;self.pending=0;self.handoff=0;self.full=False;self.air.deactivate();self.mon.disarm();self.mouse.reset_tracking()
  self.ph.hide()
 def menu_three(self,swipe,visible):
  watch=self.menu_watch
  if not visible:
   self.three=self.three_window=self.shadow.anchor=None
   return False,False
  if self.three is None or self.three_window!=watch.last_hwnd:
   self.three=self.make_three()
   self.three_window=watch.last_hwnd
   self.shadow.anchor=None
  result=self.three.step(swipe)
  hit=self.shadow.step(swipe,result)
  if hit and (not watch.is_visible(force_refresh=True) or watch.last_hwnd!=self.three_window):
   self.three=self.three_window=self.shadow.anchor=None
   return False,False
  return hit,result.state in (SwipeState.READY,SwipeState.TRACKING)
 def set_mode(self,cursor):
  self.mode_guard_until=self.ts+1000;self.mode_settle_until=self.ts+500
  if self.three is not None:self.three.reset_and_wait_release('mode',now_ms=self.ts)
  self.shadow.anchor=None
  if cursor:
   self.choose(True)
  else:
   self.cursor_mode=False
   self.stopair()
   self.sm.reset_and_wait_release('mode',now_ms=self.ts)
   self.icon.update_menu()
 def choose(self,click):
  self.sm.reset_and_wait_release("mode",now_ms=self.ts)
  self.stopair()
  self.switch_resume=False
  self.cursor_mode=True
  self.selected=click
  self.icon.update_menu()
  if self.paused or self.locked:
   self.icon.notify('请先恢复，再从托盘选择操控模式。')
   return
  self.rest=get_cursor_pos()
  self.pending=time.perf_counter()+.45;self.icon.update_menu()
 def ready(self):
  if not self.pending:return
  pos=get_cursor_pos()
  if pos!=self.rest or any(is_vk_pressed(v) for v in [1,2,16,17,18,91,92]):
   self.rest=pos
   self.pending=time.perf_counter()+.85
  if self.cam.is_connected and time.perf_counter()>=self.pending:
   self.startair(self.selected)
 def startair(self,click=False):
  self.stopair()
  if self.paused or self.locked or not self.cam.is_connected:return
  if not self.mon.is_healthy or not self.mon._kbd_hook_ok:
   self.icon.notify('输入监听不可用，仅保留 MenuCall');return
  self.air.set_os_double_click_time_ms(get_os_double_click_time_ms())
  pos=get_cursor_pos();self.last=time.perf_counter();self.mon.arm(pos);self.mouse.sync_baseline(*pos)
  self.selected=click;self.air.activate(pos);self.full=click
  self.air._recovery_wait_release=True
 def yield_mouse(self):
  self.stopair()
  self.rest=get_cursor_pos()
  self.pending=time.perf_counter()+.85
 def interrupted(self):
  if self.mon.consume_esc() or is_vk_pressed(27):
   if self.air.is_active or self.pending:self.stopair()
   return True
  if not self.air.is_active:return False
  if not self.mon.is_healthy or not self.mon._kbd_hook_ok:
   self.stopair()
   return True
  p=self.mouse.last_injected_pos
  if self.mon.consume_takeover()[0] or (p is not None and time.perf_counter()-self.mouse.last_inject_mono>.035 and math.dist(p,get_cursor_pos())>=16):
   self.yield_mouse()
   return True
  return False
 def swipe_action(self,trigger):
  self.ph.hide()
  if self.air.is_active:
   self._clear_dclick_ctx('menucall_swipe')
   self.air.pinch.reset()
   self.switching=True
   self.handoff=time.perf_counter()+.25
  if self.nav.launch_guard.desktop_swipe(self.act):
   self.fg=get_foreground_window_info()[0]
   return
  self.nav.launch_guard.arm('swipe')
  result=self.act.dispatch(trigger.action_id,dry_run=False)
  if not result.sent:
   with self.nav.launch_guard.lock:self.nav.launch_guard.pending=None
  self.fg=get_foreground_window_info()[0]
  if result.sent:self.sent+=1
  if not result.sent:
   self.icon.notify('未发出 Alt+S：'+str(result.reason)[:110])
 def step(self,p):
  self.ts=max(self.ts+1,p.timestamp_ms)
  t=self.tr.process(p.frame_bgr,self.ts);h=t.target_hand
  self.frames+=1
  if self.frames in (1,120):
   self.nav.note(('capture',self.cam.format_info,round(self.cam.raw_fps,1)))
  if time.monotonic()>=self.report_at:
   self.report_at=time.monotonic()+1
   try:
    (root/'health.txt').write_text(str((os.getpid(),self.frames,self.label,bool(h),self.sm.state.value,self.sm.last_rejection_reason,self.sent,round((time.perf_counter_ns()-p.capture_ns)/1e6))),encoding='utf8')
   except OSError:pass
  if self.interrupted() or not self.q.empty():return
  if time.perf_counter_ns()-p.capture_ns>250000000:
   if self.air.is_active:self.yield_mouse()
   return
  common=dict(timestamp_ms=self.ts,landmarks_px=h.landmarks_px if h else None,world_landmarks=h.world_landmarks if h else None,handedness=h.handedness if h else '',track_id=t.track_id,hand_swapped=t.hand_swapped,identity_uncertain=t.identity_uncertain)
  swipe=FrameObservation(**common,handedness_score=h.handedness_score if h else 0.,tracker_note=t.status_note,capture_ns=p.capture_ns,frame_height=p.height)
  fg=get_foreground_window_info()[0]
  if fg!=self.fg:
   self.fg=fg
   if self.sm.state in (SwipeState.READY,SwipeState.PREPARING,SwipeState.TRACKING):
    self.sm.reset_and_wait_release('前台窗口切换',now_ms=self.ts)
   # Foreground protection covers BOTH PINCHED (not yet released) and DOUBLE_CLICK_WINDOW!
   if self.air.is_active and (
    self._dclick_pending_c1
    or self.air.pinch.state in (PinchState.PINCHED,PinchState.DOUBLE_CLICK_WINDOW)
   ):
    if fg not in (self._fg_before_c1,self._fg_expected_c1):
     self._clear_dclick_ctx('foreground_changed')
  if time.perf_counter()<self.handoff or is_vk_pressed(17) or is_vk_pressed(18):return
  visible=self.menu_watch.is_visible(force_refresh=True)
  gesture=self.sm.step(swipe,require_right_open=not visible)
  three_hit,three_active=self.menu_three(swipe,visible)
  if three_hit:
   # Consume this movement before dispatching Alt+S, menu navigation or clicks.
   if (self.ts>=self.mode_guard_until and h and not t.hand_swapped
       and not t.identity_uncertain and not t.handedness_debouncing):
    self.set_mode(not self.cursor_mode)
    self.nav.note(('three_mode','cursor' if self.cursor_mode else 'menu',self.ts))
   return
  if self.ts<self.mode_settle_until:return
  self.nav.recovery.observe(self.ts,t.track_id,common['landmarks_px'])
  if gesture.trigger or gesture.state in (SwipeState.READY,SwipeState.TRACKING) or three_active:
   self.nav.recovery.swipe(self.ts)
  if h:common["handedness"]=t.effective_handedness or h.handedness
  if gesture.trigger:
   self.cancel_palm_candidate()
   self.swipe_action(gesture.trigger)
   return
  if gesture.state in (SwipeState.READY,SwipeState.TRACKING) or three_active:
   self.cancel_palm_candidate()
  elif not self.cursor_mode and not self.air.is_active and not self.pending:
   self.nav.step(AirTouchObservation(**common,handedness_debouncing=t.handedness_debouncing,frame_width=p.width,frame_height=p.height),get_cursor_pos(),any(is_vk_pressed(k) for k in (1,2,4,16,17,18,91,92)))
  if not self.air.is_active:
   if gesture.state in (SwipeState.PREPARING,SwipeState.READY,SwipeState.TRACKING):
    x,y=get_cursor_pos();self.ph.set_state(visible=True,active=gesture.state!=SwipeState.PREPARING,x=x,y=y)
   else:self.ph.hide()
   return
  if h and not t.hand_swapped and not t.identity_uncertain and gesture.state in (SwipeState.PREPARING,SwipeState.READY,SwipeState.TRACKING):
   if not self.switching:
    self.switching=True
    self._clear_dclick_ctx('menucall_swipe')
    self.air.pinch.reset()
   x,y=get_cursor_pos()
   self.ph.set_state(visible=True,active=gesture.state!=SwipeState.PREPARING,x=x,y=y)
   return
  if self.switching:
   self.switching=False
   self.ph.hide()
   self._clear_dclick_ctx()
   self.air._prepare_seamless_reanchor()
   self.air._recovery_wait_release=True
  r=self.air.step(AirTouchObservation(**common,handedness_debouncing=t.handedness_debouncing,frame_width=p.width,frame_height=p.height),get_virtual_screen_bounds())
  if self.interrupted():
   self._abort_unfired_click(r,'input_interrupted',self._dispatch_clock_ms(p))
   return
  if not self.air.is_active:
   self._abort_unfired_click(r,'inactive',self._dispatch_clock_ms(p))
   self.stopair();return
  if not h or t.hand_swapped or t.identity_uncertain:
   self._abort_unfired_click(r,'hand_lost_or_uncertain',self._dispatch_clock_ms(p))
   self._clear_dclick_ctx('hand_lost_or_uncertain')
   self.ph.hide();return
  if r.clicked and not self.full:
   self._abort_unfired_click(r,'move_only_mode',self._dispatch_clock_ms(p))
  click=self.full and r.clicked and r.click_pos is not None
  pos=tuple(map(round,r.click_pos if click else r.cursor_pos))
  if r.photon_visible:self.ph.set_state(visible=True,active=r.photon_active,x=pos[0],y=pos[1])
  else:self.ph.hide()
  if click or r.should_move:
   if self.interrupted() or not self.q.empty() or not is_normal_desktop()[0]:
    if click:self._abort_unfired_click(r,'interrupted_or_desktop',self._dispatch_clock_ms(p))
    return
   if any(is_vk_pressed(v) for v in [1,2,16,17,18,91,92]):
    if click:self._abort_unfired_click(r,'modifier_pressed',self._dispatch_clock_ms(p))
    self.yield_mouse();return
   if click:
    second=(r.click_index==2)
    fg_before=0;fg_expected=0
    if second:
     if not self.c.airtouch.double_click_enabled:
      self._abort_unfired_click(r,'user_disabled_dclick',self._dispatch_clock_ms(p));return
     if (not self._dclick_pending_c1 or not self._fg_expected_c1
       or get_root_window_at_point(*pos)!=self._fg_expected_c1
       or get_foreground_hwnd() not in (self._fg_before_c1,self._fg_expected_c1)):
      self._abort_unfired_click(r,'target_changed',self._dispatch_clock_ms(p));return
     if not self.air.can_dispatch_click2(self._dispatch_clock_ms(p)):
      self._abort_unfired_click(r,'window_timeout_predispatch',self._dispatch_clock_ms(p));return
    else:
     fg_before=get_foreground_hwnd()
     fg_expected=get_root_window_at_point(*pos)
    self.mon.note_airtouch_position(*pos)
    a=self.mouse.left_click(*pos)
    if not a.ok:
     self._abort_unfired_click(r,'click2_send_failed' if second else 'click1_send_failed',self._dispatch_clock_ms(p))
     self.mouse.ensure_left_button_released()
     self.stopair();return
    if not second:
     # Re-read real clock strictly AFTER left_click succeeds (Req #1)
     sent_ms=self._dispatch_clock_ms(p)
     self.air.note_click1_dispatched(sent_ms)
     self._fg_before_c1=fg_before
     self._fg_expected_c1=fg_expected
     self._dclick_pending_c1=True
    else:
     self._clear_dclick_ctx()
    self.ph.click_feedback()
   else:
    self.mon.note_airtouch_position(*pos)
    a=self.mouse.move_to(*pos)
    if not a.ok:
     self.stopair();return
  if not click and self.air.pinch.state not in (PinchState.PINCHED,PinchState.DOUBLE_CLICK_WINDOW):
   self._clear_dclick_ctx()
 def loop(self):
  import threading
  ready=threading.Event()
  def setup(icon):
   icon.visible=True
   ready.set()
  self.icon.run_detached(setup=setup)
  if not ready.wait(5):raise RuntimeError('无法启动系统托盘')
  self.mon.start();self.cam.start()
  self.bootcheck=True
  while True:
   lock=not is_normal_desktop()[0]
   if lock!=self.locked:
    self.locked=lock;self.switch_resume=True;self.stopair();self.sm.reset_and_wait_release('锁屏',now_ms=self.ts)
   while not self.q.empty():
    name=self.q.get()
    if name=='quit':return
    if name=='end':self.set_mode(False)
    elif name=='dclick':self.toggle_double_click()
    elif name=='pause':self.paused=not self.paused;self.switch_resume=True;self.stopair();self.sm.reset_and_wait_release('暂停',now_ms=self.ts)
    elif name=='click':self.set_mode(True)
   self.interrupted()
   if self.bootcheck and self.cam.is_connected and self.ts>0:
    self.bootcheck=False
    try:
     (root/'startup.txt').write_text(str((os.getpid(),VERSION,self.mon.is_healthy,self.mon._kbd_hook_ok,[x.checked for x in self.icon.menu.items[1:4]],bool(self.c.airtouch.double_click_enabled))))
    except Exception:pass
   if self.cursor_mode and not (self.paused or self.locked or self.pending or self.air.is_active) and self.switch_resume:
    self.switch_resume=False;self.choose(True)
   self.ready()
   self.nav.enable(not (self.cursor_mode or self.air.is_active or self.pending or self.paused or self.locked))
   self.status()
   self.panel.poll(self.cursor_mode,self.paused or self.locked,self.menu_watch)
   if self.paused or self.locked:
    if self.cam.is_running:self.cam.stop();self.tr.reset_tracking();self.seq=-1
    time.sleep(.08);continue
   if not self.cam.is_running:self.cam.start()
   now=time.perf_counter()
   if self.air.is_active and now-self.last>.5:self.stopair()
   if not self.pacer.should_run(now):time.sleep(.004);continue
   p=self.cam.get_latest(last_seen_seq=self.seq,timeout=.01)
   if p is not None:
    self.seq=p.seq;self.last=now;self.step(p)
 def close(self):
  self.stopair();self.nav.close();self.mon.stop();self.cam.stop();self.tr.close();self.panel.shutdown();self.ph.shutdown();self.icon.stop()

def main():
 enable_per_monitor_dpi_awareness()
 g=SingleInstanceGuard()
 if not g.acquire():alert('MenuCall 或 AirTouch 已在运行，请在托盘操作。');return
 try:
  app=App()
  try:app.loop()
  finally:app.close()
 finally:g.release()
if __name__=='__main__':
 if '--check' in sys.argv:
  from menu_switch import MenuSwitch
  from menu_nav import MenuNav
  from three_swipe import ThreeSwipe
  from recovery_guard import ThreeShadow
  from launch_guard import LaunchGuard
  cfg=load_config(root/'config.json')
  AirTouchController(cfg.airtouch)
  print('Desktop imports and configuration OK. No camera or input started.')
  raise SystemExit(0)
 try:main()
 except Exception:alert(traceback.format_exc())
