import tkinter as tk,time,json,sys,traceback
from pathlib import Path
base=Path(__file__).resolve().parent
far='--far' in sys.argv
log=base/'reports/ugreen_session.txt'
def report(x):log.write_text(str(x),encoding='utf8')
root=tk.Tk();root.title('AirTouch  |  UGREEN 手势测试');root.geometry('830x405+360+160');root.configure(bg='#132035');root.attributes('-topmost',True)
def label(size,color):
 l=tk.Label(root,font=('Microsoft YaHei UI',size),bg='#132035',fg=color);l.pack(pady=10);return l
top=label(15,'#8fcde5');title=label(30,'#ffbc50');hint=label(16,'white');status=label(13,'#92dfba')
top['text']='AirTouch   /   独立测试    ·    Esc 结束'
title['text']='正在准备 UGREEN 摄像头'
hint['text']='每轮只做一次动作，之后放松手。无需刻意收无名指。'
root.update();root.lift();root.focus_force();report('opening')
cam=tr=out=None
try:
 from src.camera import LatestFrameCamera,FixedTimelinePacer
 from src.config import load_config,PROJECT_ROOT
 from src.hand_tracker import HandTracker
 cfg=load_config();cfg.camera.width=1280;cfg.camera.height=720
 tr=HandTracker(cfg.tracker,base_dir=PROJECT_ROOT);cam=LatestFrameCamera(cfg.camera);cam.start()
 path=base/'reports'/time.strftime(('ugreen_far_' if far else 'ugreen_')+'%Y%m%d_%H%M%S.jsonl')
 out=path.open('w',encoding='utf8')
 groups=[('down','自然张掌下挥'),('pinch','捏合一次再松开'),('two','双指下划唤出菜单'),('three','食指、中指、无名指伸出下划'),('left','向左拨一次'),('rest','自然抬手再放松，不发指令')]
 trials=[(k,n,i+1,'日常距离') for k,n in groups for i in range(4)]+[(k,n,i+1,'靠后坐，手离镜头远些') for k,n in groups[:4] for i in range(2)]
 if far:
  trials=[(k,n,i+1,'远距 · 保持坐姿') for k,n in groups for i in range(2)]
  hint['text']='张掌正对镜头，后移到掌长约 45–58 px。动作时自然即可。'
 start=None;seq=-1;last=-1;closed=False;pace=FixedTimelinePacer(24)
 def begin(e=None):
  global start
  if start is None and seq>=0:start=time.monotonic()+3
 def close(e=None):
  global closed
  closed=True
 root.bind('<space>',begin);root.bind('<Escape>',close);root.protocol('WM_DELETE_WINDOW',close)
 title.bind('<Button-1>',begin)
 while not closed:
  root.update();now=time.monotonic()
  if not pace.should_run(now):time.sleep(.004);continue
  p=cam.get_latest(seq,.02)
  if p is None:continue
  seq=p.seq;t=tr.process(p.frame_bgr,p.timestamp_ms);h=t.target_hand
  status['text']=f'{p.width} × {p.height}     '+(('检测到手  '+h.handedness) if h else '未检测到手')+'     ·    仅保存关键点，不录像'
  if h:status['text']=f'掌长  {h.palm_scale_px:.0f} px     ·     {h.handedness}     ·     仅保存关键点'
  if start is None:
   if last==-1:report('ready '+str(path));last=-2
   title['text']='按空格或点击这里开始';continue
  elapsed=now-start
  if elapsed<0:title['text']='准备  '+str(1+int(-elapsed));continue
  j=int(elapsed/3.5)
  if j>=len(trials):break
  k,n,i,dist=trials[j];dt=elapsed-j*3.5
  if j!=last:
   out.flush();report(f'{j+1}/{len(trials)} {k} {path}');last=j
  top['text']=f'{j+1} / {len(trials)}     ·    {dist}    ·    第 {i} 次'
  title['text']=n if dt<2.65 else '放松，准备下一次'
  hint['text']='请做一次，保持自然手型' if dt<2.65 else ('下一项    '+trials[j+1][1] if j+1<len(trials) else '即将结束')
  row=dict(j=j,k=k,dt=round(dt,3),ts=p.timestamp_ms,id=int(t.track_id or 0),hand=h.handedness if h else '',eff=t.effective_handedness,score=float(h.handedness_score) if h else 0,swap=bool(t.hand_swapped),unc=bool(t.identity_uncertain),deb=bool(t.handedness_debouncing),infer=float(t.infer_ms),px=h.landmarks_px.round(3).tolist() if h else None,world=h.world_landmarks.round(6).tolist() if h and h.world_landmarks is not None else None)
  print(json.dumps(row),file=out)
 report(('cancelled ' if closed else 'done ')+str(path))
except BaseException:report(traceback.format_exc())
finally:
 root.destroy()
 if out:out.close()
 if cam:cam.stop()
 if tr:tr.close()
