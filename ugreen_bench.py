"""UGREEN DirectShow benchmark. Keep only aggregate counts, never images."""
import time,cv2,psutil,json,threading,os
from pathlib import Path
import numpy as np
from src.config import load_config,PROJECT_ROOT
from src.hand_tracker import HandTracker
from benchmark_camera_fps import decode_fourcc

def run(w,h,fmt,tracker,cfg):
 cap=cv2.VideoCapture(cfg.camera.index,cv2.CAP_DSHOW)
 try:
  if not cap.isOpened(): raise RuntimeError("camera unavailable")
  cap.set(cv2.CAP_PROP_BUFFERSIZE,1)

  cap.set(3,w);cap.set(4,h);cap.set(5,30)
  if fmt:cap.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*fmt))
  actual=[int(cap.get(3)),int(cap.get(4)),decode_fourcc(cap.get(6)),round(cap.get(5),1)]
  frames=[];latest=[];stop=threading.Event()
  def capture():
   while not stop.is_set():
    ok,img=cap.read()
    if ok:
     t=time.perf_counter();latest[:]=[(t,img)];frames.append(t)
    else:time.sleep(.005)
  worker=threading.Thread(target=capture);worker.start()
  try:
   start=time.perf_counter();warm=start+1.6;end=warm+6
   last=due=0;proc=psutil.Process();samples=[];cpu=False
   while time.perf_counter()<end:
    now=time.perf_counter()
    if now>=warm and not cpu:proc.cpu_percent();cpu=True
    if not latest or latest[0][0]==last or now<due:time.sleep(.001);continue
    last,img=latest[0];due=max(due+1/24,now) if due else now+1/24
    t=time.perf_counter();res=tracker.process(img,int(last*1000));finish=time.perf_counter()
    if t>=warm:samples.append([(finish-t)*1000,(finish-last)*1000,int(res.target_hand is not None)])
   pct=proc.cpu_percent()/os.cpu_count()
   raw=[t for t in frames if t>=warm]
   row=dict(request=[w,h,fmt],actual=actual,raw=round((len(raw)-1)/(raw[-1]-raw[0]),2) if len(raw)>1 else 0,infer_fps=round(len(samples)/6,1),cpu=round(pct,2))
   if samples:
    a=np.array(samples);row.update(infer_ms=np.percentile(a[:,0],[50,95]).round(2).tolist(),read_to_result_ms=np.percentile(a[:,1],[50,95]).round(2).tolist(),hands=int(a[:,2].sum()))
   return row
  finally:stop.set();worker.join()
 finally:cap.release()
if __name__=='__main__':
 cfg=load_config();tr=HandTracker(cfg.tracker,base_dir=PROJECT_ROOT)
 try:
  cases=[(w,h,fmt) for w,h in [(640,480),(1280,720),(1920,1080)] for fmt in (None,'MJPG')]
  with open('reports/ugreen_repeat_'+time.strftime('%Y%m%d_%H%M%S')+'.jsonl','x') as out:
   for w,h,fmt in cases:
    row=run(w,h,fmt,tr,cfg);print(json.dumps(row),file=out,flush=True)
 finally:tr.close()

