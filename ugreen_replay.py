"""Offline simultaneous MenuNav + two/three-finger shadow replay, no input injection."""
import sys,json
from pathlib import Path
import numpy as np
from src.config import load_config
from src.state_machine import FrameObservation,SwipeStateMachine,SwipeState
from src.airtouch.controller import AirTouchObservation
from src.airtouch.menunav_gestures import MenuNavGestureRouter,MenuNavGestureConfig
from src.palm_switch import extract_palm_switch_features
from route_c.three_swipe import ThreeSwipe
from route_c.stroke import Stroke

from route_c.recovery_guard import RecoveryGuard,ThreeShadow,PalmFlip
def replay(rows,c,stroke_cls=Stroke,three_cls=ThreeSwipe,filtered=False):
 recovery=RecoveryGuard();shadow=ThreeShadow()
 def machine(cls):return cls(c.gesture,c.state_machine,same_hand_max_jump_scale=c.tracker.same_hand_max_jump_scale,algorithm=c.gesture.pose_algorithm)
 two,three=machine(SwipeStateMachine),machine(three_cls)
 d=None;guard=pinch=0;stats={}
 for r in rows:
  ts=r['ts'];j=r['j']
  x=stats.setdefault(j,dict(k=r['k'],frames=0,scale=[],events=[],valid=[0,0],ranges=[]))
  x['frames']+=1
  px=np.array(r['px']) if r['px'] else None
  if px is not None:x['scale'].append(float(np.linalg.norm(px[0]-px[9])))
  data=dict(timestamp_ms=ts,landmarks_px=px,world_landmarks=np.array(r['world']) if r['world'] else None,handedness=r['hand'],track_id=r['id'],hand_swapped=r['swap'],identity_uncertain=r['unc'],frame_height=720)
  obs=FrameObservation(**data,handedness_score=r['score'])
  a=two.step(obs);b=three.step(obs)
  extra=shadow.step(obs,b) if filtered else False
  for i,g in enumerate((a,b)):
   if g.trigger or (i==1 and extra):x['events'].append((['two','three'][i],r['dt']))
   if g.metrics and g.metrics.pose_valid:x['valid'][i]+=1
  recovery.observe(ts,r["id"],px)
  if (filtered and (extra or b.trigger or b.state in (SwipeState.READY,SwipeState.TRACKING))) or a.trigger or a.state in (SwipeState.READY,SwipeState.TRACKING):
   recovery.swipe(ts)
   d=None;guard=ts+420;pinch=0;continue
  if ts<guard:continue
  if d is None:
   d=MenuNavGestureRouter(gesture_cfg=c.gesture,sm_cfg=c.state_machine,airtouch_cfg=c.airtouch,nav_gesture_cfg=MenuNavGestureConfig(mirror_x=c.airtouch.mirror_x,allow_menucall_toggle=False))
   stroke=stroke_cls();flip=PalmFlip()
  data['handedness']=r['eff'] or r['hand']
  o=AirTouchObservation(**data,frame_width=1280,handedness_debouncing=r['deb'])
  step=d.step(o,menu_visible=True,modifiers_pressed=False,executor_busy=False)
  name=None
  if px is not None and o.handedness in ('Right','') and not(r['swap'] or r['unc'] or r['deb']):
   f=extract_palm_switch_features(px,1280,d.arbiter.palm.cfg,o.world_landmarks)
   name=stroke.observe(ts,r['id'],f)
   if filtered and flip.step(ts,r['id'],f) and not name:name='DOWN'
  else:stroke.interrupt()
  if filtered and name=='DOWN' and not recovery.accept(name,ts):name=None
  if name=='DOWN':pinch=ts+350
  if step.action and step.action.value=='CONFIRM' and ts>pinch:name='CONFIRM'
  if name and (not filtered or name=='DOWN' or recovery.accept(name,ts)):
   x['events'].append(('pinch' if name=='CONFIRM' else name.lower(),r['dt']))
   d=None;guard=ts+420;pinch=0
 return stats

def read(path):return [json.loads(s) for s in Path(path).read_text().splitlines() if s.endswith('}')]
if __name__=='__main__':
 path=Path(sys.argv[1]) if len(sys.argv)>1 else sorted(Path('reports').glob('ugreen_2*.jsonl'))[-1]
 stats=replay(read(path),load_config(),filtered='--filtered' in sys.argv)
 for i,x in stats.items():
  print(i+1,x['k'],len(x['scale']),int(np.median(x['scale'])) if x['scale'] else '-',x['valid'],x['events'])
