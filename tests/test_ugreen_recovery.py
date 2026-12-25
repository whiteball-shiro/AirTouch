import numpy as np
from route_c.recovery_guard import RecoveryGuard

def sample(g,t,y,w,track=1):
    p=np.zeros((21,2))
    p[0]=[0,w]
    p[9]=[100,y]
    g.observe(t,track,p)

def test_drift_and_swipe():
    g=RecoveryGuard()
    sample(g,0,0,0)
    sample(g,80,10,10)
    assert not g.accept('DOWN',80)
    assert g.accept('CONFIRM',80)
    sample(g,140,90,5)
    assert g.accept('DOWN',140)
    assert not g.accept('CONFIRM',140)
    g.swipe(140)
    assert not g.accept('DOWN',160)
    assert g.accept('LEFT',160)
    assert not g.accept('DOWN',1150)
    assert g.accept('DOWN',1161)

def test_missing_track_cannot_carry_old_motion():
    g=RecoveryGuard()
    sample(g,10,0,0)
    sample(g,50,100,100)
    assert not g.accept('DOWN',50)
    sample(g,80,0,0,track=2)
    assert len(g.points)==1
    g.observe(100,2,None)
    assert not g.points

from types import SimpleNamespace as NS
from route_c.recovery_guard import PalmFlip,ThreeShadow
from src.state_machine import SwipeState

def test_flip_requires_open_start_and_fixed_wrist():
    f=NS(valid=True,is_open_palm=True,extended_fingers=4,mcp_dy_l=-.8,
         wrist_x_u=10,wrist_y_u=10,scale_l=50,is_pinch=False)
    for shift,dt,ok in [(0,130,True),(40,130,False),(0,300,False)]:
        detector=PalmFlip()
        assert not detector.step(0,1,f)
        end=NS(**vars(f))
        end.wrist_y_u+=shift
        end.mcp_dy_l=.7
        assert detector.step(dt,1,end)==ok

def test_shadow_no_trigger_without_ready_or_on_sideways_motion():
    for dx,ready,ok in [(2,True,True),(40,True,False),(2,False,False)]:
        detector=ThreeShadow()
        p=np.zeros((21,2));p[9]=[0,-50]
        o=NS(timestamp_ms=100,landmarks_px=p,track_id=1,hand_swapped=False,identity_uncertain=False)
        result=NS(state=SwipeState.READY if ready else SwipeState.IDLE,metrics=NS(pose_valid=True),trigger=None)
        assert not detector.step(o,result)
        p[9]=[dx,-5];o.timestamp_ms+=125;result.state=SwipeState.WAIT_RELEASE
        assert detector.step(o,result)==ok
