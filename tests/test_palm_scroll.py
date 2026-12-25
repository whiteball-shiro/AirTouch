from dataclasses import replace
import numpy as np
import pytest
from test_palm_switch import _make_palm_hand, _obs
from src.airtouch.palm_scroll import PalmScroll, ScrollConfig


def frame(t, y=0., x=0., scale=60, back=False, curl=False, **changes):
    p = _make_palm_hand(wrist_xy=(320+scale*x,260+scale*y),scale_l=scale,
                         finger_curl_mask=(False, False, curl, curl))
    w = np.column_stack(((p-p[0])/scale,np.zeros(21)))
    if back:
        w[:,0] *= -1
    return replace(_obs(t,p), world_landmarks=w, **changes)


@pytest.mark.parametrize("scale,back,sign", [(32,True,1),(60,False,-1),(110,True,-1),(45,False,1)])
def test_both_faces_and_distance(scale,back,sign):
    s=PalmScroll()
    path=[0]*5+[.18,.44,.76,.5,.1,0,0,0]
    events=[s.step(frame(i*42,y*sign,scale=scale,back=back)) for i,y in enumerate(path)]
    assert [e for e in events if e] == [-sign*3]


@pytest.mark.parametrize("flags",[dict(hand_swapped=True),dict(identity_uncertain=True),
   dict(track_id=8),dict(handedness_debouncing=True),dict(handedness="Left"),dict(curl=True)])
def test_interrupt(flags):
    s=PalmScroll()
    for i,y in enumerate([0]*5+[.18,.44,.76]):
        assert not s.step(frame(i*42,y,**(flags if i==6 else {})))


def test_axis_conflicts_and_gaps():
    for mode in ("diagonal","horizontal","menu","no_depth","gap","return","jump"):
        s=PalmScroll()
        for i,y in enumerate([0]*5+[.18,.44,.76]):
            x=y if mode in ("diagonal","horizontal") else 0
            t=i*42+(200 if i>=6 and mode=="gap" else 0)
            if mode=="return" and i==6:y=-.14
            if mode=="jump" and i==7:y=2
            obs=frame(t,0 if mode=="horizontal" else y,x)
            if mode=="no_depth":obs.world_landmarks=None
            assert not s.step(obs,blocked=mode=="menu")


def test_repeat_and_inversion():
    s=PalmScroll(ScrollConfig(invert=True,ticks=2))
    path=[0]*5+[.18,.44,.76]+[0]*22+[-.2,-.45,-.8]
    assert [e for i,y in enumerate(path) if (e:=s.step(frame(i*42,y)))]==[2,-2]


def test_wheel_packet_no_desktop():
    from src.airtouch.mouse_action import Win32MouseInjector
    from unittest.mock import MagicMock
    import ctypes
    m=Win32MouseInjector()
    m._user32=MagicMock()
    m._user32.SendInput.return_value=1
    for n in (-3,3):
        assert m.wheel(n).ok
        mi=m._user32.SendInput.call_args.args[1]._obj.union.mi
        assert mi.dwFlags==0x0800 and mi.dx==mi.dy==0
        assert ctypes.c_int32(mi.mouseData).value==120*n
    m._user32.SendInput.return_value=0
    assert not m.wheel(1).ok
    with pytest.raises(ValueError):
        m.wheel(0)


def test_preview_render():
    from scroll_preview import draw
    assert draw(np.zeros((480,640,3),dtype=np.uint8),PalmScroll(),496,0,0).shape==(624,1040,3)
