import numpy as np
import pytest
from src.airtouch.rehearsal import Clip, Trial, load_clip, replay
from src.config import load_config
from tests.test_phase2_double_click import _obs,_lm_open_2d,_world_hand_d48,_make_airtouch_hand
from test_palm_scroll import frame


def sequence(right=False,double=False):
    xy=(320.,280.)
    values=[(.75,.015,.06)]*2+[(None,.085,.075)]*4+[(.22,.03,.155),(.18,.03,.155)]
    if double:
        values += [(.56,.04,.115),(.22,.03,.155),(.18,.03,.155)]
    for i,(ratio,x,y) in enumerate(values):
        w=_world_hand_d48(thumb_x_m=x,thumb_y_m=y,thumb_z_m=.005)
        if right:
            w[10:13,1]=[.12,.145,.17]
        lm=_lm_open_2d(xy) if ratio is None else _make_airtouch_hand(xy,pinch_ratio=ratio)
        yield _obs(i*42,lm,w)


@pytest.mark.parametrize("label,events", [("single",["left"]),("double",["left","second"]),("right",["right"]),("up",["up"]),("down",["down"]),("idle",[])])
def test_roundtrip(tmp_path,label,events):
    cfg=load_config().airtouch
    clip=Clip(tmp_path,label,cfg,500)
    trial=Trial(cfg,500)
    if label in ("up","down","idle"):
        obs=[frame(i*42,y*(-1 if label=="up" else 1)) for i,y in enumerate([0]*5+[.18,.44,.76])]
    else:
        obs=sequence(label=="right",label=="double")
    for o in obs:
        clip.add(o,label=="idle")
        trial.step(o,label=="idle")
    clip.finish()
    meta,frames=load_clip(clip.path)
    assert trial.events==replay(meta,frames)
    assert [k for _,k in trial.events]==events


def test_incomplete(tmp_path):
    c=Clip(tmp_path,"up",load_config().airtouch,500)
    c.add(frame(0))
    c.file.close()
    with pytest.raises(ValueError):
        load_clip(c.path)


def test_lab_without_camera_or_input(tmp_path,monkeypatch):
    import scroll_preview as lab
    from unittest.mock import MagicMock
    from types import SimpleNamespace
    import csv
    from gesture_lab import compare
    monkeypatch.setattr(lab,"PROJECT_ROOT",tmp_path)
    for cls in ("LatestFrameCamera","HandTracker","SAOMenuVisibilityMonitor","FixedTimelinePacer","SingleInstanceGuard"):
        monkeypatch.setattr(lab,cls,MagicMock())
    lab.SAOMenuVisibilityMonitor.return_value.is_visible.return_value=False
    monkeypatch.setattr(lab.cv2,"imshow",MagicMock())
    monkeypatch.setattr(lab.cv2,"getWindowProperty",lambda *a:1)
    monkeypatch.setattr(lab.cv2,"destroyAllWindows",MagicMock())
    monkeypatch.setattr(lab.cv2,"waitKey",MagicMock(side_effect=[ord("3")]+[-1]*7+[32,113]))
    obs=list(sequence(True))+[frame(336)]
    lab.LatestFrameCamera.return_value.get_latest.side_effect=[
        SimpleNamespace(seq=i,timestamp_ms=o.timestamp_ms,frame_bgr=np.zeros((480,640,3),np.uint8),
                        width=640,height=480,capture_ns=10**20) for i,o in enumerate(obs)]
    lab.HandTracker.return_value.process.side_effect=[
        SimpleNamespace(target_hand=o,track_id=1,effective_handedness="Right",
                        hand_swapped=False,identity_uncertain=False,handedness_debouncing=False) for o in obs]
    lab.main(lab=True)
    folder=tmp_path/"reports"/"gestures"
    compare(folder)
    rows=list(csv.DictReader((folder/"comparison.csv").read_text("utf-8-sig").splitlines()))
    assert len(rows)==27 and rows[0]["events_ms"].startswith("right@")


def test_directional_replay(tmp_path):
    from gesture_lab import compare
    from tests.test_palm_switch import _make_palm_hand
    for direction,label in [(1,"enable"),(-1,"disable"),(0,"return_only")]:
        clip=Clip(tmp_path,label,load_config().airtouch,500)
        for i,a in enumerate([65,65,65,45,25,5,25,45,65]):
            clip.add(_obs(i*40,_make_palm_hand(tilt_deg=a*direction),None))
        clip.finish()
        events=replay(*load_clip(clip.path))
        assert [k for _,k in events]==([label] if direction else [])
    compare(tmp_path)
    assert len((tmp_path/"palm_comparison.csv").read_text().splitlines())==82
