"""Compare C1 confirmation thresholds after observed stance entry; no OS input."""
import csv
from pathlib import Path
from dataclasses import replace
from src.airtouch.pinch import PinchDetector, PinchGeometry, PinchState
from src.config import load_config

def replay(rows,start,stop,cfg,latency=0):
    det=PinchDetector(cfg,arm_override="C")
    det.set_os_double_click_time_ms(500)
    det.state=PinchState.PRE_PINCH
    det._locked_pos=(100.,100.)
    det._pre_freeze_start_ms=int(rows[start]["capture_ms"])
    hits=[]
    for i in range(start+1,stop):
        r=rows[i]
        if r["hand_ok"]!="1" or r["arm_c_state"]=="hover" or r["live_level"]!="live_full":
            break
        def f(k):return float(r[k])
        t=int(r["capture_ms"])
        g=PinchGeometry(f("d48"),f("d45"),f("t_lat"),f("thumb_perp"),f("ang_deg"),f("thumb_straight"),
            bool(int(r["has_depth"])),f("d48_3d"),f("thumb_lx"),f("thumb_ly"),f("thumb_lz"),f("thumb_abd_3d"))
        result=det.update(None,f("L_px"),(100.,100.),t,None,geom=g,hand_xy=(f("hand_cx"),f("hand_cy")))
        if result.clicked:
            if result.click_index==1:det.note_click1_dispatched(t+latency)
            hits.append((result.click_index,i))

    return hits

def compare(path,latency=0):
    rows=list(csv.DictReader(path.open(encoding="utf-8-sig")))
    starts=[i for i,r in enumerate(rows) if r["arm_c_state"]=="pre_pinch" and rows[i-1]["arm_c_state"]!="pre_pinch"]
    base=load_config().airtouch
    groups=[(40,35),(30,30),(25,25),(20,20)]
    table=[]
    for a,b in zip(starts,starts[1:]+[len(rows)]):
        real=[(int(rows[i]["click_index"]),i) for i in range(a,b) if rows[i]["clicked"]=="1"]
        sims=[replay(rows,a,b,replace(base,pinch_confirm_ms=t1,dclick_confirm_ms=t2),latency) for t1,t2 in groups]
        table.append([rows[a]["t_sec"],real,*sims])
    return table

if __name__=="__main__":
    path=Path("reports/airtouch_rec_20261220_164941.csv")
    for latency in (0,30,50,70):
        data=compare(path,latency)
        print(latency,[(sum(k==1 for c in col for k,i in c),sum(k==2 for c in col for k,i in c)) for col in list(zip(*data))[1:]])
        if latency==30:
            for line in data:
                if line[1]!=line[2] or len(line[3])!=len(line[1]):print(*line[:4])
            with path.with_name("timing_comparison_164941.csv").open("w",newline="") as out:
                csv.writer(out).writerows([["entry_sec","actual","40_35","30_30","25_25","20_20"],*data])
