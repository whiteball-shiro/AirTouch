"""Label and replay one gesture per clip. No input dispatch."""
from pathlib import Path
from itertools import product
import sys
import csv
from src.airtouch.rehearsal import load_clip, replay, EXPECTED, PALM_LABELS, PalmTrial

FOLDER=Path(__file__).resolve().parent/"reports"/"gestures"


def compare(folder):
    trials=[]
    for path in sorted(folder.glob("*.jsonl")):
        try:
            meta,frames=load_clip(path)
        except (ValueError,KeyError,StopIteration,TypeError) as e:
            print("Skipped",path.name,e)
            continue
        trials.append((path,meta,frames))
    if not trials:
        print("No completed attempts in",folder)
        return
    palm=[t for t in trials if t[1]["label"] in PALM_LABELS]
    trials=[t for t in trials if t[1]["label"] not in PALM_LABELS]
    if palm:
        with (folder/"palm_comparison.csv").open("w",newline="",encoding="utf-8-sig") as out:
            writer=csv.writer(out)
            writer.writerow(["attempt","dx","angle","tip","intended","exact","events_ms"])
            for dx,ang,tip in product((.5,.45,.6),(22,19,25),(.62,.54,.7)):
                for path,meta,frames in palm:
                    trial=PalmTrial(dx,ang,tip)
                    for obs,blocked in frames:
                        trial.step(obs,blocked)
                    exact=[k for _,k in trial.events]==EXPECTED[meta["label"]]
                    writer.writerow([path.name,dx,ang,tip,meta["label"],int(exact),
                        " ".join(f"{k}@{t-frames[0][0].timestamp_ms}" for t,k in trial.events)])
        print("Palm attempts:",len(palm),"x 27 -> palm_comparison.csv")
    if not trials:
        return
    rows=[]
    for travel,angle,reopen in product((.68,.55,.82),(155,145,165),(.48,.44,.52)):
        hits=extras=0
        for path,meta,frames in trials:
            expected=EXPECTED[meta["label"]]
            events=replay(meta,frames,travel=travel,angle=angle,reopen=reopen)
            actual=[k for _,k in events]
            hits+=int(actual==expected)
            extras+=max(0,len(actual)-len(expected))
            rows.append([path.name,travel,angle,reopen,meta["label"],int(actual==expected),
                         " ".join(f"{k}@{t-frames[0][0].timestamp_ms}" for t,k in events)])
        print(f"travel={travel} angle={angle} reopen={reopen} exact={hits}/{len(trials)} extra={extras}")
    with (folder/"comparison.csv").open("w",newline="",encoding="utf-8-sig") as out:
        writer=csv.writer(out)
        writer.writerow(["attempt","travel","angle","reopen","intended","exact","events_ms"])
        writer.writerows(rows)


if __name__=="__main__":
    if sys.argv[1:]==["--capture"]:
        from scroll_preview import main
        main(lab=True)
    else:
        compare(FOLDER)
