"""Offline A/B/C/D replay for Phase 2 Click #2 rebound & Group D entry reopen_3d trial.

Groups:
  A: 30/30 ms quick-tap + pair 0.31/0.33 (baseline regular 2-frame double-click)
  B: A + Click #1 single-frame rebound (quick_rebound=True)
  C: B + Click #2 single-frame rebound (dclick_rebound=True, entry reopen_3d=0.42)
  D: C + entry-only PINCHED -> DOUBLE_CLICK_WINDOW reopen_3d=0.35 (rebound releases stay 0.42)
  D-ref: offline sensitivity reference with entry-only reopen_3d=0.32

Evaluates all 6 historical datasets under:
  1. Capture-time & compare_rebound convention (Click #1 anchored at t1 + c1_lag, Click #2 at t2)
  2. Asymmetric pre-dispatch OS-window stress test (Click #1 anchored at t1, Click #2 verified via
     is_click2_within_window(t2 + c2_extra_lag)).
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

from src.airtouch.pinch import PinchDetector, PinchGeometry, PinchState
from src.config import AirTouchConfig, load_config

DATASETS = [
    "airtouch_rec_20261220_164941.csv",
    "airtouch_rec_20261220_165737.csv",
    "airtouch_rec_20261220_170238.csv",
    "airtouch_rec_20261220_171108.csv",
    "airtouch_rec_20261220_173046.csv",
    "airtouch_rec_20261220_174328.csv",
    "airtouch_noclick_20261220_025907.csv",
]


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if path.name.startswith("airtouch_noclick_"):
        for r in rows:
            r.setdefault("live_level", "live_full")
            r["capture_ms"] = str(round(float(r["t_sec"]) * 1000.0))
            r["has_depth"] = r.get("has_3d", "0")
    return rows


def replay_episode(
    rows: list[dict[str, str]],
    start: int,
    stop: int,
    cfg: AirTouchConfig,
    *,
    c1_lag_ms: int = 0,
    c2_extra_lag_ms: int = 0,
    check_predispatch_os_window: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay one stance episode starting from observed PRE_PINCH entry.

    Allows the single live terminal frame (first transition to arm_c_state=='hover',
    e.g., where double_click:rebound returns HOVER on its firing frame) to be evaluated,
    then stops immediately so frames are NEVER borrowed from subsequent hover/episodes.

    Returns (dispatched_events, aborted_click2_events).
    """
    det = PinchDetector(cfg, arm_override="C")
    det.set_os_double_click_time_ms(500)
    det.state = PinchState.PRE_PINCH
    det._locked_pos = (100.0, 100.0)
    det._pre_freeze_start_ms = int(rows[start]["capture_ms"])

    events: list[dict[str, Any]] = []
    aborted: list[dict[str, Any]] = []
    last_tap_ms: int | None = None

    for i in range(start + 1, stop):
        r = rows[i]
        if r["hand_ok"] != "1" or r["live_level"] != "live_full":
            break
        is_terminal_hover = r["arm_c_state"] == "hover"
        if is_terminal_hover and i > start + 1 and rows[i - 1]["arm_c_state"] == "hover":
            break

        def f(k: str) -> float:
            return float(r[k])

        t = int(r["capture_ms"])
        g = PinchGeometry(
            f("d48"),
            f("d45"),
            f("t_lat"),
            f("thumb_perp"),
            f("ang_deg"),
            f("thumb_straight"),
            bool(int(r["has_depth"])),
            f("d48_3d"),
            f("thumb_lx"),
            f("thumb_ly"),
            f("thumb_lz"),
            f("thumb_abd_3d"),
        )
        prev_dclick_tap = det._dclick_tap
        res = det.update(None, f("L_px"), (100.0, 100.0), t, None, geom=g, hand_xy=(f("hand_cx"), f("hand_cy")))
        if prev_dclick_tap is not None:
            last_tap_ms = prev_dclick_tap[0]
        elif det._dclick_tap is not None:
            last_tap_ms = det._dclick_tap[0]

        if res.clicked:
            if res.click_index == 1:
                det.note_click1_dispatched(t + c1_lag_ms)
                events.append(
                    {
                        "ep_start": start,
                        "row": i,
                        "t_sec": float(r["t_sec"]),
                        "cap_ms": t,
                        "click_index": 1,
                        "reason": res.stance_reason,
                        "gap_ms": 0,
                        "rebound_extra_ms": 0,
                    }
                )
            elif res.click_index == 2:
                dispatch_t = t + c2_extra_lag_ms
                if check_predispatch_os_window and not det.is_click2_within_window(dispatch_t):
                    aborted.append(
                        {
                            "ep_start": start,
                            "row": i,
                            "t_sec": float(r["t_sec"]),
                            "cap_ms": t,
                            "dispatch_ms": dispatch_t,
                            "reason": res.stance_reason,
                            "gap_cap_ms": res.dclick_gap_ms,
                            "gap_dispatch_ms": (dispatch_t - det._click1_ts_ms)
                            if det._click1_ts_ms is not None
                            else -1,
                        }
                    )
                    det.reset()
                    break
                extra_ms = (
                    (t - last_tap_ms)
                    if (res.stance_reason == "double_click:rebound" and last_tap_ms is not None)
                    else 0
                )
                events.append(
                    {
                        "ep_start": start,
                        "row": i,
                        "t_sec": float(r["t_sec"]),
                        "cap_ms": t,
                        "click_index": 2,
                        "reason": res.stance_reason,
                        "gap_ms": res.dclick_gap_ms,
                        "rebound_extra_ms": extra_ms,
                    }
                )

        # Exit immediately after evaluating the single terminal hover frame (no cross-event borrowing)
        if is_terminal_hover:
            break
    return events, aborted


def run_group(
    rows: list[dict[str, str]],
    cfg: AirTouchConfig,
    *,
    c1_lag_ms: int = 0,
    c2_extra_lag_ms: int = 0,
    check_predispatch_os_window: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    starts = [
        i
        for i, r in enumerate(rows)
        if r["arm_c_state"] == "pre_pinch" and (i == 0 or rows[i - 1]["arm_c_state"] != "pre_pinch")
    ]
    all_events: list[dict[str, Any]] = []
    all_aborted: list[dict[str, Any]] = []
    for a, b in zip(starts, starts[1:] + [len(rows)]):
        ev, ab = replay_episode(
            rows,
            a,
            b,
            cfg,
            c1_lag_ms=c1_lag_ms,
            c2_extra_lag_ms=c2_extra_lag_ms,
            check_predispatch_os_window=check_predispatch_os_window,
        )
        all_events.extend(ev)
        all_aborted.extend(ab)
    return all_events, all_aborted


def main() -> None:
    base = load_config().airtouch
    groups = {
        "A (30/30 regular)": replace(
            base,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
            quick_rebound=False,
            dclick_rebound=False,
            dclick_entry_reopen_3d_ratio=0.0,
        ),
        "B (A + C1 rebound)": replace(
            base,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
            quick_rebound=True,
            dclick_rebound=False,
            dclick_entry_reopen_3d_ratio=0.0,
        ),
        "C (B + C2 reb, 0.42)": replace(
            base,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
            quick_rebound=True,
            dclick_rebound=True,
            dclick_entry_reopen_3d_ratio=0.0,
        ),
        "D (C + entry 0.35)": replace(
            base,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
            quick_rebound=True,
            dclick_rebound=True,
            dclick_entry_reopen_3d_ratio=0.35,
        ),
        "D-ref (entry 0.32)": replace(
            base,
            pinch_confirm_ms=30,
            dclick_confirm_ms=30,
            dclick_pair_limit=0.33,
            quick_rebound=True,
            dclick_rebound=True,
            dclick_entry_reopen_3d_ratio=0.32,
        ),
    }

    reports_dir = Path("reports")
    print("=== 1. STEADY-STATE CAPTURE-TIME & LAG SWEEP (c1_lag in 0/30/50/70 ms, c2_extra=0) ===")
    totals_lag0 = {g: [0, 0] for g in groups}
    for name in DATASETS:
        rows = load_rows(reports_dir / name)
        print(f"\n[{name}] ({len(rows)} rows)")
        for gname, gcfg in groups.items():
            parts = []
            for lag in (0, 30, 50, 70):
                ev, ab = run_group(rows, gcfg, c1_lag_ms=lag, c2_extra_lag_ms=0)
                c1 = sum(1 for e in ev if e["click_index"] == 1)
                c2 = sum(1 for e in ev if e["click_index"] == 2)
                c2_reb = sum(1 for e in ev if e["reason"] == "double_click:rebound")
                if lag == 0 and not name.startswith("airtouch_noclick_"):
                    totals_lag0[gname][0] += c1
                    totals_lag0[gname][1] += c2
                parts.append(f"lag={lag:2d}: C1={c1:2d} C2={c2:2d}(reb={c2_reb}) ab={len(ab)}")
            print(f"  {gname:22s} | " + " | ".join(parts))

    print("\n=== 2. 5-SESSION REAL-DATA TOTALS (lag=0, excluding noclick) ===")
    for gname, (tc1, tc2) in totals_lag0.items():
        print(f"  {gname:22s}: total C1={tc1:3d} | total C2={tc2:3d}")

    print("\n=== 3. EVENT-BY-EVENT DIFF (GROUP D vs GROUP C at lag=0) ===")
    for name in DATASETS:
        rows = load_rows(reports_dir / name)
        ev_c, _ = run_group(rows, groups["C (B + C2 reb, 0.42)"], c1_lag_ms=0, c2_extra_lag_ms=0)
        ev_d, _ = run_group(rows, groups["D (C + entry 0.35)"], c1_lag_ms=0, c2_extra_lag_ms=0)
        set_c = {(e["ep_start"], e["click_index"]) for e in ev_c}
        set_d = {(e["ep_start"], e["click_index"]) for e in ev_d}
        d_added = [e for e in ev_d if (e["ep_start"], e["click_index"]) not in set_c]
        d_lost = [e for e in ev_c if (e["ep_start"], e["click_index"]) not in set_d]
        if d_added or d_lost:
            print(f"\n[{name}] D vs C: +{len(d_added)} / -{len(d_lost)}")
            for e in d_added:
                print(
                    f"  +D row={e['row']} t={e['t_sec']:.3f}s idx={e['click_index']} "
                    f"rsn={e['reason']} gap={e['gap_ms']}ms"
                )
            for e in d_lost:
                print(f"  -D LOST row={e['row']} t={e['t_sec']:.3f}s idx={e['click_index']} rsn={e['reason']}")


if __name__ == "__main__":
    main()
