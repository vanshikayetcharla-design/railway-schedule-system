"""Ready-made situations for the "Smart schedule" tab.

data/sample_schedules.csv holds situations: which trains, the weather, the day, an
optional track work section, and which trains leave late. This script runs each one
exactly as the app does and prints the numbers the app shows, so you can type a
situation into the app and check that you see the same result.

There is no "recorded answer" for a schedule (our sample history has no record of
what a controller did). So instead of comparing with history, the script checks that
the railway rules hold in every run:
  - no train overtakes another between two stations
  - trains on the same section stay at least 6 minutes apart
  - the priority plan is never worse than first come, first served
  - the summary numbers add up exactly to the train-by-train table

Run:  python -m railway.check_schedules          all situations, short table
      python -m railway.check_schedules 1        full details for situation 1
"""

import sys
from pathlib import Path

import pandas as pd

from .model import DelayModel
from .network import HEADWAY_MIN, N_SEGMENTS, STATIONS
from .scheduler import compare

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_schedules.csv"
STATION_INDEX = {s["name"]: i for i, s in enumerate(STATIONS)}


def minutes(m: float) -> str:
    """150 -> '2 h 30 min' (same wording as the app)."""
    m = round(m)
    return f"{m} min" if m < 100 else f"{m // 60} h {m % 60} min"


def read_row(row) -> dict:
    """Turn one line of the CSV into the inputs the scheduler needs."""
    shift = "morning" if row.trains.lower().startswith("morning") else "evening"
    track = None if row.track_work_on == "none" else STATION_INDEX[row.track_work_on.split(" to ")[0]]
    delays = {}
    if row.delays != "none":
        for part in row.delays.split(";"):
            train, value = part.split("=")
            delays[train.strip()] = float(value)
    return {"shift": shift, "origin_delays": delays, "weather": row.weather, "day": row.day,
            "track_work_seg": track}


def rules_hold(result: dict) -> bool:
    """Check order and gap on every section, the totals, and that the plan is not worse."""
    tolerance = 0.15   # times are rounded to 0.1 minute
    for run in ("fcfs", "plan"):
        trains = result[run]["trains"]
        for seg in range(N_SEGMENTS):
            on_section = sorted((t["dep"][seg], t["arr"][seg + 1]) for t in trains)
            for (dep_a, arr_a), (dep_b, arr_b) in zip(on_section, on_section[1:]):
                if dep_b - dep_a < HEADWAY_MIN - tolerance or arr_b - arr_a < HEADWAY_MIN - tolerance:
                    return False
    # the summary numbers must add up exactly to the train-by-train table
    for run, column in (("fcfs", "fcfs_delay"), ("plan", "plan_delay")):
        if result[run]["summary"]["total_delay"] != sum(e[column] for e in result["effects"]):
            return False
    return result["plan"]["summary"]["weighted_delay"] <= result["fcfs"]["summary"]["weighted_delay"]


def describe(row, result: dict) -> None:
    """Print everything the app shows for one situation."""
    before, after = result["fcfs"]["summary"], result["plan"]["summary"]
    print(f"\nSituation {row.case}: {row.situation}")
    print(f"  Type into the app:  Trains = {row.trains} | Weather = {row.weather} | Day = {row.day} | "
          f"Track work on = {row.track_work_on} | Late trains: {row.delays}")
    for label, s in (("First come, first served", before), ("Priority plan", after)):
        print(f"  {label:25s} total delay {minutes(s['total_delay'])}, on time {s['on_time']} of {s['trains']}, "
              f"worst {minutes(s['worst_delay'])}, weighted {s['weighted_delay']} points")
    if result["suggestions"]:
        print("  Suggested changes:")
        for i, sg in enumerate(result["suggestions"], 1):
            print(f"    {i}. {sg['text']}")
    else:
        print("  Suggested changes: none (no changes needed)")
    print("  Minutes late at the last station (first come, first served -> priority plan):")
    for e in result["effects"]:
        print(f"    {e['no']} {e['name']:22s} {e['fcfs_delay']:4d} -> {e['plan_delay']:4d}")
    print(f"  Railway rules respected: {'yes' if rules_hold(result) else 'NO'}")


if __name__ == "__main__":
    model = DelayModel()
    rows = pd.read_csv(SAMPLE_PATH, keep_default_na=False)
    wanted = [int(a) for a in sys.argv[1:] if a.isdigit()]
    table, all_ok = [], True
    for row in rows.itertuples():
        result = compare(model, **read_row(row))
        ok = rules_hold(result)
        all_ok = all_ok and ok
        if row.case in wanted:
            describe(row, result)
        before, after = result["fcfs"]["summary"], result["plan"]["summary"]
        table.append({
            "case": row.case, "situation": row.situation,
            "first come, first served": minutes(before["total_delay"]),
            "priority plan": minutes(after["total_delay"]),
            "on time": f"{before['on_time']} -> {after['on_time']} of {after['trains']}",
            "worst delay": f"{minutes(before['worst_delay'])} -> {minutes(after['worst_delay'])}",
            "suggestions": len(result["suggestions"]),
            "rules ok": "yes" if ok else "NO",
        })
    if not wanted:
        print(pd.DataFrame(table).to_string(index=False))
        print(f"\n{len(table)} situations. Railway rules respected in all of them: {'yes' if all_ok else 'NO'}")
        print("For full details of one situation:  python -m railway.check_schedules 1")
