"""The railway we model: one route, its stations, the sample trains, and the timetable.

Everything here is SAMPLE data made for the hackathon demo. Station names and
approximate distances follow the Visakhapatnam - Vijayawada main line, but the
trains and their timings are invented. They are not the official timetable.

All clock times in this project are "minutes after midnight" (so 06:30 is 390).
"""

import math
from functools import lru_cache

# --------------------------------------------------------------------------
# Route: 10 stations (the problem statement asks for one route, 5 to 10 stations)
# --------------------------------------------------------------------------
STATIONS = [
    {"code": "VSKP", "name": "Visakhapatnam", "km": 0},
    {"code": "DVD", "name": "Duvvada", "km": 17},
    {"code": "AKP", "name": "Anakapalle", "km": 33},
    {"code": "TUNI", "name": "Tuni", "km": 97},
    {"code": "ANV", "name": "Annavaram", "km": 113},
    {"code": "SLO", "name": "Samalkot", "km": 151},
    {"code": "RJY", "name": "Rajahmundry", "km": 201},
    {"code": "TDD", "name": "Tadepalligudem", "km": 243},
    {"code": "EE", "name": "Eluru", "km": 291},
    {"code": "BZA", "name": "Vijayawada", "km": 350},
]
N_STATIONS = len(STATIONS)
N_SEGMENTS = N_STATIONS - 1
CODES = [s["code"] for s in STATIONS]
SEGMENT_KM = [STATIONS[i + 1]["km"] - STATIONS[i]["km"] for i in range(N_SEGMENTS)]
MAJOR_STATIONS = {"VSKP", "RJY", "BZA"}

# --------------------------------------------------------------------------
# Train types. "weight" is how much one minute of delay counts in scheduling:
# a superfast train's minute counts 3x a passenger train's minute.
# --------------------------------------------------------------------------
TRAIN_TYPES = {
    "Superfast": {"speed_kmph": 90, "weight": 3},
    "Express": {"speed_kmph": 72, "weight": 2},
    "Passenger": {"speed_kmph": 52, "weight": 1},
}

HEADWAY_MIN = 6        # minimum gap between two trains on the same section
TIMETABLE_BUFFER = 1.08  # timetable allows 8% more than the fastest possible run
MAX_HOLD_MIN = 25      # the scheduler avoids holding any train longer than this

_EXPRESS_STOPS = ["VSKP", "AKP", "TUNI", "SLO", "RJY", "TDD", "EE", "BZA"]

# (number, name, type, departure from Visakhapatnam, stations where it stops)
TRAIN_DEFS = [
    ("PS301", "Morning Passenger", "Passenger", "05:40", CODES),
    ("EX201", "Coastal Express", "Express", "06:10", _EXPRESS_STOPS),
    ("SF101", "Kalinga Superfast", "Superfast", "06:50", ["VSKP", "RJY", "BZA"]),
    ("EX202", "Delta Express", "Express", "08:00", _EXPRESS_STOPS + ["ANV"]),
    ("PS302", "Coastal MEMU", "Passenger", "09:15", CODES),
    ("SF102", "Krishna Superfast", "Superfast", "10:10", ["VSKP", "SLO", "RJY", "BZA"]),
    ("EX203", "Simhachalam Express", "Express", "12:30", _EXPRESS_STOPS + ["DVD"]),
    ("SF103", "Dolphin Superfast", "Superfast", "14:45", ["VSKP", "RJY", "EE", "BZA"]),
    ("PS303", "Evening Passenger", "Passenger", "15:20", CODES),
    ("EX204", "Araku Link Express", "Express", "17:10", _EXPRESS_STOPS),
    ("SF104", "Night Superfast", "Superfast", "19:30", ["VSKP", "AKP", "RJY", "BZA"]),
    ("EX205", "Night Express", "Express", "21:15", _EXPRESS_STOPS + ["ANV"]),
]

SHIFTS = {
    "morning": {"label": "Morning trains (before noon)", "from": 0, "to": 12 * 60},
    "evening": {"label": "Afternoon and night trains", "from": 12 * 60, "to": 24 * 60},
}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def fmt_time(minutes: float) -> str:
    """390 -> '06:30'. Times past midnight wrap around (1500 -> '01:00')."""
    total = int(round(minutes)) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


def min_run(train_type: str, seg: int) -> float:
    """Fastest possible running time (minutes) for a section."""
    return SEGMENT_KM[seg] / TRAIN_TYPES[train_type]["speed_kmph"] * 60


def min_dwell(stops_here: bool, code: str) -> int:
    """Shortest halt needed at a station (0 if the train does not stop)."""
    if not stops_here:
        return 0
    return 2 if code in MAJOR_STATIONS else 1


def planned_dwell(stops_here: bool, code: str) -> int:
    """Halt written into the timetable."""
    if not stops_here:
        return 0
    return 5 if code in MAJOR_STATIONS else 2


# --------------------------------------------------------------------------
# Dispatcher: decides the order in which trains enter ONE section
# --------------------------------------------------------------------------
def dispatch_segment(ready, travel, weights, policy="fcfs", headway=HEADWAY_MIN, max_hold=MAX_HOLD_MIN):
    """Send trains through one section of track (station A -> station B).

    Trains cannot overtake between stations, so the order they enter is the
    order they come out. Two trains must be at least `headway` minutes apart.

    ready[k]   earliest time train k can leave station A
    travel[k]  running time of train k if nothing is in its way
    weights[k] importance of train k (bigger = more important)
    policy     "fcfs"     - whoever is ready first goes first
               "priority" - start from fcfs, then swap neighbours whenever the
                            swap lowers the total weighted arrival time

    Returns (order, entry, arrive): entry[k] is when train k leaves A and
    arrive[k] is when it reaches B.
    """
    n = len(ready)

    def run(order):
        entry, arrive = [0.0] * n, [0.0] * n
        last_entry = last_arrive = -1e9
        for k in order:
            e = max(ready[k], last_entry + headway)
            a = max(e + travel[k], last_arrive + headway)
            entry[k], arrive[k] = e, a
            last_entry, last_arrive = e, a
        return entry, arrive

    def cost(order):
        entry, arrive = run(order)
        total = 0.0
        for k in range(n):
            total += weights[k] * arrive[k]
            # strongly discourage very long holds, so no train is "sacrificed"
            total += 4 * max(0.0, entry[k] - ready[k] - max_hold)
        return total

    order = sorted(range(n), key=lambda k: (ready[k], -weights[k]))
    if policy == "priority":
        best = cost(order)
        improved = True
        while improved:
            improved = False
            for j in range(n - 1):
                trial = order[:]
                trial[j], trial[j + 1] = trial[j + 1], trial[j]
                c = cost(trial)
                if c < best - 1e-6:
                    order, best, improved = trial, c, True
    entry, arrive = run(order)
    return order, entry, arrive


# --------------------------------------------------------------------------
# Timetable
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def build_timetable():
    """Build the planned timetable for all sample trains.

    We run the dispatcher with no delays. Where a fast train would catch a slow
    one, the dispatcher makes the slow train wait at a station - that becomes a
    planned overtake in the timetable, exactly like on a real railway.

    Returns a dict: train number -> train record with
      sched_arr[i], sched_dep[i]  planned times at station i
      stops[i]                    True if the train halts at station i
      min_run[i]                  fastest run on section i -> i+1
      min_dwell[i]                shortest halt at station i
      slack[i]                    spare minutes in the plan for section i
    """
    trains = []
    for no, name, ttype, dep, stop_codes in TRAIN_DEFS:
        stops = [c in stop_codes for c in CODES]
        trains.append({
            "no": no, "name": name, "type": ttype,
            "weight": TRAIN_TYPES[ttype]["weight"],
            "stops": stops,
            "min_run": [min_run(ttype, s) for s in range(N_SEGMENTS)],
            "min_dwell": [min_dwell(stops[i], CODES[i]) for i in range(N_STATIONS)],
            "sched_arr": [0] * N_STATIONS,
            "sched_dep": [0] * N_STATIONS,
        })
        trains[-1]["sched_arr"][0] = trains[-1]["sched_dep"][0] = to_minutes(dep)

    weights = [t["weight"] for t in trains]
    for seg in range(N_SEGMENTS):
        ready, travel = [], []
        for t in trains:
            if seg == 0:
                ready.append(t["sched_dep"][0])
            else:
                ready.append(t["sched_arr"][seg] + planned_dwell(t["stops"][seg], CODES[seg]))
            travel.append(math.ceil(t["min_run"][seg] * TIMETABLE_BUFFER))
        _, entry, arrive = dispatch_segment(ready, travel, weights, policy="priority")
        for k, t in enumerate(trains):
            t["sched_dep"][seg] = int(entry[k])
            t["sched_arr"][seg + 1] = int(math.ceil(arrive[k]))
    for t in trains:
        t["sched_dep"][-1] = t["sched_arr"][-1]
        # Spare time on each section = planned time - fastest possible time.
        slack = []
        for seg in range(N_SEGMENTS):
            start = t["sched_dep"][0] if seg == 0 else t["sched_arr"][seg] + t["min_dwell"][seg]
            slack.append(round(t["sched_arr"][seg + 1] - start - t["min_run"][seg], 1))
        t["slack"] = slack
    return {t["no"]: t for t in trains}


def trains_in_shift(shift: str):
    tt = build_timetable()
    window = SHIFTS[shift]
    return [t for t in tt.values() if window["from"] <= t["sched_dep"][0] < window["to"]]


if __name__ == "__main__":
    for t in build_timetable().values():
        print(f"\n{t['no']} {t['name']} ({t['type']})")
        for i, s in enumerate(STATIONS):
            halt = t["sched_dep"][i] - t["sched_arr"][i]
            mark = "stop" if t["stops"][i] else ("wait" if halt else "pass")
            print(f"  {s['code']:5s} arr {fmt_time(t['sched_arr'][i])}  dep {fmt_time(t['sched_dep'][i])}  {mark:4s}"
                  + (f"  slack {t['slack'][i]}" if i < N_SEGMENTS else ""))
