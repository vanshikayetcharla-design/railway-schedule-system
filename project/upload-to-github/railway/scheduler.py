"""The scheduling "what-if" tool.

A late slow train can block faster trains behind it, because trains cannot
overtake between stations. This module:

  1. simulates the route station by station for a group of trains,
  2. does it twice - once with "first come, first served" and once with the
     priority rule from network.dispatch_segment,
  3. compares the two and turns the differences into plain suggestions like
     "Hold PS301 at Tuni for 8 min and let SF101 go first".

How the two parts work together:
  - the ML model says how each train's own delay will change on a section
    (weather, time of day, track work, buffer ...)
  - the simulator then checks where trains get in each other's way.
"""

from .network import (CODES, HEADWAY_MIN, N_SEGMENTS, N_STATIONS, STATIONS, dispatch_segment,
                      fmt_time, trains_in_shift)

ON_TIME_LIMIT = 5   # a train up to 5 minutes late still counts as "on time"


def simulate(model, trains, origin_delays, weather, day, track_work_seg, policy):
    """Run all `trains` down the route. Returns {train_no: {"arr": [...], "dep": [...], "ready": [...]}}."""
    n = len(trains)
    weights = [t["weight"] for t in trains]
    arr = [[0.0] * N_STATIONS for _ in range(n)]
    dep = [[0.0] * N_STATIONS for _ in range(n)]
    rdy = [[0.0] * N_STATIONS for _ in range(n)]
    orders = []
    for k, t in enumerate(trains):
        arr[k][0] = t["sched_dep"][0] + origin_delays.get(t["no"], 0)

    for seg in range(N_SEGMENTS):
        ready, rows = [], []
        for k, t in enumerate(trains):
            if seg == 0:
                r = arr[k][0]
                delay_here = arr[k][0] - t["sched_dep"][0]
            else:
                # A train never leaves before its timetable time.
                r = max(arr[k][seg] + t["min_dwell"][seg], t["sched_dep"][seg])
                delay_here = max(0.0, arr[k][seg] - t["sched_arr"][seg])
            ready.append(r)
            rows.append(model.feature_row(t["no"], seg, delay_here, weather, day,
                                          seg == track_work_seg, clock=r))
        # ML model: expected delay at the next station if nothing blocks the train
        predicted = model.predict_rows(rows)
        travel = []
        for k, t in enumerate(trains):
            free_arrival = t["sched_arr"][seg + 1] + float(predicted[k])
            travel.append(max(t["min_run"][seg], free_arrival - ready[k]))

        order, entry, arrive = dispatch_segment(ready, travel, weights, policy=policy)
        orders.append(order)
        for k in range(n):
            rdy[k][seg], dep[k][seg], arr[k][seg + 1] = ready[k], entry[k], arrive[k]
    for k in range(n):
        dep[k][-1] = rdy[k][-1] = arr[k][-1]
    return {"arr": arr, "dep": dep, "ready": rdy, "orders": orders}


def _overtakes(trains, sim):
    """Find every place where one train gets ahead of another.

    Returns a set of (station index, held train index, passing train index).
    """
    events = set()
    n = len(trains)
    # order "before" the first section = timetable order at the origin
    prev_rank = {k: r for r, k in enumerate(sorted(range(n), key=lambda k: trains[k]["sched_dep"][0]))}
    for seg, order in enumerate(sim["orders"]):
        rank = {k: r for r, k in enumerate(order)}
        for a in range(n):
            for b in range(n):
                if prev_rank[a] < prev_rank[b] and rank[a] > rank[b]:
                    events.add((seg, a, b))
        prev_rank = rank
    return events


def _summary(trains, sim):
    # Whole minutes, the same numbers the train-by-train table shows, so the
    # totals on screen always add up exactly.
    final = [round(max(0.0, sim["arr"][k][-1] - t["sched_arr"][-1])) for k, t in enumerate(trains)]
    by_type = {}
    for k, t in enumerate(trains):
        by_type.setdefault(t["type"], []).append(final[k])
    return {
        "total_delay": sum(final),
        "weighted_delay": sum(f * t["weight"] for f, t in zip(final, trains)),
        "on_time": sum(1 for f in final if f <= ON_TIME_LIMIT),
        "trains": len(trains),
        "worst_delay": max(final),
        "avg_by_type": {ty: round(sum(v) / len(v), 1) for ty, v in by_type.items()},
    }


def _paths(trains, sim):
    """Per-train times in a shape that is easy for the web page to draw."""
    out = []
    for k, t in enumerate(trains):
        out.append({
            "no": t["no"], "name": t["name"], "type": t["type"],
            "arr": [round(v, 1) for v in sim["arr"][k]],
            "dep": [round(v, 1) for v in sim["dep"][k]],
            "sched_arr": t["sched_arr"], "sched_dep": t["sched_dep"],
            "final_delay": round(max(0.0, sim["arr"][k][-1] - t["sched_arr"][-1])),
        })
    return out


def compare(model, shift, origin_delays, weather, day, track_work_seg=None):
    """Simulate both policies and build the suggestions."""
    trains = trains_in_shift(shift)
    fcfs = simulate(model, trains, origin_delays, weather, day, track_work_seg, "fcfs")
    plan = simulate(model, trains, origin_delays, weather, day, track_work_seg, "priority")
    s_fcfs, s_plan = _summary(trains, fcfs), _summary(trains, plan)

    suggestions = []
    improved = s_plan["weighted_delay"] < s_fcfs["weighted_delay"]
    if improved:
        normal = _overtakes(trains, fcfs)
        # group by (station, held train): one hold can let several trains pass
        holds = {}
        for seg, a, b in sorted(_overtakes(trains, plan) - normal):
            holds.setdefault((seg, a), []).append(b)
        for (seg, a), passing in holds.items():
            held = trains[a]
            # work in whole minutes so the sentence agrees with the clock times it shows
            hold = round(plan["dep"][a][seg]) - round(plan["ready"][a][seg])
            if hold < 1:
                continue
            passing.sort(key=lambda b: plan["dep"][b][seg])
            names = " and ".join(f"{trains[b]['no']} {trains[b]['name']}" for b in passing)
            suggestions.append({
                "station": STATIONS[seg]["name"], "code": CODES[seg],
                "hold_train": held["no"], "hold_name": held["name"], "hold_type": held["type"],
                "pass_trains": [{"no": trains[b]["no"], "name": trains[b]["name"], "type": trains[b]["type"]}
                                for b in passing],
                "hold_min": hold,
                "ready_at": fmt_time(plan["ready"][a][seg]),
                "depart_at": fmt_time(plan["dep"][a][seg]),
                "text": (f"At {STATIONS[seg]['name']}, hold {held['no']} {held['name']} for about "
                         f"{hold} min (leave at {fmt_time(plan['dep'][a][seg])} instead of "
                         f"{fmt_time(plan['ready'][a][seg])}) and let {names} go first."),
            })
    else:
        plan, s_plan = fcfs, s_fcfs   # never recommend something that is not better

    effects = []
    for k, t in enumerate(trains):
        before = round(max(0.0, fcfs["arr"][k][-1] - t["sched_arr"][-1]))
        after = round(max(0.0, plan["arr"][k][-1] - t["sched_arr"][-1]))
        effects.append({"no": t["no"], "name": t["name"], "type": t["type"],
                        "origin_delay": origin_delays.get(t["no"], 0),
                        "scheduled_arrival": fmt_time(t["sched_arr"][-1]),
                        "fcfs_delay": before, "plan_delay": after, "change": after - before})

    return {
        "improved": improved,
        "headway_min": HEADWAY_MIN,
        "stations": STATIONS,
        "fcfs": {"summary": s_fcfs, "trains": _paths(trains, fcfs)},
        "plan": {"summary": s_plan, "trains": _paths(trains, plan)},
        "suggestions": suggestions,
        "effects": effects,
    }
