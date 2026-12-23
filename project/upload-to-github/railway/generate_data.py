"""Create the sample "historical delay" dataset.

Live railway data is hard to get, so (as the problem statement suggests) we
create realistic sample data. One year of journeys is simulated for every
sample train. For each section of each journey we record how late the train
was at the previous station and how late it reached the next one.

The rules below are based on common sense about why trains run late:
  - a late train stays late, but can win back some time using timetable buffer
  - fog, rain, storms and extreme heat slow trains down
  - busy hours and busy days add small delays
  - track work adds a speed restriction
  - rarely, something unpredictable happens (accident, engine failure ...).
    These rows are flagged special_case = 1 and are kept OUT of the model.

Run:  python -m railway.generate_data
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .network import CODES, N_SEGMENTS, SEGMENT_KM, build_timetable, fmt_time

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "train_delays.csv"

WEATHER_TYPES = ["Clear", "Rain", "Heavy Rain", "Fog", "Storm", "Heat"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# How much longer a run takes in each weather (fraction of the normal run time)
WEATHER_SLOWDOWN = {"Clear": 0.0, "Rain": 0.04, "Heavy Rain": 0.12, "Fog": 0.20, "Storm": 0.35, "Heat": 0.06}

# Chance of each weather by month for coastal Andhra Pradesh (rough, for sample data)
#                 Clear  Rain  Heavy  Fog   Storm Heat
MONTH_WEATHER = {
    1:  [0.70, 0.04, 0.00, 0.26, 0.00, 0.00],
    2:  [0.86, 0.03, 0.00, 0.11, 0.00, 0.00],
    3:  [0.86, 0.04, 0.00, 0.00, 0.00, 0.10],
    4:  [0.64, 0.04, 0.01, 0.00, 0.00, 0.31],
    5:  [0.50, 0.06, 0.02, 0.00, 0.02, 0.40],
    6:  [0.48, 0.30, 0.10, 0.00, 0.01, 0.11],
    7:  [0.45, 0.38, 0.15, 0.00, 0.02, 0.00],
    8:  [0.47, 0.37, 0.14, 0.00, 0.02, 0.00],
    9:  [0.50, 0.34, 0.13, 0.00, 0.03, 0.00],
    10: [0.50, 0.30, 0.13, 0.00, 0.07, 0.00],
    11: [0.60, 0.22, 0.09, 0.03, 0.06, 0.00],
    12: [0.70, 0.07, 0.01, 0.20, 0.02, 0.00],
}

SPECIAL_EVENTS = [  # (reason, shortest delay, longest delay) in minutes
    ("Signal failure", 30, 90),
    ("Engine failure", 60, 180),
    ("Accident or track obstruction", 90, 300),
    ("Cattle run-over", 25, 60),
]
SPECIAL_EVENT_CHANCE = 0.004
PEAK_HOURS = {7, 8, 9, 17, 18, 19}
BUSY_DAYS = {"Friday", "Sunday", "Monday"}


def weather_at(day_weather: str, hour: int) -> str:
    """Fog is only there at night and early morning; heat only in the afternoon."""
    if day_weather == "Fog" and 9 <= hour < 21:
        return "Clear"
    if day_weather == "Heat" and not (11 <= hour < 17):
        return "Clear"
    return day_weather


def generate(days: int = 365, start: date = date(2025, 1, 1), seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timetable = build_timetable()
    rows = []

    for d in range(days):
        today = start + timedelta(days=d)
        day_name = DAYS[today.weekday()]
        day_weather = rng.choice(WEATHER_TYPES, p=MONTH_WEATHER[today.month])
        # About 6% of sections have track work (a speed restriction) on any day
        track_work = rng.random(N_SEGMENTS) < 0.06

        for t in timetable.values():
            # How late does the train start? Usually on time, sometimes not.
            u = rng.random()
            if u < 0.62:
                delay = rng.uniform(0, 2)
            elif u < 0.95:
                delay = rng.exponential(8)
            else:
                delay = rng.exponential(30)  # e.g. the incoming rake arrived late
            delay = float(round(delay))

            for seg in range(N_SEGMENTS):
                prev = delay
                clock = t["sched_dep"][seg] + prev
                hour = int(clock // 60) % 24
                weather = weather_at(day_weather, hour)
                run = t["min_run"][seg]

                # 1. A late train makes up time using the buffer in the timetable
                recovery = min(prev, t["slack"][seg] * rng.uniform(0.6, 1.0))
                # 2. Bad weather stretches the running time
                weather_extra = run * WEATHER_SLOWDOWN[weather] * rng.lognormal(0, 0.35)
                # 3. Busy hours: more trains, more waiting at signals
                busy_extra = rng.exponential(1.6 if hour in PEAK_HOURS else 0.4)
                # 4. Busy days: boarding takes longer at stations where the train stops
                day_extra = rng.uniform(0, 1.6) if (day_name in BUSY_DAYS and t["stops"][seg]) else 0.0
                # 5. Track work: speed restriction
                work_extra = rng.uniform(3, 9) if track_work[seg] else 0.0
                # 6. Ordinary small surprises (a slow signal, a late crossing ...)
                surprise = rng.exponential(6) if rng.random() < 0.08 else 0.0

                nxt = prev - recovery + weather_extra + busy_extra + day_extra + work_extra + surprise
                nxt += rng.normal(0, 0.7)

                # 7. Rare unpredictable events - flagged, and kept outside the model
                special, reason = 0, ""
                if rng.random() < SPECIAL_EVENT_CHANCE:
                    reason, lo, hi = SPECIAL_EVENTS[rng.integers(len(SPECIAL_EVENTS))]
                    nxt += rng.uniform(lo, hi)
                    special = 1

                nxt = float(max(0, round(nxt)))
                rows.append({
                    "date": today.isoformat(),
                    "day_of_week": day_name,
                    "train_no": t["no"],
                    "train_type": t["type"],
                    "from_station": CODES[seg],
                    "to_station": CODES[seg + 1],
                    "segment_km": SEGMENT_KM[seg],
                    "sched_dep": fmt_time(t["sched_dep"][seg]),
                    "hour": hour,
                    "weather": weather,
                    "track_work": int(track_work[seg]),
                    "slack_min": t["slack"][seg],
                    "delay_prev_min": int(prev),
                    "delay_next_min": int(nxt),
                    "special_case": special,
                    "special_reason": reason,
                })
                delay = nxt
    return pd.DataFrame(rows)


def ensure_dataset() -> pd.DataFrame:
    """Load the CSV, creating it first if it does not exist yet."""
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH, keep_default_na=False)


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate()
    df.to_csv(DATA_PATH, index=False)
    normal = df[df.special_case == 0]
    print(f"Wrote {len(df):,} rows to {DATA_PATH}")
    print(f"Special cases flagged: {int(df.special_case.sum())}")
    print(f"Average delay at next station (normal rows): {normal.delay_next_min.mean():.1f} min")
    print(normal.groupby("weather").apply(
        lambda g: (g.delay_next_min - g.delay_prev_min).mean(), include_groups=False
    ).round(2).rename("avg minutes added per section"))
