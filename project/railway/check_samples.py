"""Ready-made inputs for the "Predict delay" tab, with the recorded answer for each one.

data/sample_inputs.csv holds rows taken from TEST days: days the model never saw
while it was learning. Each row gives the values to type into the app and the delay
that was really recorded at the next station. This script runs every row through the
model (exactly what the app does) and prints prediction and recorded value side by side.

The rows are picked at random with a fixed seed, a few for each weather type.
They are NOT hand-picked to make the model look good, so some rows miss.

Run:  python -m railway.check_samples          check the rows in data/sample_inputs.csv
      python -m railway.check_samples --new    pick a fresh set of rows first
"""

import sys
from pathlib import Path

import pandas as pd

from .generate_data import WEATHER_TYPES, ensure_dataset
from .model import DelayModel, split_by_day
from .network import CODES, STATIONS, build_timetable

SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_inputs.csv"
NAME = {s["code"]: s["name"] for s in STATIONS}
CODE = {s["name"]: s["code"] for s in STATIONS}


def make_samples(per_weather: int = 4, seed: int = 2026) -> pd.DataFrame:
    """Pick sample rows from the unseen test days and save them in a friendly layout."""
    df = ensure_dataset()
    test = split_by_day(df[df.special_case == 0])["test"]
    picked = [test[test.weather == w].sample(per_weather, random_state=seed) for w in WEATHER_TYPES]
    picked.append(test[test.track_work == 1].sample(2, random_state=seed))   # two rows with track work
    rows = pd.concat(picked).drop_duplicates()
    timetable = build_timetable()
    out = pd.DataFrame({
        "train": rows.train_no,
        "train_name": [timetable[no]["name"] for no in rows.train_no],
        "train_is_at": rows.from_station.map(NAME),
        "late_now_min": rows.delay_prev_min,
        "weather": rows.weather,
        "day": rows.day_of_week,
        "track_work": rows.track_work.map({0: "no", 1: "yes"}),
        "next_station": rows.to_station.map(NAME),
        "recorded_late_at_next_min": rows.delay_next_min,
        "date": rows.date,
    }).reset_index(drop=True)
    out.insert(0, "case", range(1, len(out) + 1))
    out.to_csv(SAMPLE_PATH, index=False)
    return out


def check(samples: pd.DataFrame) -> pd.DataFrame:
    """Run each sample through the model and compare with the recorded delay."""
    model = DelayModel()
    results = []
    for r in samples.itertuples():
        seg = CODES.index(CODE[r.train_is_at])
        work = {seg} if r.track_work == "yes" else ()
        nxt = model.forecast(r.train, seg, r.late_now_min, r.weather, r.day, work)["next"]
        results.append({
            "case": r.case, "train": r.train, "train is at": r.train_is_at, "late now": r.late_now_min,
            "weather": r.weather, "day": r.day, "track work": r.track_work,
            "app says": nxt["delay"], "likely range": f"{nxt['low']} to {nxt['high']}",
            "recorded": r.recorded_late_at_next_min,
            "off by": abs(nxt["delay"] - r.recorded_late_at_next_min),
            "in range": "yes" if nxt["low"] <= r.recorded_late_at_next_min <= nxt["high"] else "NO",
        })
    return pd.DataFrame(results)


if __name__ == "__main__":
    if "--new" in sys.argv or not SAMPLE_PATH.exists():
        make_samples()
        print(f"Picked fresh sample rows -> {SAMPLE_PATH}\n")
    table = check(pd.read_csv(SAMPLE_PATH, keep_default_na=False))
    print(table.to_string(index=False))
    n = len(table)
    print(f"\n{n} sample rows from days the model never saw")
    print(f"Average error:            {table['off by'].mean():.1f} min")
    print(f"Off by 5 min or less:     {(table['off by'] <= 5).sum()} of {n}")
    print(f"Recorded value in range:  {(table['in range'] == 'yes').sum()} of {n}")
