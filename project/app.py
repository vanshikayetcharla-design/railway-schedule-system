"""RailSamay - web app for railway delay prediction and smart scheduling.

Run:  python app.py      then open http://localhost:5000
"""

import os
from datetime import date

from flask import Flask, jsonify, render_template, request

from railway.generate_data import DAYS, PEAK_HOURS, WEATHER_TYPES, ensure_dataset
from railway.model import DelayModel
from railway.network import (N_SEGMENTS, SEGMENT_KM, SHIFTS, STATIONS, TRAIN_TYPES,
                             build_timetable, fmt_time, trains_in_shift)
from railway.scheduler import compare

app = Flask(__name__)
app.json.sort_keys = False

print("Loading data and model (the first start trains the model, about 10 seconds) ...")
DATA = ensure_dataset()
MODEL = DelayModel()
TIMETABLE = build_timetable()
MAX_DELAY = 300   # input check: nobody should type a delay of 5000 minutes

SPECIAL_MESSAGE = (
    "Special case: an accident, breakdown or signal failure cannot be predicted from past "
    "patterns, so the model does not guess. Please follow control-room announcements. "
    "In our sample data such events added about {avg} minutes on average."
)


class BadInput(ValueError):
    pass


@app.errorhandler(BadInput)
def bad_input(err):
    return jsonify({"error": str(err)}), 400


def _choice(body, key, allowed, label):
    value = body.get(key)
    if value not in allowed:
        raise BadInput(f"Please choose a valid {label}.")
    return value


def _delay(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise BadInput(f"{label} must be a number of minutes.")
    if number != number or number < 0 or number > MAX_DELAY:
        raise BadInput(f"{label} must be between 0 and {MAX_DELAY} minutes.")
    return number


def _segment(value, label, allow_none=False):
    if allow_none and value in (None, "", "none"):
        return None
    try:
        seg = int(value)
    except (TypeError, ValueError):
        raise BadInput(f"Please choose a valid {label}.")
    if not 0 <= seg < N_SEGMENTS:
        raise BadInput(f"Please choose a valid {label}.")
    return seg


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/api/meta")
def meta():
    """Everything the page needs to fill its dropdowns."""
    trains = []
    for t in TIMETABLE.values():
        trains.append({
            "no": t["no"], "name": t["name"], "type": t["type"],
            "shift": next(k for k in SHIFTS if t in trains_in_shift(k)),
            "stops": t["stops"],
            "sched_arr": [fmt_time(v) for v in t["sched_arr"]],
            "sched_dep": [fmt_time(v) for v in t["sched_dep"]],
        })
    return jsonify({
        "stations": STATIONS,
        "segment_km": SEGMENT_KM,
        "trains": trains,
        "train_types": TRAIN_TYPES,
        "weather": WEATHER_TYPES,
        "days": DAYS,
        "today": DAYS[date.today().weekday()],
        "shifts": {k: v["label"] for k, v in SHIFTS.items()},
        "max_delay": MAX_DELAY,
    })


@app.post("/api/predict")
def predict():
    body = request.get_json(silent=True) or {}
    train_no = _choice(body, "train", TIMETABLE, "train")
    from_idx = _segment(body.get("from"), "station")
    delay = _delay(body.get("delay"), "Current delay")
    weather = _choice(body, "weather", WEATHER_TYPES, "weather")
    day = _choice(body, "day", DAYS, "day")
    track_work = bool(body.get("track_work"))
    t = TIMETABLE[train_no]
    here, nxt = STATIONS[from_idx], STATIONS[from_idx + 1]

    if body.get("special"):
        return jsonify({
            "special": True,
            "message": SPECIAL_MESSAGE.format(avg=int(MODEL.metrics["special_avg_extra_min"])),
        })

    result = MODEL.forecast(train_no, from_idx, delay, weather, day,
                            track_work_segs={from_idx} if track_work else ())
    n = result["next"]
    late = (f"about {n['delay']} min late (likely between {n['low']} and {n['high']} min)"
            if n["delay"] > 0 else "on time")
    final = result["stops"][-1]
    result.update({
        "special": False,
        "train": {"no": t["no"], "name": t["name"], "type": t["type"]},
        "from": here["name"],
        "clock": fmt_time(t["sched_dep"][from_idx] + delay),
        "message": (f"{t['no']} {t['name']} is expected at {n['station']} around {n['expected']}, "
                    f"{late}. Scheduled time is {n['scheduled']}."),
        "final_message": (f"At {final['station']} (last stop) it is expected around {final['expected']}, "
                          f"about {final['delay']} min late."),
    })
    return jsonify(result)


@app.post("/api/schedule")
def schedule():
    body = request.get_json(silent=True) or {}
    shift = _choice(body, "shift", SHIFTS, "shift")
    weather = _choice(body, "weather", WEATHER_TYPES, "weather")
    day = _choice(body, "day", DAYS, "day")
    track_seg = _segment(body.get("track_work_seg"), "track work section", allow_none=True)
    allowed = {t["no"] for t in trains_in_shift(shift)}
    delays = {}
    for no, value in (body.get("delays") or {}).items():
        if no not in allowed:
            raise BadInput(f"Train {no} does not run in this shift.")
        d = _delay(value, f"Delay for {no}")
        if d > 0:
            delays[no] = d
    return jsonify(compare(MODEL, shift, delays, weather, day, track_seg))


@app.get("/api/model")
def model_info():
    """Model scores plus a small sample of the data, for the 'Model and data' tab."""
    sample = DATA.sample(12, random_state=3).sort_values(["date", "train_no"])
    special = DATA[DATA.special_case == 1].head(4)
    return jsonify({
        **MODEL.metrics,
        "peak_hours": sorted(PEAK_HOURS),
        "sample_rows": sample.to_dict(orient="records"),
        "special_rows": special.to_dict(orient="records"),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=port, debug=False)
