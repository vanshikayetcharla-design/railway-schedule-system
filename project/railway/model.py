"""The delay prediction model.

Question it answers:  "How late will this train be at the NEXT station?"

Inputs (features):
  delay_prev_min  how late the train is at the previous station
  hour            time of day
  weather         Clear / Rain / Heavy Rain / Fog / Storm / Heat
  day_of_week
  train_type      Superfast / Express / Passenger
  segment_km      length of the section
  slack_min       spare minutes the timetable has on this section
  track_work      1 if there is a speed restriction on the section

Run:  python -m railway.model      (trains, compares models, saves the best one)
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .generate_data import DAYS, PEAK_HOURS, WEATHER_TYPES, ensure_dataset
from .network import CODES, N_SEGMENTS, SEGMENT_KM, STATIONS, build_timetable, fmt_time

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_PATH = MODEL_DIR / "delay_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

NUMERIC = ["delay_prev_min", "hour", "segment_km", "slack_min", "track_work"]
CATEGORICAL = ["weather", "day_of_week", "train_type"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "delay_next_min"

FEATURE_LABELS = {
    "delay_prev_min": "Delay at previous station",
    "hour": "Time of day",
    "segment_km": "Section length",
    "slack_min": "Timetable buffer",
    "track_work": "Track work",
    "weather": "Weather",
    "day_of_week": "Day of week",
    "train_type": "Train type",
}


def _pipeline(regressor) -> Pipeline:
    encode = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder="passthrough",
    )
    return Pipeline([("encode", encode), ("model", regressor)])


def _scores(y_true, y_pred) -> dict:
    err = np.abs(np.asarray(y_true) - np.asarray(y_pred))
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 3),
        "within_5_min_pct": round(float((err <= 5).mean() * 100), 1),
    }


RANGE_BINS = [0, 3, 10, 25, 60]          # predicted delay (minutes) -> size group
BAD_WEATHER = {"Fog", "Storm", "Heavy Rain"}


def _range_key(pred: float, weather: str) -> str:
    size = int(np.searchsorted(RANGE_BINS, pred, side="right")) - 1
    return f"{size}|{'bad' if weather in BAD_WEATHER else 'ok'}"


def _fit_ranges(pred, actual, weather) -> dict:
    """10th and 90th percentile of (actual - predicted) for each group."""
    err = pd.DataFrame({
        "err": actual - pred,
        "key": [_range_key(p, w) for p, w in zip(pred, weather)],
    })
    ranges = {"default": [float(err.err.quantile(0.10)), float(err.err.quantile(0.90))]}
    for key, group in err.groupby("key"):
        if len(group) >= 40:           # too few examples -> fall back to the default
            ranges[key] = [float(group.err.quantile(0.10)), float(group.err.quantile(0.90))]
    return ranges


def _apply_ranges(ranges, pred, weather):
    offs = np.array([ranges.get(_range_key(p, w), ranges["default"]) for p, w in zip(pred, weather)])
    return np.maximum(0, pred + offs[:, 0]), pred + offs[:, 1]


def split_by_day(normal: pd.DataFrame) -> dict:
    """Split the rows into train / validation / test by whole DAYS (70% / 15% / 15%).

    Split by date, not by row: all trains of one day share the same weather,
    so a whole day must sit on one side of the split or the test would be too easy.
    """
    dates = np.array(sorted(normal.date.unique()))
    rng = np.random.default_rng(7)
    rng.shuffle(dates)
    n_train, n_val = int(len(dates) * 0.70), int(len(dates) * 0.15)
    return {
        "train": normal[normal.date.isin(dates[:n_train])],
        "val": normal[normal.date.isin(dates[n_train:n_train + n_val])],
        "test": normal[normal.date.isin(dates[n_train + n_val:])],
    }


def train(verbose: bool = True) -> dict:
    """Train and compare models, save the best one, return the metrics."""
    df = ensure_dataset()
    special = df[df.special_case == 1]
    normal = df[df.special_case == 0].copy()   # accidents etc. stay outside the model

    part = split_by_day(normal)
    X = {k: v[FEATURES] for k, v in part.items()}
    y = {k: v[TARGET] for k, v in part.items()}

    candidates = {
        "Linear Regression": _pipeline(LinearRegression()),
        "Random Forest": _pipeline(RandomForestRegressor(
            n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=0)),
        "Gradient Boosting": _pipeline(HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, random_state=0)),
    }

    # The simplest possible guess: "the delay will stay exactly the same".
    # A model is only useful if it beats this.
    results = [{
        "name": "No model (delay stays the same)",
        "val": _scores(y["val"], X["val"].delay_prev_min),
        "test": _scores(y["test"], X["test"].delay_prev_min),
    }]
    fitted = {}
    for name, pipe in candidates.items():
        pipe.fit(X["train"], y["train"])
        fitted[name] = pipe
        results.append({
            "name": name,
            "val": _scores(y["val"], pipe.predict(X["val"])),
            "test": _scores(y["test"], pipe.predict(X["test"])),
        })
        if verbose:
            print(f"{name:20s} validation MAE {results[-1]['val']['mae']:.2f} min")

    # Choose on the validation days; report on the untouched test days.
    best_name = min(candidates, key=lambda n: next(r for r in results if r["name"] == n)["val"]["mae"])
    best = fitted[best_name]

    # Range: "we are about 80% sure the delay will be between LOW and HIGH".
    # We look at how wrong the model was on the validation days, separately for
    # small / medium / large predictions and for good / bad weather, and use
    # the 10th and 90th percentile of those errors as the range.
    val_pred = np.maximum(0, best.predict(X["val"]))
    ranges = _fit_ranges(val_pred, y["val"].to_numpy(), X["val"].weather.to_numpy())
    test_pred = np.maximum(0, best.predict(X["test"]))
    lo_t, hi_t = _apply_ranges(ranges, test_pred, X["test"].weather.to_numpy())
    coverage = float(((y["test"] >= np.floor(lo_t)) & (y["test"] <= np.ceil(hi_t))).mean() * 100)

    # Which inputs matter most? Shuffle one input at a time and see how much worse the model gets.
    sample = part["val"].sample(min(4000, len(part["val"])), random_state=0)
    imp = permutation_importance(best, sample[FEATURES], sample[TARGET], n_repeats=5,
                                 random_state=0, scoring="neg_mean_absolute_error")
    importance = sorted(
        [{"feature": f, "label": FEATURE_LABELS[f], "mae_increase": round(float(max(0, m)), 2)}
         for f, m in zip(FEATURES, imp.importances_mean)],
        key=lambda r: -r["mae_increase"],
    )

    added = normal.delay_next_min - normal.delay_prev_min
    by_weather = added.groupby(normal.weather).agg(["mean", "count"])
    metrics = {
        "best_model": best_name,
        "results": results,
        "range_coverage_pct": round(coverage, 1),
        "importance": importance,
        "rows_total": int(len(df)),
        "rows_used": int(len(normal)),
        "rows_special": int(len(special)),
        "special_reasons": {k: int(v) for k, v in special.special_reason.value_counts().items()},
        "special_avg_extra_min": round(float((special.delay_next_min - special.delay_prev_min).mean()), 0),
        "split_rows": {k: int(len(v)) for k, v in part.items()},
        "days": int(df.date.nunique()),
        "added_by_weather": [
            {"weather": w, "avg_added_min": round(float(by_weather.loc[w, "mean"]), 2),
             "rows": int(by_weather.loc[w, "count"])}
            for w in sorted(by_weather.index, key=lambda w: -by_weather.loc[w, "mean"])
        ],
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"main": best, "ranges": ranges, "name": best_name}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    if verbose:
        test = next(r for r in results if r["name"] == best_name)["test"]
        print(f"\nBest model: {best_name}")
        print(f"Test days:  MAE {test['mae']} min, R2 {test['r2']}, within 5 min {test['within_5_min_pct']}%")
        print(f"80% range covers {metrics['range_coverage_pct']}% of test rows")
        print(f"Saved to {MODEL_PATH}")
    return metrics


class DelayModel:
    """Loads the saved model and answers prediction questions for the app."""

    def __init__(self):
        if not MODEL_PATH.exists() or not METRICS_PATH.exists():
            train(verbose=False)
        bundle = joblib.load(MODEL_PATH)
        self.main, self.ranges = bundle["main"], bundle["ranges"]
        self.name = bundle["name"]
        self.metrics = json.loads(METRICS_PATH.read_text())
        self.timetable = build_timetable()

    # ---- building input rows -------------------------------------------
    def feature_row(self, train_no, seg, delay_prev, weather, day, track_work, clock=None) -> dict:
        t = self.timetable[train_no]
        if clock is None:
            clock = t["sched_dep"][seg] + delay_prev
        return {
            "delay_prev_min": float(delay_prev),
            "hour": int(clock // 60) % 24,
            "segment_km": SEGMENT_KM[seg],
            "slack_min": t["slack"][seg],
            "track_work": int(bool(track_work)),
            "weather": weather,
            "day_of_week": day,
            "train_type": t["type"],
        }

    def predict_rows(self, rows):
        """rows: list of feature dicts -> expected delay (minutes) for each row."""
        X = pd.DataFrame(rows)[FEATURES]
        return np.maximum(0, self.main.predict(X))

    def range_offsets(self, pred: float, weather: str):
        """(how far below, how far above) the prediction the real delay usually lands."""
        lo, hi = self.ranges.get(_range_key(pred, weather), self.ranges["default"])
        return min(lo, 0.0), max(hi, 0.0)

    # ---- one section, with a plain-language explanation ------------------
    def explain(self, row: dict, pred: float) -> list:
        """Split the prediction into simple reasons.

        Method: change one input back to "normal" and see how the prediction
        moves. E.g. the effect of fog = prediction with fog - prediction with
        clear weather. Whatever is left over is the time won back (or lost)
        in ordinary running.
        """
        normal = [
            ("weather", "Clear", f"{row['weather']} weather"),
            ("track_work", 0, "Track work on this section"),
            ("hour", 13, "Busy time of day"),
            ("day_of_week", "Wednesday", f"{row['day_of_week']} crowd"),
        ]
        variants, labels = [], []
        for key, value, label in normal:
            if row[key] != value and not (key == "hour" and row["hour"] not in PEAK_HOURS):
                variants.append({**row, key: value})
                labels.append(label)
        reasons = [{"label": "Already late at the previous station", "minutes": round(row["delay_prev_min"], 1)}]
        used = 0.0
        if variants:
            base = self.predict_rows(variants)
            for label, b in zip(labels, base):
                effect = float(pred - b)
                if abs(effect) >= 0.5:
                    reasons.append({"label": label, "minutes": round(effect, 1)})
                    used += effect
        rest = pred - row["delay_prev_min"] - used
        if abs(rest) >= 0.5:
            label = "Time made up using timetable buffer" if rest < 0 else "Usual small running delays"
            reasons.append({"label": label, "minutes": round(float(rest), 1)})
        return [r for r in reasons if abs(r["minutes"]) >= 0.5]

    # ---- the whole remaining journey --------------------------------------
    def forecast(self, train_no, from_idx, delay_now, weather, day, track_work_segs=()) -> dict:
        """Predict the delay at every station after `from_idx`.

        The prediction for one station becomes the "delay at previous station"
        for the next one. The range gets wider the further ahead we look.
        """
        t = self.timetable[train_no]
        exp = float(delay_now)
        var_lo = var_hi = 0.0
        stops, first_row, first_pred = [], None, 0.0
        for seg in range(from_idx, N_SEGMENTS):
            row = self.feature_row(train_no, seg, exp, weather, day, seg in track_work_segs)
            exp = float(self.predict_rows([row])[0])
            if seg == from_idx:
                first_row, first_pred = row, exp
            # Errors of several sections add up like independent errors do:
            # the squares add, so the range grows roughly with the square root.
            off_lo, off_hi = self.range_offsets(exp, weather)
            var_lo += off_lo ** 2
            var_hi += off_hi ** 2
            lo, hi = max(0.0, exp - var_lo ** 0.5), exp + var_hi ** 0.5
            sched = t["sched_arr"][seg + 1]
            stops.append({
                "station": STATIONS[seg + 1]["name"], "code": CODES[seg + 1],
                "halts": bool(t["stops"][seg + 1]),
                "scheduled": fmt_time(sched),
                "expected": fmt_time(sched + exp),
                "delay": round(exp), "low": int(np.floor(lo)), "high": int(np.ceil(hi)),
            })
        return {
            "next": stops[0],
            "stops": stops,
            "reasons": self.explain(first_row, first_pred),
            "inputs": first_row,
            "peak_hour": first_row["hour"] in PEAK_HOURS,
        }


if __name__ == "__main__":
    train()
