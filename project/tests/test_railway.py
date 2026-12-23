"""Checks that the main pieces behave sensibly.  Run:  python -m unittest -v"""

import unittest

from railway.generate_data import WEATHER_TYPES, generate
from railway.model import DelayModel
from railway.network import (HEADWAY_MIN, N_SEGMENTS, N_STATIONS, build_timetable, dispatch_segment,
                             trains_in_shift)
from railway.scheduler import compare, simulate

MODEL = DelayModel()   # trains the model first if it has not been trained yet


def gaps_ok(times_per_train, seg):
    """True if trains keep their order and the headway on section `seg`."""
    runs = sorted((t["dep"][seg], t["arr"][seg + 1]) for t in times_per_train)
    return all(b[0] - a[0] >= HEADWAY_MIN - 1e-6 and b[1] - a[1] >= HEADWAY_MIN - 1e-6
               for a, b in zip(runs, runs[1:]))


class TimetableTest(unittest.TestCase):
    def test_times_move_forward(self):
        for t in build_timetable().values():
            for i in range(N_STATIONS):
                self.assertGreaterEqual(t["sched_dep"][i], t["sched_arr"][i])
            for seg in range(N_SEGMENTS):
                self.assertGreater(t["sched_arr"][seg + 1], t["sched_dep"][seg])
                self.assertGreaterEqual(t["slack"][seg], 0)

    def test_timetable_has_no_conflicts(self):
        trains = [{"dep": t["sched_dep"], "arr": t["sched_arr"]} for t in build_timetable().values()]
        for seg in range(N_SEGMENTS):
            self.assertTrue(gaps_ok(trains, seg), f"conflict on section {seg}")


class DispatchTest(unittest.TestCase):
    def test_fcfs_keeps_arrival_order(self):
        order, entry, arrive = dispatch_segment([0, 2], [60, 30], [1, 3], policy="fcfs")
        self.assertEqual(order, [0, 1])
        self.assertEqual(arrive[1], arrive[0] + HEADWAY_MIN)   # fast train stuck behind the slow one

    def test_priority_lets_the_fast_train_pass(self):
        order, entry, arrive = dispatch_segment([0, 2], [60, 30], [1, 3], policy="priority")
        self.assertEqual(order, [1, 0])
        self.assertEqual(arrive[1], 32)

    def test_priority_does_not_hold_for_a_far_away_train(self):
        order, _, _ = dispatch_segment([0, 90], [60, 30], [1, 3], policy="priority")
        self.assertEqual(order, [0, 1])


class DataTest(unittest.TestCase):
    def test_sample_data_shape(self):
        df = generate(days=20, seed=1)
        self.assertEqual(len(df), 20 * len(build_timetable()) * N_SEGMENTS)
        self.assertTrue((df.delay_prev_min >= 0).all() and (df.delay_next_min >= 0).all())
        self.assertTrue(set(df.weather) <= set(WEATHER_TYPES))
        self.assertTrue(((df.special_case == 1) == (df.special_reason != "")).all())


class ModelTest(unittest.TestCase):
    def predict(self, delay, weather, work=False):
        row = MODEL.feature_row("EX201", 2, delay, weather, "Wednesday", work)
        return float(MODEL.predict_rows([row])[0])

    def test_later_now_means_later_next(self):
        self.assertGreater(self.predict(40, "Clear"), self.predict(5, "Clear") + 20)

    def test_bad_weather_and_track_work_add_delay(self):
        self.assertGreater(self.predict(10, "Storm"), self.predict(10, "Clear") + 3)
        self.assertGreater(self.predict(10, "Clear", work=True), self.predict(10, "Clear") + 1)

    def test_model_beats_the_simple_guess(self):
        results = {r["name"]: r["test"]["mae"] for r in MODEL.metrics["results"]}
        self.assertLess(results[MODEL.metrics["best_model"]], results["No model (delay stays the same)"])

    def test_forecast_covers_the_rest_of_the_route(self):
        f = MODEL.forecast("SF101", 2, 20, "Fog", "Monday")
        self.assertEqual(len(f["stops"]), N_SEGMENTS - 2)
        for s in f["stops"]:
            self.assertLessEqual(s["low"], s["delay"])
            self.assertGreaterEqual(s["high"], s["delay"])
        widths = [s["high"] - s["low"] for s in f["stops"]]
        self.assertGreater(widths[-1], widths[0])      # less sure further ahead
        self.assertAlmostEqual(sum(r["minutes"] for r in f["reasons"]), f["next"]["delay"], delta=1.5)


class SchedulerTest(unittest.TestCase):
    def test_no_train_overtakes_between_stations(self):
        trains = trains_in_shift("morning")
        for policy in ("fcfs", "priority"):
            sim = simulate(MODEL, trains, {"PS301": 35, "EX201": 20}, "Rain", "Friday", 3, policy)
            runs = [{"dep": sim["dep"][k], "arr": sim["arr"][k]} for k in range(len(trains))]
            for seg in range(N_SEGMENTS):
                self.assertTrue(gaps_ok(runs, seg), f"{policy}: conflict on section {seg}")

    def test_late_passenger_train_gets_suggestions(self):
        r = compare(MODEL, "morning", {"PS301": 35}, "Clear", "Wednesday")
        self.assertTrue(r["improved"])
        self.assertLess(r["plan"]["summary"]["weighted_delay"], r["fcfs"]["summary"]["weighted_delay"])
        self.assertTrue(any(s["hold_train"] == "PS301" for s in r["suggestions"]))

    def test_normal_day_needs_no_changes(self):
        r = compare(MODEL, "morning", {}, "Clear", "Wednesday")
        self.assertEqual(r["suggestions"], [])
        self.assertLessEqual(r["fcfs"]["summary"]["worst_delay"], 5)

    def test_plan_is_never_worse(self):
        for delays in ({"SF101": 60}, {"EX202": 15, "PS302": 50}, {"PS301": 120}):
            for weather in ("Clear", "Fog", "Storm"):
                r = compare(MODEL, "morning", delays, weather, "Sunday", 4)
                self.assertLessEqual(r["plan"]["summary"]["weighted_delay"], r["fcfs"]["summary"]["weighted_delay"])


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from app import app
        cls.client = app.test_client()

    def post(self, path, **body):
        return self.client.post(path, json=body)

    def test_pages_load(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(len(self.client.get("/api/meta").get_json()["stations"]), N_STATIONS)
        self.assertIn("best_model", self.client.get("/api/model").get_json())

    def test_predict(self):
        r = self.post("/api/predict", train="SF101", **{"from": 2}, delay=20, weather="Fog", day="Monday")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Tuni", r.get_json()["message"])

    def test_wrong_inputs_are_rejected(self):
        base = {"train": "SF101", "from": 2, "delay": 20, "weather": "Fog", "day": "Monday"}
        for change in ({"delay": 5000}, {"delay": -1}, {"delay": "abc"}, {"train": "NOPE"},
                       {"from": 9}, {"weather": "Snow"}, {"day": "Someday"}):
            r = self.post("/api/predict", **{**base, **change})
            self.assertEqual(r.status_code, 400, change)
            self.assertIn("error", r.get_json())

    def test_special_case_gives_no_number(self):
        r = self.post("/api/predict", train="SF101", **{"from": 2}, delay=20, weather="Fog",
                      day="Monday", special=True).get_json()
        self.assertTrue(r["special"])
        self.assertNotIn("stops", r)

    def test_schedule(self):
        r = self.post("/api/schedule", shift="morning", weather="Clear", day="Wednesday",
                      track_work_seg="none", delays={"PS301": 35})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.get_json()["plan"]["trains"]), 6)
        bad = self.post("/api/schedule", shift="morning", weather="Clear", day="Wednesday", delays={"EX204": 10})
        self.assertEqual(bad.status_code, 400)


if __name__ == "__main__":
    unittest.main()
