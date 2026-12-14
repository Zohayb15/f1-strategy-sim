"""Offline tests for f1sim.forecast, on synthetic practice sessions and races.

``make_practice`` builds practice sessions whose long runs follow the tyre
model exactly (plus noise): out-lap, race-pace laps, in-lap, with the fuel
burnt since the start of each run at the assumed race burn. The previous
year's race and the race itself come from ``tests.test_tyres.make_race``
(20 s pit loss, 5 s start loss).
"""

import io
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from f1sim.data import Race
from f1sim.forecast import (
    LongRun, Outcome, _fit_wear, borrow, check_year, compare_with_race, fill_from_last_year,
    fit_practice_model, forecast_from, format_check, format_forecast, long_runs, main,
    practice_sessions, previous_race, summarize, temperature_study, wear_scale,
)
from f1sim.optimize import Entry
from f1sim.sim import Strategy
from f1sim.tyres import assumed_fuel_per_lap
from tests.test_tyres import TRUTH, iso, make_race, standard_plans

LAPS = 40
FUEL = assumed_fuel_per_lap(LAPS)
SESSION_SHIFT = {"Practice 1": 0.8, "Practice 2": 0.0}   # track evolution between sessions


def make_practice(name, key, runs, noise=0.05, seed=3, truth=TRUTH, meeting=60, rain_at=None,
                  temp=40.0):
    """A practice session. ``runs`` maps driver -> [(compound, race-pace laps, start age)].

    Every run is a stint: an out-lap with no time, the race-pace laps, then a
    slow in-lap. ``rain_at``: seconds into the session when rain is reported."""
    rng = random.Random(seed)
    laps, stints = [], []
    for driver, plan in runs.items():
        n, clock = 1, 100.0 * driver
        for number, (compound, count, age0) in enumerate(plan, start=1):
            start = n
            stints.append({"driver_number": driver, "stint_number": number, "compound": compound,
                           "lap_start": start, "lap_end": start + count + 1,
                           "tyre_age_at_start": age0})
            laps.append({"driver_number": driver, "lap_number": n, "lap_duration": None,
                         "date_start": iso(clock), "is_pit_out_lap": True})
            clock += 100.0
            n += 1
            for k in range(count):
                age = age0 + 1 + k
                t = 80.0 + 0.1 * driver + SESSION_SHIFT.get(name, 0.0) - FUEL * k \
                    + rng.gauss(0.0, noise)
                if compound in truth["offset"]:
                    t += truth["offset"][compound] + truth["deg"][compound] * age
                laps.append({"driver_number": driver, "lap_number": n, "lap_duration": t,
                             "date_start": iso(clock), "is_pit_out_lap": False})
                clock += t
                n += 1
            laps.append({"driver_number": driver, "lap_number": n, "lap_duration": 110.0,
                         "date_start": iso(clock), "is_pit_out_lap": False})
            clock += 600.0       # back in the garage
            n += 1
    weather = [{"date": iso(s), "track_temperature": temp, "rainfall": 0}
               for s in range(0, 30000, 60)]
    if rain_at is not None:
        for w in weather:
            if rain_at[0] <= _secs(w["date"]) <= rain_at[1]:
                w["rainfall"] = 1
    session = {"session_key": key, "session_name": name, "session_type": "Practice",
               "meeting_key": meeting, "year": 2024, "location": "Testland",
               "date_start": f"2024-09-0{key % 9 + 1}T10:00:00+00:00"}
    return Race(session=session, drivers=[], session_result=[], laps=laps, stints=stints,
                pit=[], race_control=[], weather=weather)


def _secs(text):
    from f1sim.tyres import _parse_time
    return _parse_time(text) - _parse_time(iso(0))


def standard_practice():
    """Two sessions, eight drivers: FP1 medium runs; FP2 soft and hard runs."""
    fp1 = {d: [("MEDIUM", 10, 0)] for d in range(1, 9)}
    fp2 = {}
    for d in range(1, 9):
        fp2[d] = [("SOFT", 7, 2)] if d % 2 else [("HARD", 12, 0)]
        if d <= 4:
            fp2[d].append(("MEDIUM", 8, 0))
    return [make_practice("Practice 1", 201, fp1, seed=4),
            make_practice("Practice 2", 202, fp2, seed=5)]


def with_session(race, **session):
    race.session = dict(race.session, **session)
    return race


class LongRuns(unittest.TestCase):
    def test_long_run_kept_without_out_and_in_lap(self):
        p = make_practice("Practice 2", 202, {7: [("MEDIUM", 10, 0)]})
        counts = {}
        runs = long_runs(p, counts)
        self.assertEqual(len(runs), 1)
        r = runs[0]
        self.assertEqual((r.driver_number, r.compound, r.session), (7, "MEDIUM", "Practice 2"))
        self.assertEqual([n for n, _, _ in r.laps], list(range(2, 12)))
        self.assertEqual([a for _, a, _ in r.laps], list(range(1, 11)))
        self.assertAlmostEqual(r.track_temp, 40.0)
        self.assertEqual(counts["long runs"], 1)

    def test_qualifying_run_short_run_and_wet_tyres_are_not_long_runs(self):
        p = make_practice("Practice 2", 202, {1: [("SOFT", 3, 0)], 2: [("INTERMEDIATE", 10, 0)]})
        # A qualifying run: push, cool-down, push, cool-down, push, cool-down.
        p.laps += [{"driver_number": 3, "lap_number": n, "date_start": iso(9000 + 100 * n),
                    "lap_duration": None if n == 1 else (80.0 if n % 2 == 0 else 110.0),
                    "is_pit_out_lap": n == 1} for n in range(1, 9)]
        p.stints.append({"driver_number": 3, "stint_number": 1, "compound": "SOFT",
                         "lap_start": 1, "lap_end": 8, "tyre_age_at_start": 0})
        counts = {}
        self.assertEqual(long_runs(p, counts), [])
        self.assertEqual(counts["too short"], 1)
        self.assertEqual(counts["wet, intermediate or unknown tyre"], 1)
        self.assertEqual(counts["not race pace (push and cool-down laps)"], 1)

    def test_rain_laps_are_left_out(self):
        dry = long_runs(make_practice("Practice 2", 202, {7: [("MEDIUM", 12, 0)]}))[0]
        wet = long_runs(make_practice("Practice 2", 202, {7: [("MEDIUM", 12, 0)]},
                                      rain_at=(1000, 1200)))[0]
        self.assertLess(len(wet.laps), len(dry.laps))


class PracticeModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.practices = standard_practice()
        cls.model, cls.runs = fit_practice_model(cls.practices, LAPS, "Testland 2024")

    def test_wear_and_pace_recover_the_truth(self):
        m = self.model
        self.assertEqual(m.reference, "MEDIUM")
        self.assertEqual(set(m.compounds), {"SOFT", "MEDIUM", "HARD"})
        for c, f in m.compounds.items():
            self.assertAlmostEqual(f.deg_per_lap, TRUTH["deg"][c], delta=0.01, msg=c)
            self.assertAlmostEqual(f.offset, TRUTH["offset"][c], delta=0.1, msg=c)
            self.assertGreater(f.deg_stderr, 0)
        self.assertEqual(m.fuel_source, "assumed")
        self.assertAlmostEqual(m.fuel_per_lap, FUEL)
        self.assertEqual(m.compounds["MEDIUM"].stints_used, 12)
        self.assertEqual(m.total_laps, LAPS)

    def test_run_levels_do_not_move_wear(self):
        # Different fuel in every run shifts its level, not its slope.
        rng = random.Random(9)
        shifted = [LongRun(r.session, r.driver_number, r.compound,
                           [(n, a, t + s) for n, a, t in r.laps])
                   for r, s in ((r, rng.uniform(-1, 1)) for r in self.runs)]
        a, b = _fit_wear(self.runs, FUEL), _fit_wear(shifted, FUEL)
        for c in a.deg:
            self.assertAlmostEqual(a.deg[c], b.deg[c], places=9)

    def test_thin_compound_is_not_fitted_and_can_be_filled(self):
        fp = {d: [("MEDIUM", 10, 0), ("HARD", 10, 0)] for d in range(1, 6)}
        fp[1].append(("SOFT", 6, 0))           # one soft run only
        model, _ = fit_practice_model([make_practice("Practice 2", 202, fp)], LAPS, "X")
        self.assertNotIn("SOFT", model.compounds)
        self.assertTrue(any("SOFT: 1 long run" in w for w in model.warnings))
        prev = borrow(make_race(standard_plans()))
        filled = fill_from_last_year(model, prev)
        self.assertEqual(filled, ["SOFT"])
        self.assertEqual(list(model.compounds), ["SOFT", "MEDIUM", "HARD"])
        soft = prev.model.compounds["SOFT"]
        self.assertAlmostEqual(model.compounds["SOFT"].deg_per_lap, soft.deg_per_lap)
        self.assertAlmostEqual(model.compounds["SOFT"].offset,
                               soft.offset - prev.model.compounds["MEDIUM"].offset)

    def test_no_long_runs_is_an_error(self):
        with self.assertRaises(ValueError):
            fit_practice_model([make_practice("Practice 1", 201, {1: [("SOFT", 3, 0)]})],
                               LAPS, "X")


class ForecastAndOutcome(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prev = with_session(make_race(standard_plans()), year=2023)
        cls.borrowed = borrow(cls.prev)
        cls.session = {"session_key": 200, "location": "Testland", "year": 2024,
                       "meeting_key": 60, "circuit_key": 7}
        cls.fc = forecast_from(cls.session, standard_practice(), cls.borrowed, laps=LAPS)
        cls.race = with_session(make_race(standard_plans(), seed=2), **cls.session)
        cls.outcome = compare_with_race(cls.fc, cls.race)

    def test_borrowed_numbers(self):
        b = self.borrowed
        self.assertAlmostEqual(b.pit_loss.total, 20.0, delta=0.5)
        self.assertAlmostEqual(b.start_loss.seconds, 5.0, delta=0.5)
        self.assertEqual(b.laps, LAPS)
        self.assertEqual(b.race_name, "Testland 2023")
        for c, cap in self.fc.caps.items():
            self.assertEqual(cap.laps, b.oldest_age[c] + 1)

    def test_forecast_ranks_strategies(self):
        fc = self.fc
        self.assertIsNotNone(fc.best)
        self.assertEqual(fc.result.laps, LAPS)
        self.assertEqual(fc.result.stop_cost, self.borrowed.pit_loss.total)
        self.assertFalse(fc.sprint_weekend)
        self.assertEqual(fc.filled, [])
        self.assertTrue(fc.best.strategy.uses_two_dry_compounds())

    def test_matches_the_hindsight_model_when_practice_tells_the_truth(self):
        o = self.outcome
        self.assertFalse(o.wet)
        self.assertEqual(o.winner, 1)
        self.assertEqual(o.winner_strategy.label(), "MEDIUM 10 HARD 25 HARD")
        self.assertIsNotNone(o.hindsight)
        self.assertLess(abs(o.regret), 2.0)
        self.assertEqual(o.regret, o.regret_of(self.fc.best))
        for c, p, r, last in o.deg:
            self.assertAlmostEqual(p, r, delta=0.02, msg=c)
            self.assertIsNotNone(last)
        self.assertIsNotNone(o.last_year)
        self.assertEqual(o.last_year_winner.label(), "MEDIUM 10 HARD 25 HARD")

    def test_sprint_weekend_and_wear_scale(self):
        fc = forecast_from(self.session, standard_practice()[1:], self.borrowed, laps=LAPS,
                           wear_scale=0.5)
        self.assertTrue(fc.sprint_weekend)
        self.assertTrue(any("Sprint weekend" in n for n in fc.notes))
        self.assertAlmostEqual(fc.model.compounds["HARD"].deg_per_lap, TRUTH["deg"]["HARD"] / 2,
                               delta=0.01)

    def test_race_distance_borrowed_when_not_given(self):
        fc = forecast_from(self.session, standard_practice(), self.borrowed)
        self.assertEqual(fc.result.laps, LAPS)
        self.assertTrue(any("borrowed from Testland 2023" in n for n in fc.notes))

    def test_one_compound_is_an_error(self):
        fp = {d: [("MEDIUM", 10, 0)] for d in range(1, 6)}
        with self.assertRaises(ValueError):
            forecast_from(self.session, [make_practice("Practice 1", 201, fp)], self.borrowed,
                          laps=LAPS, fill=False)

    def test_report(self):
        text = format_forecast(self.fc, self.race, self.outcome, driver=2)
        self.assertIn("Forecast: Testland 2024, from practice (FP1, FP2)", text)
        self.assertIn("Borrowed from Testland 2023", text)
        self.assertIn("#2's long runs: FP1 MEDIUM 10 laps", text)
        self.assertIn("What happened (hindsight", text)
        self.assertIn("Winner #1: M 10 H 25 H", text)


class Matching(unittest.TestCase):
    def outcome(self, winner, podium=(), wet=False):
        return Outcome(1, winner, [(i + 1, s) for i, s in enumerate(podium or [winner])], wet,
                       None, None, None, None, [], [], None, None)

    def test_stops_order_and_podium(self):
        o = self.outcome(Strategy(["MEDIUM", "HARD"], [20]),
                         [Strategy(["MEDIUM", "HARD"], [20]), Strategy(["SOFT", "HARD"], [15])])
        same = Entry(Strategy(["MEDIUM", "HARD"], [25]), 0.0)
        other = Strategy(["SOFT", "HARD"], [10])
        two = Strategy(["MEDIUM", "HARD", "HARD"], [15, 30])
        self.assertEqual((o.stops_match(same), o.order_match(same), o.podium_match(same)),
                         (True, True, True))
        self.assertEqual((o.stops_match(other), o.order_match(other), o.podium_match(other)),
                         (True, False, True))
        self.assertEqual((o.stops_match(two), o.order_match(two), o.podium_match(two)),
                         (False, False, False))
        self.assertIsNone(o.stops_match(None))

    def test_wet_race_is_not_matched(self):
        o = self.outcome(Strategy(["INTERMEDIATE", "MEDIUM"], [20]), wet=True)
        self.assertIsNone(o.stops_match(Strategy(["MEDIUM", "HARD"], [20])))
        self.assertIsNone(o.regret_of(Entry(Strategy(["MEDIUM", "HARD"], [20]), 0.0)))

    def test_wear_scale(self):
        self.assertIsNone(wear_scale([(0.1, 0.05)] * 4))
        self.assertAlmostEqual(wear_scale([(0.1, 0.05), (0.2, 0.1)] * 3), 0.5)
        self.assertIsNone(wear_scale([(0.1, -0.05)] * 5))


class Temperature(unittest.TestCase):
    def test_hotter_runs_wear_faster(self):
        rows = []
        for weekend in range(3):
            runs = []
            for k, temp in enumerate((30.0, 35.0, 40.0, 45.0)):
                slope = 0.05 + 0.002 * (temp - 30.0) - FUEL     # +0.02 s/lap per 10 C
                runs.append(LongRun("Practice 2", k, "MEDIUM",
                                    [(n, n, 80.0 + slope * n) for n in range(1, 11)],
                                    track_temp=temp + weekend))
            fc = mock.Mock(runs=runs, model=mock.Mock(fuel_per_lap=FUEL))
            rows.append(mock.Mock(forecast=fc))
        t = temperature_study(rows)
        self.assertAlmostEqual(t["per_10c"], 0.02, places=6)
        self.assertEqual((t["runs"], t["groups"]), (12, 3))


class FakeClient:
    """Answers OpenF1 calls from synthetic sessions; counts no downloads."""

    network_calls = 0

    def __init__(self):
        prev = with_session(make_race(standard_plans()), session_key=100, year=2023,
                            location="Testland", session_name="Race", circuit_key=7,
                            meeting_key=50, date_start="2023-09-03T13:00:00+00:00")
        race = with_session(make_race(standard_plans(), seed=2), session_key=200, year=2024,
                            location="Testland", session_name="Race", circuit_key=7,
                            meeting_key=60, date_start="2024-09-01T13:00:00+00:00")
        new = with_session(make_race(standard_plans(), seed=3), session_key=300, year=2024,
                           location="Newtown", session_name="Race", circuit_key=8,
                           meeting_key=70, date_start="2024-10-01T13:00:00+00:00")
        self.races = {r.session["session_key"]: r for r in (prev, race, new)}
        self.practices = {p.session["session_key"]: p for p in standard_practice()}

    def get(self, endpoint, **params):
        if endpoint == "sessions":
            rows = [r.session for r in self.races.values() if r.session["year"] == params["year"]]
            if params.get("session_name") != "Race":
                rows += [p.session for p in self.practices.values()
                         if p.session["year"] == params["year"]]
            return rows
        key = params["session_key"]
        source = self.races.get(key) or self.practices[key]
        return getattr(source, endpoint)


class AcrossRaces(unittest.TestCase):
    def test_sessions_and_previous_race(self):
        client = FakeClient()
        race = client.races[200].session
        self.assertEqual([s["session_name"] for s in practice_sessions(race, client)],
                         ["Practice 1", "Practice 2"])
        self.assertEqual(previous_race(race, client)["session_key"], 100)
        self.assertIsNone(previous_race(client.races[300].session, client))

    def test_check_year(self):
        rows, notes = check_year(2024, FakeClient())
        self.assertEqual([r.race_name for r in rows], ["Testland 2024"])
        self.assertEqual(notes, ["Newtown 2024: no race here in 2023 to borrow pit loss from."])
        s = summarize(rows)
        self.assertEqual((s["races"], s["dry"], s["filled"]), (1, 1, 0))
        self.assertEqual(s["deg_pairs"], 3)
        self.assertLess(s["deg_mae"], 0.02)
        self.assertEqual(s["forecast"]["stops"][1], 1)
        self.assertIsNone(rows[0].wear_scale)        # nothing run before it
        text = format_check(rows, notes, 2024, 0)
        self.assertIn("Testland 2024", text)
        self.assertIn("Forecast (practice + fill-ins)", text)
        self.assertIn("Newtown 2024: no race here", text)

    def test_command_line(self):
        with mock.patch("f1sim.forecast.OpenF1Client", FakeClient):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["2024", "Testland"]), 0)
            self.assertIn("Forecast: Testland 2024", out.getvalue())
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(["2024", "Newtown"]), 1)
            self.assertIn("no race at this circuit in 2023", out.getvalue())
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(main(["2024", "--check", "--temp"]), 0)
            self.assertIn("Matches with the winner's real strategy", out.getvalue())
            self.assertIn("Temperature: not enough runs", out.getvalue())
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(main(["2024"]), 2)


if __name__ == "__main__":
    unittest.main()
