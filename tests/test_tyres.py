"""Offline tests for f1sim.tyres, on small synthetic races with known answers."""

import io
import random
import unittest
from contextlib import redirect_stdout
from unittest import mock
from datetime import datetime, timedelta, timezone

from f1sim.data import Race
from f1sim.tyres import (
    AFTER_FINISH, FEW_COMPOUND, HELD_OUT, LAP_ONE, NO_TIME, NOT_DRY, OUTLIER, PIT_IN, PIT_OUT,
    KNOWN_BAD_LABELS, RED_FLAG, SAFETY_CAR, SLOW, STINT_PROBLEM, _parse_time,
    assumed_fuel_per_lap,
    clean_laps, fit_tyre_model, main, neutral_laps, sc_laps,
)

START = datetime(2024, 9, 1, 13, 3, tzinfo=timezone.utc)
TRUTH = {
    "offset": {"SOFT": -0.6, "MEDIUM": 0.0, "HARD": 0.4},
    "deg": {"SOFT": 0.12, "MEDIUM": 0.07, "HARD": 0.03},
    "fuel": 0.06,
}
PIT_LOSS = 20.0  # added to in- and out-laps, as a real stop would


def iso(seconds: float) -> str:
    return (START + timedelta(seconds=seconds)).isoformat()


def make_race(plans, total_laps=40, noise=0.1, seed=1, truth=TRUTH,
              race_control=(), edit=None):
    """Build a Race. ``plans`` maps driver -> (base pace, [(compound, laps, age)]).

    Lap times follow the model exactly, plus Gaussian noise; ``truth`` may
    add "deg2" (compound -> s per age^2) for curved wear. ``edit(driver,
    lap, duration)`` may return a changed duration (None removes the time).
    """
    rng = random.Random(seed)
    laps, stints, pits, results = [], [], [], []
    for driver, (pace, plan) in plans.items():
        lap, clock = 1, 0.0
        kept, covered = [], 0       # drop stints that would start after the flag
        for stint in plan:
            if covered < total_laps:
                kept.append(stint)
                covered += stint[1]
        plan = kept
        for number, (compound, length, age0) in enumerate(plan, start=1):
            start = lap
            end = min(lap + length - 1, total_laps)
            stints.append({"driver_number": driver, "stint_number": number,
                           "compound": compound, "lap_start": start, "lap_end": end,
                           "tyre_age_at_start": age0})
            for n in range(start, end + 1):
                age = age0 + n - start
                t = pace - truth["fuel"] * n + rng.gauss(0.0, noise)
                if compound in truth["offset"]:
                    t += truth["offset"][compound] + truth["deg"][compound] * age
                    t += truth.get("deg2", {}).get(compound, 0.0) * age * age
                if n == 1:
                    t += 5.0
                last_stint = number == len(plan)
                if n == end and not last_stint:
                    t += PIT_LOSS / 2
                if n == start and number > 1:
                    t += PIT_LOSS / 2
                if edit:
                    t = edit(driver, n, t)
                laps.append({"driver_number": driver, "lap_number": n,
                             "lap_duration": t, "date_start": iso(clock),
                             "is_pit_out_lap": n == start and number > 1})
                clock += t if t else 80.0
            if number < len(plan):
                pits.append({"driver_number": driver, "lap_number": end,
                             "pit_duration": 24.0})
            lap = end + 1
        results.append({"driver_number": driver, "position": len(results) + 1,
                        "number_of_laps": lap - 1})
    session = {"session_key": 1, "location": "Testland", "year": 2024}
    return Race(session=session, drivers=[], session_result=results, laps=laps,
                stints=stints, pit=pits, race_control=list(race_control), weather=[])


def standard_plans(total=40):
    """Ten drivers, varied pit laps and two-stop, same-compound strategies."""
    plans = {}
    for i in range(10):
        pace = 80.0 + 0.15 * i
        first = 10 + 2 * i
        if i % 3 == 0:
            plan = [("MEDIUM", first, 0), ("HARD", 15, 0), ("HARD", total, 0)]
        elif i % 3 == 1:
            plan = [("SOFT", first + 4, 0), ("HARD", total, 0)]
        else:
            plan = [("HARD", first + 5, 0), ("MEDIUM", 12, 0), ("SOFT", total, 0)]
        plans[i + 1] = (pace, plan)
    return plans


class FitRecoversTruth(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = make_race(standard_plans())
        cls.model = fit_tyre_model(cls.race)

    def test_fuel_term_is_fitted(self):
        self.assertEqual(self.model.fuel_source, "fitted")
        self.assertAlmostEqual(self.model.fuel_per_lap, TRUTH["fuel"], delta=0.01)

    def test_compound_offsets_and_degradation(self):
        m = self.model
        self.assertEqual(m.reference, "MEDIUM")
        for c in ("SOFT", "MEDIUM", "HARD"):
            fit = m.compounds[c]
            self.assertAlmostEqual(fit.offset, TRUTH["offset"][c], delta=0.1, msg=c)
            self.assertAlmostEqual(fit.deg_per_lap, TRUTH["deg"][c], delta=0.01, msg=c)
            self.assertGreater(fit.deg_stderr, 0)
            self.assertLess(fit.deg_stderr, 0.01)
        # 3 two-hard-stint drivers + 1 cut short at the flag, + 6 one-hard-stint drivers
        self.assertEqual(m.compounds["HARD"].stints_used, 13)

    def test_fit_quality(self):
        m = self.model
        self.assertAlmostEqual(m.rmse, 0.1, delta=0.03)  # the noise we added
        self.assertGreater(m.r_squared, 0.9)
        self.assertEqual(m.laps_used + sum(m.excluded.values()), len(self.race.laps))
        self.assertEqual(m.warnings, [])

    def test_driver_pace(self):
        for driver in range(1, 11):
            expected = 80.0 + 0.15 * (driver - 1)
            self.assertAlmostEqual(self.model.driver_pace[driver], expected, delta=0.1)

    def test_lap_time(self):
        m = self.model
        expected = (m.driver_pace[3] + m.compounds["HARD"].offset
                    + m.compounds["HARD"].deg_per_lap * 7 - m.fuel_per_lap * 25)
        self.assertAlmostEqual(m.lap_time(3, "hard", 7, 25), expected)
        truth = 80.3 + 0.4 + 0.03 * 7 - 0.06 * 25
        self.assertAlmostEqual(m.lap_time(3, "HARD", 7, 25), truth, delta=0.15)
        with self.assertRaises(KeyError):
            m.lap_time(99, "HARD", 1, 2)
        with self.assertRaises(KeyError):
            m.lap_time(3, "WET", 1, 2)


class Exclusions(unittest.TestCase):
    def test_lap_one_and_pit_laps(self):
        plans = {1: (80.0, [("MEDIUM", 15, 0), ("HARD", 20, 0)]),
                 2: (80.5, [("HARD", 20, 0), ("MEDIUM", 15, 0)])}
        rows, excluded = clean_laps(make_race(plans, total_laps=35))
        self.assertEqual(excluded[LAP_ONE], 2)
        self.assertEqual(excluded[PIT_IN], 2)
        self.assertEqual(excluded[PIT_OUT], 2)
        self.assertEqual(len(rows), 70 - 6)
        laps_1 = {r["lap_number"] for r in rows if r["driver_number"] == 1}
        self.assertNotIn(15, laps_1)
        self.assertNotIn(16, laps_1)

    def test_tyre_age(self):
        plans = {1: (80.0, [("MEDIUM", 10, 0), ("HARD", 20, 3)])}
        rows, _ = clean_laps(make_race(plans, total_laps=30))
        by_lap = {r["lap_number"]: r for r in rows}
        self.assertEqual(by_lap[5]["tyre_age"], 4)
        self.assertEqual(by_lap[20]["tyre_age"], 3 + (20 - 11))
        self.assertEqual(by_lap[20]["compound"], "HARD")

    def test_pit_found_from_stints_when_pit_data_is_missing(self):
        plans = {1: (80.0, [("MEDIUM", 15, 0), ("HARD", 20, 0)])}
        race = make_race(plans, total_laps=35)
        race.pit.clear()
        for lap in race.laps:
            lap["is_pit_out_lap"] = False
        _, excluded = clean_laps(race)
        self.assertEqual(excluded[PIT_IN], 1)
        self.assertEqual(excluded[PIT_OUT], 1)

    def test_missing_time_and_after_finish(self):
        plans = {1: (80.0, [("MEDIUM", 30, 0)])}
        race = make_race(plans, total_laps=30,
                         edit=lambda d, n, t: None if n == 12 else t)
        race.laps.append({"driver_number": 1, "lap_number": 31, "lap_duration": 95.0,
                          "date_start": iso(9999), "is_pit_out_lap": False})
        _, excluded = clean_laps(race)
        self.assertEqual(excluded[NO_TIME], 1)
        self.assertEqual(excluded[AFTER_FINISH], 1)

    def test_wet_and_unknown_compounds(self):
        plans = {1: (80.0, [("INTERMEDIATE", 10, 0), ("HARD", 20, 0)]),
                 2: (80.0, [("MEDIUM", 10, 0), ("HARD", 20, 0)])}
        race = make_race(plans, total_laps=30)
        for s in race.stints:
            if s["driver_number"] == 2 and s["stint_number"] == 1:
                s["compound"] = None
        rows, excluded = clean_laps(race)
        # laps 2-9 of each driver's first stint (lap 1 and the in-lap go first)
        self.assertEqual(excluded[NOT_DRY], 16)
        self.assertTrue(all(r["compound"] == "HARD" for r in rows))

    def test_stint_gap_and_overlap(self):
        plans = {1: (80.0, [("MEDIUM", 15, 0), ("HARD", 20, 0)])}
        race = make_race(plans, total_laps=35)
        race.stints[0]["lap_end"] = 12          # gap: laps 13 and 14 have no stint
        race.stints.append({"driver_number": 1, "stint_number": 3, "compound": "SOFT",
                            "lap_start": 30, "lap_end": 32, "tyre_age_at_start": 0})
        rows, excluded = clean_laps(race)       # 30-32 now overlap two stints
        # 13-14 have no stint; 31-32 overlap. Lap 30 counts as a pit-out lap,
        # because a stint starts there.
        self.assertEqual(excluded[STINT_PROBLEM], 2 + 2)
        laps = {r["lap_number"] for r in rows}
        self.assertTrue(laps.isdisjoint({13, 14, 30, 31, 32}))

    def test_open_ended_stint_and_none_age(self):
        plans = {1: (80.0, [("MEDIUM", 15, 0), ("HARD", 20, 0)])}
        race = make_race(plans, total_laps=35)
        race.stints[0]["lap_end"] = None        # runs until the next stint
        race.stints[1]["tyre_age_at_start"] = None
        rows, excluded = clean_laps(race)
        self.assertEqual({r["compound"] for r in rows}, {"MEDIUM"})
        self.assertEqual(excluded[STINT_PROBLEM], 19)  # HARD laps 17-35 (16 is the out-lap)

    def test_slow_lap_and_residual_outlier(self):
        def edit(driver, n, t):
            if driver == 2 and n == 20:
                return t * 1.08      # far off the driver's pace
            if driver == 4 and n == 25:
                return t + 1.5       # small for a 5% rule, huge for the residuals
            return t
        race = make_race(standard_plans(), edit=edit)
        rows, excluded = clean_laps(race)
        self.assertEqual(excluded[SLOW], 1)
        model = fit_tyre_model(race)
        self.assertGreaterEqual(model.excluded[OUTLIER], 1)
        self.assertLess(model.excluded[OUTLIER], 10)  # 3.5 MADs keeps honest noise


class SafetyCars(unittest.TestCase):
    def plans(self):
        return {1: (80.0, [("MEDIUM", 20, 0), ("HARD", 20, 0)]),
                2: (80.3, [("MEDIUM", 18, 0), ("HARD", 22, 0)])}

    def test_sc_and_vsc_lap_ranges(self):
        rc = [
            {"category": "SafetyCar", "lap_number": 10, "message": "SAFETY CAR DEPLOYED"},
            {"category": "SafetyCar", "lap_number": 12, "message": "SAFETY CAR IN THIS LAP"},
            {"category": "SafetyCar", "lap_number": 30,
             "message": "VIRTUAL SAFETY CAR DEPLOYED"},
            {"category": "SafetyCar", "lap_number": 30,
             "message": "VIRTUAL SAFETY CAR ENDING"},
            {"category": "SafetyCar", "lap_number": 31,
             "message": "SAFETY CAR THROUGH THE PIT LANE"},
        ]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(sc_laps(race), {10, 11, 12, 30})
        self.assertEqual(sc_laps(race, include_restart=True), {10, 11, 12, 13, 30, 31})
        rows, excluded = clean_laps(race)
        self.assertEqual(excluded[SAFETY_CAR], 2 * 6)
        self.assertFalse({r["lap_number"] for r in rows} & {10, 11, 12, 13, 30, 31})

    def test_red_flag_runs_to_green_light(self):
        rc = [
            {"category": "Flag", "flag": "RED", "scope": "Track", "lap_number": 25,
             "message": "RED FLAG"},
            {"category": "Flag", "flag": "GREEN", "scope": "Sector", "lap_number": 25,
             "message": "CLEAR IN TRACK SECTOR 3"},
            {"category": "Flag", "flag": "GREEN", "scope": "Track", "lap_number": 26,
             "message": "GREEN LIGHT - PIT EXIT OPEN"},
        ]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(sc_laps(race), {25, 26})
        _, excluded = clean_laps(race)
        self.assertEqual(excluded[RED_FLAG], 2 * 3)

    def test_red_flag_ends_at_session_restart(self):
        # Suzuka 2024: no green flag after the red, only "SESSION STARTED".
        rc = [
            {"category": "Flag", "flag": "RED", "scope": "Track", "lap_number": 25,
             "message": "RED FLAG"},
            {"category": "SessionStatus", "flag": None, "scope": None, "lap_number": 25,
             "message": "SESSION ABORTED"},
            {"category": "Flag", "flag": "CLEAR", "scope": "Track", "lap_number": 26,
             "message": "TRACK CLEAR"},
            {"category": "SessionStatus", "flag": None, "scope": None, "lap_number": 26,
             "message": "SESSION STARTED"},
        ]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(sc_laps(race), {25, 26})
        _, excluded = clean_laps(race)
        self.assertEqual(excluded[RED_FLAG], 2 * 3)

    def test_red_flag_ends_a_running_safety_car(self):
        # Melbourne 2023: a safety car turned into a red flag with no "in this
        # lap" message; it must not stay open to the flag.
        rc = [
            {"category": "SafetyCar", "lap_number": 7, "message": "SAFETY CAR DEPLOYED"},
            {"category": "Flag", "flag": "RED", "scope": "Track", "lap_number": 8,
             "message": "RED FLAG"},
            {"category": "SessionStatus", "flag": None, "scope": None, "lap_number": 9,
             "message": "SESSION STARTED"},
        ]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(sc_laps(race), {7, 8, 9})

    def test_session_started_without_a_red_flag_changes_nothing(self):
        rc = [{"category": "SessionStatus", "lap_number": 1, "message": "SESSION STARTED"}]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(sc_laps(race), set())

    def test_sc_that_never_ends_runs_to_the_flag(self):
        rc = [{"category": "SafetyCar", "lap_number": 37, "message": "SAFETY CAR DEPLOYED"}]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(sc_laps(race), {37, 38, 39, 40})

    def test_time_window_catches_lapped_car(self):
        # Driver 2 is a lap down: its own lap 10 overlaps the leader's VSC on lap 11.
        plans = {1: (80.0, [("MEDIUM", 40, 0)]), 2: (80.0, [("MEDIUM", 40, 0)])}
        race = make_race(plans)
        lead = {lap["lap_number"]: lap for lap in race.laps if lap["driver_number"] == 1}
        for lap in race.laps:
            if lap["driver_number"] == 2:   # shift driver 2 back by a full lap
                lap["date_start"] = lead[lap["lap_number"] + 1]["date_start"] \
                    if lap["lap_number"] < 40 else iso(1e5)
        t_start = _parse_time(lead[11]["date_start"]) + 10
        t_end = t_start + 30
        rc = [
            {"category": "SafetyCar", "lap_number": 11, "date": iso_from(t_start),
             "message": "VIRTUAL SAFETY CAR DEPLOYED"},
            {"category": "SafetyCar", "lap_number": 11, "date": iso_from(t_end),
             "message": "VIRTUAL SAFETY CAR ENDING"},
        ]
        race.race_control = rc
        rows, _ = clean_laps(race)
        laps_2 = {r["lap_number"] for r in rows if r["driver_number"] == 2}
        self.assertNotIn(10, laps_2)   # under VSC by the clock
        self.assertNotIn(11, laps_2)   # its restart lap (and the leader's VSC lap)
        self.assertNotIn(12, laps_2)   # leader's restart lap number
        self.assertIn(13, laps_2)
        laps_1 = {r["lap_number"] for r in rows if r["driver_number"] == 1}
        self.assertEqual({10, 11, 12, 13} - laps_1, {11, 12})
        # neutral_laps gives the same laps per driver.
        self.assertEqual(neutral_laps(race, 2), {10, 11, 12})
        self.assertEqual(neutral_laps(race, 1), {11, 12})

    def test_neutral_laps_without_times(self):
        rc = [{"category": "SafetyCar", "lap_number": 10, "message": "SAFETY CAR DEPLOYED"},
              {"category": "SafetyCar", "lap_number": 12, "message": "SAFETY CAR IN THIS LAP"}]
        race = make_race(self.plans(), race_control=rc)
        self.assertEqual(neutral_laps(race, 1), {10, 11, 12, 13})
        self.assertEqual(neutral_laps(make_race(self.plans()), 1), set())

    def test_unmatched_end_is_warned(self):
        rc = [{"category": "SafetyCar", "lap_number": 12,
               "message": "SAFETY CAR IN THIS LAP"}]
        race = make_race(standard_plans(), race_control=rc)
        self.assertEqual(sc_laps(race), set())
        self.assertTrue(any("no matching start" in w for w in fit_tyre_model(race).warnings))


def iso_from(posix: float) -> str:
    return datetime.fromtimestamp(posix, tz=timezone.utc).isoformat()


class FuelFallback(unittest.TestCase):
    def test_assumed_when_every_driver_pits_on_the_same_lap(self):
        # Age and lap number move together in every stint, and every reset
        # happens on the same lap: lap times cannot separate fuel from wear.
        plans = {d: (80.0 + 0.2 * d, [("MEDIUM", 20, 0), ("HARD", 40, 0)])
                 for d in range(1, 9)}
        model = fit_tyre_model(make_race(plans))
        self.assertEqual(model.fuel_source, "assumed")
        self.assertAlmostEqual(model.fuel_per_lap, assumed_fuel_per_lap(40))
        self.assertTrue(any("progress" in w.lower() for w in model.warnings))

    def test_assumed_when_pit_laps_barely_differ(self):
        plans = {d: (80.0 + 0.2 * d, [("MEDIUM", 20 + d % 2, 0), ("HARD", 40, 0)])
                 for d in range(1, 9)}
        model = fit_tyre_model(make_race(plans, noise=0.3))
        self.assertEqual(model.fuel_source, "assumed")
        self.assertIsNotNone(model.fuel_fitted)
        self.assertTrue(any("ASSUMED" in w for w in model.warnings))

    def test_assumed_fuel_value(self):
        self.assertAlmostEqual(assumed_fuel_per_lap(50), 3.3 / 50)


class HoldOut(unittest.TestCase):
    def test_exclude_drivers(self):
        race = make_race(standard_plans())
        full = fit_tyre_model(race)
        model = fit_tyre_model(race, exclude_drivers={1, 2})
        self.assertNotIn(1, model.driver_pace)
        self.assertNotIn(2, model.driver_pace)
        self.assertEqual(set(model.driver_pace), set(full.driver_pace) - {1, 2})
        rows, _ = clean_laps(race)
        held = sum(r["driver_number"] in (1, 2) for r in rows)
        self.assertEqual(model.excluded[HELD_OUT], held)
        self.assertEqual(model.laps_used + sum(model.excluded.values()), len(race.laps))
        for c in ("SOFT", "MEDIUM", "HARD"):
            self.assertAlmostEqual(model.compounds[c].deg_per_lap, TRUTH["deg"][c], delta=0.015)
        self.assertNotIn(HELD_OUT, full.excluded)
        self.assertEqual(fit_tyre_model(race, exclude_drivers=()).driver_pace, full.driver_pace)


class Flags(unittest.TestCase):
    def test_thin_compound_is_dropped_and_named(self):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 35, 0), ("SOFT", 5, 0)])  # soft 37-40 clean
        plans = {d: p for d, p in plans.items() if "SOFT" not in [s[0] for s in p[1]]
                 or d == 11}
        model = fit_tyre_model(make_race(plans))
        self.assertNotIn("SOFT", model.compounds)
        self.assertEqual(model.excluded[FEW_COMPOUND], 4)
        self.assertTrue(any(w.startswith("SOFT: only 4 clean lap") for w in model.warnings))

    def test_negative_degradation_is_flagged(self):
        truth = {"offset": TRUTH["offset"],
                 "deg": {"SOFT": 0.12, "MEDIUM": 0.07, "HARD": -0.02}, "fuel": 0.06}
        model = fit_tyre_model(make_race(standard_plans(), truth=truth))
        self.assertLess(model.compounds["HARD"].deg_per_lap, 0)
        self.assertTrue(any("HARD degradation is negative" in w for w in model.warnings))

    def test_single_stint_compound_is_flagged(self):
        plans = {d: (80.0 + 0.1 * d, [("MEDIUM", 12 + d, 0), ("HARD", 40, 0)])
                 for d in range(1, 9)}
        plans[9] = (80.0, [("MEDIUM", 20, 0), ("SOFT", 40, 0)])
        model = fit_tyre_model(make_race(plans))
        self.assertTrue(any(w.startswith("SOFT comes from a single stint")
                            for w in model.warnings))


class Misc(unittest.TestCase):
    def test_known_bad_labels_are_refused(self):
        race = make_race(standard_plans())
        race.session.update(year=2025, location="Testland")
        with mock.patch.dict(KNOWN_BAD_LABELS, {(2025, "Testland"): "labels are wrong"}):
            with self.assertRaisesRegex(ValueError, "labels are wrong"):
                fit_tyre_model(race)
        fit_tyre_model(race)   # Spa 2025 is no longer there: relabels finds its stints

    def test_parse_time(self):
        a = _parse_time("2024-06-30T14:20:23+00:00")
        self.assertEqual(_parse_time("2024-06-30T14:20:23Z"), a)
        self.assertAlmostEqual(_parse_time("2024-06-30T14:20:23.5+00:00"), a + 0.5)
        self.assertAlmostEqual(_parse_time("2024-06-30T14:20:23.405000+00:00"), a + 0.405)
        self.assertIsNone(_parse_time(None))
        self.assertIsNone(_parse_time("not a date"))

    def test_cli_usage(self):
        for argv in ([], ["2024"], ["Monza", "2024"]):
            out = io.StringIO()
            with redirect_stdout(out):
                self.assertEqual(main(argv), 2)
            self.assertIn("Usage", out.getvalue())


if __name__ == "__main__":
    unittest.main()
