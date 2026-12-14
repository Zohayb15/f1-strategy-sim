"""Offline tests for f1sim.weather and the rain filter in f1sim.tyres."""

import argparse
import io
import unittest
from contextlib import redirect_stdout

from f1sim.sim import Simulator, real_strategy
from f1sim.tyres import NOT_DRY, RAIN, REASONS, clean_laps, fit_tyre_model
from f1sim.weather import (
    add_temperature_args, adjust_for_temperature, apply_temperature_args, main, rain_laps,
    summarize, temperature_check, wear_factor,
)
from tests.test_tyres import iso, make_race, standard_plans


def readings(duration=4000, temp=lambda s: 45.0, rain=lambda s: False, step=60):
    """One weather reading every ``step`` seconds from the race start."""
    return [{"date": iso(s), "track_temperature": temp(s), "air_temperature": 30.0,
             "rainfall": 1 if rain(s) else 0} for s in range(0, duration, step)]


def lap_span(race, driver, lap):
    """(start, end) of one lap in seconds after the race start."""
    clock = 0.0
    for row in race.laps_for(driver):
        if row["lap_number"] == lap:
            return clock, clock + row["lap_duration"]
        clock += row["lap_duration"]
    raise KeyError(lap)


class RainTests(unittest.TestCase):
    def test_no_weather_means_no_rain(self):
        race = make_race(standard_plans())
        self.assertEqual(rain_laps(race), set())

    def test_laps_during_rain_are_found(self):
        race = make_race(standard_plans())
        race.weather = readings(rain=lambda s: 1200 <= s <= 1500)
        rain = rain_laps(race)
        self.assertTrue(rain)
        for driver, lap in rain:
            start, end = lap_span(race, driver, lap)
            self.assertLessEqual(start - 30, 1500)   # within the margin of a rain reading
            self.assertGreaterEqual(end + 30, 1200)
        start, end = lap_span(race, 1, 2)
        self.assertNotIn((1, 2), rain)              # lap 2 ends long before 1200 s

    def test_rain_laps_on_dry_tyres_are_left_out(self):
        race = make_race(standard_plans())
        dry_rows, dry_excluded = clean_laps(race)
        race.weather = readings(rain=lambda s: 1200 <= s <= 1500)
        rows, excluded = clean_laps(race)
        self.assertGreater(excluded[RAIN], 0)
        self.assertEqual(dry_excluded[RAIN], 0)
        self.assertLess(len(rows), len(dry_rows))
        rainy = rain_laps(race)
        self.assertFalse(any((r["driver_number"], r["lap_number"]) in rainy for r in rows))

    def test_wet_tyre_laps_count_as_not_dry_not_rain(self):
        plans = {1: (80.0, [("INTERMEDIATE", 40, 0)]), 2: (80.2, [("MEDIUM", 20, 0),
                                                                    ("HARD", 40, 0)])}
        race = make_race(plans)
        race.weather = readings(rain=lambda s: True)
        _, excluded = clean_laps(race)
        self.assertEqual(excluded[NOT_DRY], 39)          # driver 1, laps 2-40
        self.assertGreater(excluded[RAIN], 0)            # driver 2's laps only
        self.assertLessEqual(excluded[RAIN], 37)

    def test_rain_reason_comes_after_compound(self):
        self.assertLess(REASONS.index(NOT_DRY), REASONS.index(RAIN))

    def test_model_warns_about_rain(self):
        race = make_race(standard_plans())
        race.weather = readings(rain=lambda s: 1200 <= s <= 1500)
        model = fit_tyre_model(race)
        self.assertTrue(any(w.startswith("Rain fell") for w in model.warnings))
        self.assertIn(RAIN, model.excluded)


class SummaryTests(unittest.TestCase):
    def test_temperatures_and_rain(self):
        race = make_race(standard_plans())
        race.weather = readings(temp=lambda s: 50.0 - s / 600.0,
                                rain=lambda s: 1200 <= s <= 1500)
        s = summarize(race)
        self.assertGreater(s.readings, 40)
        self.assertLess(s.track_min, s.track_max)
        self.assertAlmostEqual(s.track_start, 50.0, delta=0.01)
        self.assertLess(s.track_end, s.track_start)
        self.assertEqual(s.rain_readings, 6)            # 1200, 1260, ..., 1500
        self.assertEqual(s.rain_laps, len(rain_laps(race)))
        self.assertEqual(s.rain_lap_numbers, sorted(s.rain_lap_numbers))

    def test_no_weather(self):
        s = summarize(make_race(standard_plans()))
        self.assertIsNone(s.track_min)
        self.assertEqual(s.rain_laps, 0)


class TemperatureCheckTests(unittest.TestCase):
    def test_steady_cooling_is_flagged(self):
        race = make_race(standard_plans())
        race.weather = readings(temp=lambda s: 50.0 - s / 600.0)
        check = temperature_check(race, fit_tyre_model(race))
        self.assertIsNotNone(check)
        self.assertLess(check.corr_with_lap, -0.7)
        self.assertIn("moves with lap number", check.reason)
        self.assertLessEqual(check.rmse_with, check.rmse_without + 1e-9)

    def test_no_temperatures(self):
        race = make_race(standard_plans())
        self.assertIsNone(temperature_check(race, fit_tyre_model(race)))


class AdjustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = make_race(standard_plans())
        cls.race.weather = readings(temp=lambda s: 45.0 + s / 1000.0)
        cls.model = fit_tyre_model(cls.race)

    def test_factor(self):
        self.assertAlmostEqual(wear_factor(10, 20), 1.2)
        self.assertAlmostEqual(wear_factor(-5, 20), 0.9)
        self.assertAlmostEqual(wear_factor(0, 50), 1.0)

    def test_scales_degradation_only(self):
        hot = adjust_for_temperature(self.model, 10, 50)
        self.assertTrue(hot.adjusted)
        self.assertIs(hot.unadjusted(), self.model)
        for c, f in self.model.compounds.items():
            self.assertAlmostEqual(hot.compounds[c].deg_per_lap, f.deg_per_lap * 1.5)
            self.assertAlmostEqual(hot.compounds[c].offset, f.offset)
        self.assertEqual(hot.driver_pace, self.model.driver_pace)
        self.assertEqual(hot.fuel_per_lap, self.model.fuel_per_lap)
        self.assertTrue(any(w.startswith("ASSUMED weather") for w in hot.warnings))
        self.assertFalse(any(w.startswith("ASSUMED") for w in self.model.warnings))

    def test_readjusting_starts_from_the_fitted_model(self):
        twice = adjust_for_temperature(adjust_for_temperature(self.model, 10, 50), 10, 20)
        self.assertIs(twice.unadjusted(), self.model)
        c = self.model.reference
        self.assertAlmostEqual(twice.compounds[c].deg_per_lap,
                               self.model.compounds[c].deg_per_lap * 1.2)

    def test_no_change_returns_fitted_model(self):
        self.assertIs(adjust_for_temperature(self.model, 0, 50), self.model)
        self.assertIs(adjust_for_temperature(self.model, 10, 0), self.model)

    def test_rejects_impossible_values(self):
        with self.assertRaises(ValueError):
            adjust_for_temperature(self.model, -30, 50)     # factor -0.5
        with self.assertRaises(ValueError):
            adjust_for_temperature(self.model, 31, 10)      # beyond +-30 C
        with self.assertRaises(ValueError):
            adjust_for_temperature(self.model, 10, 101)     # beyond +-100 %

    def test_pit_and_start_loss_do_not_move(self):
        base = Simulator(self.race, self.model)
        hot = Simulator(self.race, adjust_for_temperature(self.model, 10, 50))
        self.assertAlmostEqual(base.pit_loss.total, hot.pit_loss.total)
        self.assertAlmostEqual(base.start_loss.seconds, hot.start_loss.seconds)

    def test_hotter_track_with_more_wear_is_slower(self):
        strategy = real_strategy(self.race, 1)
        base = Simulator(self.race, self.model).simulate(1, strategy)
        hot = Simulator(self.race, adjust_for_temperature(self.model, 10, 50)).simulate(1, strategy)
        cool = Simulator(self.race, adjust_for_temperature(self.model, -10, 50)).simulate(1, strategy)
        self.assertGreater(hot.total_time, base.total_time)
        self.assertLess(cool.total_time, base.total_time)


class ArgsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = make_race(standard_plans())
        cls.race.weather = readings(temp=lambda s: 45.0)
        cls.model = fit_tyre_model(cls.race)

    def run_args(self, *argv):
        parser = argparse.ArgumentParser()
        add_temperature_args(parser)
        return apply_temperature_args(self.race, self.model, parser.parse_args(list(argv)))

    def test_no_flags_change_nothing(self):
        model, lines = self.run_args()
        self.assertIs(model, self.model)
        self.assertEqual(lines, [])

    def test_temperature_alone_has_no_effect(self):
        model, lines = self.run_args("--track-temp", "+10")
        self.assertIs(model, self.model)
        self.assertIn("no effect", lines[0])

    def test_wear_alone_has_no_effect(self):
        model, lines = self.run_args("--wear-per-10c", "20")
        self.assertIs(model, self.model)
        self.assertIn("no effect", lines[0])

    def test_both_flags_adjust_and_say_assumed(self):
        model, lines = self.run_args("--track-temp", "-5", "--wear-per-10c", "20")
        self.assertTrue(model.adjusted)
        self.assertIn("ASSUMED", lines[0])
        self.assertIn("x0.90", lines[0])


class CommandLineTests(unittest.TestCase):
    def test_usage(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([]), 2)
        self.assertIn("Usage", out.getvalue())


if __name__ == "__main__":
    unittest.main()
