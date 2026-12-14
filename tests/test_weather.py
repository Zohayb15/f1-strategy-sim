"""Offline tests for f1sim.weather and the rain filter in f1sim.tyres."""

import argparse
import dataclasses
import io
import random
import unittest
from contextlib import redirect_stdout

from f1sim.sim import Simulator, real_strategy
from f1sim.tyres import NOT_DRY, RAIN, REASONS, clean_laps, fit_tyre_model
from f1sim.weather import (
    MEASURED_WEAR_PCT, VARIANTS, CompoundPoint, add_temperature_args, adjust_for_temperature,
    apply_temperature_args, collect_across, fit_across, fit_variants, main, rain_laps,
    leave_one_out, measured_wear_label, study_race, summarize, temperature_check, wear_factor,
    wear_source,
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
        self.assertTrue(any(w.startswith("Weather what-if, your setting") for w in hot.warnings))
        self.assertFalse(any(w.startswith("Weather what-if") for w in self.model.warnings))

    def test_readjusting_starts_from_the_fitted_model(self):
        twice = adjust_for_temperature(adjust_for_temperature(self.model, 10, 50), 10, 20)
        self.assertIs(twice.unadjusted(), self.model)
        c = self.model.reference
        self.assertAlmostEqual(twice.compounds[c].deg_per_lap,
                               self.model.compounds[c].deg_per_lap * 1.2)

    def test_warns_when_wear_starts_downhill(self):
        hot = adjust_for_temperature(self.model, 10, 50)
        self.assertFalse(any("starts downhill" in w for w in hot.warnings))
        c = self.model.reference
        f = self.model.compounds[c]
        downhill = dataclasses.replace(self.model, compounds={
            **self.model.compounds, c: dataclasses.replace(f, deg_per_lap=-abs(f.deg_per_lap))})
        hot = adjust_for_temperature(downhill, 10, 50)
        self.assertEqual([w for w in hot.warnings if "starts downhill" in w],
                         [f"{c}'s fitted wear starts downhill (new tyres gaining time), so scaling "
                          f"its wear by x1.50 makes its early laps faster; read {c} results "
                          f"under this what-if with care."])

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

    def test_temperature_alone_uses_measured_wear(self):
        model, lines = self.run_args("--track-temp", "+10")
        self.assertTrue(model.adjusted)
        self.assertEqual(model.wear_pct_per_10c, MEASURED_WEAR_PCT)
        self.assertIn("measured", lines[0])
        self.assertIn("your setting: track +10 C", lines[0])
        self.assertNotIn("ASSUMED", lines[0])
        self.assertNotIn("set by you", lines[0])
        c = self.model.reference
        self.assertAlmostEqual(model.compounds[c].deg_per_lap,
                               self.model.compounds[c].deg_per_lap * wear_factor(10, MEASURED_WEAR_PCT))

    def test_zero_wear_turns_temperature_off(self):
        model, lines = self.run_args("--track-temp", "+10", "--wear-per-10c", "0")
        self.assertIs(model, self.model)
        self.assertIn("no effect", lines[0])

    def test_help_text_formats(self):
        parser = argparse.ArgumentParser()
        add_temperature_args(parser)
        self.assertIn("measured", parser.format_help())

    def test_measured_default_is_labelled(self):
        self.assertIn("measured", measured_wear_label())
        self.assertIn("95 % range", measured_wear_label())
        self.assertIn("set by you, not measured", wear_source(MEASURED_WEAR_PCT + 1))

    def test_wear_alone_has_no_effect(self):
        model, lines = self.run_args("--wear-per-10c", "20")
        self.assertIs(model, self.model)
        self.assertIn("no effect", lines[0])

    def test_both_flags_adjust_and_say_who_set_them(self):
        model, lines = self.run_args("--track-temp", "-5", "--wear-per-10c", "20")
        self.assertTrue(model.adjusted)
        self.assertIn("your setting: track -5 C", lines[0])
        self.assertIn("x0.90", lines[0])
        self.assertIn("set by you, not measured", lines[0])
        self.assertNotIn("ASSUMED", lines[0])


def across_points(beta=0.004, relative=None, noise=0.002, seed=3, fuel=lambda c, y: "fitted"):
    """Synthetic fitted compounds: 6 circuits x 4 years x 3 compounds with
    known circuit, year and compound effects and a known temperature effect.
    ``relative``: instead, wear = cell base x (1 + relative x (T - circuit mean T))."""
    rng = random.Random(seed)
    circuits = {f"C{i}": (0.02 * i, 30.0 + 4 * i) for i in range(6)}
    years = {2023: 0.0, 2024: 0.01, 2025: -0.005, 2026: 0.02}
    compounds = {"SOFT": 0.06, "MEDIUM": 0.03, "HARD": 0.0}
    points = []
    for c, (c_eff, c_temp) in circuits.items():
        swings = [rng.uniform(-8, 8) for _ in years]
        mean_swing = sum(swings) / len(swings)
        for (y, y_eff), swing in zip(years.items(), swings):
            temp = c_temp + swing - mean_swing
            for k, k_eff in compounds.items():
                if relative is None:
                    deg = 0.03 + c_eff + y_eff + k_eff + beta * temp
                else:
                    deg = (0.05 + c_eff + k_eff) * (1 + relative * (temp - c_temp))
                points.append(CompoundPoint(year=y, circuit=c, compound=k, temp=temp,
                                            deg=deg + rng.gauss(0.0, noise), stderr=noise,
                                            laps=100, stints=8, fuel_source=fuel(c, y)))
    return points


class AcrossFitTests(unittest.TestCase):
    def test_recovers_known_beta(self):
        fit = fit_across(across_points(beta=0.004))
        self.assertAlmostEqual(fit.beta, 0.004, delta=3 * fit.stderr)
        self.assertLess(fit.stderr, 0.0005)
        self.assertEqual((fit.points, fit.races, fit.circuits_repeated), (72, 24, 6))
        eff, se = fit.per_10c
        self.assertAlmostEqual(eff, fit.beta * 10)

    def test_zero_effect_is_found_as_zero(self):
        fit = fit_across(across_points(beta=0.0))
        self.assertLess(abs(fit.beta), 3 * fit.stderr)

    def test_relative_variant_gives_percent_per_10c(self):
        points = across_points(relative=0.02, noise=0.0005)   # +20 % per 10 C
        fit = fit_across(points, ("cell", "year"), relative=True)
        eff, se = fit.per_10c
        self.assertTrue(fit.relative)
        self.assertAlmostEqual(eff, 20.0, delta=max(3 * se, 1.0))

    def test_every_variant_fits(self):
        for name, fit, why in fit_variants(across_points()):
            self.assertIsNotNone(fit, f"{name}: {why}")
        self.assertEqual(len(fit_variants(across_points())), len(VARIANTS))

    def test_keep_filters_points(self):
        points = across_points(fuel=lambda c, y: "fitted" if y != 2024 else "assumed")
        fit = fit_across(points, keep=lambda p: p.fuel_source == "fitted")
        self.assertEqual(fit.races, 18)

    def test_leave_one_out_drops_each_group(self):
        runs = leave_one_out(across_points(beta=0.004), "s/lap: circuit + year + compound",
                             "year")
        self.assertEqual([g for g, _ in runs], [2023, 2024, 2025, 2026])
        for _, eff in runs:
            self.assertAlmostEqual(eff, 0.04, delta=0.01)

    def test_one_race_per_circuit_cannot_be_fitted(self):
        points = [p for p in across_points() if int(p.circuit[1]) % 4 == p.year - 2023]
        with self.assertRaises(ValueError):
            fit_across(points)


class FakeClient:
    def __init__(self, sessions, race):
        self.sessions, self.race = sessions, race

    def get(self, endpoint, **params):
        if endpoint == "sessions":
            return [s for s in self.sessions if s["year"] == params["year"]]
        return getattr(self.race, endpoint)


class AcrossRaceTests(unittest.TestCase):
    def test_dry_race_gives_mean_temperature_and_compounds(self):
        race = make_race(standard_plans())
        race.weather = readings(temp=lambda s: 50.0 - s / 1000.0)
        record, why = study_race(race)
        self.assertIsNone(why)
        self.assertLess(record.temp_min, record.temp)
        self.assertLess(record.temp, record.temp_max)
        self.assertEqual({p.compound for p in record.points}, {"SOFT", "MEDIUM", "HARD"})
        model = fit_tyre_model(race)
        for p in record.points:
            self.assertAlmostEqual(p.deg, model.compounds[p.compound].deg_per_lap)
            self.assertEqual(p.temp, record.temp)

    def test_wet_race_is_left_out(self):
        race = make_race(standard_plans())
        race.weather = readings(rain=lambda s: 600 <= s <= 2400)
        record, why = study_race(race)
        self.assertIsNone(record)
        self.assertIn("wet", why)

    def test_zero_readings_count_as_missing(self):
        race = make_race(standard_plans())
        race.weather = readings(temp=lambda s: 0.0 if s == 1200 else 40.0)
        record, _ = study_race(race)
        self.assertAlmostEqual(record.temp, 40.0)
        self.assertEqual(summarize(race).track_min, 40.0)

    def test_race_without_temperatures_is_left_out(self):
        record, why = study_race(make_race(standard_plans()))
        self.assertIsNone(record)
        self.assertIn("temperature", why)

    def test_collect_skips_cancelled_and_future_races(self):
        race = make_race(standard_plans())
        race.weather = readings()
        base = {"session_name": "Race", "year": 2024, "circuit_short_name": "Testring"}
        sessions = [dict(base, session_key=1, location="Testland",
                         date_start="2024-09-01T13:00:00+00:00"),
                    dict(base, session_key=2, location="Gone", is_cancelled=True,
                         date_start="2024-10-01T13:00:00+00:00"),
                    dict(base, session_key=3, location="Later",
                         date_start="2099-10-01T13:00:00+00:00")]
        records, notes = collect_across([2024], FakeClient(sessions, race),
                                        now=lambda: 2.0e9)
        self.assertEqual([r.circuit for r in records], ["Testring"])
        self.assertEqual(len(notes), 2)
        self.assertIn("cancelled", notes[0])
        self.assertIn("not run yet", notes[1])


class CommandLineTests(unittest.TestCase):
    def test_usage(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main([]), 2)
        self.assertIn("Usage", out.getvalue())

    def test_across_usage(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["--across", "Monza"]), 2)
        self.assertIn("--across", out.getvalue())


if __name__ == "__main__":
    unittest.main()
