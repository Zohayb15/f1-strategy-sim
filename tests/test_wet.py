"""Offline tests for f1sim.wet, on small synthetic wet races with known answers.

``wet_race`` builds a 30-lap race where rain falls on laps 10-20: slicks are
12 s slower then, inters 3 s slower; on a dry track inters are 4 s slower than
slicks. Fifteen drivers switch to inters on in-laps 8 to 12 and back on 20 to
24, once the rain has stopped; three more fit inters early, on lap 4, and stay
out on them to lap 24.
Lap times come from ``tests.test_tyres.make_race`` (pace, 5 s start loss, a
20 s stop split 10 s / 10 s, 0.1 s noise), with no compound offsets, wear or
fuel, plus the condition above.
"""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from f1sim.risk import MEASURED_SC_STOP_FRACTION
from f1sim.sim import RaceStart, Strategy, real_strategy
from f1sim.wet import (
    ESTIMATED, INTER, INTERPOLATED, MEASURED, NEUTRAL, SLICK, START, TO_SLICKS, TO_WET, WET,
    NotMeasuredError, Relation, WetModel, WetSimulator, _fit_relation, _stop_kind,
    borrow_green_pit_loss, estimate_wet_pit_loss, filled_on, find_wet_races, fit_wet_model,
    group_of, lazy_borrow, main,
    neutral_stop_text, race_stints, shift_switches, shift_table, switch_check, switches,
    tyre_changes, wet_holdout, wet_replay, wet_tyre_laps, _prepare, race_report,
)
from tests.test_redflag import mislabelled_race
from tests.test_tyres import PIT_LOSS, make_race

LAPS = 30
RAIN = range(10, 21)
NO_TYRE_EFFECT = {"offset": {}, "deg": {}, "fuel": 0.0}


def truth(lap: int, group: str) -> float:
    """Seconds the track adds on ``lap`` for a tyre type."""
    wet = lap in RAIN
    if group == SLICK:
        return 12.0 if wet else 0.0
    return 3.0 if wet else 4.0


def wet_plans():
    plans = {}
    for i in range(15):
        to_inters, back = 8 + i % 5, 20 + i % 5
        plans[i + 1] = (80.0 + 0.2 * i, [("MEDIUM", to_inters, 0),
                                          ("INTERMEDIATE", back - to_inters, 0),
                                          ("HARD", LAPS, 0)])
    for i in range(3):
        plans[16 + i] = (81.0 + 0.1 * i, [("SOFT", 4, 0), ("INTERMEDIATE", 20, 0),
                                          ("MEDIUM", LAPS, 0)])
    return plans


def wet_race(plans=None, race_control=(), neutral=None, seed=1):
    """``neutral``: lap -> lap time every car runs (a safety car)."""
    plans = plans or wet_plans()
    compound = {}
    for d, (_, plan) in plans.items():
        lap = 1
        for c, length, _ in plan:
            for n in range(lap, min(lap + length, LAPS + 1)):
                compound[(d, n)] = c
            lap += length

    def edit(d, n, t):
        if neutral and n in neutral:
            return neutral[n] + (t - round(t))   # keep the pit loss out; tiny noise
        return t + truth(n, group_of(compound[(d, n)]))

    race = make_race(plans, total_laps=LAPS, truth=NO_TYRE_EFFECT, seed=seed, edit=edit,
                     race_control=race_control)
    race.drivers.extend({"driver_number": d, "name_acronym": f"D{d:02d}",
                         "full_name": f"Driver {d}"} for d in plans)
    return race


def hand_model(condition, relations=None):
    cars = {n: {g: 5 for g in c} for n, c in condition.items()}
    return WetModel(race_name="Testland 2024", total_laps=30, start=RaceStart(),
                    driver_pace={1: 0.0}, condition=condition, cars=cars, neutral={},
                    start_value=5.0, relations=relations or {}, laps_used=0, iterations=1)


class Groups(unittest.TestCase):
    def test_group_of(self):
        self.assertEqual(group_of("medium"), SLICK)
        self.assertEqual(group_of("INTERMEDIATE"), INTER)
        self.assertEqual(group_of("WET"), WET)
        self.assertIsNone(group_of("UNKNOWN"))
        self.assertIsNone(group_of(None))

    def test_wet_tyre_laps(self):
        stints = [{"compound": "INTERMEDIATE", "lap_start": 5, "lap_end": 9},
                  {"compound": "WET", "lap_start": 10, "lap_end": None},
                  {"compound": "SOFT", "lap_start": 1, "lap_end": 4}]
        self.assertEqual(wet_tyre_laps(stints), 6)
        self.assertEqual(wet_tyre_laps(stints[2:]), 0)


class Relations(unittest.TestCase):
    def test_line(self):
        xs = [90.0, 92.0, 94.0, 96.0, 98.0]
        r = _fit_relation(INTER, SLICK, xs, [50.0 + 0.5 * x for x in xs])
        self.assertEqual(r.kind, "line")
        self.assertAlmostEqual(r.b, 0.5)
        self.assertAlmostEqual(r.predict(100.0), 100.0)

    def test_offset_when_too_few_too_alike_or_falling(self):
        cases = [([90.0, 95.0], [99.0, 101.0]),                       # 2 laps
                 ([90.0, 90.5, 91.0, 91.2, 91.4], [99.0] * 5),         # spread < 2 s
                 ([90.0, 92.0, 94.0, 96.0, 98.0], [104.0, 103.0, 102.0, 101.0, 100.0])]
        for xs, ys in cases:
            with self.subTest(xs=xs):
                r = _fit_relation(INTER, SLICK, xs, ys)
                self.assertEqual(r.kind, "offset")
                self.assertEqual(r.b, 1.0)
                gaps = sorted(y - x for x, y in zip(xs, ys))
                self.assertAlmostEqual(r.predict(0.0), gaps[len(gaps) // 2]
                                       if len(gaps) % 2 else sum(gaps) / 2)


class FillRules(unittest.TestCase):
    def setUp(self):
        rel = Relation(INTER, SLICK, 10.0, 1.0, 6, "line")
        self.model = hand_model({
            2: {SLICK: 90.0}, 3: {SLICK: 91.0}, 4: {SLICK: 92.0, INTER: 100.0},
            6: {INTER: 98.0}, 7: {INTER: 97.0}, 8: {INTER: 96.0}, 9: {INTER: 95.0},
            10: {INTER: 94.0}, 12: {SLICK: 85.0}, 14: {SLICK: 84.0},
        }, {(INTER, SLICK): rel})

    def test_measured(self):
        self.assertEqual(self.model.value(4, INTER), (100.0, MEASURED))

    def test_same_tyre_within_two_laps(self):
        self.assertEqual(self.model.value(5, INTER), (99.0, INTERPOLATED))   # 4 and 6
        self.assertEqual(self.model.value(13, SLICK), (84.5, INTERPOLATED))  # 12 and 14
        self.assertEqual(self.model.value(11, INTER), (94.0, INTERPOLATED))  # held from 10
        self.assertEqual(self.model.value(6, SLICK), (92.0, INTERPOLATED))   # held from 4

    def test_inters_from_slicks(self):
        value, source = self.model.value(14, INTER)   # no inters within 2 laps
        self.assertEqual(source, ESTIMATED)
        self.assertAlmostEqual(value, 94.0)

    def test_slicks_are_never_guessed_from_inters(self):
        with self.assertRaises(ValueError) as caught:
            self.model.value(8, SLICK)
        self.assertIn("never guessed", str(caught.exception))
        self.assertFalse(self.model.available(8, SLICK))
        self.assertTrue(self.model.available(8, INTER))

    def test_unmeasured_tyre_type(self):
        with self.assertRaises(ValueError) as caught:
            self.model.value(8, WET)
        self.assertIn("no lap with WET", str(caught.exception))

    def test_crossovers(self):
        model = hand_model({5: {SLICK: 90.0, INTER: 94.0}, 6: {SLICK: 99.0, INTER: 95.0},
                            7: {INTER: 95.0}, 8: {SLICK: 98.0, INTER: 96.0},
                            9: {SLICK: 91.0, INTER: 95.0}})
        self.assertEqual(model.crossovers(), [(6, "faster"), (9, "slower")])
        self.assertAlmostEqual(model.gap(6), -4.0)
        self.assertIsNone(model.gap(7))


class FitOnWetRace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = wet_race()
        cls.model = fit_wet_model(cls.race)
        cls.sim = WetSimulator(cls.race, cls.model)

    def test_driver_pace(self):
        pace = self.model.driver_pace
        self.assertEqual(len(pace), 18)
        for d in range(2, 16):
            self.assertAlmostEqual(pace[d] - pace[1], 0.2 * (d - 1), delta=0.1)

    def test_conditions_follow_the_truth(self):
        c = self.model.condition
        # Relative to lap 3 on slicks (dry), as the median driver's pace is unknown.
        base = c[3][SLICK]
        for n, cell in c.items():
            for g, value in cell.items():
                self.assertAlmostEqual(value - base, truth(n, g), delta=0.25, msg=(n, g))
        self.assertIn(INTER, c[7])          # the three early cars
        self.assertNotIn(SLICK, c[15])      # everyone on inters

    def test_crossover(self):
        self.assertEqual(self.model.crossovers(), [(10, "faster"), (22, "slower")])

    def test_pit_loss(self):
        pl = self.sim.pit_loss
        self.assertAlmostEqual(pl.total, PIT_LOSS, delta=0.3)
        self.assertGreater(pl.stops_used, 20)
        self.assertEqual(pl.neutral_source, "assumed")
        self.assertAlmostEqual(pl.neutral_total, pl.total * MEASURED_SC_STOP_FRACTION)

    def test_replay(self):
        rows, skipped = wet_replay(self.race, self.sim)
        self.assertEqual(len(rows), 18)
        self.assertEqual(skipped, [])
        for r in rows:
            self.assertLess(abs(r.error), 2.0, msg=r.acronym)

    def test_holdout(self):
        rows, skipped = wet_holdout(self.race)
        self.assertEqual(len(rows), 15)
        self.assertEqual({who for who, _ in skipped}, {"D16", "D17", "D18"})  # 2 clean laps
        for r in rows:
            self.assertLess(abs(r.error_per_lap), 0.15, msg=r.acronym)

    def test_switching_into_the_rain_late_costs_what_the_truth_says(self):
        d = 1   # inters on in-lap 8, back on 20
        real = self.sim.simulate(d, real_strategy(self.race, d))
        late = self.sim.simulate(d, Strategy(["MEDIUM", "INTERMEDIATE", "HARD"], [10, 20]))
        # Laps 9-10 on slicks instead of inters: lap 9 dry (-4 s), lap 10 wet (+9 s).
        self.assertAlmostEqual(late.total_time - real.total_time, 5.0, delta=0.4)
        sources = {row.lap_number: row.source for row in late.laps}
        self.assertEqual(sources[1], START)
        self.assertEqual(sources[9], MEASURED)

    def test_staying_on_slicks_in_the_rain_cannot_be_simulated(self):
        with self.assertRaises(ValueError) as caught:
            self.sim.simulate(1, Strategy(["MEDIUM", "INTERMEDIATE", "HARD"], [16, 20]))
        self.assertIn("SLICK on lap 14", str(caught.exception))

    def test_switch_check(self):
        checks, skipped = switch_check(self.race, self.sim)
        self.assertEqual(skipped, [])
        self.assertEqual(len(checks), 10)           # five drivers, two switches each
        for c in checks:
            self.assertGreaterEqual(c.lost, 0.0)
            self.assertLessEqual(c.tried[0], c.real_lap)
            self.assertGreaterEqual(c.tried[1], c.real_lap)


class HeldFromADryLap(unittest.TestCase):
    def test_slicks_held_from_a_dry_lap_look_too_fast(self):
        # A known weakness, kept visible: back on slicks on lap 19 while it still
        # rains on lap 20, slicks on lap 20 are held from dry lap 22 (the first
        # with 3 cars on slicks), so the model has that lap 12 s too fast.
        race = wet_race()
        sim = WetSimulator(race, fit_wet_model(race))
        result = sim.simulate(1, Strategy(["MEDIUM", "INTERMEDIATE", "HARD"], [8, 19]))
        rows = {r.lap_number: r for r in result.laps}
        self.assertEqual(rows[20].source, INTERPOLATED)
        wet_lap = rows[20].lap_time - sim.pit_loss.out_lap        # lap 20 is the out-lap
        self.assertAlmostEqual(wet_lap, rows[23].lap_time, delta=0.3)   # truth: + 12 s


class Switches(unittest.TestCase):
    def test_switch_kinds(self):
        s = Strategy(["MEDIUM", "INTERMEDIATE", "WET", "INTERMEDIATE", "SOFT", "HARD"],
                     [5, 10, 15, 20, 25])
        self.assertEqual(switches(s), [(0, TO_WET), (3, TO_SLICKS)])

    def test_shift(self):
        s = Strategy(["MEDIUM", "INTERMEDIATE", "HARD"], [8, 18])
        self.assertEqual(shift_switches(s, -2, 3).pit_laps, (6, 21))
        self.assertEqual(shift_switches(s).pit_laps, (8, 18))

    def test_shift_errors(self):
        dry = Strategy(["MEDIUM", "HARD"], [20])
        for kwargs, text in ((dict(to_wet=1), "never switched from slicks"),
                             (dict(to_slicks=1), "never switched from inters")):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError) as caught:
                shift_switches(dry, **kwargs)
            self.assertIn(text, str(caught.exception))
        s = Strategy(["MEDIUM", "INTERMEDIATE", "HARD"], [8, 10])
        with self.assertRaises(ValueError) as caught:
            shift_switches(s, to_wet=3)
        self.assertIn("out of order", str(caught.exception))
        with self.assertRaises(ValueError):
            shift_switches(s, to_wet=-8)

    def test_shift_table_reports_what_cannot_be_simulated(self):
        race = wet_race()
        sim = WetSimulator(race, fit_wet_model(race))
        s = real_strategy(race, 1)
        table = dict(shift_table(sim, 1, s, 1, LAPS))     # back to slicks, real lap 20
        self.assertEqual(sorted(table), list(range(15, 26)))
        self.assertNotIsInstance(table[20], str)
        self.assertIsInstance(table[15], str)       # slicks on laps 16-20: rain, no slicks
        self.assertIn("refused, not measured: slicks on lap(s) 16, 17, 18, 19, 20", table[15])
        self.assertIn("refused, not measured: inters on lap(s) 24", table[24])
        loose = dict(shift_table(sim, 1, s, 1, LAPS, allow_filled=True))
        self.assertIn("never guessed", loose[15])  # lap 16 cannot be filled at all
        self.assertNotIsInstance(loose[24], str)    # inters on lap 24 filled from lap 23

    def test_strict_simulate_names_every_unmeasured_lap(self):
        race = wet_race()
        sim = WetSimulator(race, fit_wet_model(race))
        real = real_strategy(race, 1)
        later = Strategy(["MEDIUM", "INTERMEDIATE", "HARD"], [8, 25])
        self.assertEqual(tyre_changes(real, later, LAPS), {21, 22, 23, 24, 25})
        with self.assertRaises(NotMeasuredError) as caught:
            sim.simulate(1, later, measured_laps=tyre_changes(real, later, LAPS))
        self.assertEqual(caught.exception.laps, [(24, INTER), (25, INTER)])
        text = str(caught.exception)
        self.assertIn("inters on lap(s) 24, 25 are not measured", text)
        self.assertIn("lap 24: slicks 9, inters 0", text)
        result = sim.simulate(1, later)              # not strict: filled from lap 23
        self.assertEqual(filled_on(result, {24, 25}), 2)

    def test_stop_kind(self):
        self.assertEqual(_stop_kind(10, set(), set()), "green")
        self.assertEqual(_stop_kind(10, {11}, set()), "neutral")
        self.assertEqual(_stop_kind(10, {10, 11}, {11}), "red")


class SafetyCar(unittest.TestCase):
    def test_neutral_laps_use_the_field_time(self):
        rc = [{"category": "SafetyCar", "lap_number": 14, "message": "SAFETY CAR DEPLOYED"},
              {"category": "SafetyCar", "lap_number": 15, "message": "SAFETY CAR IN THIS LAP"}]
        race = wet_race(race_control=rc, neutral={14: 120.0, 15: 120.0})
        model = fit_wet_model(race)
        self.assertNotIn(14, model.condition)
        self.assertAlmostEqual(model.neutral[14], 120.0, delta=0.6)
        sim = WetSimulator(race, model)
        result = sim.simulate(1, real_strategy(race, 1))
        rows = {r.lap_number: r for r in result.laps}
        self.assertEqual(rows[14].source, NEUTRAL)
        self.assertEqual(rows[16].source, NEUTRAL)    # restart lap
        self.assertEqual(rows[17].source, MEASURED)


class StopCostUnderSafetyCar(unittest.TestCase):
    def test_a_cost_of_zero_or_less_is_never_used(self):
        # Three cars pit under a safety car on laps 15-16 and lap faster than the
        # field's median there, so the measured stop cost comes out negative.
        plans = {d: (80.0 + 0.1 * d, [("MEDIUM", 15 if d <= 3 else 25, 0), ("HARD", 40, 0)])
                 for d in range(1, 7)}
        rc = [{"category": "SafetyCar", "lap_number": 15, "message": "SAFETY CAR DEPLOYED"},
              {"category": "SafetyCar", "lap_number": 16, "message": "SAFETY CAR IN THIS LAP"}]

        def edit(d, n, t):
            if n in (15, 16):
                return 100.0 if d <= 3 else 120.0
            return t

        race = make_race(plans, race_control=rc, edit=edit)
        model = fit_wet_model(race)
        pl = estimate_wet_pit_loss(race, model)
        self.assertEqual(pl.neutral_stops, 3)
        self.assertAlmostEqual(pl.neutral_rejected, -40.0, delta=0.5)
        self.assertEqual(pl.neutral_source, "assumed")
        self.assertGreater(pl.neutral_total, 0.0)
        self.assertAlmostEqual(pl.neutral_total, pl.total * MEASURED_SC_STOP_FRACTION)
        self.assertIn("not believable", neutral_stop_text(pl))
        sim = WetSimulator(race, model, pit_loss=pl)
        stop = sim.simulate(1, Strategy(["MEDIUM", "HARD"], [15]))
        none = sim.simulate(1, Strategy(["MEDIUM"]))
        self.assertGreater(stop.total_time, none.total_time)


def dry_race(year, circuit_key=None):
    """A dry race with green stops (a 20 s stop), for borrowing."""
    plans = {d: (80.0 + 0.1 * d, [("MEDIUM", 10 + d, 0), ("HARD", 40, 0)])
             for d in range(1, 9)}
    race = make_race(plans)
    race.session.update(year=year, circuit_key=circuit_key)
    return race


def safety_car_stops_race():
    """A wet race where every stop is next to a safety car: inters on in-lap
    9, slicks on in-lap 19, a safety car on laps 9-10 and 19-20."""
    plans = {d: (80.0 + 0.2 * d, [("MEDIUM", 9, 0), ("INTERMEDIATE", 10, 0), ("HARD", LAPS, 0)])
             for d in range(1, 13)}
    rc = []
    for first in (9, 19):
        rc += [{"category": "SafetyCar", "lap_number": first,
                "message": "SAFETY CAR DEPLOYED"},
               {"category": "SafetyCar", "lap_number": first + 1,
                "message": "SAFETY CAR IN THIS LAP"}]
    return wet_race(plans, race_control=rc, neutral={9: 130.0, 10: 130.0, 19: 130.0, 20: 130.0})


class BorrowedPitLossFromAnotherYear(unittest.TestCase):
    def loader(self, races):
        calls = []

        def load(year, place):
            calls.append(year)
            found = races.get(year)
            if isinstance(found, Exception):
                raise found
            if found is None:
                raise LookupError(f"No {year} race matches {place!r}")
            return found
        return load, calls

    def test_nearest_year_first_and_a_tie_goes_to_the_earlier_year(self):
        race = safety_car_stops_race()
        race.session["year"] = 2025
        load, calls = self.loader({2024: dry_race(2024), 2026: dry_race(2026)})
        b = borrow_green_pit_loss(race, years=range(2023, 2027), loader=load)
        self.assertEqual(calls, [2024])
        self.assertEqual((b.year, b.race_name), (2024, "Testland 2024"))
        self.assertAlmostEqual(b.total, PIT_LOSS, delta=0.3)
        self.assertEqual(b.stops_used, 8)
        self.assertEqual(b.skipped, [])

    def test_skips_missing_wet_and_other_circuit_years_and_says_why(self):
        race = safety_car_stops_race()
        race.session.update(year=2025, circuit_key=10)
        wet = wet_race()
        wet.session["year"] = 2026
        load, calls = self.loader({2024: dry_race(2024, circuit_key=99), 2026: wet,
                                   2023: dry_race(2023, circuit_key=10)})
        b = borrow_green_pit_loss(race, years=range(2022, 2027), loader=load)
        self.assertEqual(calls, [2024, 2026, 2023])
        self.assertEqual(b.year, 2023)
        reasons = dict(b.skipped)
        self.assertIn("different circuit", reasons[2024])
        self.assertIn("only a dry race is used", reasons[2026])
        self.assertIn("2024: ", b.describe())

    def test_refuses_when_no_year_works(self):
        race = safety_car_stops_race()
        race.session["year"] = 2025
        no_stops = make_race({d: (80.0, [("MEDIUM", 40, 0)]) for d in range(1, 6)})
        load, _ = self.loader({2024: no_stops})
        with self.assertRaises(ValueError) as caught:
            borrow_green_pit_loss(race, years=[2024, 2025, 2026], loader=load)
        text = str(caught.exception)
        self.assertIn("none could be borrowed", text)
        self.assertIn("2024: no green-flag pit stops", text)
        self.assertIn("2026: No 2026 race", text)

    def test_wet_pit_loss_uses_the_borrowed_green_loss_and_says_so(self):
        race = safety_car_stops_race()
        model = fit_wet_model(race)
        with self.assertRaises(ValueError) as caught:
            estimate_wet_pit_loss(race, model)
        self.assertIn("no green-flag stop", str(caught.exception))
        load, calls = self.loader({2023: dry_race(2023)})
        borrow = lazy_borrow(race, years=[2023, 2024], loader=load)
        pl = estimate_wet_pit_loss(race, model, borrow=borrow)
        self.assertEqual(pl.borrowed.race_name, "Testland 2023")
        self.assertAlmostEqual(pl.total, pl.borrowed.total)
        self.assertEqual(pl.stops_used, 8)               # the other race's stops
        # Every car pits on the safety car laps, so none runs a plain neutral lap
        # to measure against: the borrowed green loss x the safety car fraction.
        self.assertEqual(pl.neutral_source, "assumed")
        self.assertAlmostEqual(pl.neutral_total, pl.borrowed.total * MEASURED_SC_STOP_FRACTION)
        text = pl.green_text()
        for part in ("BORROWED, not measured in this race", "Testland 2023",
                     "median of 8 green stops there"):
            self.assertIn(part, text)
        rows, skipped = wet_holdout(race, borrow=borrow)
        self.assertEqual(len(rows), 12)
        self.assertEqual(calls, [2023])                  # borrowed once, then reused


class FindWetRaces(unittest.TestCase):
    def test_lists_only_races_with_wet_tyres(self):
        class Client:
            def get(self, endpoint, **params):
                if endpoint == "sessions":
                    return [{"session_key": 1, "location": "Dryland", "date_start": "2024-03-01"},
                            {"session_key": 2, "location": "Rainland", "date_start": "2024-04-01"},
                            {"session_key": 3, "location": "Future", "date_start": "2099-01-01"},
                            {"session_key": 4, "location": "Off", "is_cancelled": True}]
                return {1: [{"driver_number": 1, "compound": "SOFT", "lap_start": 1,
                             "lap_end": 50}],
                        2: [{"driver_number": 1, "compound": "INTERMEDIATE", "lap_start": 1,
                             "lap_end": 10},
                            {"driver_number": 2, "compound": "WET", "lap_start": 3,
                             "lap_end": 6}]}[params["session_key"]]

        found = find_wet_races([2024], Client(), now=lambda: 2.0e9)
        self.assertEqual([r.location for r in found], ["Rainland"])
        r = found[0]
        self.assertEqual((r.drivers, r.wet_laps, r.first_lap, r.last_lap), (2, 14, 1, 10))
        self.assertEqual(r.compounds, ["INTERMEDIATE", "WET"])


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = wet_race()

    def run_main(self, argv, race=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("f1sim.wet.load_race", return_value=race or self.race), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_race_report(self):
        code, text = self.run_main(["2024", "Testland"])
        self.assertEqual(code, 0)
        for part in ("Track condition", "inters faster from lap 10", "Replay", "Holdout",
                     "Switch check"):
            self.assertIn(part, text)
        text.encode("ascii")

    def test_driver_table(self):
        code, text = self.run_main(["2024", "Testland", "D01"])
        self.assertEqual(code, 0)
        self.assertIn("Switch to wet tyres on lap 8", text)
        self.assertIn("Switch to slicks on lap 20", text)
        self.assertIn("refused, not measured: slicks on lap(s) 12", text)

    def test_what_if(self):
        code, text = self.run_main(["2024", "Testland", "1", "--inters", "+2"])
        self.assertEqual(code, 0, msg=text)
        self.assertIn("Yours: MEDIUM 10 INTERMEDIATE 20 HARD", text)
        self.assertIn("slower than the real one", text)
        code, text = self.run_main(["2024", "Testland", "D01", "--strategy", "M 9 I 21 H"])
        self.assertEqual(code, 0, msg=text)
        self.assertIn("Yours: MEDIUM 9 INTERMEDIATE 21 HARD", text)

    def test_allow_filled_warns_and_leaves_filled_laps_out_of_the_scale(self):
        code, text = self.run_main(["2024", "Testland", "D01", "--slicks", "+5"])
        self.assertEqual(code, 1)
        self.assertIn("inters on lap(s) 24, 25 are not measured", text)
        code, text = self.run_main(["2024", "Testland", "D01", "--slicks", "+5",
                                    "--allow-filled"])
        self.assertEqual(code, 0, msg=text)
        self.assertIn("WARNING: this result rests on 2 filled lap(s) (not measured: 24, 25)",
                      text)
        self.assertIn("Rough scale, measured laps only", text)
        self.assertIn("the 2 filled lap(s) have no error figure", text)
        self.assertNotIn("too close to call", text)

    def test_strict_what_if_has_no_warning(self):
        code, text = self.run_main(["2024", "Testland", "D01", "--inters", "+1"])
        self.assertEqual(code, 0, msg=text)
        self.assertNotIn("WARNING", text)
        self.assertIn("Rough scale, measured laps only", text)

    def test_borrowed_pit_loss_is_named_in_every_report(self):
        race = safety_car_stops_race()
        borrowed = dry_race(2023)

        def load(year, place):
            if year == 2023:
                return borrowed
            raise LookupError(f"No {year} race matches {place!r}")
        with mock.patch("f1sim.wet._load_past_race", side_effect=load):
            code, text = self.run_main(["2024", "Testland"], race=race)
            self.assertEqual(code, 0, msg=text)
            self.assertIn("Pit loss BORROWED, not measured in this race", text)
            self.assertIn("borrowed from Testland 2023, not measured here", text)
            self.assertIn("borrowed from Testland 2023 here too", text)
            code, text = self.run_main(["2024", "Testland", "D01"], race=race)
            self.assertEqual(code, 0, msg=text)
            self.assertIn("Pit loss BORROWED", text)
        with mock.patch("f1sim.wet._load_past_race", side_effect=LookupError("none")):
            code, text = self.run_main(["2024", "Testland"], race=race)
        self.assertEqual(code, 1)
        self.assertIn("none could be borrowed from Testland in another year", text)

    def test_errors(self):
        dry = make_race({1: (80.0, [("MEDIUM", 20, 0), ("HARD", 20, 0)])})
        code, text = self.run_main(["2024", "Testland"], race=dry)
        self.assertEqual(code, 1)
        self.assertIn("no laps on intermediate or wet tyres", text)
        code, text = self.run_main(["2024", "Testland", "D01", "--inters", "+6"])
        self.assertEqual(code, 1)
        self.assertIn("slicks on lap(s) 12, 13, 14 are not measured", text)
        self.assertIn("lap 12: slicks 0, inters 12", text)
        self.assertIn("--allow-filled", text)
        for argv in (["2024"], ["2024", "Testland", "--inters", "1"],
                     ["--find", "2024"], ["--find", "2024", "Testland"],
                     ["--find", "2024", "Testland", "D01"],
                     ["2024", "Testland", "D01", "--inters", "1", "--strategy", "M 9 I"]):
            with self.subTest(argv=argv):
                code, _ = self.run_main(argv)
                self.assertEqual(code, 2)


class MislabelledIntersAreRelabelled(unittest.TestCase):
    """Spa 2025: OpenF1 labels laps 2-12 MEDIUM though the cars are on inters.
    ``mislabelled_race`` (tests.test_redflag) is that race; the wet tools read
    the same relabelled stints as the dry ones (``tyres.stints_for``)."""

    @classmethod
    def setUpClass(cls):
        cls.race = mislabelled_race()
        cls.rows = _prepare(cls.race)
        cls.model = fit_wet_model(cls.race, rows=cls.rows)

    def test_stints_and_wet_laps(self):
        self.assertEqual(wet_tyre_laps(self.race.stints), 10)    # OpenF1's lap 1 only
        self.assertEqual(wet_tyre_laps(race_stints(self.race)), 120)   # 10 cars x laps 1-12
        self.assertEqual(self.race.stints_for(1)[1]["compound"], "MEDIUM")   # race unchanged
        self.assertEqual({s["compound"] for s in race_stints(self.race)
                          if s["lap_start"] == 2 and s["driver_number"] == 1}, {INTER})

    def test_laps_are_inters_not_slicks(self):
        groups = {r.lap: r.group for r in self.rows if r.driver == 1}
        self.assertEqual({groups[n] for n in range(1, 13)}, {INTER})
        self.assertEqual(groups[13], SLICK)

    def test_condition_is_measured_on_inters(self):
        for n in range(3, 12):
            self.assertEqual(set(self.model.condition[n]), {INTER}, msg=n)
            self.assertEqual(self.model.cars[n][INTER], 10)

    def test_replay_runs_instead_of_refusing_every_driver(self):
        sim = WetSimulator(self.race, self.model, rows=self.rows, borrow=lazy_borrow(self.race))
        rows, skipped = wet_replay(self.race, sim)
        self.assertEqual(len(rows), 10)
        self.assertEqual(skipped, [])
        self.assertEqual(rows[0].strategy.compounds[0], INTER)

    def test_report_counts_the_relabelled_laps(self):
        text = race_report(self.race)
        self.assertIn("120 laps on inters or wets", text)
        self.assertNotIn("no lap with INTERMEDIATE", text)


if __name__ == "__main__":
    unittest.main()
