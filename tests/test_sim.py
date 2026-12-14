"""Offline tests for f1sim.sim, on synthetic races with known answers.

``make_race`` (from test_tyres) builds lap times that follow the tyre model
exactly, plus noise, with a 5 s start loss on lap 1 and a 20 s pit stop split
10 s on the in-lap and 10 s on the out-lap.
"""

import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from f1sim.sim import (
    PitLoss, Simulator, StartLoss, Strategy, estimate_pit_loss, estimate_start_loss, holdout,
    main, match_stops, official_check, real_strategy, replay, simulate,
)
from f1sim.tyres import fit_tyre_model
from tests.test_tyres import PIT_LOSS, TRUTH, make_race, standard_plans

START_LOSS = 5.0   # what make_race adds to lap 1


def truth_total(pace, plan, total_laps, laps=None):
    """Noise-free race time for one make_race plan, over ``laps`` laps."""
    laps = laps or total_laps
    time, lap = 0.0, 1
    stints = []
    for compound, length, age0 in plan:
        if lap > total_laps:
            break
        end = min(lap + length - 1, total_laps)
        stints.append((compound, lap, end, age0))
        lap = end + 1
    for k, (compound, start, end, age0) in enumerate(stints):
        for n in range(start, min(end, laps) + 1):
            t = pace - TRUTH["fuel"] * n + TRUTH["offset"][compound] \
                + TRUTH["deg"][compound] * (age0 + n - start)
            if n == 1:
                t += START_LOSS
            if n == end and k < len(stints) - 1:
                t += PIT_LOSS / 2
            if n == start and k > 0:
                t += PIT_LOSS / 2
            time += t
    return time


class StrategyValidation(unittest.TestCase):
    def test_valid_and_normalised(self):
        s = Strategy(["medium", " Hard "], [15])
        self.assertEqual(s.compounds, ("MEDIUM", "HARD"))
        self.assertEqual(s.pit_laps, (15,))
        self.assertEqual(s.start_ages, (0, 0))
        self.assertEqual(s.label(), "MEDIUM 15 HARD")
        self.assertEqual(Strategy(["HARD"]).label(), "HARD")
        self.assertEqual(s, Strategy(("MEDIUM", "HARD"), (15,), (0, 0)))
        self.assertEqual(len({s, Strategy(["MEDIUM", "HARD"], [15])}), 1)  # hashable

    def test_errors(self):
        cases = [
            (dict(compounds=[]), "at least one compound"),
            (dict(compounds="MEDIUM"), "not a string"),
            (dict(compounds=["MEDIUM", "SUPERSOFT"], pit_laps=[10]), "unknown compound"),
            (dict(compounds=["MEDIUM", "HARD"]), "need 1 pit lap"),
            (dict(compounds=["MEDIUM"], pit_laps=[10]), "need 0 pit lap"),
            (dict(compounds=["MEDIUM", "HARD", "HARD"], pit_laps=[20, 20]), "strictly increasing"),
            (dict(compounds=["MEDIUM", "HARD", "HARD"], pit_laps=[30, 20]), "strictly increasing"),
            (dict(compounds=["MEDIUM", "HARD"], pit_laps=[0]), "before lap 1"),
            (dict(compounds=["MEDIUM", "HARD"], pit_laps=[10.5]), "whole lap"),
            (dict(compounds=["MEDIUM", "HARD"], pit_laps=[True]), "whole lap"),
            (dict(compounds=["MEDIUM", "HARD"], pit_laps=[10], start_ages=[0]), "start age"),
            (dict(compounds=["MEDIUM", "HARD"], pit_laps=[10], start_ages=[0, -1]), ">= 0"),
        ]
        for kwargs, text in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError) as caught:
                    Strategy(**kwargs)
                self.assertIn(text, str(caught.exception))

    def test_pit_laps_must_fit_the_race(self):
        s = Strategy(["MEDIUM", "HARD"], [40])
        s.check_laps(41)
        with self.assertRaises(ValueError) as caught:
            s.check_laps(40)
        self.assertIn("pit laps must be 1 to 39", str(caught.exception))

    def test_two_dry_compounds(self):
        self.assertTrue(Strategy(["MEDIUM", "HARD"], [20]).uses_two_dry_compounds())
        self.assertFalse(Strategy(["HARD", "HARD"], [20]).uses_two_dry_compounds())
        self.assertFalse(Strategy(["INTERMEDIATE", "MEDIUM"], [20]).uses_two_dry_compounds())
        self.assertTrue(Strategy(["WET", "SOFT", "HARD"], [5, 20]).uses_two_dry_compounds())

    def test_stints(self):
        s = Strategy(["MEDIUM", "HARD", "SOFT"], [10, 30], [2, 0, 1])
        self.assertEqual(s.stints(40), [("MEDIUM", 1, 10, 2), ("HARD", 11, 30, 0),
                                        ("SOFT", 31, 40, 1)])


class RealStrategy(unittest.TestCase):
    def test_normal(self):
        race = make_race({1: (80.0, [("MEDIUM", 15, 0), ("HARD", 20, 3)])}, total_laps=35)
        s = real_strategy(race, 1)
        self.assertEqual(s, Strategy(["MEDIUM", "HARD"], [15], [0, 3]))

    def test_one_lap_first_stint(self):
        # Like Leclerc at Spielberg 2024: pitted at the end of lap 1.
        race = make_race({1: (80.0, [("MEDIUM", 1, 0), ("HARD", 39, 0)])})
        self.assertEqual(real_strategy(race, 1), Strategy(["MEDIUM", "HARD"], [1]))

    def test_gap_between_stints(self):
        race = make_race({1: (80.0, [("MEDIUM", 15, 0), ("HARD", 20, 0)])}, total_laps=35)
        race.stints[0]["lap_end"] = 12           # laps 13-14 in no stint
        notes = []
        self.assertEqual(real_strategy(race, 1, notes=notes).pit_laps, (15,))
        self.assertTrue(any("laps 13-15 are in no stint" in n for n in notes))

    def test_split_stint_without_a_stop_is_merged(self):
        race = make_race({1: (80.0, [("MEDIUM", 10, 0), ("MEDIUM", 10, 10), ("HARD", 20, 0)])})
        race.pit[:] = [p for p in race.pit if p["lap_number"] != 10]
        for lap in race.laps:
            if lap["lap_number"] == 11:
                lap["is_pit_out_lap"] = False
        notes = []
        s = real_strategy(race, 1, notes=notes)
        self.assertEqual(s, Strategy(["MEDIUM", "HARD"], [20]))
        self.assertTrue(any("treated as one stint" in n for n in notes))

    def test_stint_starting_a_lap_early(self):
        # Like Montreal, Melbourne and Monaco: the stint data starts the new
        # tyre on the in-lap; the pit record and the out-lap are a lap later.
        race = make_race({1: (80.0, [("MEDIUM", 15, 0), ("HARD", 25, 0)])})
        race.stints[0]["lap_end"] = 14
        race.stints[1]["lap_start"] = 15
        notes = []
        self.assertEqual(real_strategy(race, 1, notes=notes).pit_laps, (15,))
        self.assertTrue(any("starts the new tyre on lap 15" in n for n in notes))
        self.assertFalse(any("no tyre change" in n for n in notes))

    def test_missing_age_and_stop_without_tyre_change(self):
        race = make_race({1: (80.0, [("MEDIUM", 15, 0), ("HARD", 25, 0)])})
        race.stints[1]["tyre_age_at_start"] = None
        race.pit.append({"driver_number": 1, "lap_number": 30, "pit_duration": 35.0})
        notes = []
        s = real_strategy(race, 1, notes=notes)
        self.assertEqual(s.start_ages, (0, 0))
        self.assertTrue(any("no tyre age" in n for n in notes))
        self.assertTrue(any("lap 30 with no tyre change" in n for n in notes))

    def test_truncated_to_completed_laps(self):
        race = make_race({1: (80.0, [("MEDIUM", 15, 0), ("HARD", 25, 0)])})
        self.assertEqual(real_strategy(race, 1, laps=14), Strategy(["MEDIUM"]))
        self.assertEqual(real_strategy(race, 1, laps=16), Strategy(["MEDIUM", "HARD"], [15]))

    def test_errors(self):
        def broken(edit):
            race = make_race({1: (80.0, [("MEDIUM", 15, 0), ("HARD", 25, 0)])})
            edit(race)
            return race

        cases = [
            (lambda r: r.stints.clear(), "no tyre stints"),
            (lambda r: r.stints[1].update(compound=None), "compound missing"),
            (lambda r: r.stints[1].update(compound="UNKNOWN"), "compound UNKNOWN"),
            (lambda r: r.stints[0].update(lap_start=3), "starts on lap 3"),
            (lambda r: r.stints[1].update(lap_start=None), "no start lap"),
            (lambda r: r.stints[1].update(lap_start=1), "two stints start on lap 1"),
        ]
        for edit, text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    real_strategy(broken(edit), 1)
                self.assertIn(text, str(caught.exception))


def start_a_lap_early(race, driver=1):
    """Make the stint data start every new tyre on the in-lap, as OpenF1 does
    at Montreal, Melbourne and Monaco; the pit rows and out-laps stay."""
    stints = sorted((s for s in race.stints if s["driver_number"] == driver),
                    key=lambda s: s["lap_start"])
    for before, after in zip(stints, stints[1:]):
        before["lap_end"] -= 1
        after["lap_start"] -= 1


SAFETY_CAR = [{"category": "SafetyCar", "lap_number": 25, "message": "SAFETY CAR DEPLOYED"},
              {"category": "SafetyCar", "lap_number": 29, "message": "SAFETY CAR IN THIS LAP"}]
# MEDIUM to HARD on lap 15, then three laps through the pit lane (in-laps 25,
# 26 and 27) on the same HARD set: the stint data splits each time, and the
# tyre age carries on.
PASS_PLAN = [("MEDIUM", 15, 0), ("HARD", 10, 0), ("HARD", 1, 10), ("HARD", 1, 11),
             ("HARD", 13, 12)]


class PitLanePasses(unittest.TestCase):
    """The pit lane records that real_strategy has to pair with stint changes
    (Montreal 2025, Monte Carlo 2026 and Kuala Lumpur 2026 used to fail with
    "pit laps must be strictly increasing")."""

    def test_passes_under_a_safety_car_are_not_stops(self):
        for early in (False, True):
            with self.subTest(early=early):
                race = make_race({1: (80.0, PASS_PLAN)}, race_control=SAFETY_CAR)
                if early:
                    start_a_lap_early(race)
                notes = []
                s = real_strategy(race, 1, notes=notes)
                self.assertEqual(s, Strategy(["MEDIUM", "HARD"], [15], [0, 0]))
                self.assertEqual(sum("a pass through the pit lane" in n for n in notes), 3)
                self.assertFalse(any("no tyre change" in n for n in notes))

    def test_same_tyres_on_green_laps_stay_stops(self):
        # No neutralised lap: a stop with no tyre change (a stop-go penalty)
        # costs real time, so it is still simulated as a stop.
        race = make_race({1: (80.0, PASS_PLAN)})
        s = real_strategy(race, 1)
        self.assertEqual(s.pit_laps, (15, 25, 26, 27))
        self.assertEqual(s.start_ages, (0, 0, 10, 11, 12))

    def test_changes_on_consecutive_laps_each_keep_their_pit_record(self):
        # Like Monte Carlo 2026 under the red flag: tyres changed on the in-laps
        # 20, 25 and 26. With the stint data starting a lap early, the stint
        # starting on lap 26 also fits lap 25's record; it must not take it.
        plan = [("MEDIUM", 20, 0), ("SOFT", 5, 0), ("SOFT", 1, 7), ("SOFT", 14, 0)]
        for early in (False, True):
            with self.subTest(early=early):
                race = make_race({1: (80.0, plan)})
                if early:
                    start_a_lap_early(race)
                s = real_strategy(race, 1)
                self.assertEqual(s, Strategy(["MEDIUM", "SOFT", "SOFT", "SOFT"],
                                             [20, 25, 26], [0, 0, 7, 0]))

    def test_a_one_lap_stint_does_not_take_the_next_stops_record(self):
        # Like Kuala Lumpur 2026: SOFT lap 1, INTERMEDIATE lap 2 (no pit record
        # on lap 1), SOFT from lap 3 after the pit record on lap 2.
        race = make_race({1: (80.0, [("SOFT", 1, 0), ("INTERMEDIATE", 1, 0), ("SOFT", 38, 2)])})
        race.pit[:] = [p for p in race.pit if p["lap_number"] != 1]
        for lap in race.laps:
            if lap["lap_number"] == 2:
                lap["is_pit_out_lap"] = False
        notes = []
        s = real_strategy(race, 1, notes=notes)
        self.assertEqual(s, Strategy(["SOFT", "INTERMEDIATE", "SOFT"], [1, 2], [0, 0, 2]))
        self.assertTrue(any("no pit stop is recorded; treated as a stop on lap 1" in n
                            for n in notes))

    def test_two_changes_that_cannot_be_told_apart_are_refused(self):
        # No pit records at all (as Melbourne 2023): one pit-out lap, on lap
        # 11, for two tyre changes on laps 10 and 11.
        race = make_race({1: (80.0, [("MEDIUM", 9, 0), ("HARD", 1, 0), ("SOFT", 30, 0)])})
        race.pit[:] = []
        for lap in race.laps:
            if lap["lap_number"] == 10:
                lap["is_pit_out_lap"] = False
        with self.assertRaises(ValueError) as caught:
            real_strategy(race, 1)
        self.assertIn("cannot be told apart", str(caught.exception))
        self.assertIn("lap 10", str(caught.exception))

    def test_match_stops(self):
        # Exact readings, then early ones; each record used once.
        self.assertEqual(match_stops([16, 26], {15, 25}, {16, 26}), [15, 25])
        self.assertEqual(match_stops([15, 25], {15, 25}, {16, 26}), [15, 25])
        # Kuala Lumpur: one record, two stints; the exact reading wins.
        self.assertEqual(match_stops([2, 3], {2}, {3}), [None, 2])
        # Consecutive early starts each keep their own record.
        self.assertEqual(match_stops([67, 68], {67, 68}, {68, 69}), [67, 68])
        # A pass takes whichever record fits and shares it.
        self.assertEqual(match_stops([67, 68], {67}, {68}, [False, True]), [67, 67])
        self.assertEqual(match_stops([30], set(), set()), [None])


class Losses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = make_race(standard_plans())
        cls.model = fit_tyre_model(cls.race)

    def test_pit_loss_matches_truth(self):
        pl = estimate_pit_loss(self.race, self.model)
        self.assertAlmostEqual(pl.in_lap, PIT_LOSS / 2, delta=0.3)
        self.assertAlmostEqual(pl.out_lap, PIT_LOSS / 2, delta=0.3)
        self.assertAlmostEqual(pl.total, pl.in_lap + pl.out_lap)
        self.assertEqual(pl.stops_used, 15)   # every stop in standard_plans(40)
        self.assertEqual(pl.excluded, {})

    def test_pit_loss_spread_and_standard_error(self):
        # Each stop adds noise from two laps (0.1 s each) plus fit error, so
        # the per-stop spread is a few tenths of a second.
        pl = estimate_pit_loss(self.race, self.model)
        self.assertGreater(pl.spread, 0.05)
        self.assertLess(pl.spread, 0.5)
        self.assertAlmostEqual(pl.total_stderr, 1.2533 * pl.spread / 15 ** 0.5)
        self.assertEqual(PitLoss(4.0, 16.0, 20.0, 0).total_stderr, 0.0)   # old form still works

    def test_start_loss_matches_truth(self):
        sl = estimate_start_loss(self.race, self.model)
        self.assertAlmostEqual(sl.seconds, START_LOSS, delta=0.3)
        self.assertEqual(sl.drivers_used, 10)

    def test_stops_near_a_safety_car_are_left_out(self):
        rc = [{"category": "SafetyCar", "lap_number": 15, "message": "SAFETY CAR DEPLOYED"},
              {"category": "SafetyCar", "lap_number": 16, "message": "SAFETY CAR IN THIS LAP"}]
        race = make_race(standard_plans(), race_control=rc)
        pl = estimate_pit_loss(race, fit_tyre_model(race))
        # Laps 15-16 plus restart lap 17: drivers 2 and 4 pit on lap 16.
        self.assertEqual(pl.excluded, {"safety car / VSC nearby": 2})
        self.assertEqual(pl.stops_used, 13)
        self.assertAlmostEqual(pl.total, PIT_LOSS, delta=0.5)

    def test_lap_one_stops_and_unfitted_compounds_are_left_out(self):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 1, 0), ("HARD", 39, 0)])
        plans[12] = (80.0, [("MEDIUM", 20, 0), ("WET", 20, 0)])
        race = make_race(plans)
        model = fit_tyre_model(race)
        pl = estimate_pit_loss(race, model)
        self.assertEqual(pl.excluded, {"in-lap is lap 1 (start)": 1, "unfitted compound": 1})
        self.assertEqual(estimate_start_loss(race, model).drivers_used, 11)  # not driver 11

    def test_no_green_stops_is_an_error(self):
        plans = {d: (80.0 + 0.1 * d, [("MEDIUM", 40, 0)]) for d in range(1, 6)}
        race = make_race(plans)
        with self.assertRaises(ValueError) as caught:
            estimate_pit_loss(race, fit_tyre_model(race))
        self.assertIn("no green-flag pit stops", str(caught.exception))


class Simulate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = standard_plans()
        cls.race = make_race(cls.plans)
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_replay_matches_truth(self):
        # Fitted numbers carry noise, so allow about 0.06 s/lap per driver
        # (seeds 1-6 give at most 1.9 s) and less on average.
        errors = []
        for d, (pace, plan) in self.plans.items():
            strategy = real_strategy(self.race, d)
            result = self.sim.simulate(d, strategy)
            self.assertEqual(result.n_laps, 40)
            error = result.total_time - truth_total(pace, plan, 40)
            self.assertLess(abs(error), 2.5, msg=f"driver {d}")
            errors.append(error)
            self.assertAlmostEqual(result.total_time, sum(r.lap_time for r in result.laps))
        self.assertLess(sum(abs(e) for e in errors) / len(errors), 1.2)
        self.assertLess(abs(sum(errors) / len(errors)), 0.5)   # no bias

    def test_replay_report(self):
        rep = replay(self.race, self.model, self.sim)
        self.assertEqual(len(rep.rows), 10)
        self.assertEqual(rep.skipped, [])
        stats = rep.stats()
        self.assertLess(stats["mean_abs"], 1.5)
        for row in rep.rows:
            self.assertEqual(row.green_laps, 40)          # no safety car here
            self.assertAlmostEqual(row.green_error, row.error)
            self.assertIsNone(row.official_time)

    def test_lap_rows(self):
        s = Strategy(["MEDIUM", "HARD", "HARD"], [10, 11], [2, 0, 4])
        rows = self.sim.simulate(1, s).laps
        self.assertEqual([r.lap_number for r in rows], list(range(1, 41)))
        self.assertEqual(rows[0].kind, "start")
        self.assertEqual(rows[0].tyre_age, 2)
        self.assertEqual(rows[9].kind, "in")
        self.assertEqual((rows[10].kind, rows[10].compound, rows[10].tyre_age), ("out+in", "HARD", 0))
        self.assertEqual((rows[11].kind, rows[11].tyre_age), ("out", 4))
        self.assertEqual(rows[12].kind, "normal")
        m, pl = self.model, self.sim.pit_loss
        self.assertAlmostEqual(rows[12].lap_time, m.lap_time(1, "HARD", 5, 13))
        self.assertAlmostEqual(rows[10].lap_time,
                               m.lap_time(1, "HARD", 0, 11) + pl.in_lap + pl.out_lap)
        first = self.sim.simulate(1, Strategy(["MEDIUM", "HARD"], [1])).laps[0]
        self.assertEqual(first.kind, "start+in")

    def test_lapped_driver_runs_fewer_laps(self):
        s = Strategy(["MEDIUM", "HARD"], [20])
        full = self.sim.simulate(3, s)
        short = self.sim.simulate(3, s, laps=38)
        self.assertEqual(len(short.laps), 38)
        self.assertAlmostEqual(full.total_time - short.total_time,
                               full.laps[38].lap_time + full.laps[39].lap_time)
        self.assertAlmostEqual(short.time_between(21, 38), full.time_between(21, 38))
        with self.assertRaises(ValueError):
            self.sim.simulate(3, Strategy(["MEDIUM", "HARD"], [38]), laps=38)

    def test_lap_hooks(self):
        s = Strategy(["MEDIUM", "HARD"], [20])
        base = self.sim.simulate(2, s)
        extra = self.sim.simulate(2, s, lap_extra={5: 30.0, 6: 12.5})
        self.assertAlmostEqual(extra.total_time, base.total_time + 42.5)
        self.assertAlmostEqual(extra.laps[4].lap_time, base.laps[4].lap_time + 30.0)
        slow = self.sim.simulate(2, s, lap_factor={5: 1.4, 1: 2.0})
        self.assertAlmostEqual(slow.laps[4].lap_time, 1.4 * base.laps[4].lap_time)
        clean_lap1 = self.model.lap_time(2, "MEDIUM", 0, 1)
        start = self.sim.start_loss.seconds
        self.assertAlmostEqual(slow.laps[0].lap_time, 2.0 * clean_lap1 + start)

    def test_pit_loss_override(self):
        s = Strategy(["MEDIUM", "HARD", "SOFT"], [15, 30])
        pl = self.sim.pit_loss
        base = self.sim.simulate(4, s)
        cheap = self.sim.simulate(4, s, pit_loss_override={15: 8.0, 3: 99.0})
        self.assertAlmostEqual(cheap.total_time, base.total_time - pl.total + 8.0)
        share = pl.in_lap / pl.total
        self.assertAlmostEqual(cheap.laps[14].lap_time - base.laps[14].lap_time,
                               8.0 * share - pl.in_lap)
        self.assertAlmostEqual(cheap.laps[29].lap_time, base.laps[29].lap_time)  # other stop
        unused = self.sim.simulate(4, s, pit_loss_override={3: 99.0})
        self.assertAlmostEqual(unused.total_time, base.total_time)

    def test_own_losses_and_keep_laps(self):
        sim = Simulator(self.race, self.model, pit_loss=PitLoss(4.0, 16.0, 20.0, 0),
                        start_loss=StartLoss(6.0, 0))
        s = Strategy(["MEDIUM", "HARD"], [20])
        result = sim.simulate(1, s)
        m = self.model
        self.assertAlmostEqual(result.laps[0].lap_time, m.lap_time(1, "MEDIUM", 0, 1) + 6.0)
        self.assertAlmostEqual(result.laps[19].lap_time, m.lap_time(1, "MEDIUM", 19, 20) + 4.0)
        self.assertAlmostEqual(result.laps[20].lap_time, m.lap_time(1, "HARD", 0, 21) + 16.0)
        fast = sim.simulate(1, s, keep_laps=False)
        self.assertEqual(fast.laps, [])
        self.assertAlmostEqual(fast.total_time, result.total_time)

    def test_module_level_simulate(self):
        s = Strategy(["SOFT", "HARD"], [12])
        self.assertAlmostEqual(simulate(self.race, self.model, 5, s).total_time,
                               self.sim.simulate(5, s).total_time)

    def test_unfitted_compound_and_driver(self):
        plans = {d: (80.0 + 0.1 * d, [("MEDIUM", 10 + d, 0), ("HARD", 40, 0)])
                 for d in range(1, 9)}
        race = make_race(plans)
        sim = Simulator(race, fit_tyre_model(race))
        with self.assertRaises(ValueError) as caught:
            sim.simulate(1, Strategy(["MEDIUM", "SOFT"], [20]))
        self.assertIn("SOFT was not fitted", str(caught.exception))
        self.assertIn("fitted: MEDIUM, HARD", str(caught.exception))
        with self.assertRaises(ValueError) as caught:
            sim.simulate(99, Strategy(["MEDIUM", "HARD"], [20]))
        self.assertIn("driver 99 has no fitted pace", str(caught.exception))


class Validation(unittest.TestCase):
    def test_safety_car_laps_are_split_out(self):
        rc = [{"category": "SafetyCar", "lap_number": 30, "message": "SAFETY CAR DEPLOYED"},
              {"category": "SafetyCar", "lap_number": 31, "message": "SAFETY CAR IN THIS LAP"}]
        slow = {30: 40.0, 31: 40.0}

        def edit(driver, n, t):
            return t + slow.get(n, 0.0)
        race = make_race(standard_plans(), race_control=rc, edit=edit)
        rep = replay(race, fit_tyre_model(race))
        for row in rep.rows:
            self.assertEqual(row.green_laps, 40 - 3)       # 30, 31 and restart lap 32
            self.assertLess(row.error, -60.0)              # the simulator has no safety car
            self.assertLess(abs(row.green_error), 2.0)
        self.assertLess(rep.stats(green=True)["mean_abs"], 1.5)

    def test_skips_are_explained(self):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 20, 0), ("WET", 20, 0)])
        race = make_race(plans)
        race.session_result.append({"driver_number": 12, "position": None,
                                    "number_of_laps": 3, "dnf": True})
        rep = replay(race, fit_tyre_model(race))
        skipped = dict(rep.skipped)
        self.assertIn("WET was not fitted", skipped["#11"])
        self.assertEqual(skipped["#12"], "did not finish")
        self.assertEqual(len(rep.rows), 10)

    def test_holdout(self):
        race = make_race(standard_plans())
        hold = holdout(race)
        self.assertEqual(len(hold.rows), 10)
        for row in hold.rows:
            self.assertEqual(row.first_lap, row.strategy.pit_laps[0])
            self.assertEqual(row.last_lap, 40)
            self.assertGreaterEqual(row.pace_laps, 5)
        stats = hold.stats()
        self.assertLess(stats["mean_abs_per_lap"], 0.1)
        self.assertLess(stats["mean_abs"], 3.0)
        self.assertEqual(stats["n"], 10)

    def test_holdout_skips(self):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 40, 0)])                       # never stops
        plans[12] = (80.0, [("MEDIUM", 4, 0), ("HARD", 36, 0)])       # short first stint
        hold = holdout(make_race(plans))
        skipped = dict(hold.skipped)
        self.assertIn("no pit stop", skipped["#11"])
        self.assertIn("fewer than 5", skipped["#12"])
        self.assertEqual(len(hold.rows), 10)


class OfficialTimes(unittest.TestCase):
    def test_lap_sum_against_official_time(self):
        race = make_race(standard_plans())
        sums = {d: sum(lap["lap_duration"] for lap in race.laps if lap["driver_number"] == d)
                for d in range(1, 11)}
        winner = sums[1] - 0.4
        for r in race.session_result:
            d = r["driver_number"]
            r["duration"] = sums[d] - 0.4 + (10.0 if d == 3 else 0.0)
            r["gap_to_leader"] = r["duration"] - winner + (0.5 if d == 5 else 0.0)
        race.session_result[9]["duration"] = None       # lapped: no official time
        race.race_control.append({"category": "Other", "lap_number": 12, "message":
                                  "FIA STEWARDS: 10 SECOND TIME PENALTY FOR CAR 3 (X) - CAUSING A COLLISION"})
        checks = {c.driver_number: c for c in official_check(race)}
        self.assertEqual(set(checks), set(range(1, 10)))
        self.assertAlmostEqual(checks[1].diff, -0.4)
        self.assertAlmostEqual(checks[3].diff, 9.6)
        self.assertEqual(len(checks[3].penalties), 1)
        self.assertEqual(checks[2].penalties, [])
        self.assertAlmostEqual(checks[5].gap_mismatch, -0.5)
        self.assertAlmostEqual(checks[2].gap_mismatch, 0.0)


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = make_race(standard_plans())
        cls.race.drivers = [{"driver_number": d, "name_acronym": f"D{d:02d}",
                             "full_name": f"Driver {d}", "team_name": "Team"}
                            for d in range(1, 11)]

    def run_main(self, argv):
        out = io.StringIO()
        with mock.patch("f1sim.sim.load_race", return_value=self.race), redirect_stdout(out):
            code = main(argv)
        return code, out.getvalue()

    def test_usage(self):
        for argv in ([], ["2024"], ["Monza", "2024"], ["2024", "Monza", "LEC", "extra"]):
            code, text = self.run_main(argv)
            self.assertEqual(code, 2)
            self.assertIn("Usage", text)

    def test_race_report(self):
        code, text = self.run_main(["2024", "Testland"])
        self.assertEqual(code, 0)
        for part in ("Pit loss", "Start loss", "IN-SAMPLE", "D01", "Holdout", "Green laps"):
            self.assertIn(part, text)
        text.encode("ascii")   # raises if anything is not ASCII

    def test_driver_report(self):
        for who in ("d03", "3"):
            code, text = self.run_main(["2024", "Testland", who])
            self.assertEqual(code, 0)
            self.assertIn("D03 Driver 3 (#3)", text)
            self.assertIn("Total: real", text)
            self.assertEqual(sum(1 for line in text.splitlines()
                                 if line[:3].strip().isdigit()), 40)
            text.encode("ascii")

    def test_unknown_driver(self):
        code, text = self.run_main(["2024", "Testland", "XYZ"])
        self.assertEqual(code, 1)
        self.assertIn("No driver 'XYZ'", text)


if __name__ == "__main__":
    unittest.main()
