"""Offline tests for f1sim.traffic, on small hand-made races and ghosts."""

import io
import random
import unittest
from contextlib import redirect_stdout
from unittest import mock

from f1sim.data import Race
from f1sim.sim import Strategy, real_strategy
from f1sim.tyres import fit_tyre_model
from f1sim.traffic import (
    DIRTY_AIR_GAP, ENCOUNTER_GAP, MEASURED_PARAMS, MIN_CIRCUIT_PASSES, CircuitPassing, Field,
    Ghost, GhostField, TrafficParams, UserPlan, _logistic, check_race, code_block,
    first_difference, fit_params, lap_crossings, main, measure_race, pit_laps_of, what_if,
)
from tests.test_compare import named
from tests.test_tyres import iso, make_race, standard_plans


def params(pass_a=-30.0, pass_b=1.0, dirty=0.0, follow=0.5, circuits=None):
    """Traffic numbers for tests: pass_a -30 never passes, +30 always does."""
    return TrafficParams(dirty, 0.0, 2, follow, 10, pass_a, 0.0, pass_b, 0.0, 100, 10, 2,
                         "2024", circuits or {})


def ghost(number, ends, pits=(), pace=None, classified=True):
    """A ghost from end-of-lap times {lap: s}; pace defaults to its real laps."""
    pred = {} if pace is None else {n: pace for n in ends}
    return Ghost(number, f"G{number}", dict(ends), set(pits), pred, max(ends), classified)


def plan(free, anchor_lap=1, anchor_time=0.0, pits=(), neutral=(), stops=()):
    laps = max(free)
    return UserPlan(99, anchor_lap, anchor_time, laps, dict(free), dict(free), set(pits),
                    set(neutral), tuple(stops))


def tiny_race():
    """Three cars, five laps, 90 s laps; car 2 is 0.5 s behind car 1 and
    passes it on lap 4; car 3 pits on lap 2 (in-lap)."""
    starts = {1: 0.0, 2: 0.0, 3: 0.0}
    times = {1: [92.0, 90.0, 90.0, 90.0, 90.0],
             2: [92.5, 90.0, 90.0, 89.0, 90.0],
             3: [95.0, 110.0, 105.0, 90.0, 90.0]}
    laps = []
    for d, ts in times.items():
        clock = starts[d]
        for n, t in enumerate(ts, start=1):
            laps.append({"driver_number": d, "lap_number": n, "lap_duration": t,
                         "date_start": iso(clock), "is_pit_out_lap": d == 3 and n == 3})
            clock += t
    stints = [{"driver_number": 1, "stint_number": 1, "compound": "MEDIUM", "lap_start": 1,
               "lap_end": 5, "tyre_age_at_start": 0},
              {"driver_number": 2, "stint_number": 1, "compound": "MEDIUM", "lap_start": 1,
               "lap_end": 5, "tyre_age_at_start": 0},
              {"driver_number": 3, "stint_number": 1, "compound": "MEDIUM", "lap_start": 1,
               "lap_end": 2, "tyre_age_at_start": 0},
              {"driver_number": 3, "stint_number": 2, "compound": "HARD", "lap_start": 3,
               "lap_end": 5, "tyre_age_at_start": 0}]
    results = [{"driver_number": d, "position": i + 1, "number_of_laps": 5}
               for i, d in enumerate((2, 1, 3))]
    return Race(session={"session_key": 1, "location": "Testland", "year": 2024},
                drivers=[], session_result=results, laps=laps, stints=stints,
                pit=[{"driver_number": 3, "lap_number": 2, "pit_duration": 24.0}],
                race_control=[], weather=[])


class Crossings(unittest.TestCase):
    def setUp(self):
        self.race = tiny_race()
        self.cross = lap_crossings(self.race)

    def test_end_of_lap_is_next_start_and_last_is_start_plus_duration(self):
        self.assertAlmostEqual(self.cross[1][2] - self.cross[1][1], 90.0, places=3)
        self.assertAlmostEqual(self.cross[2][5] - self.cross[2][4], 90.0, places=3)
        self.assertAlmostEqual(self.cross[2][1] - self.cross[1][1], 0.5, places=3)

    def test_pit_laps(self):
        ins, outs = pit_laps_of(self.race, 3)
        self.assertEqual(ins, {2})
        self.assertEqual(outs, {3})
        self.assertEqual(pit_laps_of(self.race, 1), (set(), set()))

    def test_gap_ahead_and_leader(self):
        f = Field.__new__(Field)
        f.cross = self.cross
        f.order = {}
        for d, ends in self.cross.items():
            for n, t in ends.items():
                f.order.setdefault(n, []).append((t, d))
        for rows in f.order.values():
            rows.sort()
        self.assertIsNone(f.gap_ahead(1, 2))               # leading after lap 1
        ahead, gap = f.gap_ahead(2, 2)
        self.assertEqual(ahead, 1)
        self.assertAlmostEqual(gap, 0.5, places=3)
        self.assertEqual(f.gap_ahead(1, 5)[0], 2)           # 2 passed 1 on lap 4
        self.assertIsNone(f.gap_ahead(1, 1))                # no crossing before lap 1


class Logistic(unittest.TestCase):
    def test_recovers_known_curve(self):
        rng = random.Random(3)
        xs = [rng.uniform(-2, 4) for _ in range(6000)]
        ys = [rng.random() < 1 / (1 + 2.718281828 ** -(-2.0 + 1.5 * x)) for x in xs]
        a, b, sa, sb = _logistic(xs, ys)
        self.assertAlmostEqual(a, -2.0, delta=4 * sa)
        self.assertAlmostEqual(b, 1.5, delta=4 * sb)
        a2, b2, _, sb2 = _logistic(xs, ys, b_fixed=1.5)
        self.assertEqual((b2, sb2), (1.5, 0.0))
        self.assertAlmostEqual(a2, -2.0, delta=0.1)

    def test_one_outcome_is_an_error(self):
        with self.assertRaises(ValueError):
            _logistic([0.0, 1.0], [True, True])


class Params(unittest.TestCase):
    def test_circuit_shift_needs_enough_passes(self):
        p = params(pass_a=-2.0, pass_b=1.0, circuits={
            "Busy": CircuitPassing(-1.0, 0.1, MIN_CIRCUIT_PASSES, 100, 3),
            "Quiet": CircuitPassing(-6.0, 0.3, MIN_CIRCUIT_PASSES - 1, 900, 3)})
        self.assertEqual(p.intercept("Busy")[0], -1.0)
        self.assertEqual(p.intercept("Quiet")[0], -2.0)
        self.assertIn("under", p.intercept("Quiet")[1])
        self.assertEqual(p.intercept("Nowhere")[0], -2.0)
        self.assertAlmostEqual(p.even_odds("Busy"), 1.0)
        self.assertAlmostEqual(p.pass_chance(2.0), 0.5)
        self.assertLess(p.pass_chance(0.0), p.pass_chance(1.0))

    def test_code_block_round_trip(self):
        p = params(pass_a=-2.5, pass_b=1.4, circuits={"Busy": CircuitPassing(-1.5, 0.1, 30, 200, 2)})
        space = {"TrafficParams": TrafficParams, "CircuitPassing": CircuitPassing}
        exec(code_block(p, "today"), space)
        self.assertEqual(space["MEASURED_PARAMS"], p)

    def test_measured_numbers_make_sense(self):
        p = MEASURED_PARAMS
        self.assertGreater(p.dirty_loss, 0)
        self.assertGreater(p.pass_b, 0)
        self.assertTrue(0 < p.follow_gap < ENCOUNTER_GAP)
        self.assertLess(p.pass_chance(0.0, "Monza"), p.pass_chance(1.0, "Monza"))
        # Monte Carlo has too few passes, so it falls back to all circuits.
        self.assertEqual(p.intercept("Monte Carlo")[0], p.pass_a)


class GhostRuns(unittest.TestCase):
    """Your car (99) starts lap 2 at t = 100; ghosts are hand-made."""

    def run_once(self, ghosts, user, p):
        return GhostField.from_ghosts(ghosts, p).run(user, random.Random(1))

    def test_held_behind_a_slower_car_it_cannot_pass(self):
        slow = ghost(1, {1: 99.0, 2: 191.0, 3: 283.0})       # 92 s laps, 1 s ahead
        user = plan({2: 90.0, 3: 90.0}, anchor_time=100.0)
        run = self.run_once([slow], user, params(pass_a=-30.0))
        self.assertAlmostEqual(run.lap_times[2], 91.5)      # held 0.5 s behind
        self.assertAlmostEqual(run.end_time, 283.5)
        self.assertEqual(run.position, 2)
        self.assertAlmostEqual(run.lost, 1.5 + 2.0)   # 190 -> 191.5, 281.5 -> 283.5
        self.assertEqual(run.passes, 0)

    def test_passes_when_the_chance_is_certain(self):
        slow = ghost(1, {1: 99.0, 2: 191.0, 3: 283.0})
        user = plan({2: 90.0, 3: 90.0}, anchor_time=100.0)
        run = self.run_once([slow], user, params(pass_a=30.0))
        self.assertAlmostEqual(run.end_time, 280.0)
        self.assertEqual((run.position, run.passes), (1, 1))

    def test_a_car_in_the_pits_does_not_block(self):
        pitting = ghost(1, {1: 99.0, 2: 191.0, 3: 283.0}, pits={2, 3})
        user = plan({2: 90.0, 3: 90.0}, anchor_time=100.0)
        run = self.run_once([pitting], user, params(pass_a=-30.0))
        self.assertAlmostEqual(run.end_time, 280.0)

    def test_no_passing_under_a_safety_car(self):
        slow = ghost(1, {1: 99.0, 2: 191.0, 3: 283.0})
        user = plan({2: 90.0, 3: 90.0}, anchor_time=100.0, neutral={2, 3})
        run = self.run_once([slow], user, params(pass_a=30.0))
        self.assertAlmostEqual(run.end_time, 283.5)
        self.assertEqual(run.passes, 0)

    def test_dirty_air_on_a_lap_started_close_behind(self):
        fast = ghost(1, {1: 99.5, 2: 185.5, 3: 271.5})       # 86 s laps, pulls away
        user = plan({2: 90.0, 3: 90.0}, anchor_time=100.0)
        run = self.run_once([fast], user, params(dirty=0.2))
        self.assertAlmostEqual(run.lap_times[2], 90.2)      # started 0.5 s behind
        self.assertAlmostEqual(run.lap_times[3], 90.0)      # 4.7 s behind by then
        self.assertLess(0.5, DIRTY_AIR_GAP)

    def test_a_faster_ghost_behind_is_held_and_keeps_the_loss(self):
        fast = ghost(1, {1: 100.5, 2: 188.5, 3: 276.5})     # 88 s laps, 0.5 s behind
        user = plan({2: 90.0, 3: 90.0}, anchor_time=100.0)
        field = GhostField.from_ghosts([fast], params(pass_a=-30.0))
        run = field.run(user, random.Random(1))
        self.assertEqual(run.position, 1)
        self.assertEqual(run.passed_by, 0)
        held = GhostField.from_ghosts([fast], params(pass_a=30.0)).run(user, random.Random(1))
        self.assertEqual((held.position, held.passed_by), (2, 1))

    def test_rejoin_after_a_stop(self):
        a = ghost(1, {1: 90.0, 2: 180.0, 3: 270.0, 4: 360.0})
        b = ghost(2, {1: 120.0, 2: 210.0, 3: 300.0, 4: 390.0})
        user = plan({2: 100.0, 3: 110.0, 4: 90.0}, anchor_time=100.0, pits={2, 3}, stops=(2,))
        run = self.run_once([a, b], user, params())
        (rejoin,) = run.rejoins
        # The out-lap (lap 3) ends at 310: after both ghosts (270, 300).
        self.assertEqual((rejoin.pit_lap, rejoin.position), (2, 3))
        self.assertEqual(rejoin.ahead[0], "G2")
        self.assertAlmostEqual(rejoin.ahead[1], 10.0)
        self.assertIsNone(rejoin.behind)

    def test_finish_position_counts_laps_then_time(self):
        lapped = ghost(1, {1: 90.0, 2: 180.0})
        ahead = ghost(2, {1: 90.0, 2: 180.0, 3: 270.0})
        dnf = ghost(3, {1: 80.0, 2: 160.0, 3: 240.0}, classified=False)
        field = GhostField.from_ghosts([lapped, ahead, dnf], params())
        self.assertEqual(field.finish_position(3, 275.0), 2)
        self.assertEqual(field.finish_position(3, 265.0), 1)
        self.assertEqual(field.finish_position(3, 275.0, {2: 10.0}), 1)


class Strategies(unittest.TestCase):
    def test_first_difference(self):
        a = Strategy(["MEDIUM", "HARD"], [15])
        self.assertIsNone(first_difference(a, a, 40))
        # The real in-lap (15) is the first lap that differs from a later stop.
        self.assertEqual(first_difference(a, Strategy(["MEDIUM", "HARD"], [20]), 40), 15)
        self.assertEqual(first_difference(a, Strategy(["MEDIUM", "HARD"], [10]), 40), 10)
        self.assertEqual(first_difference(a, Strategy(["HARD", "MEDIUM"], [15]), 40), 1)


class SyntheticRace(unittest.TestCase):
    """make_race: ten cars on independent clocks, so they meet by chance."""

    @classmethod
    def setUpClass(cls):
        cls.race = named(make_race(standard_plans()))
        cls.model = fit_tyre_model(cls.race)

    def test_measure_matches_the_crossings(self):
        m = measure_race(self.race, self.model)
        cross = lap_crossings(self.race)
        self.assertTrue(m.encounters)
        for e in m.encounters:
            self.assertLess(e.gap, ENCOUNTER_GAP)
            self.assertEqual(e.passed, cross[e.follower][e.lap] < cross[e.leader][e.lap])
        self.assertEqual(len(m.laps), len(Field(self.race, self.model).residual))

    def test_fit_params_pools_races(self):
        m = measure_race(self.race, self.model)
        p = fit_params([m, m])   # the same race twice: only the plumbing is tested
        self.assertEqual(p.races, 2)
        self.assertEqual(p.chances, 2 * len(m.encounters))

    def test_what_if_runs_both_strategies(self):
        real = real_strategy(self.race, 1)
        later = Strategy(real.compounds, [p + 2 for p in real.pit_laps])
        w = what_if(self.race, self.model, 1, later, params(pass_a=-2.0), runs=5)
        self.assertEqual(len(w.yours.runs), 5)
        self.assertEqual(w.anchor_lap, real.pit_laps[0] - 1)
        self.assertEqual(w.real.real_position, w.yours.real_position)
        self.assertEqual(sum(w.yours.positions().values()), 5)
        with self.assertRaises(ValueError):
            what_if(self.race, self.model, 1, real, params(), runs=2)

    def test_check_race_rows(self):
        c = check_race(self.race, params(pass_a=-2.0), runs=3)
        modes = {r.mode for r in c.rows}
        self.assertEqual(modes, {"replay", "holdout"})
        s = c.stats("replay")
        self.assertEqual(s["n"], len([r for r in c.rows if r.mode == "replay"]))
        for r in c.rows:
            self.assertTrue(0.0 <= r.ghost_share <= 1.0)


class CommandLine(unittest.TestCase):
    def call(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(list(argv))
        return code, out.getvalue()

    def test_usage_and_bad_options(self):
        self.assertEqual(self.call()[0], 2)
        self.assertEqual(self.call("2024", "Monza", "--runs", "0")[0], 2)
        code, text = self.call("2024", "Monza", "--measure")
        self.assertEqual(code, 2)
        self.assertIn("no race", text)

    def test_what_if_and_errors_on_a_synthetic_race(self):
        race = make_race(standard_plans())
        named(race)
        with mock.patch("f1sim.traffic.load_race", return_value=race):
            code, text = self.call("2024", "Testland", "D01", "M 14 H 30 H", "--runs", "3")
            self.assertEqual(code, 0, text)
            self.assertIn("Your stops", text)
            code, text = self.call("2024", "Testland", "D01", "M 99 H")
            self.assertEqual(code, 1)
            self.assertIn("out of range", text)
            code, text = self.call("2024", "Testland", "XYZ", "M 20 H")
            self.assertEqual(code, 1)
            self.assertIn("No driver", text)
            self.assertEqual(self.call("2024", "Testland", "D01")[0], 2)


if __name__ == "__main__":
    unittest.main()
