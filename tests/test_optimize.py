"""Offline tests for f1sim.optimize, on synthetic races with known answers.

``make_race`` (from test_tyres) builds lap times that follow the tyre model
exactly, plus noise, with a 5 s start loss and a 20 s pit stop.
"""

import io
import itertools
import math
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from unittest import mock

from f1sim.optimize import (
    Limits, StintCap, at_cap, breakdown, build_driver_report, candidate_strategies, compound_orders,
    explain, field_check, format_driver_report, format_field_check, limit_problems, main,
    optimize, short_label, stint_caps, strategy_time,
)
from f1sim.sim import PitLoss, Simulator, StartLoss, Strategy
from f1sim.tyres import fit_tyre_model
from tests.test_compare import named
from tests.test_tyres import make_race, standard_plans

SMALL_PLANS = {   # 20 laps; caps from the clean laps: SOFT 8, MEDIUM 10, HARD 13
    1: (80.0, [("MEDIUM", 8, 0), ("HARD", 12, 0)]),
    2: (80.2, [("HARD", 10, 0), ("MEDIUM", 10, 0)]),
    3: (80.4, [("SOFT", 6, 0), ("MEDIUM", 7, 0), ("HARD", 7, 0)]),
    4: (80.6, [("MEDIUM", 5, 0), ("SOFT", 6, 0), ("HARD", 9, 0)]),
    5: (80.8, [("HARD", 12, 0), ("SOFT", 8, 0)]),
    6: (81.0, [("SOFT", 7, 0), ("HARD", 13, 0)]),
}


def small_race():
    return named(make_race(SMALL_PLANS, total_laps=20))


def brute_force(sim, driver, laps, limits, caps):
    """Every legal strategy by a separate route: all pit-lap sets times all
    compound orders, filtered by the rules, each run through Simulator.simulate."""
    fitted = list(sim.model.compounds)
    out = {}
    for stops in range(1, limits.max_stops + 1):
        for pits in itertools.combinations(range(1, laps), stops):
            bounds = (0,) + pits + (laps,)
            lengths = [b - a for a, b in zip(bounds, bounds[1:])]
            if min(lengths) < limits.min_stint:
                continue
            for seq in itertools.product(fitted, repeat=stops + 1):
                if len(set(seq)) < 2:
                    continue
                if any(n > caps[c] for c, n in zip(seq, lengths)):
                    continue
                s = Strategy(seq, pits)
                out[(s.compounds, s.pit_laps)] = sim.simulate(driver, s, laps=laps,
                                                              keep_laps=False).total_time
    return out


def random_strategy(rng, laps, compounds, used=True):
    stops = rng.randint(0, 3)
    pits = sorted(rng.sample(range(1, laps), stops))
    seq = [rng.choice(compounds) for _ in range(stops + 1)]
    ages = [rng.choice([0, 0, 1, 3, 7]) if used else 0 for _ in seq]
    return Strategy(seq, pits, ages)


class ClosedForm(unittest.TestCase):
    def test_equals_simulate_for_random_strategies(self):
        race = make_race(standard_plans())
        model = fit_tyre_model(race)
        sim = Simulator(race, model)
        rng = random.Random(7)
        compounds = list(model.compounds)
        self.assertEqual(len(compounds), 3)
        for _ in range(500):
            s = random_strategy(rng, 40, compounds)
            d = rng.randint(1, 10)
            laps = rng.choice([None, 40, 37])
            if s.pit_laps and laps is not None and s.pit_laps[-1] >= laps:
                continue
            simulated = sim.simulate(d, s, laps=laps, keep_laps=False).total_time
            self.assertAlmostEqual(strategy_time(sim, d, s, laps), simulated, delta=1e-6,
                                   msg=s.label())

    def test_optimize_totals_equal_simulate(self):
        race = small_race()
        sim = Simulator(race, fit_tyre_model(race))
        result = optimize(sim, 3, Limits(min_stint=3), keep=None)
        self.assertEqual(len(result.entries), result.candidates)
        for e in result.entries[::7]:
            self.assertAlmostEqual(e.total_time,
                                   sim.simulate(3, e.strategy, keep_laps=False).total_time,
                                   delta=1e-6)

    def test_unfitted_raises(self):
        race = make_race({1: (80.0, [("MEDIUM", 20, 0), ("HARD", 20, 0)]),
                          2: (80.1, [("HARD", 20, 0), ("MEDIUM", 20, 0)])})
        sim = Simulator(race, fit_tyre_model(race))
        with self.assertRaises(ValueError):
            strategy_time(sim, 1, Strategy(["SOFT", "HARD"], [10]))
        with self.assertRaises(ValueError):
            strategy_time(sim, 99, Strategy(["MEDIUM", "HARD"], [10]))


class BruteForce(unittest.TestCase):
    """optimize() against every strategy simulated one by one, on a 20-lap race."""

    @classmethod
    def setUpClass(cls):
        cls.race = small_race()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)
        cls.limits = Limits(max_stops=3, min_stint=3)
        cls.result = optimize(cls.sim, 2, cls.limits, keep=None, window=1.0)
        caps = {c: cap.laps for c, cap in cls.result.caps.items()}
        cls.caps = caps
        cls.truth = brute_force(cls.sim, 2, 20, cls.limits, caps)

    def test_caps_bind(self):
        self.assertEqual(self.caps, {"SOFT": 8, "MEDIUM": 10, "HARD": 13})

    def test_same_set_and_totals(self):
        got = {(e.strategy.compounds, e.strategy.pit_laps): e.total_time
               for e in self.result.entries}
        self.assertEqual(set(got), set(self.truth))
        self.assertGreater(len(got), 1000)
        for key, total in self.truth.items():
            self.assertAlmostEqual(got[key], total, delta=1e-6)
        self.assertEqual(self.result.candidates, len(self.truth))
        by_stops = {}
        for (seq, pits) in self.truth:
            by_stops[len(pits)] = by_stops.get(len(pits), 0) + 1
        self.assertEqual(self.result.candidates_by_stops, by_stops)

    def test_best_and_order(self):
        best = min(self.truth.values())
        self.assertAlmostEqual(self.result.best.total_time, best, delta=1e-6)
        totals = [e.total_time for e in self.result.entries]
        for a, b in zip(totals, totals[1:]):       # sorted, up to rounding noise
            self.assertLessEqual(a, b + 1e-6)
        for stops in (1, 2, 3):
            want = min(t for (seq, pits), t in self.truth.items() if len(pits) == stops)
            self.assertAlmostEqual(self.result.best_by_stops[stops].total_time, want,
                                   delta=1e-6)

    def test_families_and_pit_ranges(self):
        families = {}
        for (seq, pits), t in self.truth.items():
            families.setdefault(seq, []).append((t, pits))
        self.assertEqual(len(self.result.best_by_family), len(families))
        for f in self.result.best_by_family:
            rows = families[f.compounds]
            best = min(t for t, _ in rows)
            self.assertAlmostEqual(f.best.total_time, best, delta=1e-6)
            self.assertEqual(f.candidates, len(rows))
            near = [p for t, p in rows if t <= best + 1.0 + 1e-6]
            want = tuple((min(p[k] for p in near), max(p[k] for p in near))
                         for k in range(len(f.compounds) - 1))
            self.assertEqual(f.pit_ranges, want, msg=f.compounds)
        fam_totals = [f.best.total_time for f in self.result.best_by_family]
        for a, b in zip(fam_totals, fam_totals[1:]):
            self.assertLessEqual(a, b + 1e-6)

    def test_rank_of(self):
        totals = sorted(self.truth.values())
        for e in self.result.entries[::37]:
            faster = sum(1 for t in totals if t < e.total_time - 1e-6)
            self.assertEqual(self.result.rank_of(e.total_time), faster + 1)
        self.assertEqual(self.result.rank_of(totals[0] - 5.0), 1)
        self.assertEqual(self.result.rank_of(totals[-1] + 5.0), len(totals) + 1)

    def test_keep_and_same_ranking_for_every_driver(self):
        top = optimize(self.sim, 2, self.limits, keep=5)
        self.assertEqual([e.strategy for e in top.entries],
                         [e.strategy for e in self.result.entries[:5]])
        other = optimize(self.sim, 5, self.limits, keep=5)
        shift = other.best.total_time - top.best.total_time
        for a, b in zip(top.entries, other.entries):
            self.assertEqual(a.strategy, b.strategy)
            self.assertAlmostEqual(b.total_time - a.total_time, shift, delta=1e-6)

    def test_candidate_strategies_match(self):
        listed = {(s.compounds, s.pit_laps)
                  for s in candidate_strategies(20, list(self.model.compounds), self.caps,
                                                self.limits)}
        self.assertEqual(listed, set(self.truth))


class Rules(unittest.TestCase):
    def test_compound_orders(self):
        self.assertEqual(compound_orders(["MEDIUM", "HARD"], 1),
                         [("MEDIUM", "HARD"), ("HARD", "MEDIUM")])
        self.assertEqual(len(compound_orders(["HARD", "MEDIUM"], 2)), 6)
        self.assertEqual(len(compound_orders(["SOFT", "MEDIUM", "HARD"], 1)), 6)
        self.assertEqual(len(compound_orders(["SOFT", "MEDIUM", "HARD"], 2)), 27 - 3)
        self.assertEqual(len(compound_orders(["SOFT", "MEDIUM", "HARD"], 3)), 81 - 3)
        self.assertEqual(compound_orders(["HARD"], 2), [])
        for seq in compound_orders(["SOFT", "MEDIUM", "HARD"], 3):
            self.assertGreaterEqual(len(set(seq)), 2)

    def test_two_compound_rule_and_stint_limits(self):
        caps = {"MEDIUM": 12, "HARD": 25}
        limits = Limits(max_stops=3, min_stint=4)
        seen = list(candidate_strategies(30, ["MEDIUM", "HARD"], caps, limits))
        self.assertTrue(seen)
        lengths = {"MEDIUM": set(), "HARD": set()}
        for s in seen:
            self.assertTrue(s.uses_two_dry_compounds())
            self.assertEqual(s.start_ages, (0,) * len(s.compounds))
            for c, first, last, _ in s.stints(30):
                lengths[c].add(last - first + 1)
        self.assertEqual(min(lengths["MEDIUM"]), 4)
        self.assertEqual(max(lengths["MEDIUM"]), 12)
        self.assertEqual(min(lengths["HARD"]), 4)
        self.assertEqual(max(lengths["HARD"]), 25)
        self.assertEqual({len(s.pit_laps) for s in seen}, {1, 2, 3})

    def test_count_without_caps(self):
        # Stint lengths >= m summing to L: C(L - k*m + k - 1, k - 1) per order.
        laps, m = 30, 4
        limits = Limits(max_stops=3, min_stint=m)
        caps = {"MEDIUM": 99, "HARD": 99}
        want = sum(len(compound_orders(["MEDIUM", "HARD"], s))
                   * math.comb(laps - (s + 1) * m + s, s) for s in (1, 2, 3))
        self.assertEqual(sum(1 for _ in candidate_strategies(laps, ["MEDIUM", "HARD"], caps,
                                                             limits)), want)

    def test_no_legal_strategy_for_a_stop_count(self):
        # 6-lap caps on a 20-lap race: one stop covers 12 laps at most, two 18.
        race = small_race()
        sim = Simulator(race, fit_tyre_model(race))
        caps = {c: StintCap(c, 6, None) for c in sim.model.compounds}
        r = optimize(sim, 1, Limits(max_stops=3, min_stint=3), caps=caps)
        self.assertIsNone(r.best_by_stops[1])
        self.assertIsNone(r.best_by_stops[2])
        self.assertEqual(r.candidates_by_stops[1], 0)
        self.assertIsNotNone(r.best_by_stops[3])
        none = optimize(sim, 1, Limits(max_stops=1, min_stint=3), caps=caps)
        self.assertIsNone(none.best)
        self.assertEqual(none.entries, [])

    def test_limits_validation(self):
        for kwargs in (dict(max_stops=0), dict(max_stops=4), dict(min_stint=0),
                       dict(stretch=-1), dict(max_stops=True), dict(min_stint=2.5),
                       dict(max_stint={"HARD": 0})):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    Limits(**kwargs)

    def test_limit_problems(self):
        caps = {"MEDIUM": 10, "HARD": 20}
        limits = Limits(max_stops=2, min_stint=5)
        fitted = ["MEDIUM", "HARD"]
        self.assertEqual(limit_problems(Strategy(["MEDIUM", "HARD"], [10]), 30, caps, limits,
                                        fitted), [])
        cases = [
            (Strategy(["MEDIUM", "HARD"], [11]), "longer than the 10-lap cap"),
            (Strategy(["MEDIUM", "HARD"], [3]), "shorter than 5"),
            (Strategy(["HARD", "HARD"], [15]), "only one dry compound"),
            (Strategy(["MEDIUM", "HARD"], [10], [2, 0]), "used tyres (MEDIUM 2 laps old)"),
            (Strategy(["SOFT", "HARD"], [10]), "SOFT, which the tyre model did not fit"),
            (Strategy(["MEDIUM", "HARD", "MEDIUM", "HARD"], [8, 15, 22]), "makes 3 stops"),
            (Strategy(["HARD"]), "no pit stop"),
        ]
        for s, text in cases:
            with self.subTest(s=s.label()):
                self.assertTrue(any(text in p for p in limit_problems(s, 30, caps, limits,
                                                                       fitted)))


class Caps(unittest.TestCase):
    def test_cap_from_oldest_clean_tyre_age(self):
        # MEDIUM: driver 1's first stint runs laps 1-18 (lap 1 and in-lap 18 are
        # not clean), so its oldest clean lap is lap 17 at age 16. Driver 2's last
        # MEDIUM stint starts 3 laps old on lap 26 and reaches age 17 on lap 40.
        plans = {1: (80.0, [("MEDIUM", 18, 0), ("HARD", 22, 0)]),
                 2: (80.1, [("HARD", 25, 0), ("MEDIUM", 15, 3)]),
                 3: (80.2, [("MEDIUM", 12, 0), ("HARD", 28, 0)])}
        race = named(make_race(plans))
        model = fit_tyre_model(race)
        caps = stint_caps(race, model)
        self.assertEqual(caps["MEDIUM"].oldest_age, 17)
        self.assertEqual(caps["MEDIUM"].laps, 18)
        self.assertEqual(caps["MEDIUM"].reached_by, ("D02",))
        # HARD: driver 3 runs laps 13-40 new: ages 0-27, the last lap clean.
        self.assertEqual(caps["HARD"].oldest_age, 27)
        self.assertEqual(caps["HARD"].laps, 28)
        stretched = stint_caps(race, model, Limits(stretch=4))
        self.assertEqual(stretched["MEDIUM"].laps, 22)
        self.assertEqual(stretched["MEDIUM"].oldest_age, 17)
        by_hand = stint_caps(race, model, Limits(stretch=4, max_stint={"HARD": 9}))
        self.assertEqual(by_hand["HARD"].laps, 9)
        self.assertTrue(by_hand["HARD"].by_hand)
        self.assertEqual(by_hand["HARD"].oldest_age, 27)
        self.assertFalse(by_hand["MEDIUM"].by_hand)
        self.assertEqual(by_hand["MEDIUM"].laps, 22)

    def test_no_simulated_lap_is_older_than_the_evidence(self):
        race = small_race()
        sim = Simulator(race, fit_tyre_model(race))
        r = optimize(sim, 1, Limits(min_stint=3), keep=None)
        for e in r.entries:
            for lap in sim.simulate(1, e.strategy).laps:
                self.assertLessEqual(lap.tyre_age, r.caps[lap.compound].oldest_age)


def hand_model(race, deg, pit_total, offsets=None):
    """The race's fitted model with chosen degradation and offsets, and a
    chosen pit loss, so the right answer is known."""
    model = fit_tyre_model(race)
    offsets = offsets or {}
    comps = {c: replace(f, deg_per_lap=deg, offset=offsets.get(c, 0.0))
             for c, f in model.compounds.items()}
    model = replace(model, compounds=comps)
    pit = PitLoss(pit_total / 2, pit_total / 2, pit_total, 20, total_stderr=0.3)
    return Simulator(race, model, pit_loss=pit, start_loss=StartLoss(5.0, 10))


class KnownWinners(unittest.TestCase):
    def setUp(self):
        self.race = named(make_race(standard_plans()))
        self.open = Limits(max_stops=3, min_stint=5, max_stint={"SOFT": 40, "MEDIUM": 40,
                                                                "HARD": 40})

    def test_one_stop_wins_with_low_wear_and_dear_stops(self):
        sim = hand_model(self.race, deg=0.02, pit_total=25.0)
        r = optimize(sim, 1, self.open)
        self.assertEqual(r.best.stops, 1)
        # Two stops: 25 s more, and at most 0.02 x (190 x 2 - 3 x ~85) ~ 2.5 s back.
        self.assertGreater(r.best_by_stops[2].total_time - r.best.total_time, 20.0)
        # The best one-stop splits the laps evenly: 20 + 20.
        self.assertEqual(sorted(n for n in (r.best.strategy.pit_laps[0],
                                            40 - r.best.strategy.pit_laps[0])), [20, 20])

    def test_two_stop_wins_with_high_wear_and_cheap_stops(self):
        # deg 0.25 s/lap, 20 s a stop, 40 laps: one stop (20+20) costs
        # 0.25 x 380 + 20 = 115 s, two stops (13+13+14) 0.25 x 247 + 40 = 101.75 s,
        # three stops (10 x 4) 0.25 x 180 + 60 = 105 s.
        sim = hand_model(self.race, deg=0.25, pit_total=20.0)
        r = optimize(sim, 1, self.open)
        self.assertEqual(r.best.stops, 2)
        self.assertAlmostEqual(r.best_by_stops[1].total_time - r.best.total_time, 13.25,
                               delta=1e-6)
        self.assertAlmostEqual(r.best_by_stops[3].total_time - r.best.total_time, 3.25,
                               delta=1e-6)
        self.assertEqual(sorted(b - a for a, b in zip((0,) + r.best.strategy.pit_laps,
                                                      r.best.strategy.pit_laps + (40,))),
                         [13, 13, 14])

    def test_order_of_stints_does_not_change_the_total(self):
        sim = hand_model(self.race, deg=0.05, pit_total=20.0,
                         offsets={"MEDIUM": 0.0, "HARD": 0.3, "SOFT": -0.4})
        a = strategy_time(sim, 1, Strategy(["MEDIUM", "HARD"], [15]))
        b = strategy_time(sim, 1, Strategy(["HARD", "MEDIUM"], [25]))
        self.assertAlmostEqual(a, b, delta=1e-9)


class AtCap(unittest.TestCase):
    def test_flags_a_binding_cap(self):
        race = named(make_race(standard_plans()))
        # HARD is 0.3 s faster new, wear 0.02 s/lap on both: a one-stop wants
        # about 27.5 laps of HARD (0.02 x (40 - 2x) = 0.3 at x = 12.5 MEDIUM
        # laps), so a 25-lap cap binds and a 40-lap cap does not.
        sim = hand_model(race, deg=0.02, pit_total=25.0,
                         offsets={"SOFT": 0.0, "MEDIUM": 0.0, "HARD": -0.3})
        capped = Limits(max_stint={"SOFT": 25, "MEDIUM": 25, "HARD": 25})
        r = optimize(sim, 1, capped)
        self.assertEqual(r.best.stops, 1)
        self.assertEqual(at_cap(r.best, r), [("HARD", 25)])
        rep = build_driver_report(race, sim.model, "D01", capped, sim=sim)
        text = " ".join(format_driver_report(rep).split())
        self.assertIn("HARD stint is at its 25-lap cap", text)
        free = optimize(sim, 1, Limits(max_stint={"SOFT": 40, "MEDIUM": 40, "HARD": 40}))
        self.assertEqual(at_cap(free.best, free), [])
        hard = sum(last - first + 1 for c, first, last, _ in free.best.strategy.stints(40)
                   if c == "HARD")
        self.assertIn(hard, (27, 28))


class Breakdowns(unittest.TestCase):
    def test_parts_add_up(self):
        race = make_race(standard_plans())
        sim = Simulator(race, fit_tyre_model(race))
        rng = random.Random(3)
        compounds = list(sim.model.compounds)
        for _ in range(300):
            a = random_strategy(rng, 40, compounds)
            b = random_strategy(rng, 40, compounds)
            bd = breakdown(sim, 4, a, b, 40)
            truth = (sim.simulate(4, a, keep_laps=False).total_time
                     - sim.simulate(4, b, keep_laps=False).total_time)
            self.assertAlmostEqual(bd.pit + bd.wear + bd.pace, truth, delta=1e-6)
            self.assertAlmostEqual(bd.total, truth, delta=1e-6)
            stop = sim.pit_loss.in_lap + sim.pit_loss.out_lap
            self.assertAlmostEqual(bd.pit, (len(a.pit_laps) - len(b.pit_laps)) * stop)
            self.assertEqual(bd.stops, (len(a.pit_laps), len(b.pit_laps)))
            self.assertEqual(sum(bd.laps_by_compound[0].values()), 40)

    def test_known_numbers_and_sentence(self):
        race = named(make_race(standard_plans()))
        sim = hand_model(race, deg=0.1, pit_total=20.0, offsets={"HARD": 0.5})
        one = Strategy(["MEDIUM", "HARD"], [20])
        two = Strategy(["MEDIUM", "HARD", "HARD"], [20, 30])
        bd = breakdown(sim, 1, one, two, 40)
        self.assertAlmostEqual(bd.pit, -20.0)
        # HARD ages 0-19 vs 0-9 twice: 190 - 90 = 100 lap-ages x 0.1 s.
        self.assertAlmostEqual(bd.wear, 10.0)
        self.assertAlmostEqual(bd.pace, 0.0)
        self.assertAlmostEqual(bd.total, -10.0)
        text = explain(bd, "the best")
        self.assertIn("One fewer stop saves 20.0 s", text)
        self.assertIn("more tyre wear costs 10.0 s", text)
        self.assertIn("Net: the best is 10.0 s faster.", text)
        mix = breakdown(sim, 1, Strategy(["MEDIUM", "HARD"], [25]), one, 40)
        self.assertIn("HARD -5", explain(mix))
        self.assertIn("saves 2.5 s in pace", explain(mix))
        two_fewer = breakdown(sim, 1, one, Strategy(["MEDIUM", "HARD", "MEDIUM", "HARD"],
                                                    [10, 20, 30]), 40)
        self.assertIn("Two fewer stops save 40.0 s", explain(two_fewer))


class Reports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 20, 0), ("WET", 40, 0)])     # unfitted compound
        plans[12] = (80.1, [("MEDIUM", 20, 2), ("HARD", 40, 0)])    # used tyres
        cls.race = named(make_race(plans))
        cls.model = fit_tyre_model(cls.race)

    def report(self, driver, **kwargs):
        rep = build_driver_report(self.race, self.model, driver, **kwargs)
        text = format_driver_report(rep, kwargs.get("top", 10), kwargs.get("show_all", False))
        text.encode("ascii")
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()),
                        [line for line in text.splitlines() if len(line) > 100])
        return rep, text

    def test_driver_report(self):
        rep, text = self.report("D01")
        self.assertIsNotNone(rep.real.rank)
        self.assertEqual(rep.real.problems, [])
        bd = rep.real.breakdown
        self.assertAlmostEqual(bd.total, rep.result.best.total_time - rep.real.total_time,
                               delta=1e-6)
        self.assertAlmostEqual(-rep.real.comparison.delta, rep.real.total_time
                               - rep.result.best.total_time, delta=1e-6)
        for part in ("Limits:", "Shortest stint: 5 laps", "Longest stint", "Best for each",
                     "Real strategy:", "Rank", "Why ", "Tyre wear", "Compound pace",
                     "Pit stops", "What this ignores", "hindsight", "cliff", "Pits within"):
            self.assertIn(part, text)

    def test_all_lists_raw_neighbours(self):
        rep, text = self.report("D01", show_all=True, top=7)
        self.assertIn("--all", text)
        self.assertNotIn("Pits within", text)
        lines = text.splitlines()
        start = next(i for i, line in enumerate(lines) if line.lstrip().startswith("Rank"))
        end = next(i for i, line in enumerate(lines) if line.startswith("+- ="))
        self.assertEqual(end - start - 1, 7)

    def test_real_strategy_with_used_tyres(self):
        rep, text = self.report("D12")
        self.assertIsNone(rep.real.rank)
        self.assertTrue(any("used tyres" in p for p in rep.real.problems))
        self.assertIsNotNone(rep.real.comparison)       # still simulated, as run
        self.assertIn("Outside the search limits, so it has no rank", " ".join(text.split()))

    def test_real_strategy_with_unfitted_compound(self):
        rep, text = self.report("D11")
        self.assertIsNone(rep.real.comparison)
        self.assertIsNone(rep.real.rank)
        self.assertIn("WET", rep.real.error)
        self.assertIn("Not simulated", text)

    def test_real_stint_past_the_cap(self):
        # D02 really ran SOFT 16 HARD: its 24-lap HARD stint is past a 15-lap cap.
        limits = Limits(max_stint={"SOFT": 15, "MEDIUM": 15, "HARD": 15})
        rep, text = self.report("D02", limits=limits)
        self.assertTrue(any("longer than the 15-lap cap" in p for p in rep.real.problems))
        self.assertIsNone(rep.real.rank)

    def test_refusals(self):
        race = named(make_race(standard_plans()))
        race.session_result[4].update(position=None, dnf=True, number_of_laps=7)
        with self.assertRaises(ValueError) as caught:
            build_driver_report(race, fit_tyre_model(race), "D05")
        self.assertIn("did not finish", str(caught.exception))
        with self.assertRaises(LookupError):
            build_driver_report(race, fit_tyre_model(race), "XYZ")

    def test_field_check(self):
        sim = Simulator(self.race, self.model)
        fc = field_check(self.race, self.model, Limits(), sim)
        self.assertEqual(len(fc.rows), 12)
        best = {r.best.strategy for r in fc.rows if r.laps == 40}
        self.assertEqual(len(best), 1)                   # same laps, same best
        d11 = next(r for r in fc.rows if r.acronym == "D11")
        self.assertIsNone(d11.gap)
        d1 = next(r for r in fc.rows if r.acronym == "D01")
        self.assertAlmostEqual(d1.gap, strategy_time(sim, 1, d1.real.strategy)
                               - d1.best.total_time, delta=1e-6)
        text = format_field_check(fc, sim)
        text.encode("ascii")
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()))
        for part in ("Field check", "Model's best:", "Real-best s", "Stops, 12 drivers",
                     "WET not fitted", "used tyres"):
            self.assertIn(part, text)

    def test_short_label(self):
        self.assertEqual(short_label(Strategy(["MEDIUM", "HARD", "SOFT"], [15, 30])),
                         "M 15 H 30 S")


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = named(make_race(standard_plans()))
        cls.race.session_result.append({"driver_number": 12, "position": None,
                                        "number_of_laps": 3, "dnf": True})
        cls.race.drivers.append({"driver_number": 12, "name_acronym": "D12",
                                 "full_name": "Driver 12"})

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("f1sim.optimize.load_race", return_value=self.race), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_driver_and_field(self):
        code, text = self.run_main(["2024", "Testland", "D01"])
        self.assertEqual(code, 0, text)
        self.assertIn("Strategy optimizer: D01", text)
        text.encode("ascii")
        code, text = self.run_main(["2024", "Testland", "1", "--max-stops", "2", "--top", "3",
                                    "--all", "--min-stint", "6", "--stretch", "2",
                                    "--window", "0.5"])
        self.assertEqual(code, 0, text)
        self.assertIn("Stops: 1 to 2", text)
        self.assertIn("Shortest stint: 6 laps", text)
        code, text = self.run_main(["2024", "Testland"])
        self.assertEqual(code, 0, text)
        self.assertIn("Field check", text)
        self.assertIn("D12: did not finish", text)

    def test_usage_errors(self):
        for argv in ([], ["2024"], ["year", "Testland"], ["2024", "Testland", "D01", "x"],
                     ["2024", "Testland", "D01", "--max-stops", "4"],
                     ["2024", "Testland", "D01", "--max-stops", "0"],
                     ["2024", "Testland", "D01", "--min-stint", "0"],
                     ["2024", "Testland", "D01", "--stretch", "-1"],
                     ["2024", "Testland", "D01", "--top", "0"],
                     ["2024", "Testland", "D01", "--top", "two"],
                     ["2024", "Testland", "D01", "--window", "-1"]):
            with self.subTest(argv=argv):
                code, text = self.run_main(argv)
                self.assertEqual(code, 2)
                self.assertIn("usage", text.lower())

    def test_failures(self):
        for args, message in ((["XYZ"], "No driver 'XYZ'"), (["D12"], "did not finish")):
            code, text = self.run_main(["2024", "Testland"] + args)
            self.assertEqual(code, 1, msg=args)
            self.assertIn(message, text)
            self.assertNotIn("Traceback", text)

    def test_no_legal_strategy(self):
        code, text = self.run_main(["2024", "Testland", "D01", "--min-stint", "25"])
        self.assertEqual(code, 1)
        self.assertIn("No strategy fits these limits", text)
        self.assertNotIn("Traceback", text)


if __name__ == "__main__":
    unittest.main()
