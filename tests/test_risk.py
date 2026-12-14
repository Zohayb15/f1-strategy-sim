"""Offline tests for f1sim.risk, on synthetic races with known answers.

``make_race`` (from test_tyres) builds lap times that follow the tyre model
exactly, plus noise. ``sc_race`` adds a safety car on laps 20-22 with a known
lap factor, restart lap and cost of a stop made under it.
"""

import io
import math
import random
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

from f1sim import history
from f1sim.risk import (
    DEFAULT_SEED, RiskConfig, Period, Scenario, apply_reaction, candidates, check_replay,
    draw_scenarios, format_risk, main, measure_neutral, percentile, real_periods, ref_lap,
    input_lines, run_risk, scenario_hooks, share_stderr, start_weights,
)


def format_inputs(config):
    return input_lines(config, 20.0, 10, 50)
from f1sim.sim import Simulator, Strategy
from f1sim.tyres import _parse_time, fit_tyre_model
from tests.test_compare import named
from tests.test_optimize import hand_model
from tests.test_tyres import TRUTH, iso_from, make_race, standard_plans

SC_FACTOR, RESTART, SC_STOP = 1.5, 1.03, 12.0   # the truth built into sc_race
GREEN_STOP = 20.0                               # make_race's pit loss (PIT_LOSS)


def sc_race():
    """40 laps, ten drivers, a safety car on laps 20-22. Drivers 1-6 pit under
    it (in-lap 20), drivers 7-10 stay out and stop under green on laps 27-30."""
    plans = {}
    for d in range(1, 11):
        first = 20 if d <= 6 else 37 - d
        plans[d] = (80.0 + 0.1 * d, [("MEDIUM", first, 0), ("HARD", 40, 0)])

    def edit(driver, n, t):
        ref = 80.0 + 0.1 * driver - TRUTH["fuel"] * n
        if 20 <= n <= 22:
            t = SC_FACTOR * ref
            if driver <= 6 and n in (20, 21):
                t += SC_STOP / 2
        elif n == 23:
            t *= RESTART
        return t

    race = named(make_race(plans, edit=edit))
    starts = {}
    for lap in race.laps:
        t0 = _parse_time(lap["date_start"])
        starts.setdefault(lap["lap_number"], []).append((t0, t0 + lap["lap_duration"]))
    deploy = max(a for a, _ in starts[20]) + 1.0
    ending = max(a for a, _ in starts[22]) + 1.0
    assert deploy < min(b for _, b in starts[20]) and ending < min(b for _, b in starts[22])
    race.race_control = [
        {"category": "SafetyCar", "lap_number": 20, "date": iso_from(deploy),
         "message": "SAFETY CAR DEPLOYED"},
        {"category": "SafetyCar", "lap_number": 22, "date": iso_from(ending),
         "message": "SAFETY CAR IN THIS LAP"},
    ]
    return race


def clean_race():
    return named(make_race(standard_plans()))


def capture(fn, *args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = fn(*args)
    return code, out.getvalue() + err.getvalue()


class Config(unittest.TestCase):
    def test_validation(self):
        for bad in ({"sc_chance": 1.5}, {"vsc_chance": -0.1}, {"sc_laps": (0, 2)},
                    {"sc_laps": (4, 3)}, {"vsc_laps": (1,)}, {"first_lap": 1},
                    {"green_finish": 0}, {"react_window": -1}, {"react_min_stint": 0},
                    {"sc_factor": 0.1}, {"restart_factor": 9.0}, {"sc_stop_fraction": 3.0},
                    {"vsc_stop_fraction": -0.5}, {"sc_lengths": ()}, {"sc_lengths": ((0, 1),)},
                    {"vsc_lengths": ((2, 0),)}, {"sc_counts": ()}, {"vsc_counts": (0, 0)},
                    {"sc_starts": (1, 2, 3)}, {"vsc_starts": (0,) * 11},
                    {"track": "Nowhere"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                RiskConfig(**bad)

    def test_sources(self):
        c = RiskConfig()
        label = f"measured ({history.measured_label()})"
        m = history.MEASURED
        self.assertEqual(label, f"measured ({m['races']} races, {m['years'][0]}-{m['years'][-1]})")
        for name in ("sc_chance", "vsc_chance", "sc_counts", "sc_lengths", "vsc_starts"):
            self.assertEqual(c.source(name), label)
        self.assertEqual(c.source("first_lap"), "assumed")
        self.assertEqual(c.source("react_window"), "assumed")
        self.assertTrue(c.source("sc_factor").startswith("measured:"))
        self.assertTrue(c.source("vsc_stop_fraction").startswith("measured:"))
        self.assertEqual(RiskConfig(sc_factor=1.4).source("sc_factor"), "set by you")
        self.assertEqual(RiskConfig(sc_chance=0.2).source("sc_chance"), "set by you")
        self.assertEqual(RiskConfig(sc_laps=(3, 5)).source("sc_lengths"), "set by you")
        self.assertEqual(RiskConfig(sc_starts=None).source("sc_starts"), "set by you")

    def test_measured_defaults(self):
        c, m = RiskConfig(), history.MEASURED
        self.assertAlmostEqual(c.sc_chance, m["sc"]["races_with"] / m["races"])
        self.assertAlmostEqual(c.vsc_chance, m["vsc"]["races_with"] / m["races"])
        self.assertEqual(sum(c.sc_counts), m["sc"]["races_with"])
        self.assertEqual(dict(c.vsc_lengths), m["vsc"]["lengths"])
        self.assertEqual(c.sc_starts, (m["sc"]["lap1"],) + tuple(m["sc"]["starts"]))
        self.assertIsNone(c.sc_laps)
        # a uniform range replaces the measured lengths
        self.assertEqual(RiskConfig(sc_laps=(3, 5)).sc_lengths, ((3, 1.0), (4, 1.0), (5, 1.0)))

    def test_with_track(self):
        monza = RiskConfig().with_track("monza")
        self.assertEqual(monza.track, "Monza")
        sc = history.measured_chance("SC", "Monza")
        vsc = history.measured_chance("VSC", "Monza")
        self.assertEqual((monza.sc_chance, monza.vsc_chance), (sc, vsc))
        self.assertEqual(monza.source("sc_chance"), "measured, blended with all races")
        self.assertEqual(monza.sc_lengths, RiskConfig().sc_lengths)   # lengths stay all-race
        mine = RiskConfig(sc_chance=0.7).with_track("Monza")
        self.assertEqual(mine.sc_chance, 0.7)
        self.assertEqual(mine.source("sc_chance"), "set by you")
        self.assertEqual(mine.vsc_chance, vsc)
        for thin in ("Testland", "Imola"):     # Imola has 2 races (2023 cancelled, none in 2026)
            with self.subTest(thin=thin), self.assertRaises(ValueError):
                RiskConfig().with_track(thin)


    def test_with_track_blends(self):
        # With a finite prior (a = b = 1.5): Jeddah's 3 of 3 safety cars and 0 of 3 VSCs
        # become (3 + 1.5) / (3 + 3) = 0.75 and 1.5 / 6 = 0.25, never 100% or 0%.
        ab = {"ab": (1.5, 1.5), "observed": 0.125, "noise": 0.0625}
        with mock.patch.dict(history.MEASURED["prior"], {"sc": ab, "vsc": ab}), \
                mock.patch.dict(history.MEASURED["tracks"], {"Jeddah": (3, 3, 0, (2023,))}):
            jeddah = RiskConfig().with_track("Jeddah")
            self.assertAlmostEqual(jeddah.sc_chance, 0.75)
            self.assertAlmostEqual(jeddah.vsc_chance, 0.25)
            lines = "\n".join(format_inputs(jeddah))
        self.assertIn("a safety car in 3 of its 3 races, blended 75% (prior weight 3.0 races)",
                      " ".join(lines.split()))
        # the stored prior: with no spread beyond chance, every circuit gets the all-races rate
        if history.MEASURED["prior"]["sc"]["ab"] is None:
            self.assertEqual(RiskConfig().with_track("Jeddah").sc_chance, RiskConfig().sc_chance)


class Draws(unittest.TestCase):
    def test_same_seed_same_draws_other_seed_different(self):
        c = RiskConfig()
        self.assertEqual(draw_scenarios(c, 50, 200, seed=5), draw_scenarios(c, 50, 200, seed=5))
        self.assertNotEqual(draw_scenarios(c, 50, 200, seed=5),
                            draw_scenarios(c, 50, 200, seed=6))

    def test_bounds_lengths_and_no_overlap(self):
        # the old shape: at most one of each, starts uniform
        c = RiskConfig(sc_chance=0.8, vsc_chance=0.8, sc_laps=(2, 6), vsc_laps=(1, 3),
                       first_lap=3, green_finish=4, sc_counts=(1,), vsc_counts=(1,),
                       sc_starts=None, vsc_starts=None)
        draws = draw_scenarios(c, 30, 3000, seed=1)
        seen_sc, seen_vsc = set(), set()
        for sc in draws:
            self.assertLessEqual(len(sc.periods), 2)
            for p in sc.periods:
                self.assertGreaterEqual(p.start, 3)
                self.assertLessEqual(p.end, 30 - 4)
                lo, hi = c.sc_laps if p.kind == "SC" else c.vsc_laps
                self.assertTrue(lo <= p.end - p.start + 1 <= hi)
                (seen_sc if p.kind == "SC" else seen_vsc).add(p.start)
            self.assertEqual([p.start for p in sc.periods],
                             sorted(p.start for p in sc.periods))
            if len(sc.periods) == 2:
                a, b = sc.periods
                self.assertNotEqual(a.kind, b.kind)
                # one green lap between them, and never on a safety car's restart lap
                gap = b.start - a.end
                self.assertGreaterEqual(gap, 3 if a.kind == "SC" else 2)
        # every allowed start lap is drawn somewhere
        self.assertEqual(min(seen_sc), 3)
        self.assertEqual(max(seen_sc), 26 - 2 + 1)
        self.assertEqual(max(seen_vsc), 26)

    def test_chances(self):
        none = draw_scenarios(RiskConfig(sc_chance=0, vsc_chance=0), 40, 100)
        self.assertTrue(all(not s.periods for s in none))
        always = draw_scenarios(RiskConfig(sc_chance=1, vsc_chance=0), 40, 100)
        self.assertTrue(all(s.kind == "sc" for s in always))
        draws = draw_scenarios(RiskConfig(), 50, 4000)
        share = sum(s.has_sc for s in draws) / 4000
        self.assertAlmostEqual(share, RiskConfig().sc_chance, delta=0.03)
        share = sum(s.has_vsc for s in draws) / 4000
        self.assertAlmostEqual(share, RiskConfig().vsc_chance, delta=0.03)

    def test_several_per_race(self):
        c = RiskConfig(sc_chance=1, vsc_chance=1, sc_counts=(0, 0, 1), vsc_counts=(0, 1),
                       sc_laps=(3, 3), vsc_laps=(1, 1))
        for sc in draw_scenarios(c, 60, 300, seed=2):
            kinds = [p.kind for p in sc.periods]
            self.assertEqual((kinds.count("SC"), kinds.count("VSC")), (3, 2))
            for a, b in zip(sc.periods, sc.periods[1:]):
                self.assertGreaterEqual(b.start - a.end, 3 if a.kind == "SC" else 2)
        # measured counts: 1 to 3 safety cars, and more than one in some runs
        draws = [s for s in draw_scenarios(RiskConfig(sc_chance=1), 60, 2000, seed=3)]
        counts = {sum(p.kind == "SC" for p in s.periods) for s in draws}
        self.assertEqual(counts, {1, 2, 3})
        # too little room: the period that does not fit is dropped
        tight = RiskConfig(sc_chance=1, vsc_chance=0, sc_counts=(0, 0, 1), sc_laps=(5, 5))
        for sc in draw_scenarios(tight, 14, 50):
            self.assertLessEqual(len(sc.periods), 2)

    def test_lengths_follow_the_weights(self):
        c = RiskConfig(sc_chance=1, vsc_chance=0, sc_counts=(1,),
                       sc_lengths=((3, 1.0), (6, 3.0), (9, 0.0)))
        lengths = [s.periods[0].end - s.periods[0].start + 1 for s in draw_scenarios(c, 60, 4000)]
        self.assertEqual(set(lengths), {3, 6})
        self.assertAlmostEqual(lengths.count(6) / 4000, 0.75, delta=0.03)

    def test_start_weights(self):
        laps = 41                         # laps 2-5 are the first tenth, 38-41 the last
        cands = list(range(2, 38))
        self.assertEqual(start_weights(None, laps, 2, cands), [1.0] * len(cands))
        lap1 = start_weights((5,) + (0,) * 10, laps, 2, cands)
        self.assertEqual(lap1[0], 5)
        self.assertEqual(sum(lap1), 5)
        first_tenth = start_weights((0, 8) + (0,) * 9, laps, 2, cands)
        self.assertEqual(first_tenth[:5], [2.0, 2.0, 2.0, 2.0, 0.0])
        # all weight on laps that are not candidates: fall back to uniform
        last = start_weights((0,) * 10 + (1,), laps, 2, cands)
        self.assertEqual(last, [1.0] * len(cands))
        # in the draw: lap 1 starts run from first_lap
        c = RiskConfig(sc_chance=1, vsc_chance=0, sc_counts=(1,), sc_laps=(3, 3), first_lap=4,
                       sc_starts=(1,) + (0,) * 10)
        self.assertEqual({s.periods[0].start for s in draw_scenarios(c, 50, 200)}, {4})
        late = RiskConfig(sc_chance=1, vsc_chance=0, sc_counts=(1,), sc_laps=(3, 3),
                          sc_starts=(0,) * 8 + (1, 0, 0))     # 70-80% of 50 laps: laps 36-40
        self.assertEqual({s.periods[0].start for s in draw_scenarios(late, 50, 500)},
                         set(range(36, 41)))

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            draw_scenarios(RiskConfig(sc_laps=(5, 8)), 9, 10)    # laps 2-7 hold 6 at most
        for runs in (0, -1, 1.5, True):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                draw_scenarios(RiskConfig(), 40, runs)
        with self.assertRaises(ValueError):
            Period("RED", 3, 4)
        with self.assertRaises(ValueError):
            Period("SC", 5, 4)


OPEN_CAPS = {"SOFT": 40, "MEDIUM": 40, "HARD": 40}


class Reaction(unittest.TestCase):
    # Cheap stops under both kinds of period and little wear, so a move the
    # window and minimum stint allow is also faster; caps out of the way.
    c = RiskConfig(react_window=10, react_min_stint=5, vsc_stop_fraction=0.5)

    @classmethod
    def setUpClass(cls):
        cls.race = clean_race()
        cls.sim = hand_model(cls.race, deg=0.01, pit_total=20.0)

    def plan(self, *pits):
        compounds = ["MEDIUM"] + ["HARD"] * len(pits)
        return Strategy(compounds, list(pits))

    def react(self, strategy, *periods, config=None, caps=OPEN_CAPS, sim=None):
        return apply_reaction(sim or self.sim, 1, strategy, Scenario(tuple(periods)),
                              config or self.c, 40, caps)

    def total(self, sim, strategy, scenario, config):
        factor, extra, override = scenario_hooks(sim, 1, scenario, config, 40)
        return sim.simulate(1, strategy, laps=40, lap_factor=factor, lap_extra=extra,
                            pit_loss_override=override, keep_laps=False).total_time

    def test_moves_a_stop_inside_the_window(self):
        self.assertEqual(self.react(self.plan(20), Period("SC", 12, 14)).pit_laps, (12,))
        self.assertEqual(self.react(self.plan(20), Period("SC", 10, 12)).pit_laps, (10,))
        self.assertEqual(self.react(self.plan(20), Period("VSC", 15, 15)).pit_laps, (15,))

    def test_not_outside_the_window(self):
        s = self.plan(20)
        self.assertIs(self.react(s, Period("SC", 9, 11)), s)   # due 11 laps later
        self.assertIs(self.react(s, Period("SC", 25, 27)), s)  # stop already made

    def test_minimum_stint(self):
        s = self.plan(8)
        self.assertIs(self.react(s, Period("SC", 4, 6)), s)    # 4 laps on the tyres < 5
        self.assertEqual(self.react(s, Period("SC", 5, 7)).pit_laps, (5,))
        two = self.plan(10, 20)
        self.assertIs(self.react(two, Period("SC", 14, 16)), two)   # 4 laps since lap 10
        self.assertEqual(self.react(two, Period("SC", 15, 17)).pit_laps, (10, 15))

    def test_stop_already_inside_stays(self):
        s = self.plan(13)
        self.assertIs(self.react(s, Period("SC", 12, 14)), s)

    def test_only_the_next_stop_moves(self):
        moved = self.react(self.plan(15, 30), Period("SC", 10, 12))
        self.assertEqual(moved.pit_laps, (10, 30))
        self.assertEqual(moved.compounds, ("MEDIUM", "HARD", "HARD"))
        both = self.react(self.plan(15, 30), Period("SC", 8, 10), Period("VSC", 25, 25))
        self.assertEqual(both.pit_laps, (8, 25))

    def test_no_react(self):
        s = self.plan(20)
        off = RiskConfig(react=False)
        self.assertIs(self.react(s, Period("SC", 12, 14), config=off), s)

    def test_keeps_tyre_ages(self):
        s = Strategy(["MEDIUM", "HARD"], [20], [3, 0])
        self.assertEqual(self.react(s, Period("SC", 12, 14)).start_ages, (3, 0))

    def test_no_move_to_a_vsc_stop_that_is_no_cheaper(self):
        # Equal compounds and more wear: pitting on lap 12 instead of 20 runs
        # 64 more tyre-laps (+3.2 s at 0.05 s a lap) and saves nothing at 1.0.
        sim = hand_model(self.race, deg=0.05, pit_total=20.0)
        s, vsc = self.plan(20), Period("VSC", 12, 12)
        full = RiskConfig(vsc_stop_fraction=1.0)
        self.assertIs(self.react(s, vsc, config=full, sim=sim), s)
        # The window and minimum stint alone would have moved it ...
        moved = Strategy(["MEDIUM", "HARD"], [12])
        scen = Scenario((vsc,))
        self.assertAlmostEqual(self.total(sim, moved, scen, full) - self.total(sim, s, scen, full),
                               3.2, delta=1e-6)
        # ... and with a stop at half price it does move.
        half = RiskConfig(vsc_stop_fraction=0.5)
        self.assertEqual(self.react(s, vsc, config=half, sim=sim).pit_laps, (12,))

    def test_cap_blocks_a_move_that_overruns_it(self):
        s, sc = self.plan(20), Period("SC", 12, 14)        # HARD would run laps 13-40: 28
        self.assertIs(self.react(s, sc, caps={"MEDIUM": 40, "HARD": 27}), s)
        self.assertEqual(self.react(s, sc, caps={"MEDIUM": 40, "HARD": 28}).pit_laps, (12,))
        # a stint already past its cap may stay as long, but not grow
        long_first = Strategy(["MEDIUM", "HARD"], [30])      # MEDIUM 30 laps, cap 25
        self.assertEqual(self.react(long_first, Period("SC", 22, 24),
                                    caps={"MEDIUM": 25, "HARD": 40}).pit_laps, (22,))
        long_second = self.plan(15)                          # HARD 25 laps, cap 20
        self.assertIs(self.react(long_second, Period("SC", 10, 12),
                                 caps={"MEDIUM": 40, "HARD": 20}), long_second)
        # default caps: stint_caps of the race (HARD 30 here): a stop moved to lap 9
        # leaves 31 laps of HARD, one to lap 10 leaves 30
        late = self.plan(18)
        self.assertIs(apply_reaction(self.sim, 1, late, Scenario((Period("SC", 9, 11),)),
                                     self.c, 40), late)
        self.assertEqual(apply_reaction(self.sim, 1, late, Scenario((Period("SC", 10, 12),)),
                                        self.c, 40).pit_laps, (10,))

    def test_a_reaction_is_never_slower(self):
        sim = hand_model(self.race, deg=0.05, pit_total=20.0,
                         offsets={"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.3})
        rng = random.Random(4)
        plans = []
        while len(plans) < 12:
            stops = rng.choice((1, 2))
            pits = sorted(rng.sample(range(5, 36), stops))
            comps = [rng.choice(("SOFT", "MEDIUM", "HARD")) for _ in range(stops + 1)]
            if len(set(comps)) > 1:
                plans.append(Strategy(comps, pits))
        moved = kept = 0
        for config in (RiskConfig(sc_chance=0.9, vsc_chance=0.7),
                       RiskConfig(sc_chance=0.9, vsc_chance=0.7, vsc_stop_fraction=0.4,
                                  react_window=15)):
            for scen in draw_scenarios(config, 40, 60, seed=11):
                for s in plans:
                    plan = self.react(s, *scen.periods, config=config, caps=OPEN_CAPS, sim=sim)
                    before = self.total(sim, s, scen, config)
                    after = self.total(sim, plan, scen, config)
                    self.assertLessEqual(after, before + 1e-9)
                    if plan is s:
                        kept += 1
                    else:
                        moved += 1
                        self.assertLess(after, before)
        self.assertGreater(moved, 50)
        self.assertGreater(kept, 50)


class Hooks(unittest.TestCase):
    def test_hooks(self):
        race = clean_race()
        sim = hand_model(race, deg=0.05, pit_total=20.0)
        c = RiskConfig(sc_factor=1.6, vsc_factor=1.3, restart_factor=1.04,
                       sc_stop_fraction=0.5, vsc_stop_fraction=0.8)
        sc = Scenario((Period("SC", 10, 12), Period("VSC", 30, 31)))
        factor, extra, override = scenario_hooks(sim, 1, sc, c, 40)
        self.assertEqual(factor, {10: 0.0, 11: 0.0, 12: 0.0, 13: 1.04, 30: 0.0, 31: 0.0})
        self.assertAlmostEqual(extra[11], 1.6 * ref_lap(sim.model, 1, 11))
        self.assertAlmostEqual(extra[30], 1.3 * ref_lap(sim.model, 1, 30))
        self.assertEqual(override, {10: 10.0, 11: 10.0, 12: 10.0, 30: 16.0, 31: 16.0})
        # laps past the driver's last lap are left out
        factor, _, override = scenario_hooks(sim, 1, Scenario((Period("SC", 38, 41),)), c, 39)
        self.assertEqual(sorted(factor), [38, 39])
        self.assertEqual(sorted(override), [38, 39])


class MonteCarlo(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = clean_race()
        cls.sim = hand_model(cls.race, deg=0.05, pit_total=20.0,
                             offsets={"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.3})
        cls.best = Strategy(["MEDIUM", "HARD"], [17])
        cls.others = [Strategy(["MEDIUM", "HARD"], [10]), Strategy(["SOFT", "HARD"], [8]),
                      Strategy(["MEDIUM", "HARD", "HARD"], [12, 26])]

    def test_same_seed_same_result_other_seed_different(self):
        s = [self.best] + self.others
        a = run_risk(self.sim, 1, s, runs=100, seed=3, laps=40)
        b = run_risk(self.sim, 1, s, runs=100, seed=3, laps=40)
        c = run_risk(self.sim, 1, s, runs=100, seed=4, laps=40)
        self.assertEqual(a.totals, b.totals)
        self.assertEqual(a.win_shares(), b.win_shares())
        self.assertNotEqual(a.totals, c.totals)
        self.assertEqual(a.seed, 3)
        self.assertEqual(DEFAULT_SEED, run_risk(self.sim, 1, s, runs=5, laps=40).seed)

    def test_no_safety_cars_equals_clean_simulation(self):
        s = self.others + [self.best]
        res = run_risk(self.sim, 1, s, RiskConfig(sc_chance=0, vsc_chance=0), runs=50, laps=40)
        for i, strategy in enumerate(s):
            clean = self.sim.simulate(1, strategy, laps=40, keep_laps=False).total_time
            self.assertEqual(res.clean[i], clean)
            self.assertTrue(all(t == clean for t in res.totals[i]))
        self.assertEqual(res.baseline, 3)
        self.assertEqual(res.win_shares(), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(res.counts(), {"sc_only": 0, "vsc_only": 0, "both": 0, "neither": 50})
        self.assertEqual(res.gaps(3), [0.0] * 50)

    def expected(self, strategy, period, config, cheap):
        """Hand-built total: the clean laps, with the safety car laps replaced,
        the restart lap scaled and the stop made cheaper if its in-lap is in
        the period."""
        m, d = self.sim.model, 1
        total = self.sim.start_loss.seconds + len(strategy.pit_laps) * GREEN_STOP
        for c, first, last, age0 in strategy.stints(40):
            for n in range(first, last + 1):
                clean = m.lap_time(d, c, age0 + n - first, n)
                if period.start <= n <= period.end:
                    total += config.sc_factor * (m.driver_pace[d] - m.fuel_per_lap * n)
                elif n == period.end + 1:
                    total += config.restart_factor * clean
                else:
                    total += clean
        if cheap:
            total -= (1.0 - config.sc_stop_fraction) * GREEN_STOP
        return total

    def test_certain_safety_car_on_a_fixed_lap(self):
        period = Period("SC", 15, 17)
        config = RiskConfig(react=False)
        on = Strategy(["MEDIUM", "HARD"], [16])       # in-lap under the safety car
        off = Strategy(["MEDIUM", "HARD"], [25])      # stops under green
        res = run_risk(self.sim, 1, [on, off], config, laps=40,
                       scenarios=[Scenario((period,))] * 3)
        self.assertIsNone(res.seed)
        self.assertAlmostEqual(res.totals[0][0], self.expected(on, period, config, True),
                               delta=1e-6)
        self.assertAlmostEqual(res.totals[1][0], self.expected(off, period, config, False),
                               delta=1e-6)
        # the stop under the safety car saved (1 - 0.59) x 20 s against a green stop
        clean_gap = res.clean[0] - res.clean[1]
        sc_gap = res.totals[0][0] - res.totals[1][0]
        tyre_part = (self.expected(on, period, config, False)
                     - self.expected(off, period, config, False))
        self.assertAlmostEqual(sc_gap - tyre_part, -(1 - config.sc_stop_fraction) * GREEN_STOP,
                               delta=1e-6)
        self.assertNotAlmostEqual(clean_gap, sc_gap, delta=1.0)

    def test_reaction_changes_the_result(self):
        period = Period("SC", 15, 17)
        late = Strategy(["MEDIUM", "HARD"], [22])
        scen = [Scenario((period,))]
        react = run_risk(self.sim, 1, [late], RiskConfig(), laps=40, scenarios=scen)
        still = run_risk(self.sim, 1, [late], RiskConfig(react=False), laps=40, scenarios=scen)
        moved = Strategy(["MEDIUM", "HARD"], [15])
        self.assertEqual(react.reacted, [1])
        self.assertEqual(still.reacted, [0])
        self.assertAlmostEqual(react.totals[0][0],
                               self.expected(moved, period, RiskConfig(), True), delta=1e-6)
        self.assertAlmostEqual(still.totals[0][0],
                               self.expected(late, period, RiskConfig(), False), delta=1e-6)

    def test_shares_add_up_with_ties(self):
        twin = Strategy(["MEDIUM", "HARD"], [17])
        res = run_risk(self.sim, 1, [self.best, twin] + self.others, runs=300, seed=2, laps=40)
        shares = res.win_shares()
        self.assertAlmostEqual(sum(shares), 1.0, delta=1e-12)
        self.assertEqual(shares[0], shares[1])     # identical plans share every win
        for kind in ("none", "vsc", "sc"):
            if res.runs_of(kind):
                self.assertAlmostEqual(sum(res.win_shares(kind)), 1.0, delta=1e-12)
        self.assertEqual(sum(res.counts().values()), 300)
        self.assertEqual(sum(len(res.runs_of(k)) for k in ("none", "vsc", "sc")), 300)
        self.assertEqual(res.wins(0, outright=True), [])
        self.assertEqual(res.wins(0), res.wins(1))
        for i in range(len(res.strategies)):
            for j in range(len(res.strategies)):
                if i == j:
                    continue
                f_ij, t_ij, g_ij = res.head_to_head(i, j)
                f_ji, t_ji, g_ji = res.head_to_head(j, i)
                self.assertAlmostEqual(f_ij + f_ji + t_ij, 1.0, delta=1e-12)
                self.assertEqual(t_ij, t_ji)
                self.assertAlmostEqual(g_ij, -g_ji, delta=1e-9)
        self.assertEqual(res.head_to_head(0, 1), (0.0, 1.0, 0.0))

    def test_percentiles(self):
        self.assertEqual(percentile([4, 1, 3, 2], 0), 1)
        self.assertEqual(percentile([4, 1, 3, 2], 100), 4)
        self.assertEqual(percentile([4, 1, 3, 2], 50), 2.5)
        self.assertAlmostEqual(percentile(list(range(11)), 10), 1.0)
        self.assertEqual(percentile([7.0], 90), 7.0)
        with self.assertRaises(ValueError):
            percentile([], 50)
        res = run_risk(self.sim, 1, [self.best] + self.others, runs=200, laps=40)
        for i in range(4):
            g = res.gaps(i)
            self.assertLessEqual(percentile(g, 10), percentile(g, 50))
            self.assertLessEqual(percentile(g, 50), percentile(g, 90))
        self.assertAlmostEqual(share_stderr(0.5, 1000), 0.0158, delta=0.0001)
        self.assertEqual(share_stderr(1.0, 1000), 0.0)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            run_risk(self.sim, 1, [], laps=40)
        with self.assertRaises(ValueError):
            run_risk(self.sim, 1, [self.best], laps=40, scenarios=[])
        with self.assertRaises(ValueError):
            run_risk(self.sim, 99, [self.best], runs=5, laps=40)
        with self.assertRaises(ValueError):
            run_risk(self.sim, 1, [self.best], runs=5, laps=40, names=["a", "b"])


class Measure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = sc_race()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)
        cls.m = measure_neutral(cls.race, cls.model, cls.sim)

    def test_known_factor_restart_and_stop_cost(self):
        m = self.m
        self.assertEqual(m.periods[0][:3], ("SC", 20, 22))
        self.assertEqual(m.sc_factor.n, 4)                 # drivers 7-10 stayed out
        self.assertAlmostEqual(m.sc_factor.value, SC_FACTOR, delta=0.01)
        self.assertEqual(m.restart_factor.n, 10)
        self.assertAlmostEqual(m.restart_factor.value, RESTART, delta=0.005)
        self.assertEqual(m.sc_stop.n, 6)                   # drivers 1-6 pitted under it
        self.assertAlmostEqual(m.sc_stop.value, SC_STOP, delta=0.5)
        self.assertEqual({who for kind, who, lap, _ in m.stops}, {f"D0{d}" for d in range(1, 7)})
        self.assertAlmostEqual(m.green_stop, GREEN_STOP, delta=0.5)
        self.assertAlmostEqual(m.fraction("SC"), SC_STOP / GREEN_STOP, delta=0.03)
        self.assertIsNone(m.vsc_factor)
        self.assertIsNone(m.fraction("VSC"))

    def test_race_without_safety_car(self):
        race = clean_race()
        m = measure_neutral(race, fit_tyre_model(race))
        self.assertIsNone(m.sc_factor)
        self.assertIsNone(m.sc_stop)
        self.assertTrue(any("nothing to measure" in n for n in m.notes))

    def test_check_with_the_true_numbers(self):
        config = RiskConfig(sc_factor=SC_FACTOR, restart_factor=RESTART,
                            sc_stop_fraction=SC_STOP / self.sim.pit_loss.total)
        chk = check_replay(self.race, self.model, self.sim, config)
        self.assertEqual(len(chk.rows), 10)
        self.assertEqual([p.kind for p in chk.periods], ["SC"])
        before, after = chk.stats(False), chk.stats(True)
        self.assertGreater(before["mean_abs"], 50)
        self.assertLess(after["mean_abs"], 2.0)
        self.assertEqual(sum(r.cheap_stops for r in chk.rows), 6)
        self.assertEqual(real_periods(self.race, 1), [Period("SC", 20, 22)])


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = sc_race()
        cls.race.session_result.append({"driver_number": 12, "position": None,
                                        "number_of_laps": 3, "dnf": True})
        cls.race.drivers.append({"driver_number": 12, "name_acronym": "D12",
                                 "full_name": "Driver 12"})

    def run_main(self, argv):
        with mock.patch("f1sim.risk.load_race", return_value=self.race):
            return capture(main, argv)

    def test_run(self):
        code, text = self.run_main(["2024", "Testland", "D01", "--runs", "200", "--seed", "9"])
        self.assertEqual(code, 0, text)
        text.encode("ascii")
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()), text)
        for part in ("Safety car risk: D01", "200 runs, seed 9", "assumed", "measured",
                     "Reaction rule (assumed", "Head to head against the real strategy",
                     "Where the odds come from", "What this ignores", "fastest in"):
            self.assertIn(part, text)

    def test_options(self):
        code, text = self.run_main(["2024", "Testland", "D07", "M 15 H", "M 25 H", "--runs",
                                    "50", "--no-react", "--sc-chance", "80%", "--sc-laps", "4",
                                    "--vsc-stop", "0.5", "--sc-factor", "1.4"])
        self.assertEqual(code, 0, text)
        self.assertIn("Reaction rule: OFF", text)
        self.assertIn("yours 1", text)
        self.assertIn("MEDIUM 25 HARD", text)
        self.assertIn("80%", text)
        self.assertIn("set by you", text)

    def test_odds_track(self):
        self.race.session["circuit_short_name"] = "Monza"
        try:
            code, text = self.run_main(["2024", "Testland", "D01", "--runs", "50", "--odds",
                                        "track", "--vsc-chance", "0.5"])
        finally:
            del self.race.session["circuit_short_name"]
        self.assertEqual(code, 0, text)
        self.assertIn("measured, blended with all races", text)
        self.assertIn("Chances at Monza: a safety car in", text)
        self.assertIn("prior weight", text)
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()), text)
        code, text = self.run_main(["2024", "Testland", "D01", "--runs", "10", "--odds", "track"])
        self.assertEqual(code, 1, text)
        self.assertIn("fewer than 3 races", text)

    def test_one_each_and_uniform_starts(self):
        code, text = self.run_main(["2024", "Testland", "D01", "--runs", "50", "--one-each",
                                    "--starts", "uniform"])
        self.assertEqual(code, 0, text)
        rows = {line[2:29].strip(): line for line in text.splitlines() if line.startswith("  ")}
        self.assertIn("set by you", rows["Safety cars, if any"])
        self.assertIn("uniform", rows["Where a period starts"])
        self.assertIn(f"measured ({history.measured_label()})", rows["Safety car length"])

    def test_measure_and_check(self):
        code, text = self.run_main(["2024", "Testland", "--measure"])
        self.assertEqual(code, 0, text)
        self.assertIn("Stop under a safety car", text)
        code, text = self.run_main(["2024", "Testland", "--check"])
        self.assertEqual(code, 0, text)
        self.assertIn("Before: mean abs error", text)

    def test_usage_errors(self):
        for argv in ([], ["2024"], ["year", "Testland", "D01"], ["2024", "Testland"],
                     ["2024", "Testland", "--measure", "--check"],
                     ["2024", "Testland", "D01", "--measure"],
                     ["2024", "Testland", "D01", "--runs", "0"],
                     ["2024", "Testland", "D01", "--runs", "many"],
                     ["2024", "Testland", "D01", "--sc-chance", "1.5"],
                     ["2024", "Testland", "D01", "--sc-laps", "5-3"],
                     ["2024", "Testland", "D01", "--sc-laps", "x"],
                     ["2024", "Testland", "D01", "--sc-factor", "0.1"],
                     ["2024", "Testland", "D01", "--vsc-stop", "half"],
                     ["2024", "Testland", "D01", "--react-window", "-1"],
                     ["2024", "Testland", "D01", "--first-lap", "1"]):
            with self.subTest(argv=argv):
                code, text = self.run_main(argv)
                self.assertEqual(code, 2, text)
                self.assertNotIn("Traceback", text)

    def test_failures(self):
        for args, message in ((["XYZ"], "No driver 'XYZ'"), (["D12"], "did not finish"),
                              (["D01", "M", "20", "H"], "quote each strategy"),
                              (["D01", "M 50 H"], "out of range"),
                              (["D01", "--sc-laps", "40"], "too few")):
            with self.subTest(args=args):
                code, text = self.run_main(["2024", "Testland"] + args + ["--runs", "10"])
                self.assertEqual(code, 1, text)
                self.assertIn(message, text)
                self.assertNotIn("Traceback", text)


class Candidates(unittest.TestCase):
    def test_default_candidates(self):
        race = clean_race()
        sim = Simulator(race, fit_tyre_model(race))
        strategies, names, notes = candidates(sim, 1, 40, extra=["M 15 H"])
        self.assertEqual(names[0], "real")
        self.assertIn("best", names)
        self.assertEqual(names[-1], "yours")
        self.assertEqual(len({(s.compounds, s.pit_laps) for s in strategies}), len(strategies))
        res = run_risk(sim, 1, strategies, runs=30, laps=40, names=names)
        text = format_risk(res, race, notes)
        self.assertIn("Head to head", text)
        self.assertTrue(math.isfinite(res.mean(0)))


if __name__ == "__main__":
    unittest.main()
