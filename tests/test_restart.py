"""Offline tests for races whose lap 1 was neutralised, on synthetic races
with known answers.

``red_flag_race``: a red flag on lap 1, a standing restart on lap 3 (like
Suzuka 2024). Lap 2 holds the stoppage and the drive to the grid; the cars
reach the grid one after another, so the ones in front wait longer before the
lights go out, and that wait is in their lap 3 time. Some cars change
compound during the stoppage, for free.

``safety_car_race``: a safety car from lap 1 to lap 4, a rolling restart on
lap 5. One car stops under it on lap 2, one on lap 4 (its lap 5 is an
out-lap).
"""

import unittest

from f1sim.compare import build_report, parse_strategy
from f1sim.optimize import optimize, strategy_time
from f1sim.risk import (Period, RiskConfig, Scenario, _cars, _clean_lap, apply_reaction,
                        check_replay, draw_scenarios, run_risk)
from f1sim.sim import (ROLLING_RESTART, STANDING_RESTART, RaceStart, Simulator, Strategy,
                       _parse_time, race_start, real_strategy, replay, span_lap_times,
                       span_offset)
from f1sim.tyres import fit_tyre_model
from f1sim.web import build_page_data
from tests.test_compare import named
from tests.test_tyres import PIT_LOSS, iso, make_race, standard_plans

RESTART_LOSS = 4.0       # standing restart lap, from the lights out
LIGHTS_AFTER_GRID = 15.0  # lights out, after the last car reached the grid
ROLLING_LOSS = 1.0       # rolling restart lap after the safety car


def grid_arrival(driver):
    return 1600.0 + 3.0 * driver   # seconds after the first start


def red_flag_race(seed=1):
    plans = standard_plans()
    # Drivers 2 and 5 change compound during the red flag (pit row on lap 1).
    plans[2] = (plans[2][0], [("SOFT", 1, 0), ("MEDIUM", 14, 1), ("HARD", 40, 0)])
    plans[5] = (plans[5][0], [("MEDIUM", 1, 0), ("HARD", 18, 1), ("MEDIUM", 40, 0)])
    last = max(grid_arrival(d) for d in plans)
    lights = last + LIGHTS_AFTER_GRID

    def edit(driver, n, t):
        if n == 1:
            return 100.0 + driver                      # the aborted first lap
        if n == 2:
            return grid_arrival(driver) - (100.0 + driver)   # stoppage + drive to grid
        if n == 3:
            return (lights - grid_arrival(driver)) + t + RESTART_LOSS
        return t

    rc = [
        {"category": "SessionStatus", "lap_number": 1, "message": "SESSION STARTED",
         "date": iso(0)},
        {"category": "Flag", "flag": "RED", "scope": "Track", "lap_number": 1,
         "message": "RED FLAG", "date": iso(60)},
        {"category": "Other", "lap_number": 2,
         "message": "RACE WILL RESUME AT 14:32 - STANDING START PROCEDURE", "date": iso(1400)},
        {"category": "SessionStatus", "lap_number": 2, "message": "SESSION STARTED",
         "date": iso(1500)},
    ]
    return named(make_race(plans, race_control=rc, edit=edit, seed=seed)), last


def safety_car_race():
    plans = standard_plans()
    plans[3] = (plans[3][0], [("MEDIUM", 2, 0), ("HARD", 20, 0), ("SOFT", 40, 0)])
    plans[4] = (plans[4][0], [("MEDIUM", 4, 0), ("HARD", 20, 0), ("SOFT", 40, 0)])

    def edit(driver, n, t):
        if n == 1:
            return 110.0 + 1.5 * driver
        if n in (2, 3):
            return 130.0
        if n == 4:
            return 115.0 - 1.0 * driver     # the queue closes up as the car comes in
        if n == 5:
            return t + ROLLING_LOSS
        return t

    rc = [
        {"category": "SafetyCar", "lap_number": 1, "message": "SAFETY CAR DEPLOYED",
         "date": iso(30)},
        {"category": "SafetyCar", "lap_number": 4, "message": "SAFETY CAR IN THIS LAP",
         "date": iso(400)},
    ]
    return named(make_race(plans, race_control=rc, edit=edit))


class RaceStartFinding(unittest.TestCase):
    def test_normal_race_starts_on_lap_one(self):
        race = make_race(standard_plans())
        self.assertEqual(race_start(race), RaceStart())
        self.assertEqual(race_start(race).describe(), "from the start")

    def test_red_flag_on_lap_one(self):
        race, last = red_flag_race()
        start = race_start(race)
        self.assertEqual((start.lap, start.kind), (3, STANDING_RESTART))
        self.assertEqual(start.cause, "red flag on laps 1-2")
        self.assertAlmostEqual(start.reference_time, _parse_time(iso(last)), delta=0.01)
        self.assertIn("from the restart on lap 3", start.describe())

    def test_red_flag_restarted_rolling(self):
        race, _ = red_flag_race()
        race.race_control[2]["message"] = "RACE WILL RESUME - ROLLING START PROCEDURE"
        self.assertEqual(race_start(race).kind, ROLLING_RESTART)

    def test_safety_car_on_lap_one(self):
        start = race_start(safety_car_race())
        self.assertEqual((start.lap, start.kind, start.cause),
                         (5, ROLLING_RESTART, "safety car on laps 1-4"))

    def test_periods_that_follow_on_are_chained(self):
        # A lap 1 safety car that turns into a red flag; restart after both.
        race = make_race(standard_plans(), race_control=[
            {"category": "SafetyCar", "lap_number": 1, "message": "SAFETY CAR DEPLOYED"},
            {"category": "Flag", "flag": "RED", "scope": "Track", "lap_number": 2,
             "message": "RED FLAG"},
            {"category": "SessionStatus", "lap_number": 3, "message": "SESSION STARTED"},
            {"category": "SafetyCar", "lap_number": 20, "message": "SAFETY CAR DEPLOYED"},
            {"category": "SafetyCar", "lap_number": 21, "message": "SAFETY CAR IN THIS LAP"},
        ])
        start = race_start(race)
        self.assertEqual((start.lap, start.kind), (4, STANDING_RESTART))
        self.assertEqual(start.cause, "safety car on laps 1-3 then red flag on laps 2-3")


class RedFlagRestart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race, cls.last = red_flag_race()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_restart_lap_is_timed_from_the_full_grid(self):
        # The grid wait (up to 27 s more for the front car) is gone.
        for d in (1, 10):
            s = real_strategy(self.race, d)
            model_lap = self.model.lap_time(d, s.compounds[0], s.start_ages[0], 3)
            self.assertAlmostEqual(span_lap_times(self.race, d)[3],
                                   LIGHTS_AFTER_GRID + RESTART_LOSS + model_lap, delta=0.6)
        self.assertNotIn(1, span_lap_times(self.race, 1))
        self.assertNotIn(2, span_lap_times(self.race, 1))

    def test_free_tyre_change_is_not_a_stop(self):
        notes = []
        s = real_strategy(self.race, 2, notes=notes)
        # MEDIUM fitted on lap 2 at age 1, so age 2 on lap 3; no stop on lap 1.
        self.assertEqual(s, Strategy(["MEDIUM", "HARD"], [15], [2, 0]))
        self.assertTrue(any("changed SOFT to MEDIUM before the restart on lap 3 (free during "
                            "a red flag)" in n for n in notes))
        self.assertEqual(real_strategy(self.race, 5), Strategy(["HARD", "MEDIUM"], [19], [2, 0]))
        self.assertEqual(real_strategy(self.race, 1).start_ages[0], 2)

    def test_losses(self):
        self.assertEqual(self.sim.start_loss.lap, 3)
        self.assertAlmostEqual(self.sim.start_loss.seconds, LIGHTS_AFTER_GRID + RESTART_LOSS,
                               delta=0.3)
        self.assertAlmostEqual(self.sim.pit_loss.total, PIT_LOSS, delta=0.5)

    def test_replay_from_the_restart(self):
        rep = replay(self.race, self.model, self.sim)
        self.assertEqual(len(rep.rows), 10)
        for row in rep.rows:
            with self.subTest(driver=row.acronym):
                self.assertEqual(row.first_lap, 3)
                # A stop charged for the free change, or the grid wait, would be 10+ s.
                self.assertLess(abs(row.error), 2.0)
        self.assertLess(rep.stats()["mean_abs"], 1.0)

    def test_simulation_starts_on_the_restart_lap(self):
        result = self.sim.simulate(1, Strategy(["MEDIUM", "HARD"], [20], [2, 0]))
        self.assertEqual(result.first_lap, 3)
        self.assertEqual([r.lap_number for r in result.laps], list(range(3, 41)))
        first = result.laps[0]
        self.assertEqual((first.kind, first.tyre_age), ("restart", 2))
        self.assertEqual(result.laps[1].tyre_age, 3)
        with self.assertRaises(ValueError) as caught:
            self.sim.simulate(1, Strategy(["MEDIUM", "HARD"], [2]))
        self.assertIn("before lap 3", str(caught.exception))
        self.sim.simulate(1, Strategy(["MEDIUM", "HARD"], [3]))   # a stop on lap 3 is fine

    def test_compare(self):
        rep = build_report(self.race, self.model, "D02", "M 20 H", sim=self.sim)
        self.assertEqual(rep.first_lap, 3)
        real = span_lap_times(self.race, 2)
        self.assertAlmostEqual(rep.real_total, sum(real[n] for n in range(3, 41)))
        self.assertEqual(rep.rows[0].lap, 3)
        self.assertTrue(any("restart on lap 3" in n for n in rep.notes))
        self.assertEqual(rep.yours.start_ages[0], 2)     # the restart tyre's age
        with self.assertRaises(ValueError) as caught:
            parse_strategy("M 2 H", laps=40, first_lap=3)
        self.assertIn("before the restart on lap 3", str(caught.exception))

    def test_optimize_matches_the_simulator(self):
        result = optimize(self.sim, 1)
        self.assertEqual(result.first_lap, 3)
        for entry in result.entries[:20]:
            self.assertGreaterEqual(entry.strategy.pit_laps[0], 3 + 5 - 1)   # min stint 5
            total = self.sim.simulate(1, entry.strategy, laps=result.laps).total_time
            self.assertAlmostEqual(entry.total_time, total, places=6)
        real = real_strategy(self.race, 1)
        self.assertAlmostEqual(strategy_time(self.sim, 1, real, 40),
                               self.sim.simulate(1, real, laps=40).total_time, places=6)

    def test_web_page_data(self):
        data = build_page_data(self.race, self.model, self.sim)
        self.assertEqual((data["startLap"], data["startKind"]), (3, STANDING_RESTART))
        for d in data["drivers"]:
            for compounds, pits, ages, total in d["checks"]:
                self.assertTrue(all(p >= 3 for p in pits))
                s = Strategy(compounds, pits, ages)
                self.assertAlmostEqual(
                    self.sim.simulate(d["n"], s, laps=d["laps"]).total_time, total)


class SafetyCarRestart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = safety_car_race()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_restart_loss(self):
        self.assertEqual(self.sim.start_loss.lap, 5)
        self.assertAlmostEqual(self.sim.start_loss.seconds, ROLLING_LOSS, delta=0.3)

    def test_stop_under_the_safety_car_is_before_the_span(self):
        # Driver 3 stopped on lap 2: HARD from lap 3, so age 2 on lap 5.
        self.assertEqual(real_strategy(self.race, 3),
                         Strategy(["HARD", "SOFT"], [22], [2, 0]))
        # Driver 4 stopped on lap 4: HARD new on lap 5, which is its out-lap.
        self.assertEqual(real_strategy(self.race, 4),
                         Strategy(["HARD", "SOFT"], [24], [0, 0]))

    def test_replay(self):
        rep = replay(self.race, self.model, self.sim)
        self.assertEqual(len(rep.rows), 10)
        for row in rep.rows:
            with self.subTest(driver=row.acronym):
                self.assertLess(abs(row.error), 2.0)
        four = next(r for r in rep.rows if r.driver_number == 4)
        self.assertTrue(any("out-lap" in n for n in four.notes))

    def test_queue_offset(self):
        # Driver d starts lap 5 at 485 + 0.5 d s; the first car (d = 1) at 485.5.
        for d in (1, 5, 10):
            self.assertAlmostEqual(span_offset(self.race, d), 0.5 * (d - 1), delta=0.01)
        red, _ = red_flag_race()
        self.assertEqual(span_offset(red, 10), 0.0)   # standing: one moment for all



OPEN_CAPS = {"SOFT": 40, "MEDIUM": 40, "HARD": 40}


class RiskFromTheRestart(unittest.TestCase):
    """The safety car and VSC risk runs on a race simulated from lap 5."""

    @classmethod
    def setUpClass(cls):
        cls.race = safety_car_race()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_drawn_periods_start_after_the_restart(self):
        self.assertEqual(self.sim.start_lap, 5)
        c = RiskConfig(sc_chance=1, vsc_chance=1)
        starts = [p.start for s in draw_scenarios(c, 40, 500, seed=4, start_lap=5)
                  for p in s.periods]
        self.assertTrue(starts)
        self.assertGreaterEqual(min(starts), 6)
        # A race from lap 1 draws exactly as before.
        self.assertEqual(draw_scenarios(c, 40, 200, seed=4, start_lap=1),
                         draw_scenarios(c, 40, 200, seed=4))

    def test_lap_one_weight_is_not_moved_after_the_restart(self):
        c = RiskConfig(sc_chance=1, vsc_chance=0, sc_starts=(1.0,) + (0.0,) * 10)
        self.assertEqual({s.periods[0].start for s in draw_scenarios(c, 40, 200)}, {2})
        after = {s.periods[0].start for s in draw_scenarios(c, 40, 200, start_lap=5)}
        self.assertGreater(len(after), 1)       # no weight left: all laps equal
        self.assertGreaterEqual(min(after), 6)

    def test_period_before_the_restart_moves_no_stop(self):
        # Before the fix the stop moved to lap 3, before the restart, and the
        # run raised ValueError.
        plan = Strategy(["MEDIUM", "HARD"], [12])
        config = RiskConfig(react_min_stint=1)
        scenario = Scenario((Period("SC", 3, 4),))
        self.assertIs(apply_reaction(self.sim, 1, plan, scenario, config, 40, OPEN_CAPS), plan)
        res = run_risk(self.sim, 1, [plan], config, laps=40, scenarios=[scenario],
                       caps=OPEN_CAPS)
        self.assertEqual(res.reacted, [0])
        self.assertEqual(res.start_lap, 5)

    def test_minimum_stint_counts_from_the_restart(self):
        plan = Strategy(["MEDIUM", "HARD"], [12])
        config = RiskConfig(react_min_stint=5)
        react = lambda p: apply_reaction(self.sim, 1, plan, Scenario((p,)), config, 40,
                                         OPEN_CAPS)
        self.assertIs(react(Period("SC", 8, 9)), plan)          # 4 laps since the restart
        self.assertEqual(react(Period("SC", 9, 10)).pit_laps, (9,))

    def test_measured_tyre_ages_run_from_the_restart(self):
        cars = _cars(self.race, self.model, self.sim.start)
        self.assertEqual(cars[1].stints[0], ("MEDIUM", 5, 10, 4))    # 4 laps old on lap 5
        self.assertEqual(cars[4].stints[0], ("HARD", 5, 24, 0))      # changed under the SC
        self.assertIsNone(_clean_lap(self.model, 1, cars[1], 3))
        self.assertAlmostEqual(_clean_lap(self.model, 1, cars[1], 6),
                               self.model.lap_time(1, "MEDIUM", 5, 6))

    def test_check_leaves_out_the_opening_safety_car(self):
        # Its restart is in the restart loss already, so nothing changes.
        chk = check_replay(self.race, self.model, self.sim)
        self.assertTrue(chk.rows)
        for row in chk.rows:
            self.assertAlmostEqual(row.after, row.before, places=6)
            self.assertEqual(row.cheap_stops, 0)


if __name__ == "__main__":
    unittest.main()
