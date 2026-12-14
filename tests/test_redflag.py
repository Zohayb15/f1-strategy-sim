"""Offline tests for red flags later in the race, the 2026 race control
messages, and the data fixes that let more races be fitted, on small
synthetic races with known answers.

``mid_race_red_flag``: a red flag on lap 20 of 40. Lap 21 holds the stoppage
(the cars wait in the pit lane), lap 22 is the restart. Driver 1 changes
MEDIUM to HARD while the race is stopped; driver 2's stint data splits at the
red flag on the same HARD set (its tyre age carries on), with a pit row on
lap 20 like everyone in the pit lane. The data has no pit loss for either.
"""

import re
import shutil
import unittest

from f1sim.data import Race
from f1sim.history import race_periods
from f1sim.optimize import breakdown, optimize, strategy_time
from f1sim.risk import Period, RiskConfig, Scenario, scenario_hooks
from f1sim.sim import (RESTART_MIN_DRIVERS, ROLLING_RESTART, STANDING_RESTART, Simulator,
                       Strategy, _parse_time, estimate_pit_loss, estimate_restart_losses,
                       holdout, real_strategy, red_flag_laps, replay)
from f1sim.tyres import (NOT_DRY, UNLINKED, _neutral_periods, clean_laps, fit_tyre_model,
                         relabels, stints_for)
from f1sim.web import build_page_data, render_page
from tests import test_curve
from tests.test_tyres import PIT_LOSS, iso, make_race, standard_plans

STOPPAGE = 1200.0     # seconds the cars wait in the pit lane, in lap 21


def red_flag_plans():
    plans = {}
    for i in range(10):
        pace = 80.0 + 0.15 * i
        if i == 0:
            plan = [("MEDIUM", 20, 0), ("HARD", 40, 0)]               # change during the red flag
        elif i == 1:
            plan = [("MEDIUM", 12, 0), ("HARD", 8, 0), ("HARD", 40, 8)]   # same set, split
        else:
            plan = [("SOFT" if i % 2 else "MEDIUM", 8 + i, 0), ("HARD", 40, 0)]
        plans[i + 1] = (pace, plan)
    return plans


def mid_race_red_flag(messages="flag"):
    """``messages``: "flag" (a RED flag, as in 2023-2025) or "2026" (only
    "SESSION ABORTED" and "RED FLAG - RACE SUSPENDED")."""
    def edit(driver, n, t):
        if n == 21:
            t += STOPPAGE
        if driver in (1, 2) and n in (20, 21):
            t -= PIT_LOSS / 2         # no pit loss: the tyres were changed in the stoppage
        return t

    race = make_race(red_flag_plans(), edit=edit)
    starts = [_parse_time(lap["date_start"]) - _parse_time(iso(0)) for lap in race.laps
              if lap["lap_number"] == 20]
    red, go = max(starts) + 5.0, max(starts) + 5.0 + 900.0
    if messages == "flag":
        rc = [{"category": "Flag", "flag": "RED", "scope": "Track", "lap_number": 20,
               "message": "RED FLAG", "date": iso(red)}]
    else:
        rc = [{"category": "SessionStatus", "lap_number": 20, "message": "SESSION ABORTED",
               "date": iso(red)},
              {"category": "Other", "lap_number": 20, "message": "RED FLAG - RACE SUSPENDED",
               "date": iso(red + 1)}]
    rc.append({"category": "SessionStatus", "lap_number": 21, "message": "SESSION STARTED",
               "date": iso(go)})
    race.race_control = rc
    return race


class RedFlagMessages(unittest.TestCase):
    def test_2026_messages_are_a_red_flag(self):
        for messages in ("flag", "2026"):
            periods, _ = _neutral_periods(mid_race_red_flag(messages))
            self.assertEqual([(p.kind, p.start_lap, p.end_lap) for p in periods],
                             [("RED", 20, 21)], messages)

    def test_safety_car_with_a_2026_red_flag_inside_ends_with_it(self):
        # Monza 2026: a safety car, then the race suspended, and no end message.
        race = make_race(standard_plans(), race_control=[
            {"category": "SafetyCar", "lap_number": 3, "message": "SAFETY CAR DEPLOYED",
             "date": iso(170)},
            {"category": "SessionStatus", "lap_number": 3, "message": "SESSION ABORTED",
             "date": iso(220)},
            {"category": "Other", "lap_number": 3, "message": "RED FLAG - RACE SUSPENDED",
             "date": iso(221)},
            {"category": "SessionStatus", "lap_number": 4, "message": "SESSION STARTED",
             "date": iso(300)},
        ])
        got = sorted((p.kind, p.start_lap, p.end_lap) for p in _neutral_periods(race)[0])
        self.assertEqual(got, [("RED", 3, 4), ("SC", 3, 4)])   # before: SC 3 to the flag
        self.assertGreater(fit_tyre_model(race).laps_used, 200)

    def test_aborted_start_is_not_a_red_flag(self):
        race = make_race(standard_plans(), race_control=[
            {"category": "Other", "lap_number": 1, "message": "ABORTED START", "date": iso(0)},
            {"category": "Other", "lap_number": 30, "message": "FIA STEWARDS: INCIDENT "
             "INVOLVING CAR 6 (HAD) NOTED - RED FLAG INFRINGEMENT", "date": iso(2400)}])
        self.assertEqual(_neutral_periods(race)[0], [])

    def test_extra_formation_lap_extends_the_red_flag(self):
        # Monza and Zandvoort 2026: one more lap not raced before the restart.
        race = mid_race_red_flag("2026")
        go = _parse_time(race.race_control[-1]["date"]) - _parse_time(iso(0))
        race.race_control.append({"category": "Other", "lap_number": 22,
                                  "message": "EXTRA FORMATION LAP", "date": iso(go + 60)})
        periods, _ = _neutral_periods(race)
        self.assertEqual([(p.kind, p.start_lap, p.end_lap) for p in periods], [("RED", 20, 22)])
        # One long before the restart signal is not about this restart.
        race.race_control[-1]["lap_number"] = 25
        self.assertEqual(_neutral_periods(race)[0][0].end_lap, 21)

    def test_slow_laps_after_the_restart_signal_are_neutral(self):
        # Monte Carlo 2026: after the restart signal, a lap behind the safety
        # car from the pit lane (lap 22), then the formation lap and the start
        # (lap 23, twice a normal lap); racing from lap 24.
        def edit(driver, n, t):
            return t + STOPPAGE if n == 21 else t + 25.0 if n == 22 else \
                t + 90.0 if n == 23 else t
        race = make_race(red_flag_plans(), edit=edit)
        race.race_control = mid_race_red_flag().race_control
        self.assertEqual([(p.start_lap, p.end_lap) for p in _neutral_periods(race)[0]],
                         [(20, 22)])
        # Laps only a little slow
        # (a standing start lap) do not count.
        race = make_race(red_flag_plans(), edit=lambda d, n, t: t + 10.0 if n == 22 else t)
        race.race_control = mid_race_red_flag().race_control
        self.assertEqual(_neutral_periods(race)[0][0].end_lap, 21)

    def test_history_counts_a_2026_red_flag(self):
        race = mid_race_red_flag("2026")
        race.race_control.insert(0, {"category": "SafetyCar", "lap_number": 19,
                                     "message": "SAFETY CAR DEPLOYED",
                                     "date": race.race_control[0]["date"]})
        race.race_control.append({"category": "Flag", "flag": "CHEQUERED", "lap_number": 40,
                                  "message": "CHEQUERED FLAG", "date": iso(5000)})
        got, _ = race_periods({"year": 2026, "location": "Testland", "session_key": 1},
                              race.race_control)
        self.assertEqual([(p.kind, p.start, p.end, p.ended) for p in got.periods],
                         [("SC", 19, 21, False), ("RED", 20, 21, True)])


class RedFlagLater(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = mid_race_red_flag()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_red_flag_laps(self):
        for d in range(1, 11):
            self.assertEqual(red_flag_laps(self.race, d), {20, 21}, d)
            self.assertEqual(self.sim.free_laps(d), {20, 21})

    def test_real_strategy(self):
        notes = []
        self.assertEqual(real_strategy(self.race, 1, notes=notes),
                         Strategy(["MEDIUM", "HARD"], [20]))
        self.assertTrue(any("during the red flag (in-lap 20)" in n and "free" in n
                            for n in notes), notes)
        notes = []
        self.assertEqual(real_strategy(self.race, 2, notes=notes),
                         Strategy(["MEDIUM", "HARD"], [12]))    # not a HARD-to-HARD stop
        self.assertTrue(any("same tyres" in n and "not a stop" in n for n in notes), notes)
        self.assertFalse(any("penalty" in n for n in notes), notes)

    def test_a_stop_during_the_red_flag_is_free(self):
        s = Strategy(["MEDIUM", "HARD"], [20])
        result = self.sim.simulate(1, s)
        for row in result.laps:
            age = row.tyre_age
            self.assertAlmostEqual(row.lap_time - (self.sim.start_loss.seconds
                                                   if row.lap_number == 1 else 0.0)
                                   - self.sim.restart_extra(1).get(row.lap_number, 0.0),
                                   self.model.lap_time(1, row.compound, age, row.lap_number),
                                   delta=1e-9)
        green = self.sim.simulate(1, Strategy(["MEDIUM", "HARD"], [19]))
        self.assertEqual({r.lap_number for r in green.laps if r.kind in ("in", "out")}, {19, 20})
        # Any strategy that stops then gets it free, whatever an override says.
        overridden = self.sim.simulate(1, s, pit_loss_override={20: 99.0})
        self.assertEqual(overridden.total_time, result.total_time)

    def test_pit_loss_leaves_out_the_free_change(self):
        pl = estimate_pit_loss(self.race, self.model)
        self.assertEqual(pl.excluded.get("tyre change during a red flag (free)"), 1)
        self.assertAlmostEqual(pl.total, PIT_LOSS, delta=0.5)

    def test_replay(self):
        rep = replay(self.race, self.model, self.sim)
        rows = {r.driver_number: r for r in rep.rows}
        # The stoppage is in the real total, not in the simulator; green laps are right.
        for d in (1, 2):
            self.assertAlmostEqual(rows[d].error, -STOPPAGE, delta=10.0)
            self.assertLess(abs(rows[d].green_error), 2.0)

    def test_optimizer_matches_the_simulator(self):
        for s in (Strategy(["MEDIUM", "HARD"], [20]), Strategy(["MEDIUM", "HARD"], [21]),
                  Strategy(["MEDIUM", "SOFT", "HARD"], [10, 20]),
                  Strategy(["MEDIUM", "HARD"], [15])):
            self.assertAlmostEqual(strategy_time(self.sim, 1, s),
                                   self.sim.simulate(1, s).total_time, delta=1e-6)
        result = optimize(self.sim, 1, keep=None)
        for e in result.entries[:200]:
            self.assertAlmostEqual(e.total_time, self.sim.simulate(1, e.strategy).total_time,
                                   delta=1e-6)
        # The free stop is found: the best stops during the red flag.
        self.assertTrue(set(result.best.strategy.pit_laps) & {20, 21},
                        result.best.strategy.label())

    def test_breakdown_charges_paid_stops_only(self):
        free = Strategy(["MEDIUM", "HARD"], [20])
        paid = Strategy(["MEDIUM", "HARD"], [15])
        bd = breakdown(self.sim, 1, free, paid)
        self.assertEqual(bd.stops, (1, 1))
        self.assertEqual(bd.free_stops, (1, 0))
        self.assertAlmostEqual(bd.pit, -self.sim.pit_loss.total)
        self.assertAlmostEqual(bd.total, self.sim.simulate(1, free).total_time
                               - self.sim.simulate(1, paid).total_time, delta=1e-6)

    def test_risk_keeps_the_red_flag_free(self):
        scenario = Scenario((Period("SC", 19, 21),))
        factor, extra, override = scenario_hooks(self.sim, 1, scenario, RiskConfig(), 40)
        s = Strategy(["MEDIUM", "HARD"], [20])
        run = self.sim.simulate(1, s, lap_factor=factor, lap_extra=extra,
                                pit_loss_override=override)
        cheap = self.sim.simulate(1, Strategy(["MEDIUM", "HARD"], [19]), lap_factor=factor,
                                  lap_extra=extra, pit_loss_override=override)
        in_19 = next(r for r in cheap.laps if r.lap_number == 19)
        self.assertGreater(in_19.lap_time, extra[19])          # cheap stop, not free
        self.assertEqual(next(r for r in run.laps if r.lap_number == 20).lap_time, extra[20])

    def test_holdout_starts_at_the_first_paid_stop(self):
        hold = holdout(self.race)
        skipped = dict(hold.skipped)
        self.assertIn("every stop was a tyre change during a red flag", skipped["#1"])
        rows = {r.driver_number: r for r in hold.rows}
        self.assertEqual(rows[2].first_lap, 12)

    def test_page_data(self):
        data = build_page_data(self.race, self.model, sim=self.sim)
        d1 = next(d for d in data["drivers"] if d["n"] == 1)
        self.assertEqual(d1["free"], [20, 21])
        self.assertEqual(d1["checks"][0][1], [20])
        self.assertTrue(any("red flag" in n for n in d1["notes"]))


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class RedFlagPageScript(unittest.TestCase):
    """The page's own JavaScript (run with node) agrees with the simulator."""

    def test_page_script_charges_nothing_for_a_red_flag_stop(self):
        race = mid_race_red_flag()
        page = render_page(build_page_data(race, fit_tyre_model(race)))
        got = test_curve.PageScript.run_page(self, page)
        self.assertEqual(got["check"], "check ok", got["text"])
        self.assertTrue(re.search(r"Self-check: (\d+) of \1 totals match", got["text"]))


class CompoundNoDriverLinks(unittest.TestCase):
    def test_unlinked_compound_is_left_out(self):
        # Spa 2025: HARD run on clean laps only by drivers who ran nothing else.
        plans = standard_plans()
        for d in (2, 3, 5, 6, 8, 9):
            plans[d] = (plans[d][0], [("SOFT", 10 + d, 0), ("MEDIUM", 40, 0)])
        for d in (4, 7, 10):
            plans[d] = (plans[d][0], [("HARD", 40, 0)])
        plans[1] = (plans[1][0], [("MEDIUM", 18, 0), ("SOFT", 40, 0)])
        race = make_race(plans)
        model = fit_tyre_model(race)      # before: "the model is not identifiable"
        self.assertEqual(set(model.compounds), {"SOFT", "MEDIUM"})
        self.assertNotIn(4, model.driver_pace)
        self.assertGreater(model.excluded[UNLINKED], 100)
        self.assertTrue(any("HARD" in w and "cannot be told apart" in w
                            for w in model.warnings), model.warnings)

    def test_linked_race_is_unchanged(self):
        model = fit_tyre_model(make_race(standard_plans()))
        self.assertNotIn(UNLINKED, model.excluded)
        self.assertEqual(set(model.compounds), {"SOFT", "MEDIUM", "HARD"})


class MessyStints(unittest.TestCase):
    def test_stint_that_ends_before_it_starts_is_left_out(self):
        race = make_race(standard_plans())
        # Melbourne 2023: an empty stint record on the lap the next one starts.
        nxt = next(s for s in race.stints if s["driver_number"] == 2 and s["stint_number"] == 2)
        race.stints.append({"driver_number": 2, "stint_number": 9, "compound": nxt["compound"],
                            "lap_start": nxt["lap_start"], "lap_end": nxt["lap_start"] - 1,
                            "tyre_age_at_start": 0})
        notes = []
        got = real_strategy(race, 2, notes=notes)       # before: "two stints start on lap"
        self.assertEqual(got, real_strategy(make_race(standard_plans()), 2))
        self.assertTrue(any("covers no laps" in n for n in notes), notes)

    def test_no_pit_records_uses_the_pit_out_laps(self):
        race = make_race(standard_plans())
        truth = real_strategy(race, 4)
        # Melbourne 2023: no pit data, and the stint data starts each new tyre
        # one lap before the pit-out lap says.
        race.pit = []
        mine = sorted((s for s in race.stints if s["driver_number"] == 4),
                      key=lambda s: s["stint_number"])
        for a, b in zip(mine, mine[1:]):
            a["lap_end"] -= 1
            b["lap_start"] -= 1
        notes = []
        self.assertEqual(real_strategy(race, 4, notes=notes).pit_laps, truth.pit_laps)
        self.assertTrue(any("no pit records" in n for n in notes), notes)


RESTART_LOSS = 6.0   # the first racing lap after the red flag (lap 23), every car


def red_flag_with_restart_loss():
    """``mid_race_red_flag`` with lap 23, the first racing lap after the
    restart lap (22), RESTART_LOSS slower for every car."""
    race = mid_race_red_flag()
    for lap in race.laps:
        if lap["lap_number"] == 23:
            lap["lap_duration"] += RESTART_LOSS
    return race


class RestartLossLater(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = red_flag_with_restart_loss()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_measured_on_the_first_racing_lap(self):
        (r,) = self.sim.restart_losses
        self.assertEqual((r.red_lap, r.lap, r.kind), (20, 23, STANDING_RESTART))
        self.assertAlmostEqual(r.seconds, RESTART_LOSS, delta=0.3)
        self.assertEqual(r.drivers_used, 10)
        self.assertEqual(r.lap_for(4), 23)

    def test_simulator_charges_it_on_that_lap_only(self):
        s = Strategy(["MEDIUM", "HARD"], [15])
        rows = {row.lap_number: row for row in self.sim.simulate(1, s).laps}
        self.assertEqual(rows[23].kind, "restart")
        for n in (22, 24):
            self.assertEqual(rows[n].kind, "normal")
        plain = Simulator(self.race, self.model, restart_losses=[])
        self.assertAlmostEqual(self.sim.simulate(1, s).total_time
                               - plain.simulate(1, s).total_time,
                               self.sim.restart_losses[0].seconds, delta=1e-9)

    def test_optimizer_matches_the_simulator(self):
        for s in (Strategy(["MEDIUM", "HARD"], [20]), Strategy(["MEDIUM", "HARD"], [23]),
                  Strategy(["MEDIUM", "SOFT", "HARD"], [10, 30])):
            self.assertAlmostEqual(strategy_time(self.sim, 1, s),
                                   self.sim.simulate(1, s).total_time, delta=1e-6)

    def test_replay_green_error_drops(self):
        plain = Simulator(self.race, self.model, restart_losses=[])
        before = replay(self.race, self.model, plain).stats(green=True)["mean_abs"]
        after = replay(self.race, self.model, self.sim).stats(green=True)["mean_abs"]
        self.assertGreater(before, RESTART_LOSS - 1.0)
        self.assertLess(after, 1.0)

    def test_holdout_measures_it_without_the_driver(self):
        got = estimate_restart_losses(self.race, self.model, exclude_drivers={1, 2})
        self.assertEqual(got[0].drivers_used, 8)
        self.assertLess(holdout(self.race).stats(green=True)["mean_abs_per_lap"], 0.1)

    def test_pit_loss_leaves_out_a_stop_on_that_lap(self):
        race = red_flag_with_restart_loss()
        for row in race.stints:
            if row["driver_number"] == 5 and row["stint_number"] == 2:
                row["lap_start"] = 24       # stop on lap 23 (in-lap)
            if row["driver_number"] == 5 and row["stint_number"] == 1:
                row["lap_end"] = 23
        for p in race.pit:
            if p["driver_number"] == 5:
                p["lap_number"] = 23
        pl = estimate_pit_loss(race, fit_tyre_model(race))
        self.assertEqual(pl.excluded.get("first lap after a red flag restart"), 1)

    def test_rolling_restart_is_named(self):
        race = red_flag_with_restart_loss()
        race.race_control.append({"category": "Other", "lap_number": 21,
                                  "message": "ROLLING START",
                                  "date": race.race_control[-1]["date"]})
        (r,) = estimate_restart_losses(race, fit_tyre_model(race))
        self.assertEqual(r.kind, ROLLING_RESTART)

    def test_not_modelled_under_a_safety_car_or_with_too_few_drivers(self):
        race = red_flag_with_restart_loss()
        go = race.race_control[-1]["date"]
        race.race_control += [
            {"category": "SafetyCar", "lap_number": 23, "message": "SAFETY CAR DEPLOYED",
             "date": iso(_parse_time(go) - _parse_time(iso(0)) + 500.0)},
            {"category": "SafetyCar", "lap_number": 24, "message": "SAFETY CAR IN THIS LAP",
             "date": iso(_parse_time(go) - _parse_time(iso(0)) + 600.0)}]
        (r,) = Simulator(race, fit_tyre_model(race)).restart_losses
        self.assertIsNone(r.seconds)
        self.assertIn("safety car", r.reason)
        drivers = set(range(1, 11 - RESTART_MIN_DRIVERS + 2))
        (r,) = estimate_restart_losses(self.race, self.model, exclude_drivers=drivers)
        self.assertIsNone(r.seconds)
        self.assertIn(f"fewer than {RESTART_MIN_DRIVERS}", r.reason)

    def test_page_data(self):
        data = build_page_data(self.race, self.model, sim=self.sim)
        d1 = next(d for d in data["drivers"] if d["n"] == 1)
        self.assertEqual([lap for lap, _ in d1["restart"]], [23])


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class RestartLossPageScript(unittest.TestCase):
    def test_page_script_charges_the_restart_loss(self):
        race = red_flag_with_restart_loss()
        page = render_page(build_page_data(race, fit_tyre_model(race)))
        got = test_curve.PageScript.run_page(self, page)
        self.assertEqual(got["check"], "check ok", got["text"])
        self.assertTrue(re.search(r"Self-check: (\d+) of \1 totals match", got["text"]))


INTER_SLOWER = 14.0   # s: inters on a damp track against slicks on a dry one


def mislabelled_race(slower=INTER_SLOWER, pit_at_switch=False):
    """Spa 2025: every car on inters (lap 1 labelled INTERMEDIATE), then laps
    2-12 labelled MEDIUM with no pit stop, though still on inters, then a
    stop for real slicks on lap 12."""
    plans = {}
    for d, (pace, plan) in standard_plans().items():
        dry = [(c, n, a) for c, n, a in plan]
        plans[d] = (pace, [("INTERMEDIATE", 1, 0), ("MEDIUM", 11, 0)] + dry)

    def edit(driver, n, t):
        if n == 1 and not pit_at_switch:
            t -= PIT_LOSS / 2
        if n == 2 and not pit_at_switch:
            t -= PIT_LOSS / 2
        if 2 <= n <= 12:
            t += slower
        return t

    race = make_race(plans, edit=edit)
    if not pit_at_switch:
        race.pit = [p for p in race.pit if p["lap_number"] != 1]
        for lap in race.laps:
            if lap["lap_number"] == 2:
                lap["is_pit_out_lap"] = False
    return race


class MislabelledInters(unittest.TestCase):
    def test_found_and_relabelled(self):
        race = mislabelled_race()
        found = relabels(race)
        self.assertEqual(len(found), 10)
        self.assertEqual({(r.lap_start, r.lap_end, r.label) for r in found}, {(2, 12, "MEDIUM")})
        self.assertTrue(all(r.ratio > 1.1 for r in found))
        self.assertEqual([s["compound"] for s in stints_for(race, 1)][:2],
                         ["INTERMEDIATE", "INTERMEDIATE"])
        self.assertEqual(race.stints_for(1)[1]["compound"], "MEDIUM")   # race unchanged

    def test_dry_fit_uses_only_the_slick_laps(self):
        race = mislabelled_race()
        rows, excluded = clean_laps(race)
        self.assertFalse(any(r["lap_number"] <= 12 for r in rows))
        self.assertGreater(excluded[NOT_DRY], 0)
        model = fit_tyre_model(race)
        self.assertAlmostEqual(model.compounds["MEDIUM"].offset, 0.0, delta=0.2)
        self.assertLess(model.rmse, 0.2)
        self.assertEqual(real_strategy(race, 1).compounds[0], "INTERMEDIATE")

    def test_not_fired_on_slick_pace_or_a_real_stop(self):
        self.assertEqual(relabels(mislabelled_race(slower=0.0)), [])
        self.assertEqual(relabels(mislabelled_race(pit_at_switch=True)), [])
        self.assertEqual(relabels(make_race(standard_plans())), [])


def neutral_finish_race():
    """Melbourne 2023: a safety car from lap 36 to the flag, and every car
    switches to SOFT under it (in-lap 36), so SOFT has no clean lap and is not
    fitted."""
    plans = {}
    for i in range(10):
        plans[i + 1] = (80.0 + 0.15 * i, [("MEDIUM", 12 + i, 0), ("HARD", 24 - i, 0),
                                          ("SOFT", 4, 0)])
    race = make_race(plans)
    begin = min(_parse_time(lap["date_start"]) for lap in race.laps if lap["lap_number"] == 36)
    race.race_control = [{"category": "SafetyCar", "lap_number": 36,
                          "message": "SAFETY CAR DEPLOYED",
                          "date": iso(begin - _parse_time(iso(0)) + 1.0)}]
    return race


class NeutralFinishOnAnUnfittedCompound(unittest.TestCase):
    def test_replay_ends_before_the_neutral_tail(self):
        race = neutral_finish_race()
        model = fit_tyre_model(race)
        self.assertNotIn("SOFT", model.compounds)
        rep = replay(race, model)
        self.assertEqual(len(rep.rows), 10)
        for r in rep.rows:
            self.assertEqual(r.laps, 35)
            self.assertEqual(r.strategy.compounds, ("MEDIUM", "HARD"))
            self.assertTrue(any("compared up to lap 35" in n for n in r.notes), r.notes)
        self.assertLess(rep.stats(green=True)["mean_abs"], 2.0)
        self.assertEqual(len(holdout(race).rows), 10)

    def test_a_tail_with_green_laps_is_still_refused(self):
        race = neutral_finish_race()
        race.race_control[0]["lap_number"] = 39   # lap 37 on SOFT is green
        race.race_control[0]["date"] = iso(
            min(_parse_time(lap["date_start"]) for lap in race.laps if lap["lap_number"] == 39)
            - _parse_time(iso(0)) + 1.0)
        rep = replay(race, fit_tyre_model(race))
        self.assertEqual(rep.rows, [])
        self.assertTrue(all("SOFT was not fitted" in why for _, why in rep.skipped))


if __name__ == "__main__":
    unittest.main()
