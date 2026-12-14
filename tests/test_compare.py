"""Offline tests for f1sim.compare, on synthetic races with known answers.

``make_race`` (from test_tyres) builds lap times that follow the tyre model
exactly, plus noise, with a 5 s start loss and a 20 s pit stop.
"""

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from f1sim.compare import (
    Comparison, build_report, compare_strategies, format_report, main, parse_strategy,
    render_html, verdict, write_html,
)
from f1sim.sim import PitLoss, Simulator, Strategy
from f1sim.tyres import fit_tyre_model
from tests.test_sim import truth_total
from tests.test_tyres import make_race, standard_plans


def named(race, names=None):
    """Give the synthetic race driver acronyms D01, D02, ..."""
    names = names or {}
    race.drivers = [{"driver_number": d, "name_acronym": f"D{d:02d}",
                     "full_name": names.get(d, f"Driver {d}"), "team_name": "Team"}
                    for d in sorted({r["driver_number"] for r in race.session_result})]
    return race


class ParseStrategy(unittest.TestCase):
    def test_forms(self):
        two = Strategy(["MEDIUM", "HARD"], [20])
        for text in ("M 20 H", "MEDIUM 20 HARD", "m-20-h", "medium,20,hard", "M>20>H",
                     "  m 20  hard ", "Medium - 20 > Hard", "M, 20, H"):
            with self.subTest(text=text):
                self.assertEqual(parse_strategy(text), two)
        self.assertEqual(parse_strategy("M 15 H 35 M"),
                         Strategy(["MEDIUM", "HARD", "MEDIUM"], [15, 35]))
        self.assertEqual(parse_strategy("soft"), Strategy(["SOFT"]))
        self.assertEqual(parse_strategy("S 10 M", start_ages=[2, 0]).start_ages, (2, 0))

    def test_one_compound_still_parses(self):
        s = parse_strategy("H 30 H")
        self.assertEqual(s, Strategy(["HARD", "HARD"], [30]))
        self.assertFalse(s.uses_two_dry_compounds())

    def test_errors(self):
        cases = [
            ("", {}, "empty strategy"),
            ("  ,  ", {}, "empty strategy"),
            ("20 M", {}, "must start with a compound"),
            ("M H", {}, "two compounds in a row (MEDIUM then HARD)"),
            ("M 20 30 H", {}, "two pit laps in a row (20 then 30)"),
            ("M 20", {}, "ends with pit lap 20"),
            ("M 20 X", {}, "unknown compound 'X'"),
            ("M 20 SUPERSOFT", {}, "unknown compound"),
            ("M 20.5 H", {}, "not a whole lap number"),
            ("M 30 H 20 M", {}, "pit laps must go up: 30 then 20"),
            ("M 30 H 30 M", {}, "pit laps must go up"),
            ("M 0 H", {}, "before lap 1"),
            ("M 40 H", {"laps": 40}, "pit laps (in-laps) must be 1 to 39"),
            ("M 52 H", {"laps": 40}, "out of range"),
            ("S 20 H", {"fitted": {"MEDIUM": 1, "HARD": 1}},
             "did not fit SOFT for this race"),
            ("S 20 H", {"fitted": ["HARD", "MEDIUM"]}, "fitted: MEDIUM, HARD"),
            ("M 20 WET", {"fitted": ["MEDIUM", "HARD"]}, "did not fit WET"),
        ]
        for text, kwargs, message in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError) as caught:
                    parse_strategy(text, **kwargs)
                self.assertIn(message, str(caught.exception))

    def test_in_range_and_fitted(self):
        s = parse_strategy("M 39 H", laps=40, fitted=["MEDIUM", "HARD"])
        self.assertEqual(s.pit_laps, (39,))


class Delta(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = standard_plans()
        cls.race = make_race(cls.plans)
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)

    def test_matches_truth(self):
        # An extra stop costs about one pit loss (20 s) minus what the fresher
        # tyres give back; the truth comes from the race's own formula.
        pace = self.plans[1][0]
        cases = [
            ([("MEDIUM", 20, 0), ("HARD", 40, 0)], Strategy(["MEDIUM", "HARD"], [20]),
             [("MEDIUM", 15, 0), ("HARD", 13, 0), ("HARD", 40, 0)],
             Strategy(["MEDIUM", "HARD", "HARD"], [15, 28])),
            ([("MEDIUM", 20, 0), ("HARD", 40, 0)], Strategy(["MEDIUM", "HARD"], [20]),
             [("SOFT", 12, 0), ("HARD", 40, 0)], Strategy(["SOFT", "HARD"], [12])),
            ([("HARD", 25, 0), ("MEDIUM", 40, 0)], Strategy(["HARD", "MEDIUM"], [25]),
             [("MEDIUM", 25, 0), ("HARD", 40, 0)], Strategy(["MEDIUM", "HARD"], [25])),
        ]
        for plan_a, a, plan_b, b in cases:
            with self.subTest(a=a.label(), b=b.label()):
                truth = truth_total(pace, plan_b, 40) - truth_total(pace, plan_a, 40)
                c = compare_strategies(self.sim, 1, a, b)
                self.assertEqual(c.laps, 40)
                self.assertAlmostEqual(c.delta, truth, delta=1.0)
                self.assertAlmostEqual(c.delta, c.other.total_time - c.base.total_time)
        extra = compare_strategies(self.sim, 1, cases[0][1], cases[0][3])
        self.assertGreater(extra.delta, 5.0)              # the extra stop does not pay
        self.assertLess(extra.delta, 20.0)                # but the new tyres give some back

    def test_gap_by_lap(self):
        a, b = Strategy(["MEDIUM", "HARD"], [20]), Strategy(["MEDIUM", "HARD"], [25])
        c = compare_strategies(self.sim, 2, a, b)
        gaps = c.gap_by_lap()
        self.assertEqual([lap for lap, _ in gaps], list(range(1, 41)))
        self.assertAlmostEqual(gaps[-1][1], c.delta)
        self.assertAlmostEqual(gaps[18][1], 0.0)          # identical up to lap 19
        self.assertLess(gaps[19][1], -5.0)                # b stays out on lap 20: ahead

    def test_laps_default_to_completed(self):
        race = named(make_race(standard_plans()))
        race.session_result[2]["number_of_laps"] = 38
        sim = Simulator(race, fit_tyre_model(race))
        c = compare_strategies(sim, 3, Strategy(["MEDIUM", "HARD"], [20]),
                               Strategy(["MEDIUM", "HARD"], [25]))
        self.assertEqual(c.laps, 38)
        self.assertEqual(len(c.base.laps), 38)


class Sensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = make_race(standard_plans())
        model = fit_tyre_model(cls.race)
        exact = {c: replace(f, deg_stderr=0.0, offset_stderr=0.0)
                 for c, f in model.compounds.items()}
        cls.exact = replace(model, compounds=exact)
        cls.model = model
        cls.pit = PitLoss(10.0, 10.0, 20.0, 15)

    def sim(self, model, pit_stderr=0.0):
        return Simulator(self.race, model, pit_loss=replace(self.pit, total_stderr=pit_stderr))

    def test_no_uncertainty_gives_zero(self):
        c = compare_strategies(self.sim(self.exact), 1, Strategy(["MEDIUM", "HARD"], [20]),
                               Strategy(["SOFT", "HARD", "HARD"], [10, 25]))
        self.assertEqual(c.delta_stderr, 0.0)
        self.assertEqual(c.sensitivity, [])

    def test_same_strategy_gives_zero(self):
        s = Strategy(["MEDIUM", "HARD"], [20])
        c = compare_strategies(Simulator(self.race, self.model), 1, s, s)
        self.assertEqual(c.delta, 0.0)
        self.assertAlmostEqual(c.delta_stderr, 0.0)
        self.assertTrue(c.too_close_to_call)

    def test_pit_loss_counts_only_extra_stops(self):
        sim = self.sim(self.exact, pit_stderr=0.5)
        one, other_one = Strategy(["MEDIUM", "HARD"], [20]), Strategy(["SOFT", "HARD"], [12])
        two = Strategy(["MEDIUM", "HARD", "HARD"], [15, 28])
        self.assertAlmostEqual(compare_strategies(sim, 1, one, other_one).delta_stderr, 0.0)
        c = compare_strategies(sim, 1, one, two)
        self.assertAlmostEqual(c.delta_stderr, 0.5)
        self.assertEqual([s.name for s in c.sensitivity], ["Pit loss"])

    def test_degradation_step(self):
        # Only HARD degradation is uncertain (0.01 s/lap). MEDIUM 20 HARD runs
        # HARD at ages 0-19, MEDIUM 25 HARD at ages 0-14: 190 - 105 = 85 fewer
        # lap-ages, so the delta moves by 0.85 s.
        f = self.exact.compounds["HARD"]
        model = replace(self.exact, compounds={**self.exact.compounds,
                                               "HARD": replace(f, deg_stderr=0.01)})
        c = compare_strategies(self.sim(model), 1, Strategy(["MEDIUM", "HARD"], [20]),
                               Strategy(["MEDIUM", "HARD"], [25]))
        self.assertAlmostEqual(c.delta_stderr, 0.85, places=6)

    def test_quadrature(self):
        c = compare_strategies(Simulator(self.race, self.model), 1,
                               Strategy(["MEDIUM", "HARD"], [20]),
                               Strategy(["SOFT", "HARD", "HARD"], [10, 25]))
        names = {s.name for s in c.sensitivity}
        self.assertIn("SOFT degradation", names)
        self.assertIn("SOFT pace vs MEDIUM", names)
        self.assertNotIn("MEDIUM pace vs MEDIUM", names)  # the reference has no offset
        self.assertAlmostEqual(c.delta_stderr ** 2, sum(s.change ** 2 for s in c.sensitivity))
        self.assertGreater(c.delta_stderr, 0.0)

    def test_too_close_to_call(self):
        def comp(delta, se):
            return Comparison(1, 40, None, None, delta, se)
        self.assertTrue(comp(0.5, 1.0).too_close_to_call)
        self.assertTrue(comp(-0.9, 1.0).too_close_to_call)
        self.assertFalse(comp(2.0, 1.0).too_close_to_call)
        self.assertFalse(comp(-2.0, 1.0).too_close_to_call)

    def test_verdict_text(self):
        real, mine = Strategy(["MEDIUM", "HARD"], [20]), Strategy(["MEDIUM", "HARD"], [25])

        def rep(delta, se):
            return SimpleNamespace(delta=delta, delta_stderr=se, real=real, yours=mine,
                                   comparison=Comparison(1, 40, None, None, delta, se))
        self.assertEqual(verdict(rep(4.1, 2.3)),
                         "Your strategy: 4.1 s slower than the real one (+- 2.3 s).")
        self.assertEqual(verdict(rep(-1.0, 2.0)),
                         "Your strategy: 1.0 s faster than the real one (+- 2.0 s): "
                         "too close to call.")


class Reports(unittest.TestCase):
    def setUp(self):
        self.race = named(make_race(standard_plans()))
        self.model = fit_tyre_model(self.race)

    def test_report_and_text(self):
        rep = build_report(self.race, self.model, "d01", "M 20 H")
        self.assertEqual(rep.driver_number, 1)
        self.assertEqual(rep.laps, 40)
        self.assertEqual(len(rep.rows), 40)
        self.assertIsNotNone(rep.comparison)
        self.assertAlmostEqual(rep.rows[-1].gap, rep.delta)
        self.assertAlmostEqual(rep.real_total, sum(lap["lap_duration"] for lap in self.race.laps
                                                   if lap["driver_number"] == 1))
        text = format_report(rep)
        text.encode("ascii")
        self.assertTrue(all(len(line) <= 100 for line in text.splitlines()))
        for part in ("Clean-air pace only", "Real, simulated", "Yours, simulated",
                     "Your strategy:", "+-", "does not cover traffic", "Gap s"):
            self.assertIn(part, " ".join(text.split()))
        short = format_report(rep, summary=True)
        self.assertNotIn("Gap s", short)
        self.assertLess(len(short.splitlines()), len(text.splitlines()) - 40)

    def test_position_on_time_alone(self):
        rep = build_report(self.race, self.model, "D10", "S 15 H")
        sums = {d: sum(lap["lap_duration"] for lap in self.race.laps if lap["driver_number"] == d)
                for d in range(1, 11)}
        new_total = sums[10] + rep.delta
        expected = 1 + sum(1 for d, t in sums.items() if d != 10 and t < new_total)
        self.assertEqual(rep.position.new, expected)
        self.assertEqual(rep.position.real, 1 + sum(1 for t in sums.values() if t < sums[10]))
        self.assertEqual(rep.position.group, 10)

    def test_same_strategy(self):
        rep = build_report(self.race, self.model, "D01", "M 10 H 25 H")
        self.assertEqual(rep.delta, 0.0)
        self.assertIn("the same as the real one", verdict(rep))

    def test_one_compound_warning(self):
        rep = build_report(self.race, self.model, "D01", "H 20 H")
        self.assertTrue(any("two different dry compounds" in n for n in rep.notes))

    def test_lapped_driver(self):
        self.race.session_result[3]["number_of_laps"] = 38
        rep = build_report(self.race, self.model, "D04", "S 15 H")
        self.assertEqual(rep.laps, 38)
        self.assertEqual(len(rep.rows), 38)
        self.assertTrue(any("completed 38 of 40 laps" in n for n in rep.notes))
        with self.assertRaises(ValueError) as caught:
            build_report(self.race, self.model, "D04", "S 38 H")
        self.assertIn("must be 1 to 37", str(caught.exception))

    def test_did_not_finish(self):
        self.race.session_result[4].update(position=None, dnf=True, number_of_laps=7)
        with self.assertRaises(ValueError) as caught:
            build_report(self.race, self.model, "D05", "M 20 H")
        self.assertIn("D05 did not finish (7 laps completed)", str(caught.exception))

    def test_driver_not_in_tyre_model(self):
        pace = {d: p for d, p in self.model.driver_pace.items() if d != 6}
        with self.assertRaises(ValueError) as caught:
            build_report(self.race, replace(self.model, driver_pace=pace), "D06", "M 20 H")
        self.assertIn("D06 has no fitted pace", str(caught.exception))

    def test_unknown_driver(self):
        with self.assertRaises(LookupError):
            build_report(self.race, self.model, "XYZ", "M 20 H")

    def test_real_strategy_with_unfitted_compound(self):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 20, 0), ("WET", 40, 0)])
        race = named(make_race(plans))
        model = fit_tyre_model(race)
        rep = build_report(race, model, "D11", "M 20 H")
        self.assertIsNone(rep.comparison)
        self.assertIsNone(rep.delta_stderr)
        self.assertIsNone(rep.position)
        self.assertIn("uses WET", rep.fallback)
        self.assertAlmostEqual(rep.delta, rep.your_result.total_time - rep.real_total)
        text = format_report(rep)
        self.assertIn("Not like for like", text)
        self.assertIn("does not cancel", text)
        self.assertNotIn("Both strategies run on the same model", text)
        self.assertIn("Gap s*", text)
        self.assertIn("<svg", render_html(rep))


class Html(unittest.TestCase):
    def setUp(self):
        hostile = '<script>alert("x")</script> & O\'Neil'
        self.race = named(make_race(standard_plans()), {1: hostile})
        self.race.session["location"] = "<b>Test</b>land"
        self.rep = build_report(self.race, fit_tyre_model(self.race), "D01", "M 20 H")
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "compare.html"

    def tearDown(self):
        self.tmp.cleanup()

    def test_self_contained_and_escaped(self):
        page = render_html(self.rep)
        self.assertTrue(page.startswith("<!DOCTYPE html>"))
        self.assertEqual(page.count("<svg"), 4)            # two charts, wide and narrow
        self.assertIn("viewBox=", page)
        for banned in ("http://", "https://", "<script", "<link", "@import", "url("):
            self.assertNotIn(banned, page.lower())
        self.assertIn("&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; O&#x27;Neil",
                      page)
        self.assertIn("&lt;b&gt;Test&lt;/b&gt;land", page)
        self.assertNotIn("<b>Test", page)

    def test_write_refuses_to_overwrite(self):
        write_html(self.rep, self.path)
        data = self.path.read_bytes()
        self.assertNotIn(b"\r\n", data)
        self.path.write_text("mine", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            write_html(self.rep, self.path)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "mine")
        write_html(self.rep, self.path, force=True)
        self.assertIn("<svg", self.path.read_text(encoding="utf-8"))


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        plans = standard_plans()
        plans[11] = (80.0, [("MEDIUM", 20, 0), ("WET", 40, 0)])
        cls.race = named(make_race(plans))
        cls.race.session_result.append({"driver_number": 12, "position": None,
                                        "number_of_laps": 3, "dnf": True})
        cls.race.drivers.append({"driver_number": 12, "name_acronym": "D12",
                                 "full_name": "Driver 12"})

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("f1sim.compare.load_race", return_value=self.race), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_success(self):
        code, text = self.run_main(["2024", "Testland", "D01", "M 20 H"])
        self.assertEqual(code, 0)
        self.assertIn("Your strategy:", text)
        text.encode("ascii")
        lap_lines = [line for line in text.splitlines() if line[:3].strip().isdigit()]
        self.assertEqual(len(lap_lines), 40)

    def test_summary_and_unquoted_strategy(self):
        code, text = self.run_main(["2024", "Testland", "1", "m", "20", "h", "--summary"])
        self.assertEqual(code, 0)
        self.assertIn("MEDIUM 20 HARD", text)
        self.assertEqual([line for line in text.splitlines() if line[:3].strip().isdigit()], [])

    def test_usage_errors(self):
        for argv in ([], ["2024", "Testland", "D01"], ["year", "Testland", "D01", "M 20 H"]):
            code, text = self.run_main(argv)
            self.assertEqual(code, 2, msg=argv)
            self.assertIn("usage", text.lower())

    def test_failures(self):
        cases = [
            (["XYZ", "M 20 H"], "No driver 'XYZ'"),
            (["D01", "M H"], "two compounds in a row"),
            (["D01", "M 40 H"], "must be 1 to 39"),
            (["D12", "M 20 H"], "did not finish"),
        ]
        for args, message in cases:
            code, text = self.run_main(["2024", "Testland"] + args)
            self.assertEqual(code, 1, msg=args)
            self.assertIn(message, text)
            self.assertNotIn("Traceback", text)

    def test_unfitted_real_strategy(self):
        code, text = self.run_main(["2024", "Testland", "D11", "M 20 H", "--summary"])
        self.assertEqual(code, 0)
        self.assertIn("WET", text)
        self.assertIn("Not like for like", text)

    def test_html_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "out.html")
            code, text = self.run_main(["2024", "Testland", "D01", "M 20 H", "--summary",
                                        "--html", path])
            self.assertEqual(code, 0)
            self.assertIn("Wrote", text)
            self.assertTrue(Path(path).exists())
            code, text = self.run_main(["2024", "Testland", "D01", "M 25 H", "--html", path])
            self.assertEqual(code, 1)
            self.assertIn("already exists; add --force", text)
            self.assertNotIn("Your strategy", text)       # refused before any work
            code, _ = self.run_main(["2024", "Testland", "D01", "M 25 H", "--html", path,
                                     "--force"])
            self.assertEqual(code, 0)
            self.assertIn("MEDIUM 25 HARD", Path(path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
