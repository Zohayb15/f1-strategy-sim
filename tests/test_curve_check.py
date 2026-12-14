"""Offline tests for the curve check (``python -m f1sim.tyres --curve-check``):
holdout error with straight lines vs ``CURVE_RULE`` across races, on small
synthetic races, and its summary on hand-made rows."""

import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest import mock

from f1sim.data import OpenF1Error
from f1sim.tyres import (
    KNOWN_BAD_LABELS, CurveCheckRow, collect_curve_check, curve_check_summary, format_curve_check, main,
)
from tests.test_curve import curved_race
from tests.test_tyres import make_race, standard_plans


def wet_plans():
    return {d: (pace, [("INTERMEDIATE", n, a) if c != "SOFT" else (c, n, a)
                       for c, n, a in plan])
            for d, (pace, plan) in standard_plans().items()}


class FakeClient:
    """Serves races by session key; 2023 is "not in the cache"."""

    def __init__(self, races):
        self.races = {}
        self.sessions = []
        for key, (race, year, location) in enumerate(races, start=1):
            session = {"session_key": key, "year": year, "location": location,
                       "session_name": "Race", "date_start": f"{year}-0{key}-01T13:00:00+00:00"}
            self.races[key] = replace(race, session=session)
            self.sessions.append(session)

    def get(self, endpoint, **params):
        if endpoint == "sessions":
            if params["year"] == 2023:
                raise OpenF1Error("not in the local cache")
            return [s for s in self.sessions if s["year"] == params["year"]]
        return getattr(self.races[params["session_key"]], endpoint)


class CollectAndCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        client = FakeClient([
            (curved_race(), 2024, "Testland"),
            (make_race(wet_plans()), 2024, "Rainville"),
            (make_race(standard_plans()), 2025, "Badlabel"),   # refused
        ])
        with mock.patch.dict(KNOWN_BAD_LABELS, {(2025, "Badlabel"): "labels are wrong"}):
            cls.rows, cls.notes = collect_curve_check([2023, 2024, 2025], client=client)

    def test_dry_race_is_checked_and_the_rule_helps_on_a_curved_race(self):
        self.assertEqual([r.name for r in self.rows], ["Testland 2024"])
        r = self.rows[0]
        self.assertEqual(r.curved, ("HARD",))
        self.assertEqual(set(r.fitted), {"SOFT", "MEDIUM", "HARD"})
        self.assertLess(r.rule_green, r.straight_green)
        self.assertLess(r.change_green, 0)
        self.assertTrue(r.changed)

    def test_left_out_races_say_why(self):
        text = "\n".join(self.notes)
        self.assertIn("2023: season not in the cache", text)
        self.assertIn("Rainville 2024: wet (", text)
        self.assertIn("Badlabel 2025: tyre model refused or failed", text)
        self.assertEqual(len(self.notes), 3)

    def test_report(self):
        text = format_curve_check(self.rows, self.notes)
        self.assertIn("1 dry races", text)
        self.assertIn("Adoption condition HOLDS", text)
        self.assertIn("HARD 1 of 1", text)
        self.assertIn("Testland 2024", text)
        self.assertIn("Left out (3):", text)


def row(name, green, all_=None, curved=(), fitted=("MEDIUM", "HARD")):
    """A row whose straight-line error is 0.4 s/lap (4 all laps), changed by ``green``."""
    return CurveCheckRow(name, tuple(fitted), tuple(curved), 4.0, 4.0 + (all_ or 0.0),
                         0.4, 0.4 + green)


class Summary(unittest.TestCase):
    def test_counts_means_and_ratio(self):
        rows = [row("A", -0.03, -0.02, curved=("HARD",)), row("B", -0.01, curved=("MEDIUM",)),
                row("C", 0.02), row("D", 0.0), row("E", 0.0, fitted=("SOFT", "MEDIUM", "HARD"))]
        s = curve_check_summary(rows)
        self.assertEqual(s["races"], 5)
        g = s["green"]
        self.assertEqual((g["better"], g["worse"], g["same"]), (2, 1, 2))
        self.assertAlmostEqual(g["mean"], -0.004)
        changes = [-0.03, -0.01, 0.02, 0.0, 0.0]
        sd = (sum((x + 0.004) ** 2 for x in changes) / 4) ** 0.5
        self.assertAlmostEqual(g["se"], sd / 5 ** 0.5)
        self.assertAlmostEqual(g["ratio"], -0.004 / (sd / 5 ** 0.5))
        a = s["all"]
        self.assertEqual((a["better"], a["worse"], a["same"]), (1, 0, 4))
        self.assertAlmostEqual(s["straight_green"], 0.4)
        self.assertAlmostEqual(s["rule_green"], 0.396)
        self.assertTrue(s["adopt"])
        self.assertEqual(s["by_compound"], {"SOFT": (0, 1), "MEDIUM": (1, 5), "HARD": (1, 5)})
        self.assertEqual((s["curved_fits"], s["fits"]), (2, 11))
        self.assertEqual(s["curved_races"]["better"], 2)
        self.assertEqual((s["other_changed"]["worse"], s["other_changed"]["same"]), (1, 0))

    def test_worse_overall_fails_the_condition_and_says_so(self):
        rows = [row("A", -0.01, curved=("HARD",)), row("B", 0.02)]
        self.assertFalse(curve_check_summary(rows)["adopt"])
        text = format_curve_check(rows, [])
        self.assertIn("Adoption condition FAILS", text)
        self.assertIn("off by default", text)

    def test_unchanged_races_are_not_listed(self):
        text = format_curve_check([row("Changed", 0.01), row("Quiet", 0.0)], [])
        self.assertIn("Changed", text)
        self.assertNotIn("Quiet", text)
        self.assertIn("the other 1 are the same", text)

    def test_no_races(self):
        self.assertEqual(curve_check_summary([]), {"races": 0})
        self.assertIn("No race could be checked", format_curve_check([], ["X 2024: wet."]))


class CommandLine(unittest.TestCase):
    def test_bad_years_give_usage(self):
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(main(["--curve-check", "soon"]), 2)
        self.assertIn("--curve-check [year ...]", out.getvalue())


if __name__ == "__main__":
    unittest.main()
