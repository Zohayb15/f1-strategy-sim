"""Offline tests for curved tyre wear (``tyres.CURVE_RULE``), on synthetic races
with known answers: a race whose HARD wear curves must be found curved, with
the right curvature, and a race with straight-line wear must stay straight.
Every place that computes a lap time must agree on a curved model.
"""

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import unittest
from dataclasses import replace

from f1sim.compare import compare_strategies
from f1sim.optimize import _age_sums, breakdown, optimize, strategy_time
from f1sim.sim import Simulator, Strategy, holdout
from f1sim.tyres import CURVE_OFF, CURVE_RULE, _report, fit_tyre_model
from f1sim.weather import adjust_for_temperature, temperature_check
from f1sim.web import build_page_data, render_page
from tests.test_optimize import random_strategy
from tests.test_tyres import TRUTH, make_race, standard_plans

CURVED = dict(TRUTH, deg2={"HARD": 0.002})   # +0.8 s at age 20, +1.8 s at age 30


def curved_race(seed=1):
    return make_race(standard_plans(), truth=CURVED, seed=seed)


class CurveRecovered(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = curved_race()
        cls.model = fit_tyre_model(cls.race, curvature=True)

    def test_hard_is_curved_with_the_true_curvature(self):
        hard = self.model.compounds["HARD"]
        self.assertTrue(hard.curved, hard.curve_note)
        self.assertAlmostEqual(hard.deg2, 0.002, delta=0.0004)
        self.assertAlmostEqual(hard.deg_per_lap, TRUTH["deg"]["HARD"], delta=0.012)
        self.assertGreater(hard.deg2 / hard.deg2_stderr, 3.0)
        self.assertIn("kept", hard.curve_note)
        self.assertLess(hard.deg_deg2_corr, 0.0)   # a steeper curve, a flatter line

    def test_thin_compounds_stay_straight_and_say_why(self):
        for c in ("SOFT", "MEDIUM"):
            f = self.model.compounds[c]
            self.assertFalse(f.curved)
            self.assertEqual(f.deg2, 0.0)
            self.assertIn("too few old tyres", f.curve_note)
            self.assertAlmostEqual(f.deg_per_lap, TRUTH["deg"][c], delta=0.015)

    def test_fuel_and_lap_time(self):
        m = self.model
        self.assertEqual(m.fuel_source, "fitted")
        self.assertAlmostEqual(m.fuel_per_lap, TRUTH["fuel"], delta=0.01)
        truth = 80.3 + 0.4 + 0.03 * 25 + 0.002 * 25 * 25 - 0.06 * 30
        self.assertAlmostEqual(m.lap_time(3, "HARD", 25, 30), truth, delta=0.2)
        self.assertAlmostEqual(m.rmse, 0.1, delta=0.03)

    def test_straight_line_fit_is_worse_out_of_sample(self):
        straight = fit_tyre_model(self.race, curvature=False)
        self.assertFalse(any(f.curved for f in straight.compounds.values()))
        self.assertEqual(straight.compounds["HARD"].curve_note, CURVE_OFF)
        curved = holdout(self.race, curvature=True).stats(green=True)["mean_abs_per_lap"]
        flat = holdout(self.race, curvature=False).stats(green=True)["mean_abs_per_lap"]
        self.assertLess(curved, flat)

    def test_report(self):
        text = _report(self.model)
        self.assertIn("Curvature s/lap^2", text)
        self.assertIn("HARD: curved, +0.00", text)
        self.assertIn("SOFT: straight line: too few old tyres", text)
        self.assertIn("none (straight)", text)
        self.assertIn(CURVE_RULE, " ".join(text.split()))


class LinearStaysLinear(unittest.TestCase):
    def test_no_curve_on_straight_line_wear(self):
        for seed in (1, 2, 3):
            model = fit_tyre_model(make_race(standard_plans(), seed=seed), curvature=True)
            for c, f in model.compounds.items():
                self.assertFalse(f.curved, f"seed {seed} {c}: {f.curve_note}")
                self.assertEqual(f.deg2, 0.0)
                self.assertTrue(f.curve_note)
            hard = model.compounds["HARD"]
            self.assertIsNotNone(hard.curve_fitted)      # it was tried, and turned down
            self.assertLess(abs(hard.curve_fitted), 0.0006)

    def test_report_says_straight(self):
        text = _report(fit_tyre_model(make_race(standard_plans()), curvature=True))
        self.assertIn("HARD: straight line:", text)
        self.assertIn("data said", text)


class EverythingAgrees(unittest.TestCase):
    """Simulator, closed forms, breakdown, weather, compare and the page, on a
    curved model."""

    @classmethod
    def setUpClass(cls):
        cls.race = curved_race()
        cls.model = fit_tyre_model(cls.race, curvature=True)
        assert cls.model.compounds["HARD"].curved
        cls.sim = Simulator(cls.race, cls.model)

    def test_age_sums(self):
        for length in range(0, 12):
            for age0 in range(0, 6):
                ages = range(age0, age0 + length)
                self.assertEqual(_age_sums(length, age0), (sum(ages), sum(a * a for a in ages)))

    def test_simulate_matches_lap_time(self):
        s = Strategy(["MEDIUM", "HARD"], [12], [2, 0])
        result = self.sim.simulate(3, s)
        for row in result.laps:
            if row.kind == "normal":
                self.assertAlmostEqual(row.lap_time, self.model.lap_time(
                    3, row.compound, row.tyre_age, row.lap_number), delta=1e-9)

    def test_closed_form_and_breakdown_equal_simulate(self):
        rng = random.Random(11)
        compounds = list(self.model.compounds)
        for _ in range(300):
            a = random_strategy(rng, 40, compounds)
            b = random_strategy(rng, 40, compounds)
            ta = self.sim.simulate(4, a, keep_laps=False).total_time
            tb = self.sim.simulate(4, b, keep_laps=False).total_time
            self.assertAlmostEqual(strategy_time(self.sim, 4, a), ta, delta=1e-6)
            bd = breakdown(self.sim, 4, a, b, 40)
            self.assertAlmostEqual(bd.total, ta - tb, delta=1e-6)

    def test_optimizer_totals_equal_simulate(self):
        r = optimize(self.sim, 2, keep=None)
        for e in r.entries[::11]:
            self.assertAlmostEqual(e.total_time, self.sim.simulate(
                2, e.strategy, keep_laps=False).total_time, delta=1e-6)

    def test_temperature_scales_both_wear_terms(self):
        hot = adjust_for_temperature(self.model, 10, 50)
        for c, f in self.model.compounds.items():
            self.assertAlmostEqual(hot.compounds[c].deg2, f.deg2 * 1.5)
            self.assertAlmostEqual(hot.compounds[c].deg2_stderr, f.deg2_stderr * 1.5)
            self.assertAlmostEqual(hot.compounds[c].wear(17), f.wear(17) * 1.5)

    def test_temperature_check_keeps_the_curve(self):
        from tests.test_weather import readings
        race = curved_race()
        race.weather = readings(temp=lambda s: 45.0 + s / 1000.0)
        check = temperature_check(race, fit_tyre_model(race, curvature=True))
        self.assertIsNotNone(check)
        self.assertLess(check.rmse_without, 0.15)   # the curve is in the base fit

    def test_compare_uncertainty_uses_the_correlation(self):
        one = Strategy(["MEDIUM", "HARD"], [12])
        two = Strategy(["MEDIUM", "HARD", "HARD"], [12, 26])
        comp = compare_strategies(self.sim, 1, one, two, laps=40)
        self.assertAlmostEqual(comp.delta, comp.other.total_time - comp.base.total_time)
        hard = [s for s in comp.sensitivity if s.name.startswith("HARD degradation")]
        self.assertEqual(len(hard), 1)
        self.assertIn("(curved)", hard[0].name)
        # Moving the rate and curvature one stderr each, apart and together.
        f = self.model.compounds["HARD"]

        def delta(fit):
            m = replace(self.model, compounds={**self.model.compounds, "HARD": fit})
            s = Simulator(self.race, m, pit_loss=self.sim.pit_loss,
                          start_loss=self.sim.start_loss)
            return (s.simulate(1, two, laps=40).total_time
                    - s.simulate(1, one, laps=40).total_time)
        a = delta(replace(f, deg_per_lap=f.deg_per_lap + f.deg_stderr)) - comp.delta
        b = delta(replace(f, deg2=f.deg2 + f.deg2_stderr)) - comp.delta
        r = f.deg_deg2_corr
        self.assertAlmostEqual(hard[0].change, (a * a + b * b + 2 * r * a * b) ** 0.5, delta=1e-9)
        self.assertLess(hard[0].change, abs(a) + abs(b))

    def test_page_embeds_the_curve(self):
        data = build_page_data(self.race, self.model)
        offset, deg, deg2 = data["model"]["HARD"]
        self.assertEqual(deg2, self.model.compounds["HARD"].deg2)
        self.assertNotEqual(deg2, 0.0)
        for d in data["drivers"]:
            for comps, pits, ages, total in d["checks"]:
                s = Strategy(comps, pits, ages)
                self.assertAlmostEqual(total, self.sim.simulate(d["n"], s, laps=d["laps"])
                                       .total_time, delta=1e-9)


# A tiny DOM stand-in: enough for the page script to run its self-check.
_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const data = html.match(/<script type="application\/json" id="f1-data">([\s\S]*?)<\/script>/)[1];
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const valueOf = {};
for (const m of html.matchAll(/<input[^>]*id="(\w+)"[^>]*value="([^"]*)"/g)) valueOf[m[1]] = m[2];
function node(id) {
  return {id, textContent: id === "f1-data" ? data : "", className: "", value: valueOf[id] || "",
    hidden: false, disabled: false, style: {}, children: [], firstChild: null, namespaceURI: "svg",
    appendChild(c) { this.children.push(c); this.firstChild = this.children[0]; return c; },
    removeChild(c) { this.children = this.children.filter(x => x !== c);
      this.firstChild = this.children[0] || null; },
    setAttribute() {}, addEventListener() {}};
}
const byId = {};
global.document = {getElementById: id => (byId[id] = byId[id] || node(id)),
  createElement: t => node(t), createElementNS: (ns, t) => node(t), createTextNode: () => node("")};
global.window = {addEventListener() {}, matchMedia: () => ({matches: false, addEventListener() {}}),
  location: {hash: process.argv[3] || "", replace() {}}, history: {replaceState() {}}};
for (const s of scripts) eval(s);
console.log(JSON.stringify({check: byId.selfcheck.className, text: byId.selfcheck.textContent,
  weather: byId["weather-line"].textContent}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class PageScript(unittest.TestCase):
    """Runs the page's own JavaScript (with node) on a curved model."""

    def run_page(self, page, hash_=""):
        with tempfile.TemporaryDirectory() as tmp:
            html, js = os.path.join(tmp, "page.html"), os.path.join(tmp, "harness.js")
            with open(html, "w", encoding="utf-8") as fh:
                fh.write(page)
            with open(js, "w", encoding="utf-8") as fh:
                fh.write(_HARNESS)
            out = subprocess.run(["node", js, html, hash_], capture_output=True, text=True,
                                 timeout=60, check=True).stdout
        return json.loads(out.strip().splitlines()[-1])

    def test_self_check_passes_with_a_curve(self):
        race = curved_race()
        page = render_page(build_page_data(race, fit_tyre_model(race, curvature=True)))
        got = self.run_page(page)
        self.assertEqual(got["check"], "check ok", got["text"])
        self.assertTrue(re.search(r"Self-check: (\d+) of \1 totals match", got["text"]))
        self.assertEqual(got["weather"], "")
        hot = self.run_page(page, "#driver=1&s=M-12-H&t=10")
        self.assertIn("your setting: track +10 C", hot["weather"])
        self.assertIn("measured across", hot["weather"])
        mine = self.run_page(page, "#driver=1&s=M-12-H&t=10&w=40")
        self.assertIn("set by you, not measured", mine["weather"])


if __name__ == "__main__":
    unittest.main()
