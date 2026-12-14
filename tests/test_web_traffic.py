"""Offline tests for the traffic view of the strategy page (f1sim.web_traffic), on the
synthetic race of tests.test_web: no network, no data/, no browser.

Python-side tests check the embedded data: the ghosts are the traffic module's
field, and every self-check case is what ``f1sim.traffic.what_if`` answers for
the same seed and run count. With node installed, the page's own JavaScript runs
in a tiny DOM stand-in: its random numbers must be Python's, its traffic
self-check must pass, a tampered answer must fail it, and the traffic it shows
for a link must read as the command line prints it.
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from f1sim.sim import Strategy
from f1sim.sim import Simulator, real_strategy
from f1sim.traffic import (COVERS_DEFAULT, MEASURED_PARAMS, Field, GhostField, format_what_if,
                           free_air_model, stoppage_times, what_if)
from f1sim.tyres import fit_tyre_model
from f1sim.web import build_page_data, render_page, sample_strategies
from f1sim.web_traffic import (HONESTY, TRAFFIC_JS, TRAFFIC_RUNS, TRAFFIC_SEED, _by_lap,
                               build_traffic_data, pick_cases, your_ages)
from tests.test_redflag import STOPPAGE, mid_race_red_flag
from tests.test_web import data_block, test_race


class TrafficData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = test_race()
        cls.model = fit_tyre_model(cls.race)
        cls.data = build_page_data(cls.race, cls.model)
        cls.traffic = cls.data["traffic"]

    def test_there_is_a_traffic_view(self):
        t = self.traffic
        self.assertEqual((t["runs"], t["seed"]), (TRAFFIC_RUNS, TRAFFIC_SEED))
        self.assertEqual(self.data["trafficNote"], "")
        self.assertGreaterEqual(len(t["checks"]), 6)
        self.assertEqual(t["covers"], COVERS_DEFAULT)
        self.assertIn("Dirty air", t["modelText"][0])

    def test_ghosts_are_the_traffic_field(self):
        f = Field(self.race, self.model)
        ghosts = {g["n"]: g for g in self.traffic["ghosts"]}
        self.assertEqual(sorted(ghosts), f.drivers)
        for g in GhostField(f, MEASURED_PARAMS).ghosts:
            raw = ghosts[g.driver_number]
            self.assertEqual(raw["code"], g.acronym)
            self.assertEqual(raw["cls"], g.classified)
            self.assertEqual(raw["laps"], g.laps)
            for lap, t in g.cross.items():
                self.assertEqual(raw["cross"][lap], t)
            self.assertEqual(sum(x is not None for x in raw["cross"]), len(g.cross))
            for lap, p in g.pred.items():
                self.assertEqual(raw["pred"][lap], p)
            self.assertEqual({k: v for k, v in enumerate(raw["ages"]) if v is not None}, g.ages)
            self.assertEqual(raw["pits"], sorted(g.pits))
            self.assertEqual(raw["ins"], list(g.ins))
            self.assertEqual(raw["pace"], self.model.driver_pace.get(g.driver_number))
            self.assertEqual(raw["shift"], f.shift.get(g.driver_number, f.field_shift))

    def test_every_case_is_the_python_what_if(self):
        f = Field(self.race, self.model)
        for c in self.traffic["checks"]:
            s = Strategy(*c["s"])
            w = what_if(self.race, self.model, c["n"], s, MEASURED_PARAMS, TRAFFIC_RUNS,
                        TRAFFIC_SEED, f)
            self.assertEqual(c["anchor"], w.anchor_lap)
            self.assertEqual(c["cleanPos"], w.clean_yours_position)
            for key, o in (("yours", w.yours), ("real", w.real)):
                got = c[key]
                self.assertEqual(sum(n for _, n in got["pos"]), TRAFFIC_RUNS)
                self.assertEqual(dict(map(tuple, got["pos"])), o.positions())
                self.assertEqual(got["end"], o.median_end)
                self.assertEqual(got["lost"], o.median_lost)
                self.assertEqual(got["realPos"], o.real_position)
                self.assertEqual(len(got["rejoin"]), len(o.rejoin_summary()))

    def test_cases_exercise_traffic(self):
        stops, passes, ages = set(), 0, False
        for c in self.traffic["checks"]:
            stops.add(len(c["s"][1]))
            passes += c["yours"]["passes"] + c["yours"]["passedBy"]
            ages = ages or any(c["s"][2])
        self.assertGreater(passes, 0)
        self.assertTrue({1, 2} <= stops)
        for c in self.traffic["checks"]:
            self.assertTrue(c["yours"]["rejoin"], c["s"])

    def test_cases_are_built_the_way_the_page_builds_yours(self):
        drivers = self.data["drivers"]
        cases = pick_cases(drivers, 1, self.data["compounds"], sample_strategies)
        self.assertLessEqual(len({d["n"] for d, _ in cases}), 3)
        by_n = {d["n"]: d for d in drivers}
        for drv, s in cases[:2]:
            real = Strategy(*by_n[drv["n"]]["real"])
            self.assertEqual(list(s.start_ages), your_ages(real, s.compounds))
        real = Strategy(["MEDIUM", "HARD"], [10], [4, 0])
        self.assertEqual(your_ages(real, ["MEDIUM", "SOFT"]), [4, 0])
        self.assertEqual(your_ages(real, ["HARD", "SOFT"]), [0, 0])
        self.assertEqual(your_ages(Strategy(["MEDIUM"]), ["MEDIUM"]), [0])

    def test_seeded(self):
        again = build_page_data(self.race, self.model)
        self.assertEqual(again["traffic"], self.traffic)

    def test_by_lap(self):
        self.assertEqual(_by_lap({2: 5.5, 4: 7}), [None, None, 5.5, None, 7])
        self.assertEqual(_by_lap({}), [None])

    def test_no_crossings_no_traffic_view(self):
        race = test_race()
        for lap in race.laps:
            lap.pop("date_start", None)
        data = build_page_data(race, fit_tyre_model(race))
        self.assertIsNone(data["traffic"])
        self.assertTrue(data["trafficNote"])
        page = render_page(data)
        self.assertIn("Not available for this race", page)
        self.assertNotIn('id="tr-out"', page)
        self.assertEqual(len(data["drivers"]), 10)       # the rest of the page is unaffected

    def test_a_field_of_one_has_no_traffic(self):
        race = test_race()
        race.laps = [lap for lap in race.laps if lap["driver_number"] == 1]
        with self.assertRaises(ValueError):
            build_traffic_data(race, fit_tyre_model(race), [], sample_strategies, 1, ["MEDIUM"])


class TrafficRedFlag(unittest.TestCase):
    """A red flag on lap 20 of 40 with a 1200 s stoppage on lap 21 (tests.test_redflag)."""

    @classmethod
    def setUpClass(cls):
        cls.race = mid_race_red_flag()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)
        cls.data = build_page_data(cls.race, cls.model)

    def test_the_stoppage_comes_from_the_real_crossings(self):
        f = Field(self.race, self.model)
        free = Simulator(self.race, free_air_model(f), pit_loss=self.sim.pit_loss,
                         start_loss=self.sim.start_loss, restart_losses=self.sim.restart_losses)
        real = real_strategy(self.race, 5, 40, start=self.sim.start)
        got = stoppage_times(f, free, 5, real, 40)
        self.assertEqual(sorted(got), [20, 21])
        self.assertAlmostEqual(got[21], STOPPAGE, delta=1.0)
        self.assertAlmostEqual(got[20], 0.0, delta=1.0)

    def test_your_car_is_frozen_with_the_field_through_the_stoppage(self):
        # Without the stoppage your car would finish 1200 s before the real race.
        w = what_if(self.race, self.model, 5, Strategy(["SOFT", "HARD"], [15]), runs=20)
        for outcome in (w.real, w.yours):
            self.assertLess(abs(outcome.median_end - w.real.real_end), 30.0)
        self.assertLess(abs(w.clean_yours_end - w.real.real_end), 30.0)
        self.assertLess(abs(w.yours.no_traffic_end - w.real.real_end), 30.0)

    def test_python_and_page_agree_with_a_red_flag_in_the_race(self):
        self.assertEqual(len(self.data["traffic"]["checks"]) > 0, True)
        for c in self.data["traffic"]["checks"]:
            w = what_if(self.race, self.model, c["n"], Strategy(*c["s"]), runs=TRAFFIC_RUNS)
            self.assertEqual(dict(map(tuple, c["yours"]["pos"])), w.yours.positions())
            self.assertEqual(c["yours"]["end"], w.yours.median_end)
            self.assertLess(abs(c["yours"]["end"] - c["yours"]["realEnd"]), 120.0)

    def test_the_page_says_where_the_stoppage_went(self):
        self.assertEqual(self.data["redFlags"], 1)
        for d in self.data["drivers"]:
            self.assertEqual(d["green"][1], 37)
            self.assertLess(abs(d["green"][0]), 5.0)
        clean = build_page_data(test_race(), fit_tyre_model(test_race()))
        self.assertEqual(clean["redFlags"], 0)
        self.assertTrue(all(d["green"] is None for d in clean["drivers"]))


class TrafficPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = test_race()
        cls.page = render_page(build_page_data(cls.race, fit_tyre_model(cls.race)))

    def test_parts(self):
        for part in ('id="tr-out"', 'id="tr-verdict"', 'id="tr-table"', 'id="tr-rejoin"',
                     'id="tr-chart"', 'id="trafficcheck"', "In traffic", "Where you rejoin",
                     "Traffic self-check: not run", "Hover or tap a bar"):
            self.assertIn(part, self.page)

    def test_the_honesty_note_is_the_command_lines(self):
        self.assertIn(HONESTY, self.page)
        race = self.race
        model = fit_tyre_model(race)
        w = what_if(race, model, 5, Strategy(["MEDIUM", "HARD"], [12]), runs=5)
        self.assertEqual(format_what_if(w).splitlines()[-1], HONESTY)

    def test_javascript_only_in_the_one_script(self):
        self.assertEqual(self.page.count("<script>"), 1)
        self.assertNotIn("innerHTML", TRAFFIC_JS)
        self.assertNotIn("fetch(", TRAFFIC_JS)
        self.assertNotIn("Math.random", TRAFFIC_JS)
        self.assertIn(TRAFFIC_JS, re.search(r"<script>(.*?)</script>", self.page, re.S).group(1))


# A tiny DOM stand-in, enough for the page script to run its self-checks and show the
# traffic for a link. Waits for the traffic self-check, then prints what was written.
_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const data = html.match(/<script type="application\/json" id="f1-data">([\s\S]*?)<\/script>/)[1];
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const valueOf = {};
for (const m of html.matchAll(/<input[^>]*id="([\w-]+)"[^>]*value="([^"]*)"/g)) valueOf[m[1]] = m[2];
function node(id) {
  return {id, _text: id === "f1-data" ? data : "", className: "", value: valueOf[id] || "",
    hidden: false, disabled: false, style: {}, children: [], firstChild: null, namespaceURI: "svg",
    get textContent() { return this._text + this.children.map(c => c.textContent).join(""); },
    set textContent(v) { this._text = String(v); this.children = []; this.firstChild = null; },
    appendChild(c) { this.children.push(c); this.firstChild = this.children[0]; return c; },
    removeChild(c) { this.children = this.children.filter(x => x !== c);
      this.firstChild = this.children[0] || null; },
    setAttribute() {}, addEventListener() {}};
}
const byId = {};
global.document = {getElementById: id => (byId[id] = byId[id] || node(id)),
  createElement: t => node(t),
  createElementNS: (ns, t) => node(t),
  createTextNode: s => { const n = node(""); n._text = s; return n; }};
global.window = {addEventListener() {}, matchMedia: () => ({matches: false, addEventListener() {}}),
  location: {hash: process.argv[3] || ""}, history: {replaceState() {}}};
for (const s of scripts) eval(s);
const N = id => document.getElementById(id);
const text = id => N(id).textContent;
const items = id => N(id).children.map(c => c.textContent);
const started = Date.now();
const wait = () => {
  if (byId.trafficcheck.className === "check" && Date.now() - started < 90000) return setTimeout(wait, 50);
  setTimeout(() => {
    const out = {check: byId.trafficcheck.className, text: text("trafficcheck"),
      selfcheck: text("selfcheck"), vsReal: text("vs-real"), status: text("tr-status"), verdict: text("tr-verdict"),
      hidden: N("tr-out").hidden, vs: text("tr-vs"),
      rows: N("tr-table").children.map(r => r.children.map(c => c.textContent)),
      notes: items("tr-notes"), rejoin: items("tr-rejoin"), model: items("tr-model"),
      bars: N("tr-chart").children.filter(c => c.id === "rect").length};
    console.log(JSON.stringify(out));
  }, 700);
};
wait();
"""

# Python's random generator, as the page ports it: the first draws for some seeds.
_RANDOM_HARNESS = r"""
%s
const out = {};
for (const seed of [0, 1, 2, 7, 123456789, 4294967295, 4294967296, 1099511627781]) {
  const r = trRandom(seed), xs = [];
  for (let i = 0; i < 2500; i++) xs.push(r());
  out[seed] = xs;
}
console.log(JSON.stringify(out));
"""


def run_node(script: str, *args: str) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        js = os.path.join(tmp, "harness.js")
        with open(js, "w", encoding="utf-8") as fh:
            fh.write(script)
        return subprocess.run(["node", js, *args], capture_output=True, text=True, timeout=180,
                              check=True).stdout


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TrafficScript(unittest.TestCase):
    """Runs the page's own JavaScript with node."""

    @classmethod
    def setUpClass(cls):
        cls.race = test_race()
        cls.model = fit_tyre_model(cls.race)
        cls.data = build_page_data(cls.race, cls.model)
        cls.page = render_page(cls.data)

    def run_page(self, page, hash_=""):
        with tempfile.TemporaryDirectory() as tmp:
            html = os.path.join(tmp, "page.html")
            with open(html, "w", encoding="utf-8") as fh:
                fh.write(page)
            out = run_node(_HARNESS, html, hash_)
        return json.loads(out.strip().splitlines()[-1])

    def test_random_numbers_are_pythons(self):
        import random
        start = TRAFFIC_JS.index("function trRandom")
        stop = TRAFFIC_JS.index("function trMedian")
        got = json.loads(run_node(_RANDOM_HARNESS % TRAFFIC_JS[start:stop]).strip())
        for seed, draws in got.items():
            rng = random.Random(int(seed))
            self.assertEqual(draws, [rng.random() for _ in range(len(draws))], msg=seed)

    def test_self_check_passes(self):
        got = self.run_page(self.page)
        self.assertEqual(got["check"], "check ok", got["text"])
        n = len(self.data["traffic"]["checks"])
        self.assertTrue(got["text"].startswith(f"Traffic self-check: {n} of {n} strategies match"))
        self.assertIn("200 races each, seed 1", got["text"])
        self.assertTrue(got["hidden"])          # the real strategy is on screen: nothing to race
        self.assertIn("This is the real strategy", got["status"])

    def test_a_wrong_place_count_fails_the_self_check(self):
        data = json.loads(data_block(self.page))
        pos = data["traffic"]["checks"][2]["yours"]["pos"]
        pos[0][1] += 1
        pos[-1][1] -= 1
        got = self.run_page(render_page(data))
        self.assertEqual(got["check"], "check bad")
        self.assertIn("Traffic self-check FAILED: only", got["text"])
        self.assertIn("Do not trust the traffic numbers", got["text"])

    def test_times_are_held_to_a_millisecond(self):
        data = json.loads(data_block(self.page))
        data["traffic"]["checks"][0]["yours"]["end"] += 0.0005
        data["traffic"]["checks"][1]["real"]["lost"] += 0.0004
        self.assertEqual(self.run_page(render_page(data))["check"], "check ok")
        data["traffic"]["checks"][0]["yours"]["end"] += 0.01
        self.assertEqual(self.run_page(render_page(data))["check"], "check bad")
        data = json.loads(data_block(self.page))
        data["traffic"]["checks"][3]["yours"]["rejoin"][0][1] += 1      # a rejoin place
        self.assertEqual(self.run_page(render_page(data))["check"], "check bad")
        data = json.loads(data_block(self.page))
        data["traffic"]["checks"][3]["yours"]["coverRuns"] += 1
        self.assertEqual(self.run_page(render_page(data))["check"], "check bad")

    def test_a_different_seed_or_run_count_fails_the_self_check(self):
        for key, value in (("seed", 2), ("runs", 150)):
            with self.subTest(key=key):
                data = json.loads(data_block(self.page))
                data["traffic"][key] = value
                self.assertEqual(self.run_page(render_page(data))["check"], "check bad")

    def test_no_cases_is_not_a_pass(self):
        data = json.loads(data_block(self.page))
        data["traffic"]["checks"] = []
        got = self.run_page(render_page(data))
        self.assertEqual(got["check"], "check bad")
        self.assertIn("no case could be built", got["text"])

    def test_the_page_reads_as_the_command_line_prints_it(self):
        drv = self.data["drivers"][4]                 # D05
        pits = [drv["laps"] // 3]
        yours = Strategy(["MEDIUM", "HARD"], pits)
        w = what_if(self.race, self.model, drv["n"], yours)
        lines = [x.strip() for x in format_what_if(w).splitlines()]
        got = self.run_page(self.page, f"#driver={drv['code']}&s=M-{pits[0]}-H")
        self.assertEqual(got["check"], "check ok", got["text"])
        self.assertFalse(got["hidden"], got["status"])
        self.assertIn("200 races each", got["status"])
        for line in got["rejoin"] + got["model"]:
            self.assertIn(line, lines)
        for line in got["notes"]:
            self.assertIn(line, lines)
        self.assertIn(got["vs"], lines)
        self.assertEqual(got["rows"][0][0], "")
        for name, o in (("Real", w.real), ("Yours", w.yours)):
            row = next(r for r in got["rows"] if r[0] == name)
            self.assertEqual(row[1], o.strategy.label())
            top = o.most_likely_position
            self.assertTrue(row[2].startswith(f"P{top} "))
            self.assertEqual(row[5], f"{o.median_lost:.1f} s")
            flag = f"{o.median_end - o.real_end:+.1f} s"
            self.assertEqual(row[4], flag)
        self.assertIn(f"P{w.yours.most_likely_position}", got["verdict"])
        self.assertGreater(got["bars"], 2)

    def test_model_vs_reality_names_the_stoppage_at_a_red_flag_race(self):
        race = mid_race_red_flag()
        model = fit_tyre_model(race)
        page = render_page(build_page_data(race, model))
        got = self.run_page(page, "#driver=5&s=M-15-H")
        self.assertEqual(got["check"], "check ok", got["text"])
        self.assertIn("A red flag stopped this race: the stoppage is in the real race time",
                      got["vsReal"])
        self.assertIn("Read the green-lap error instead: ", got["vsReal"])
        self.assertIn(" s over 37 laps (laps under a safety car, VSC or red flag", got["vsReal"])
        self.assertFalse(self.run_page(self.page, "#driver=D05&s=M-15-H")["vsReal"]
                         .count("red flag"))
        self.assertFalse(self.run_page(page, "#driver=5&s=M-15-H&t=5&w=20")["vsReal"]
                         .count("A red flag stopped"))

    def test_a_link_with_a_bad_strategy_races_nothing(self):
        got = self.run_page(self.page, "#driver=D05&s=M-999-H")
        self.assertEqual(got["check"], "check ok")
        self.assertTrue(got["hidden"])

    def test_the_weather_what_if_is_said_to_be_left_out(self):
        got = self.run_page(self.page, "#driver=D05&s=M-13-H&t=5&w=20")
        self.assertIn("ignores the track temperature what-if", got["vs"])


if __name__ == "__main__":
    unittest.main()
