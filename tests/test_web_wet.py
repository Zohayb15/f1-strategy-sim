"""Offline tests for f1sim.web_wet (a wet race in the strategy page), on the synthetic
wet race of tests.test_wet: no network, no data/, no browser.

Python-side tests check the embedded data (every self-check outcome is the
command line's what-if path), the escaping, the Content-Security-Policy, the
track view's data (the other cars, the rain picture) and
``python -m f1sim.wet ... --html``. With node installed, the page's own
JavaScript runs in a tiny DOM stand-in: its self-check must pass, a tampered
outcome must fail it, and the what-ifs it shows for a link must read exactly
as the command line prints them, the model's refusals included; the laps it
hands the track view must add up to the wet simulator's totals.
"""

import base64
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from f1sim.sim import Strategy, real_strategy
from f1sim.web import _JS
from f1sim.web_wet import (CHECK_TEXTS, WET_JS, build_wet_page_data, little_changes,
                           render_wet_page, stoppage, what_if)
from f1sim.wet import (WetSimulator, fit_wet_model, main, shift_switches)
from tests.test_redflag import mislabelled_race
from tests.test_tyres import make_race
from tests.test_wet import wet_race

HOSTILE = '</script><img src=x onerror=alert(1)><!--    & "q" \'s'


def data_block(page: str) -> str:
    return re.search(r'<script type="application/json" id="f1-data">(.*?)</script>', page,
                     re.S).group(1)


def test_race():
    """The wet race; D01 has a hostile name, D18 did not finish."""
    race = wet_race()
    race.drivers[0]["full_name"] = HOSTILE
    for r in race.session_result:
        if r["driver_number"] == 18:
            r.update(position=None, dnf=True)
    race.session["location"] = "<b>Test</b>land"
    return race


def outcome(value, messages):
    return messages[value] if isinstance(value, int) else value


class WetPageData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = test_race()
        cls.data = build_wet_page_data(cls.race)
        cls.sim = WetSimulator(cls.race, fit_wet_model(cls.race))

    def test_drivers_and_left_out(self):
        self.assertEqual(len(self.data["drivers"]), 17)
        self.assertEqual(self.data["skipped"], [["D18", "did not finish"]])
        self.assertEqual(self.data["groups"], ["SLICK", "INTERMEDIATE"])
        self.assertEqual(self.data["compounds"], ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE"])

    def test_every_outcome_is_the_command_line_what_if(self):
        messages = self.data["messages"]
        kinds = set()
        for d in self.data["drivers"]:
            n, laps = d["n"], d["laps"]
            real = real_strategy(self.race, n, laps)
            for c in d["checks"]:
                kinds.add(c[0])
                if c[0] == "s":
                    make = lambda c=c: Strategy(c[1], c[2])
                elif c[0] == "w":
                    make = lambda c=c: shift_switches(real, c[1], c[2])
                else:
                    from f1sim.compare import parse_strategy
                    make = lambda c=c: parse_strategy(c[1], laps=laps)
                want = what_if(self.sim, n, laps, real, make, bool(c[-2]))
                got = outcome(c[-1], messages)
                if isinstance(want, str):
                    self.assertEqual(got, want)
                else:
                    self.assertAlmostEqual(got[0], want[0], delta=1e-9)
                    self.assertEqual(got[1], want[1])
        self.assertEqual(kinds, {"s", "w", "p"})

    def test_checks_cover_totals_refusals_and_filled_laps(self):
        messages = self.data["messages"]
        outs = [outcome(c[-1], messages) for d in self.data["drivers"] for c in d["checks"]]
        totals = [o for o in outs if not isinstance(o, str)]
        refusals = [o for o in outs if isinstance(o, str)]
        self.assertGreater(len(totals), 100)
        self.assertTrue(any(o[1] > 0 for o in totals))                 # filled laps allowed
        self.assertTrue(any("are not measured" in o for o in refusals))  # strict mode
        self.assertTrue(any("never guessed" in o for o in refusals))     # cannot be filled
        for start in ("empty strategy", "the shift moves a stop", "pit laps must go up",
                      "unknown compound"):
            self.assertTrue(any(o.startswith(start) for o in refusals), start)
        self.assertEqual(len(messages), len(set(messages)))
        texts = [c[1] for c in self.data["drivers"][0]["checks"] if c[0] == "p"]
        self.assertEqual(len(texts), 2 * len(CHECK_TEXTS))

    def test_real_strategy_first_and_lap_times(self):
        for d in self.data["drivers"]:
            kind, comps, pits, strict, (total, filled) = d["checks"][0]
            self.assertEqual((kind, comps, pits, strict, filled), ("s", d["real"][0], d["real"][1], 0, 0))
            self.assertAlmostEqual(total, self.sim.simulate(d["n"], Strategy(comps, pits),
                                                            laps=d["laps"]).total_time, delta=1e-9)
            self.assertEqual(len(d["realTimes"]), d["laps"])
            self.assertAlmostEqual(d["realTotal"], sum(d["realTimes"]), delta=1e-6)

    def test_what_the_track_view_reads(self):
        d = self.data
        self.assertEqual(d["kind"], "wet")
        self.assertIsNone(d["track"])                     # none given: no track view, and no cars for it
        self.assertEqual(d["ghosts"], [])
        self.assertNotIn("traffic", d)                    # the traffic view stays off
        self.assertEqual((d["start"], d["caps"], d["minStint"], d["maxStops"]), (0, {}, 0, 3))
        self.assertIn("livery", d)
        self.assertIn("setting", d)

    def test_wet_picture(self):
        """D.wet: one number 0 to 1 per race lap, rain and road; the road follows the field onto inters."""
        wet = self.data["wet"]
        self.assertEqual(set(wet), {"rain", "wet"})
        for key in ("rain", "wet"):
            self.assertEqual(len(wet[key]), self.data["raceLaps"])
            self.assertTrue(all(0 <= v <= 1 for v in wet[key]), key)
        road = wet["wet"]
        self.assertLess(road[0], 0.05)                    # all on slicks, no rain readings
        self.assertGreater(max(road), 0.5)                # most of the field on inters
        self.assertLess(road[-1], max(road))              # back on slicks: it dries

    def test_other_cars(self):
        race = test_race()
        track = {"seconds": 80.0, "length": 4000, "driver": "D01", "lapNumber": 5, "pit": None}
        d = build_wet_page_data(race, track=track)
        self.assertEqual(len(d["ghosts"]), 18)
        g = d["ghosts"][0]
        self.assertEqual(set(g), {"n", "code", "cross", "ins"})           # only what the view reads
        self.assertIsNone(g["cross"][0])
        self.assertTrue(all(b > a for a, b in zip(g["cross"][1:], g["cross"][2:])))
        self.assertEqual(stoppage(d), ([], []))

    def test_red_flag_and_little_changes(self):
        d = dict(self.data, red=[12, 13], neutral={12: 160.0, 13: 1500.0},
                 track={"seconds": 80.0})
        self.assertEqual(stoppage(d), ([12, 13], [13]))                  # only the long lap is a stoppage
        self.assertEqual(little_changes(d), "")                          # two tyre types measured
        one = dict(d, groups=["INTERMEDIATE"])
        self.assertIn("Changing a stop changes little here", little_changes(one))
        self.assertIn("nothing in the red flag", little_changes(one))

    def test_dry_race_refused(self):
        dry = make_race({1: (80.0, [("MEDIUM", 20, 0), ("HARD", 20, 0)])})
        with self.assertRaises(ValueError) as caught:
            build_wet_page_data(dry)
        self.assertIn("no laps on intermediate or wet tyres", str(caught.exception))


class WetPage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_wet_page_data(test_race())
        cls.page = render_wet_page(cls.data)

    def test_parts(self):
        """The dry page's layout, with the wet model's controls; what it lacks is left out."""
        for part in ('<label for="driver">', '<label for="stops">', 'id="stints"', 'id="reset"',
                     '<label for="allow-filled">', 'type="checkbox" id="allow-filled"',
                     'id="verdict"', 'id="laps"', 'id="strip"', 'id="strip-msg"',
                     'id="chart"', 'id="switch-tables"', 'id="selfcheck"', "Self-check: not run",
                     "strict mode, the default", "--allow-filled", "What this is",
                     "Track condition lap by lap", "inters faster", "Drivers left out",
                     "D18: did not finish", "CC BY-NC-SA 4.0", 'name="viewport"',
                     "prefers-color-scheme: dark", "max-width: 600px",
                     "Track view.</b> Not available for this race", "an illustration, not measured",
                     "Not for a wet race: the traffic model"):
            self.assertIn(part, self.page)
        markup = re.sub(r"<script.*?</script>", "", self.page, flags=re.S)
        for gone in ('id="best"', 'id="temp"', 'id="wear"', 'id="trafficcheck"', 'id="tr-out"',
                     "Model's best", "Weather what-if"):
            self.assertNotIn(gone, markup)

    def test_nothing_external_and_csp(self):
        low = self.page.lower()
        for banned in ("http://", "https://", "<link", "@import", "url(", "<iframe",
                       "fetch(", "xmlhttprequest", "<img"):
            self.assertNotIn(banned, low)
        markup = low.replace(data_block(self.page).lower(), "")
        self.assertIsNone(re.search(r"\b(src|href|action)\s*=", markup))
        policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"',
                           self.page).group(1)
        scripts = re.findall(r"<script>(.*?)</script>", self.page, re.S)
        styles = re.findall(r"<style>(.*?)</style>", self.page, re.S)
        self.assertEqual((len(scripts), len(styles)), (1, 1))
        for kind, body in (("script-src", scripts[0]), ("style-src", styles[0])):
            digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
            self.assertIn(f"{kind} 'sha256-{digest}'", policy)
        self.assertIn("default-src 'none'", policy)
        self.assertNotIn("unsafe-inline", policy)
        self.assertNotIn(" style=", self.page)
        self.assertNotIn("innerHTML", scripts[0])

    def test_hostile_text_stays_inert(self):
        self.assertEqual(self.page.count("</script>"), 2)
        block = data_block(self.page)
        for ch in "<>&":
            self.assertNotIn(ch, block)
        names = [d["name"] for d in json.loads(block)["drivers"]]
        self.assertIn(HOSTILE, names)
        self.assertIn("&lt;b&gt;Test&lt;/b&gt;land", self.page)
        self.assertNotIn("<b>Test", self.page)


class WetPageCommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = wet_race()

    def run_main(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("f1sim.wet.load_race", return_value=self.race), \
                mock.patch("f1sim.track.build_track", side_effect=ValueError("no car positions")), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_write_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wet.html"
            code, text = self.run_main(["2024", "Testland", "--html", str(path)])
            self.assertEqual(code, 0, text)
            self.assertIn("self-check what-ifs", text)
            self.assertIn("track view: not available (no car positions)", text)
            self.assertIn("do not commit it", text)
            page = path.read_text(encoding="utf-8")
            self.assertTrue(page.startswith("<!DOCTYPE html>"))
            self.assertNotIn(b"\r\n", path.read_bytes())
            path.write_text("mine", encoding="utf-8")
            code, text = self.run_main(["2024", "Testland", "--html", str(path)])
            self.assertEqual(code, 1)
            self.assertIn("already exists", text)
            self.assertEqual(path.read_text(encoding="utf-8"), "mine")
            code, _ = self.run_main(["2024", "Testland", "--html", str(path), "--force"])
            self.assertEqual(code, 0)
            self.assertIn("f1-data", path.read_text(encoding="utf-8"))

    def test_usage_errors(self):
        for argv in (["2024", "Testland", "D01", "--html", "x.html"],
                     ["2024", "Testland", "--html", "x.html", "--allow-filled"],
                     ["2024", "Testland", "--force"],
                     ["--find", "--html", "x.html"]):
            with self.subTest(argv=argv):
                code, _ = self.run_main(argv)
                self.assertEqual(code, 2)
        self.assertFalse(Path("x.html").exists())


# A tiny DOM stand-in: enough for the page script to run its self-check and
# show the what-if in the link; prints the text of the result lines.
_HARNESS = r"""
const fs = require("fs");
const html = fs.readFileSync(process.argv[2], "utf8");
const data = html.match(/<script type="application\/json" id="f1-data">([\s\S]*?)<\/script>/)[1];
const scripts = [...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(m => m[1]);
const valueOf = {};
for (const m of html.matchAll(/<input[^>]*id="([\w-]+)"[^>]*value="([^"]*)"/g)) valueOf[m[1]] = m[2];
function node(id) {
  return {id, textContent: id === "f1-data" ? data : "", className: "", value: valueOf[id] || "",
    hidden: false, disabled: false, checked: false, style: {}, children: [], firstChild: null,
    namespaceURI: "svg", options: [],
    appendChild(c) { this.children.push(c); this.firstChild = this.children[0]; return c; },
    removeChild(c) { this.children = this.children.filter(x => x !== c);
      this.firstChild = this.children[0] || null; },
    setAttribute() {}, getAttribute() { return null; }, addEventListener() {}};
}
const byId = {};
global.document = {getElementById: id => (byId[id] = byId[id] || node(id)),
  createElement: t => node(t), createElementNS: (ns, t) => node(t), createTextNode: () => node("")};
global.window = {addEventListener() {}, matchMedia: () => ({matches: false, addEventListener() {}}),
  location: {hash: process.argv[3] || "", replace() {}}, history: {replaceState() {}}};
const text = n => (n.textContent || "") + n.children.map(text).join(" ");
for (const s of scripts) eval(s);
const out = {check: byId.selfcheck.className};
for (const id of ["selfcheck", "yours", "verdict", "verdict-sub", "filled-warning", "scale",
                  "refusal-line", "vs-real", "link-msg"]) out[id] = document.getElementById(id).textContent;
out.invalid = text(document.getElementById("invalid")); out.numbers = text(document.getElementById("numbers"));
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class WetPageScript(unittest.TestCase):
    """Runs the page's own JavaScript with node."""

    @classmethod
    def setUpClass(cls):
        cls.race = wet_race()
        cls.page = render_wet_page(build_wet_page_data(cls.race))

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

    def cli(self, argv):
        out = io.StringIO()
        with mock.patch("f1sim.wet.load_race", return_value=self.race), redirect_stdout(out):
            code = main(["2024", "Testland"] + argv)
        return code, out.getvalue()

    def test_self_check_passes(self):
        got = self.run_page(self.page)
        self.assertEqual(got["check"], "check ok", got["selfcheck"])
        self.assertTrue(re.search(r"Self-check: (\d+) of \1 what-ifs match", got["selfcheck"]))
        self.assertIn("(the real strategy)", got["yours"])

    def test_page_of_a_mislabelled_race_checks_out(self):
        # Spa 2025: laps OpenF1 labels MEDIUM that are really inters.
        race = mislabelled_race()
        data = build_wet_page_data(race)
        self.assertEqual(data["wetLaps"], 120)    # not the 10 OpenF1 labels
        self.assertEqual(len(data["drivers"]), 10)
        got = self.run_page(render_wet_page(data))
        self.assertEqual(got["check"], "check ok", got["selfcheck"])
        self.assertTrue(re.search(r"Self-check: (\d+) of \1 what-ifs match", got["selfcheck"]))

    def test_self_check_catches_a_wrong_total_and_a_wrong_refusal(self):
        data = json.loads(data_block(self.page))
        checks = data["drivers"][0]["checks"]
        total = next(c for c in checks if not isinstance(c[-1], int))
        total[-1][0] += 0.01
        got = self.run_page(render_wet_page(data))
        self.assertEqual(got["check"], "check bad")
        self.assertIn("Self-check FAILED", got["selfcheck"])
        data = json.loads(data_block(self.page))
        data["messages"][0] += "!"
        got = self.run_page(render_wet_page(data))
        self.assertEqual(got["check"], "check bad")

    def test_what_ifs_read_as_the_command_line_prints_them(self):
        for link, argv in (("#driver=D01&inters=2&slicks=0", ["D01", "--inters", "+2"]),
                           ("#driver=D01&inters=1&slicks=0", ["D01", "--inters", "+1"]),
                           ("#driver=D01&s=M-9-I-21-H", ["D01", "--strategy", "M 9 I 21 H"]),
                           ("#driver=D01&inters=0&slicks=5&filled=1",
                            ["D01", "--slicks", "+5", "--allow-filled"])):
            with self.subTest(link=link):
                got = self.run_page(self.page, link)
                code, text = self.cli(argv)
                self.assertEqual(code, 0, text)
                lines = text.splitlines()
                self.assertIn(got["vs-real"].rstrip("."), lines)
                for key in ("yours", "verdict-sub", "scale"):
                    self.assertIn(got[key], lines)
                total = re.search(r"simulated ([0-9.]+) s", got["yours"]).group(1)
                self.assertIn("Your strategy, simulated", got["numbers"])
                self.assertIn(total, got["numbers"])
                if "--allow-filled" in argv:
                    self.assertIn(got["filled-warning"], lines)
                    self.assertTrue(got["filled-warning"].startswith("WARNING: this result "
                                                                     "rests on 2 filled lap(s)"))
                else:
                    self.assertEqual(got["filled-warning"], "")

    def test_refusals_read_as_the_command_line_prints_them(self):
        """The model's refusals are the command line's, word for word; the page says which laps
        and why in a few words first. A strategy that is not a strategy for this race (a stop
        outside it) is caught by the page's editor, in its own words, before the model."""
        link, argv = "#driver=D01&inters=0&slicks=5", ["D01", "--slicks", "+5"]
        got = self.run_page(self.page, link)
        code, text = self.cli(argv)
        self.assertEqual(code, 1)
        self.assertEqual(got["refusal-line"], text.strip())
        self.assertEqual(got["verdict"], "Refused.")
        self.assertIn("Refused (strict mode, the default)", got["invalid"])
        self.assertIn("Inters on laps 24-25: 0 cars ran a clean lap on inters then", got["invalid"])
        self.assertIn("are needed", got["invalid"])
        self.assertIn("As python -m f1sim.wet says it", got["invalid"])
        for link, argv in (("#driver=D01&inters=6&slicks=0", ["D01", "--inters", "+6"]),
                           ("#driver=D01&s=M-30-H", ["D01", "--strategy", "M 30 H"]),
                           ("#driver=D16&inters=0&slicks=9", ["D16", "--slicks", "+9"])):
            with self.subTest(link=link):
                got = self.run_page(self.page, link)
                code, text = self.cli(argv)
                self.assertEqual(code, 1)
                if text.startswith("Testland 2024:"):             # the model's own refusal
                    self.assertEqual(got["refusal-line"], text.strip())
                    self.assertEqual(got["verdict"], "Refused.")
                else:                                             # the editor's
                    lap = re.search(r"pit lap (\d+)", text).group(1)
                    self.assertIn(f"lap {lap} is outside the race", got["refusal-line"])
                    self.assertEqual(got["verdict"], "No result.")

    def test_a_refusal_offers_filled_laps_only_when_they_would_run(self):
        """"Tick Allow filled laps to run it anyway" must be true: where the command refuses
        --allow-filled too, the page says so and gives that reason."""
        said = set()
        for strategy in ("I 10 M 20 H", "M 10 M 20 H", "M 12 I 22 H", "M 10 I 25 H", "M 20 H"):
            with self.subTest(strategy=strategy):
                code, _ = self.cli(["D01", "--strategy", strategy])
                got = self.run_page(self.page, "#driver=D01&s=" + strategy.replace(" ", "-"))
                if code == 0:
                    self.assertEqual(got["invalid"], "")
                    continue
                filled, text = self.cli(["D01", "--strategy", strategy, "--allow-filled"])
                said.add(filled)
                if filled == 0:
                    self.assertIn('Tick "Allow filled laps" to run it anyway', got["invalid"])
                else:
                    self.assertNotIn("to run it anyway", got["invalid"])
                    self.assertIn('"Allow filled laps" would not help here: ' +
                                  text.strip().replace("Testland 2024: ", ""), got["invalid"])
        self.assertEqual(said, {0, 1})     # both kinds were tried

    def test_laps_for_the_track_view_add_up(self):
        """wtShape hands the track view the wet simulator's own laps: the same total, and each
        lap's time is its base plus its losses; no wear."""
        data = json.loads(data_block(self.page))
        script = ("var D = %s;\nvar NAMES = {S: 'SOFT', M: 'MEDIUM', H: 'HARD', I: 'INTERMEDIATE', "
                  "W: 'WET'};\n%s\nwtInit();\nvar out = [];\nD.drivers.forEach(function (drv) {\n"
                  "  [[drv.real[0], drv.real[1]], [['MEDIUM', 'INTERMEDIATE', 'HARD'], [10, 20]]].forEach(function (s) {\n"
                  "    var res; try { res = wtSimulate(drv, s[0], s[1], drv.laps, []); } catch (e) { return; }\n"
                  "    var shaped = wtShape(drv, s[0], s[1], [0, 0, 0], res), sum = 0, worst = 0;\n"
                  "    shaped.laps.forEach(function (r) { sum += r.time; worst = Math.max(worst, Math.abs(r.base + r.inLoss + r.outLoss + r.start - r.time)); });\n"
                  "    out.push([drv.n, s[0], s[1], res.total, shaped.total, sum, worst, shaped.laps.some(function (r) { return 'worn' in r; })]);\n"
                  "  });\n});\nconsole.log(JSON.stringify(out));\n") % (json.dumps(data), WET_JS)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "shape.js")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(script)
            out = json.loads(subprocess.run(["node", path], capture_output=True, text=True,
                                            timeout=60, check=True).stdout)
        self.assertGreater(len(out), 17)
        for n, comps, pits, total, shaped, added, worst, worn in out:
            want = WetSimulator(self.race, fit_wet_model(self.race)).simulate(
                n, Strategy(comps, pits), laps=next(d["laps"] for d in data["drivers"] if d["n"] == n)).total_time
            self.assertAlmostEqual(total, want, delta=1e-6)
            self.assertEqual(shaped, total)
            self.assertAlmostEqual(added, total, delta=1e-6)
            self.assertLess(worst, 1e-9)
            self.assertFalse(worn)


class OneScript(unittest.TestCase):
    def test_no_function_is_named_twice(self):
        """Dry and wet races share the page's one script and its one scope."""
        names = re.findall(r"^  (?:async )?function (\w+)\(", _JS, re.M)
        self.assertGreater(len(names), 150)
        self.assertEqual([n for n in set(names) if names.count(n) > 1], [])
        self.assertEqual(_JS.count(WET_JS.strip()[:60]), 1)


if __name__ == "__main__":
    unittest.main()
