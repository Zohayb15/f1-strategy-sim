"""Offline tests for f1sim.web_wet (the wet race page), on the synthetic wet race
of tests.test_wet: no network, no data/, no browser.

Python-side tests check the embedded data (every self-check outcome is the
command line's what-if path), the escaping, the Content-Security-Policy and
``python -m f1sim.wet ... --html``. With node installed, the page's own
JavaScript runs in a tiny DOM stand-in: its self-check must pass, a tampered
outcome must fail it, and the what-ifs it shows for a link must read exactly
as the command line prints them, refusals included.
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
from f1sim.web_wet import CHECK_TEXTS, build_wet_page_data, render_wet_page, what_if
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
        for part in ('<label for="driver">', '<label for="inters">', '<label for="slicks">',
                     '<label for="strategy">', '<label for="allow-filled">',
                     'type="checkbox" id="allow-filled"', 'id="verdict"', 'id="laps"',
                     'id="chart"', 'id="switch-tables"', 'id="selfcheck"', "Self-check: not run",
                     "strict mode, the default", "--allow-filled", "What this is",
                     "Track condition lap by lap", "inters faster", "Drivers left out",
                     "D18: did not finish", "CC BY-NC-SA 4.0", 'name="viewport"',
                     "prefers-color-scheme: dark", "max-width: 600px"):
            self.assertIn(part, self.page)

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
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_write_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wet.html"
            code, text = self.run_main(["2024", "Testland", "--html", str(path)])
            self.assertEqual(code, 0, text)
            self.assertIn("self-check what-ifs", text)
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
    namespaceURI: "svg",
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
const out = {check: byId.selfcheck.className};
for (const id of ["selfcheck", "yours", "verdict", "filled-warning", "scale", "refusal-line",
                  "real-sim"]) out[id] = document.getElementById(id).textContent;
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
                self.assertIn(got["real-sim"].rstrip("."), lines)
                for key in ("yours", "verdict", "scale"):
                    self.assertIn(got[key], lines)
                if "--allow-filled" in argv:
                    self.assertIn(got["filled-warning"], lines)
                    self.assertTrue(got["filled-warning"].startswith("WARNING: this result "
                                                                     "rests on 2 filled lap(s)"))
                else:
                    self.assertEqual(got["filled-warning"], "")

    def test_refusals_read_as_the_command_line_prints_them(self):
        for link, argv in (("#driver=D01&inters=0&slicks=5", ["D01", "--slicks", "+5"]),
                           ("#driver=D01&inters=6&slicks=0", ["D01", "--inters", "+6"]),
                           ("#driver=D01&s=M-30-H", ["D01", "--strategy", "M 30 H"]),
                           ("#driver=D16&inters=0&slicks=9", ["D16", "--slicks", "+9"])):
            with self.subTest(link=link):
                got = self.run_page(self.page, link)
                code, text = self.cli(argv)
                self.assertEqual(code, 1)
                self.assertEqual(got["refusal-line"], text.strip())


if __name__ == "__main__":
    unittest.main()
