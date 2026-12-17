"""Offline tests for f1sim.web, on synthetic races (no network, no data/, no browser).

The page's JavaScript cannot run here; it is checked in a real browser by
hand. These tests check what Python controls: the embedded data (and that its
self-check totals are the simulator's), the escaping, the page parts, the
Content-Security-Policy and the command line.
"""

import base64
import hashlib
import io
import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

from f1sim.data import OpenF1Error
from f1sim.optimize import Limits, optimize
from f1sim.sim import Simulator, Strategy, real_strategy
from f1sim.tyres import fit_tyre_model
from f1sim.web import (CHECK_TOLERANCE, build_page_data, embed_json, main, render_page,
                       sample_strategies, write_page)
from f1sim.web_wet import build_wet_page_data
from tests.test_compare import named
from tests.test_tyres import make_race, standard_plans
from tests.test_wet import wet_race

HOSTILE = '</script><img src=x onerror=alert(1)><!--    & "q" \'s'


def data_block(page: str) -> str:
    m = re.search(r'<script type="application/json" id="f1-data">(.*?)</script>', page, re.S)
    return m.group(1)


def test_race():
    """Ten drivers; D11 ran an unfitted compound, D12 did not finish."""
    plans = standard_plans()
    plans[11] = (80.0, [("MEDIUM", 20, 0), ("WET", 40, 0)])
    race = named(make_race(plans), {1: HOSTILE})
    race.session_result.append({"driver_number": 12, "position": None, "number_of_laps": 3,
                                "dnf": True})
    race.drivers.append({"driver_number": 12, "name_acronym": "D12", "full_name": "Driver 12"})
    race.session["location"] = "<b>Test</b>land"
    return race


class PageData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = test_race()
        cls.model = fit_tyre_model(cls.race)
        cls.sim = Simulator(cls.race, cls.model)
        cls.data = build_page_data(cls.race, cls.model, cls.sim)

    def test_page_ignores_an_adjusted_model(self):
        from f1sim.weather import adjust_for_temperature
        hot = adjust_for_temperature(self.model, 10, 50)
        data = build_page_data(self.race, hot)
        self.assertEqual(data["model"], self.data["model"])
        self.assertEqual(data["drivers"][0]["checks"], self.data["drivers"][0]["checks"])

    def test_weather_summary(self):
        w = self.data["weather"]
        self.assertIsNone(w["trackMin"])
        self.assertEqual((w["tempLimit"], w["wearLimit"]), (30.0, 100.0))
        from f1sim.weather import MEASURED_WEAR_PCT, MEASURED_WEAR_RACES, MEASURED_WEAR_STDERR
        self.assertEqual((w["wearDefault"], w["wearStderr"], w["wearRaces"]),
                         (MEASURED_WEAR_PCT, MEASURED_WEAR_STDERR, MEASURED_WEAR_RACES))

    def test_drivers_and_left_out(self):
        codes = [d["code"] for d in self.data["drivers"]]
        self.assertEqual(codes, [f"D{n:02d}" for n in range(1, 11)])
        skipped = dict(self.data["skipped"])
        self.assertIn("uses WET", skipped["D11"])
        self.assertEqual(skipped["D12"], "did not finish")

    def test_only_what_the_page_needs(self):
        self.assertEqual(set(self.data), {
            "race", "raceLaps", "compounds", "model", "fuel", "start", "startLap",
            "startCause", "startKind", "pit", "caps", "minStint", "maxStops", "bestMaxStops",
            "tolerance", "drivers", "skipped", "warnings", "weather", "redFlags", "traffic",
            "trafficNote", "track", "trackNote", "setting", "livery"})
        self.assertEqual(set(self.data["weather"]), {"trackMin", "trackMax", "rainLaps",
                                                     "tempLimit", "wearLimit", "wearDefault",
                                                     "wearStderr", "wearRaces", "wearYears"})
        for d in self.data["drivers"]:
            self.assertEqual(set(d), {"n", "code", "name", "pos", "laps", "pace", "real",
                                      "realTotal", "best", "notes", "checks", "free", "green",
                                      "restart"})
        self.assertNotIn("lap_duration", embed_json(self.data))
        self.assertEqual(self.data["compounds"], ["SOFT", "MEDIUM", "HARD"])
        self.assertEqual(self.data["tolerance"], CHECK_TOLERANCE)

    def test_model_numbers(self):
        m, d = self.model, self.data
        for c, (offset, deg, deg2) in d["model"].items():
            self.assertEqual(offset, m.compounds[c].offset)
            self.assertEqual(deg, m.compounds[c].deg_per_lap)
            self.assertEqual(deg2, m.compounds[c].deg2)
        self.assertEqual(d["fuel"], m.fuel_per_lap)
        self.assertEqual(d["start"], self.sim.start_loss.seconds)
        self.assertEqual(d["pit"]["inLap"], self.sim.pit_loss.in_lap)
        self.assertEqual(d["pit"]["outLap"], self.sim.pit_loss.out_lap)

    def test_self_check_totals_are_the_simulator(self):
        n = 0
        for d in json.loads(data_block(render_page(self.data)))["drivers"]:
            for compounds, pits, ages, total in d["checks"]:
                s = Strategy(compounds, pits, ages)
                want = self.sim.simulate(d["n"], s, laps=d["laps"]).total_time
                self.assertEqual(total, want)
                n += 1
        self.assertGreater(n, 50)

    def test_check_cases_cover_the_page(self):
        stops, compounds, used = set(), set(), False
        for d in self.data["drivers"]:
            self.assertEqual(d["checks"][0][:3], d["real"])
            self.assertEqual(d["checks"][1][:3], d["best"])
            for c, p, a, _ in d["checks"]:
                stops.add(len(p))
                compounds.update(c)
                used = used or any(a)
        self.assertEqual(stops, {0, 1, 2, 3})
        self.assertEqual(compounds, {"SOFT", "MEDIUM", "HARD"})
        self.assertTrue(used)

    def test_real_and_best(self):
        d1 = self.data["drivers"][0]
        real = real_strategy(self.race, 1)
        self.assertEqual(d1["real"], [list(real.compounds), list(real.pit_laps),
                                      list(real.start_ages)])
        best = optimize(self.sim, 1, Limits()).best.strategy
        self.assertEqual(d1["best"][:2], [list(best.compounds), list(best.pit_laps)])
        laps = [lap["lap_duration"] for lap in self.race.laps if lap["driver_number"] == 1]
        self.assertAlmostEqual(d1["realTotal"], sum(laps))

    def test_seeded(self):
        again = build_page_data(self.race, self.model, self.sim)
        self.assertEqual(again, self.data)

    def test_lapped_driver_note(self):
        race = named(make_race(standard_plans()))
        race.session_result[3]["number_of_laps"] = 38
        data = build_page_data(race, fit_tyre_model(race))
        d4 = data["drivers"][3]
        self.assertEqual(d4["laps"], 38)
        self.assertTrue(any("completed 38 of 40 laps" in n for n in d4["notes"]))
        for c, p, a, _ in d4["checks"]:
            self.assertTrue(all(1 <= lap <= 37 for lap in p))

    def test_sample_strategies(self):
        import random
        out = sample_strategies(random.Random(3), 10, ["MEDIUM", "HARD"], per_stops=3)
        self.assertEqual(sorted({len(s.pit_laps) for s in out}), [0, 1, 2, 3])
        for s in out:
            s.check_laps(10)


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = test_race()
        cls.data = build_page_data(cls.race, fit_tyre_model(cls.race))
        cls.page = render_page(cls.data)

    def test_parts(self):
        page = self.page
        self.assertTrue(page.startswith("<!DOCTYPE html>"))
        for part in ('id="driver"', 'id="stops"', 'id="reset"', 'id="best"', 'id="stints"',
                     'id="verdict"', 'id="numbers"', 'id="chart"', 'id="stint-tables"',
                     'id="selfcheck"', "Reset to real", "Model's best", "What this is",
                     "no traffic, safety cars or rivals", "inside the model's error",
                     "Unofficial fan project", "CC BY-NC-SA 4.0", "non-commercial",
                     "Drivers left out", "D12: did not finish", "Self-check: not run",
                     'name="viewport"', "prefers-color-scheme: dark"):
            self.assertIn(part, page)
        for label in ('<label for="driver">', '<label for="stops">'):
            self.assertIn(label, page)

    def test_weather_inputs(self):
        from f1sim.weather import MEASURED_WEAR_PCT, MEASURED_WEAR_RACES
        page = self.page
        for part in ('<label for="temp">', 'id="temp" value="0"', 'min="-30" max="30"',
                     '<label for="wear">', f'id="wear" value="{MEASURED_WEAR_PCT:g}"',
                     'min="-100" max="100"', 'id="weather-line"', "Weather what-if",
                     "The track temperature change is your setting",
                     f"measured across {MEASURED_WEAR_RACES} races", "95 % range",
                     "You can change it", "no track temperature readings"):  # no weather here
            self.assertIn(part, page)
        for gone in ("(assumed)", "you choose it", "cannot measure", "your guess", "ASSUMED"):
            self.assertNotIn(gone, page)

    def test_nothing_external(self):
        low = self.page.lower()
        for banned in ("http://", "https://", "<link", "@import", "url(", "<iframe",
                       "fetch(", "xmlhttprequest", "<img"):
            self.assertNotIn(banned, low)
        # The data block holds the hostile test name as inert JSON text (no '<'
        # in it, see test_hostile_name_cannot_break_out); look at the markup.
        markup = low.replace(data_block(self.page).lower(), "")
        self.assertIsNone(re.search(r"\b(src|href|action)\s*=", markup))
        self.assertIn("default-src 'none'", self.page)

    def test_csp_hashes_match_the_inline_code(self):
        csp = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', self.page)
        policy = csp.group(1).replace("&#x27;", "'")
        scripts = re.findall(r"<script>(.*?)</script>", self.page, re.S)
        styles = re.findall(r"<style>(.*?)</style>", self.page, re.S)
        self.assertEqual((len(scripts), len(styles)), (1, 1))
        for kind, body in (("script-src", scripts[0]), ("style-src", styles[0])):
            digest = base64.b64encode(hashlib.sha256(body.encode("utf-8")).digest()).decode()
            self.assertIn(f"{kind} 'sha256-{digest}'", policy)
        self.assertNotIn("unsafe-inline", policy)
        self.assertNotIn("<!--", scripts[0])
        self.assertNotIn(" style=", self.page)       # blocked by the policy
        self.assertNotIn("innerHTML", scripts[0])

    def test_hostile_name_cannot_break_out(self):
        page = self.page
        self.assertEqual(page.count("</script>"), 2)    # the data block and the code
        self.assertEqual(page.lower().count("<script"), 2)
        self.assertNotIn("<img", page)
        self.assertNotIn(" ", page)
        self.assertNotIn(" ", page)
        block = data_block(page)
        for ch in "<>&":
            self.assertNotIn(ch, block)
        self.assertEqual(json.loads(block)["drivers"][0]["name"], HOSTILE)
        self.assertIn("&lt;b&gt;Test&lt;/b&gt;land", page)
        self.assertNotIn("<b>Test", page)

    def test_hostile_skipped_reason_escaped(self):
        data = dict(self.data, skipped=[["<x>", "a </script> reason & more"]])
        page = render_page(data)
        self.assertIn("&lt;x&gt;: a &lt;/script&gt; reason &amp; more", page)

    def test_embed_json(self):
        value = {"a": "</script><!--  &", "b": [1.5, None, True]}
        text = embed_json(value)
        self.assertTrue(text.isascii())
        for ch in "<>&":
            self.assertNotIn(ch, text)
        self.assertEqual(json.loads(text), value)
        with self.assertRaises(ValueError):
            embed_json({"x": float("nan")})

    def test_floats_round_trip_exactly(self):
        back = json.loads(data_block(self.page))
        self.assertEqual(back, json.loads(json.dumps(self.data)))
        self.assertEqual(back["drivers"][0]["pace"], self.data["drivers"][0]["pace"])

    def test_write_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "page.html"
            write_page(self.page, path)
            self.assertNotIn(b"\r\n", path.read_bytes())
            path.write_text("mine", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_page(self.page, path)
            self.assertEqual(path.read_text(encoding="utf-8"), "mine")
            write_page(self.page, path, force=True)
            self.assertIn("f1-data", path.read_text(encoding="utf-8"))


class CommandLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = test_race()

    def run_main(self, argv, race=None, error=None, track=ValueError("no <positions>")):
        out, err = io.StringIO(), io.StringIO()
        kwargs = {"side_effect": error} if error else {"return_value": race or self.race}
        with mock.patch("f1sim.web.load_race", **kwargs), \
                mock.patch("f1sim.web.build_track", side_effect=track), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue() + err.getvalue()

    def test_nothing_written_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("f1sim.web.write_page") as write:
                code, text = self.run_main(["2024", "Testland"])
            self.assertEqual(code, 0)
            write.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertIn("Nothing written", text)
        self.assertIn("D11:", text)
        text.encode("ascii")

    def test_write_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "out.html")
            code, text = self.run_main(["2024", "Testland", "--html", path])
            self.assertEqual(code, 0, text)
            self.assertIn("Wrote", text)
            self.assertIn("do not commit it", text)
            first = Path(path).read_text(encoding="utf-8")
            Path(path).write_text("mine", encoding="utf-8")
            code, text = self.run_main(["2024", "Testland", "--html", path])
            self.assertEqual(code, 1)
            self.assertIn("already exists; add --force", text)
            self.assertNotIn("Strategy page", text)      # refused before any work
            self.assertEqual(Path(path).read_text(encoding="utf-8"), "mine")
            code, _ = self.run_main(["2024", "Testland", "--html", path, "--force"])
            self.assertEqual(code, 0)
            self.assertEqual(Path(path).read_text(encoding="utf-8"), first)

    def test_track_view(self):
        """No car positions, no connection, or --no-track: the page is made without it."""
        for error, extra, want in ((ValueError("no <positions>"), [], "no <positions>"),
                                   (OpenF1Error("offline"), [], "offline"),
                                   (AssertionError("not asked for"), ["--no-track"], "--no-track")):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "out.html"
                code, text = self.run_main(["2024", "Testland", "--html", str(path), *extra],
                                           track=error)
                self.assertEqual(code, 0, text)
                self.assertIn("track view: not available", text)
                self.assertIn(want, text)
                page = path.read_text(encoding="utf-8")
                self.assertIn("Not available for this race", page)
                self.assertNotIn("no <positions>", page)

    def test_usage_errors(self):
        for argv in ([], ["2024"], ["year", "Monza"], ["2024", "Monza", "--bogus"]):
            code, text = self.run_main(argv)
            self.assertEqual(code, 2, msg=argv)
            self.assertIn("usage", text.lower())

    def test_failures(self):
        code, text = self.run_main(["2024", "Nowhere"], error=OpenF1Error("No race found"))
        self.assertEqual(code, 1)
        self.assertIn("No race found", text)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "missing" / "out.html")
            code, text = self.run_main(["2024", "Testland", "--html", path])
            self.assertEqual(code, 1)
            self.assertNotIn("Traceback", text)

    def test_no_driver_to_show(self):
        race = test_race()
        for r in race.session_result:
            r.update(position=None, dnf=True)
        code, text = self.run_main(["2024", "Testland", "--html", "unused.html"], race=race)
        self.assertEqual(code, 1)
        self.assertIn("No driver can be simulated", text)
        self.assertFalse(Path("unused.html").exists())

    def test_a_wet_race_gets_the_wet_page(self):
        """One wet race, as in the season page: the wet-race model runs it."""
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "wet.html")
            code, text = self.run_main(["2024", "Testland", "--html", path], race=wet_race())
            self.assertEqual(code, 0, text)
            self.assertIn("Wet race page", text)
            page = Path(path).read_text(encoding="utf-8")
        data = json.loads(re.search(r'id="f1-data">(.*?)</script>', page, re.S).group(1))
        self.assertEqual(data["kind"], "wet")

    def test_only_a_wet_race_has_a_grey_sky(self):
        """The grey of a circuit's wet 2024 race is not its dry races' sky."""
        dry, wet = test_race(), wet_race()
        for race in (dry, wet):
            race.session["circuit_short_name"] = "Silverstone"
        self.assertEqual(build_page_data(dry, fit_tyre_model(dry))["setting"]["overcast"], 0)
        self.assertGreater(build_wet_page_data(wet)["setting"]["overcast"], 0.5)


if __name__ == "__main__":
    unittest.main()
