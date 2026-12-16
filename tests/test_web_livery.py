"""Offline tests for f1sim.web_livery: team names, the embedded data, the optional logo
files and that none of them is ever in git. How it looks is checked by eye in a browser."""

import base64
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from f1sim.tyres import fit_tyre_model
from f1sim.web import build_page_data, render_page
from f1sim.web_livery import LIVERY_JS, MAX_LOGO, TEAMS, livery_data, load_logos, team_key
from f1sim.web_track import TRACK_JS
from tests.test_web import HOSTILE, data_block, test_race

REPO = Path(__file__).resolve().parent.parent
PNG = b"\x89PNG\r\n\x1a\n" + b"not really a picture"
WEBP = b"RIFF\x00\x00\x00\x00WEBPVP8L"
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path fill="url(#a)" d="M0 0"/></svg>'

# every team name in OpenF1's races from 2023 to 2026
NAMES = {
    "Red Bull Racing": "red_bull", "Ferrari": "ferrari", "Mercedes": "mercedes",
    "McLaren": "mclaren", "Aston Martin": "aston_martin", "Alpine": "alpine",
    "Williams": "williams", "Haas F1 Team": "haas", "AlphaTauri": "alphatauri", "RB": "rb",
    "Racing Bulls": "racing_bulls", "Alfa Romeo": "alfa_romeo", "Kick Sauber": "sauber",
    "Audi": "audi", "Cadillac": "cadillac"}


def race_with(teams):
    """The test race, with (team_name, team_colour) for drivers 1, 2, ..."""
    race = test_race()
    for d, (name, colour) in zip(race.drivers, teams):
        d["team_name"], d["team_colour"] = name, colour
    return race


class Teams(unittest.TestCase):
    def test_every_team_has_its_look(self):
        for name, key in NAMES.items():
            self.assertEqual(team_key(name), key)
        self.assertEqual(set(NAMES.values()), set(TEAMS))

    def test_unknown_teams(self):
        for name in (None, "", "Andretti", "Herb Racing", "Carbon GP"):
            self.assertEqual(team_key(name), "")
        self.assertEqual(team_key("  alpha-tauri "), "alphatauri")

    def test_colours_are_colours(self):
        for key, (_, label, seasons) in TEAMS.items():
            self.assertTrue(label.isascii() and label.isupper())
            self.assertIn(2023, seasons)        # so every season has a look
            for paints in seasons.values():
                self.assertEqual(len(paints), 5, key)
                for n, c in enumerate(paints):
                    if n < 3 or c is not None:
                        self.assertRegex(c, r"^[0-9a-f]{6}$")

    def test_script_is_in_the_page_script(self):
        self.assertNotIn("/*TEAMS*/", LIVERY_JS)
        self.assertNotIn("/*LIVERY*/", TRACK_JS)
        self.assertIn(LIVERY_JS.lstrip("\n"), TRACK_JS)
        table = re.search(r"var TK_TEAMS = (\{.*\});", LIVERY_JS).group(1)
        self.assertEqual(list(json.loads(table)), list(TEAMS))       # the order decides
        self.assertNotIn("</", LIVERY_JS)


class Data(unittest.TestCase):
    def test_drivers(self):
        race = race_with([("Ferrari", "E8002D"), ("RB", "#6692ff"), (None, None),
                          (HOSTILE, "javascript:"), ("Haas F1 Team", "fff")])
        race.session["year"] = 2024
        got = livery_data(race)
        self.assertEqual(set(got), {"year", "drivers", "logos"})
        self.assertEqual((got["year"], got["logos"]), (2024, {}))
        self.assertEqual(len(got["drivers"]), len(race.drivers))
        for d in got["drivers"]:
            self.assertEqual(set(d), {"n", "code", "name", "team", "colour"})
        self.assertEqual([d["team"] for d in got["drivers"][:5]],
                         ["Ferrari", "RB", "", HOSTILE, "Haas F1 Team"])
        self.assertEqual([d["colour"] for d in got["drivers"][:5]],
                         ["e8002d", "6692ff", "", "", ""])

    def test_missing_values(self):
        race = test_race()
        race.session.pop("year", None)
        race.drivers = [{"driver_number": 7}, {"driver_number": 7, "name_acronym": "TWO"}, {},
                        {"driver_number": 8, "name_acronym": None, "team_name": None}]
        got = livery_data(race)
        self.assertIsNone(got["year"])
        self.assertEqual(got["drivers"], [
            {"n": n, "code": "", "name": "", "team": "", "colour": ""} for n in (7, 8)])

    def test_page_escapes_a_team_name(self):
        race = race_with([(HOSTILE, None)])
        page = render_page(build_page_data(race, fit_tyre_model(race)))
        self.assertNotIn(HOSTILE, page)
        self.assertEqual(json.loads(data_block(page))["livery"]["drivers"][0]["team"], HOSTILE)


class Logos(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def put(self, name, raw):
        (self.folder / name).write_bytes(raw)

    def test_no_folder_or_files(self):
        self.assertEqual(load_logos(["ferrari"], self.folder / "missing"), {})
        self.assertEqual(load_logos(["ferrari", ""], self.folder), {})

    def test_found_by_name(self):
        self.put("ferrari.webp", WEBP)
        self.put("haas.png", PNG)
        self.put("haas_word.svg", SVG)
        self.put("audi.svg", SVG)
        self.put("pirelli.svg", SVG)
        got = load_logos(["haas", "ferrari", "williams"], self.folder)
        self.assertEqual(list(got), ["ferrari", "haas", "haas_word"])
        self.assertEqual(got["haas"],
                         "data:image/png;base64," + base64.b64encode(PNG).decode())
        self.assertTrue(got["haas_word"].startswith("data:image/svg+xml;base64,"))

    def test_only_pictures(self):
        self.put("ferrari.png", b"<html>")
        self.put("haas.webp", PNG)
        self.put("audi.svg", b"plain text")
        self.put("alpine.png", PNG + b"x" * MAX_LOGO)
        for n, bad in enumerate((
                b"<script>alert(1)</script>", b'<path onload="alert(1)"/>',
                b'<image href="https://example.org/a.png"/>', b"<foreignObject/>",
                b'<use xlink:href="other.svg#a"/>', b'<a href="javascript:alert(1)"/>',
                b'<path style="fill:url(http://example.org/a)"/>',
                b"<style>@import 'a.css';</style>")):
            key = list(TEAMS)[n]
            self.put(key + "_word.svg", b"<svg>" + bad + b"</svg>")
        self.assertEqual(load_logos(TEAMS, self.folder), {})

    def test_a_broken_file_does_not_hide_a_good_one(self):
        self.put("ferrari.webp", b"")
        self.put("ferrari.svg", SVG)
        self.assertIn("svg", load_logos(["ferrari"], self.folder)["ferrari"])

    def test_page_with_and_without(self):
        self.put("ferrari.svg", SVG)
        race = race_with([("Ferrari", "E8002D")])
        model = fit_tyre_model(race)
        self.assertEqual(build_page_data(race, model, track=None, logos=self.folder)
                         ["livery"]["logos"], {})      # no track view, so no use for them
        self.assertIn("ferrari", livery_data(race, self.folder)["logos"])
        page = render_page(build_page_data(race, model))
        policy = re.search(r'Content-Security-Policy" content="([^"]+)"', page).group(1)
        self.assertIn("default-src 'none'", policy)
        self.assertIn("img-src data:;", policy)        # pictures inside the page, nothing else
        self.assertNotRegex(policy, r"http|\*|unsafe")


_SCRIPT = """
%s
var out = {};
out.m23 = tkTeam("Mercedes", "00d2be", 2023); out.m24 = tkTeam("Mercedes", "00d2be", 2024);
out.mNew = tkTeam("Mercedes", "00d2be", null); out.mOld = tkTeam("Mercedes-AMG", "00d2be", 2019);
out.unknown = tkTeam("Herb Racing", "ff0000", 2024); out.none = tkTeam("", "", 2024);
out.alpine = tkTeam("Alpine F1 Team", "2293d1", 2024); out.pink = tkTeam("Alpine", "ff87bc", 2024);
var livery = tkLivery({year: 2024, logos: {}, drivers: [
  {n: 16, code: "LEC", name: "Charles Leclerc", team: "Ferrari", colour: "e8002d"},
  {n: 44, code: "HAM", name: "Lewis Hamilton", team: "Mercedes", colour: "27f4d2"},
  {n: 99, code: "HRB", name: "Herb", team: "Herb Racing", colour: "33cc33"}]}, {mine: [0.95, 0.3, 0.05], real: [0.07, 0.38, 0.92]});
out.mine = livery.dress({}, 16, "mine"); out.real = livery.dress({}, 44, "real"); out.plain = livery.dress({}, 16);
out.other = livery.dress({}, 99); out.nobody = livery.dress({}, 7);
out.teams = livery.teams.map(function (t) { return [t.key, t.name, t.car.n, t.car.paint]; });
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Script(unittest.TestCase):
    """The page's own livery JavaScript, run with node: the season, the two main cars, the rest."""

    @classmethod
    def setUpClass(cls):
        from tests.test_web_traffic import run_node
        cls.o = json.loads(run_node(_SCRIPT % LIVERY_JS))

    def hexes(self, key, year):
        return [None if c is None else [int(c[i:i + 2], 16) / 255 for i in (0, 2, 4)] for c in TEAMS[key][2][year]]

    def close(self, a, b):
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertAlmostEqual(x, y, places=6)

    def test_the_season_decides_the_look(self):
        o = self.o
        self.close(o["m23"]["main"], self.hexes("mercedes", 2023)[0])
        self.close(o["m24"]["main"], self.hexes("mercedes", 2024)[0])
        self.assertNotEqual(o["m23"]["main"], o["m24"]["main"])
        self.assertEqual(o["mNew"]["main"], o["m24"]["main"])       # no year: the newest
        self.assertEqual(o["mOld"]["main"], o["m23"]["main"])       # before the first: the first
        self.assertEqual((o["m24"]["key"], o["m24"]["label"]), ("mercedes", "MERCEDES"))

    def test_an_unknown_team_gets_its_colour_toned_down(self):
        u = self.o["unknown"]
        self.assertEqual((u["key"], u["label"]), ("", "HERB RACING"))
        self.assertEqual(u["dot"], [1, 0, 0])                          # the map keeps the data's colour
        self.assertLess(max(u["main"]), 0.87)
        self.assertGreater(min(u["main"]), 0.03)
        self.assertGreater(u["main"][0], 3 * u["main"][1])           # still red
        self.assertEqual(len(self.o["none"]["main"]), 3)

    def test_alpine_pink(self):
        self.close(self.o["alpine"]["main"], self.hexes("alpine", 2023)[0])
        self.close(self.o["pink"]["main"], [0xe2 / 255, 0x7a / 255, 0xac / 255])

    def test_the_two_main_cars(self):
        o = self.o
        self.assertEqual((o["mine"]["key"], o["mine"]["paint"], o["mine"]["code"], o["mine"]["n"]), ("mine", [0.95, 0.3, 0.05], "LEC", 16))
        self.assertEqual((o["real"]["key"], o["real"]["paint"], o["real"]["team"]), ("real", [0.07, 0.38, 0.92], "Mercedes"))
        self.assertTrue(o["mine"]["look"]["own"])
        self.assertEqual(o["mine"]["look"]["label"], "FERRARI")
        self.assertTrue(o["mine"]["livery"].startswith("mine."))

    def test_every_other_car_wears_its_team(self):
        o = self.o
        self.close(o["plain"]["paint"], self.hexes("ferrari", 2023)[0])
        self.assertEqual((o["plain"]["key"], o["plain"]["n"], o["plain"]["number"], o["plain"]["code"]), ("16", 16, 16, "LEC"))
        self.assertNotIn("own", o["plain"]["look"])
        self.assertEqual(o["other"]["code"], "HRB")
        self.assertEqual(o["other"]["look"]["key"], "")
        self.assertEqual((o["nobody"]["key"], o["nobody"]["code"], o["nobody"]["team"]), ("7", "", ""))
        self.assertEqual([t[:3] for t in o["teams"]],
                         [["team:Ferrari", "Ferrari", "16"], ["team:Mercedes", "Mercedes", "44"], ["team:Herb Racing", "Herb Racing", "99"]])


class NeverInGit(unittest.TestCase):
    def test_folder_is_ignored(self):
        lines = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("/logos/", lines)

    @unittest.skipUnless(shutil.which("git") and (REPO / ".git").exists(), "not a git checkout")
    def test_no_logo_is_tracked(self):
        def git(*args):
            return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True,
                                  text=True, timeout=30)
        self.assertEqual(git("ls-files", "logos").stdout, "")
        self.assertEqual(git("check-ignore", "logos/ferrari.svg").returncode, 0)


if __name__ == "__main__":
    unittest.main()
