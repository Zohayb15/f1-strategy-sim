"""Offline tests for f1sim.web_season: one page with every race, on synthetic races.

The small script that opens a race runs here in node, with a pretend page around it.
"""

import base64
import gzip
import json
import re
import shutil
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from f1sim import web_season
from f1sim.data import OpenF1Error
from f1sim.web import _csp_hash, main
from f1sim.web_season import build_season, race_key, race_label, render_season, season_script
from tests.test_track import FakeClient, circle_race, run_node
from tests.test_web import HOSTILE

LOGO = "data:image/png;base64,AAAA"


def session(place, country, day, **more):
    return {"location": place, "country_name": country, "date_start": f"2024-{day}T13:00:00+00:00", **more}


class Client:
    def __init__(self, sessions):
        self.sessions = sessions

    def get(self, endpoint, **params):
        assert endpoint == "sessions" and params == {"year": 2024, "session_name": "Race"}
        return self.sessions


def season():
    """Five races: two dry ones that work (one without a track), a wet one that the wet-race
    model runs, a wet one it cannot run (no lap times) and one that OpenF1 has no laps for."""
    sessions = [session("São Paulo", "Brazil", "11-03"), session("Monza", "Italy", "09-01"),
                session("Mexico City", "Mexico", "10-27"), session("Lost", HOSTILE, "12-01"),
                session("Spa", "Belgium", "11-17"), session("Off", "Nowhere", "12-02", is_cancelled=True)]
    said = []

    def load(year, place, client):
        if place == "Lost":
            raise OpenF1Error("no laps of " + HOSTILE)
        race = circle_race()
        race.session.update(location=place)
        if place in ("São Paulo", "Spa"):
            for s in race.stints:
                s["compound"] = "INTERMEDIATE"
        if place == "Spa":
            for lap in race.laps:
                lap["lap_duration"] = None
        return race

    def track(race, client):
        if race.session["location"] in ("Mexico City", "Spa"):
            raise ValueError("no clean timed lap")
        return BUILD(race, FakeClient(race))

    BUILD = web_season.build_track
    with mock.patch.object(web_season, "load_race", load), mock.patch.object(web_season, "build_track", track):
        races = build_season(2024, Client(sessions), say=said.append)
    return races, said


class Season(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.races, cls.said = season()
        for r in cls.races:
            if r["data"]:
                r["data"]["livery"]["logos"] = {"team": LOGO}
        cls.page = render_season(2024, cls.races)
        cls.blocks = {k: json.loads(gzip.decompress(base64.b64decode(b))) for k, b in
                      re.findall(r'<script type="text/plain" data-race="([^"]+)">([^<]+)</script>', cls.page)}

    def test_names(self):
        self.assertEqual(race_key("São Paulo"), "sao-paulo")
        self.assertEqual(race_key("Spa-Francorchamps"), "spa-francorchamps")
        self.assertEqual(race_label({"location": "Monaco", "country_name": "Monaco"}), "Monaco")
        self.assertEqual(race_label({"location": "Monza", "country_name": "Italy"}), "Monza, Italy")

    def test_races_in_calendar_order(self):
        self.assertEqual([r["key"] for r in self.races], ["monza", "mexico-city", "sao-paulo", "spa", "lost"])
        self.assertEqual([bool(r["data"]) for r in self.races], [True, True, True, False, False])
        self.assertTrue(self.races[0]["data"]["track"])
        self.assertIsNone(self.races[1]["data"]["track"])
        self.assertEqual([r["data"].get("kind") for r in self.races[:3]], [None, None, "wet"])
        self.assertTrue(self.races[2]["data"]["track"])                 # a wet race gets the track view too
        self.assertEqual(self.races[3]["why"], "a wet race, and the wet-race model cannot simulate it "
                                                "(Spa 2024: no clean laps to measure the track from)")
        self.assertIn("no laps", self.races[4]["why"])
        self.assertEqual(len(self.said), 5)
        self.assertIn("track view", self.said[0])
        self.assertIn("no clean timed lap", self.said[1])
        self.assertIn("(wet), track view", self.said[2])
        self.assertIn("left out", self.said[3])
        for r in self.races[:2]:                                        # dry data as before: nothing wet in it
            self.assertFalse({"kind", "wet", "hold", "ghosts"} & set(r["data"]))

    def test_no_races(self):
        with self.assertRaises(LookupError):
            build_season(2024, Client([]))
        with self.assertRaises(ValueError):
            render_season(2024, [r for r in self.races if not r["data"]])

    def test_each_race_is_packed_once(self):
        self.assertEqual(list(self.blocks), ["monza", "mexico-city", "sao-paulo"])
        for key, block in self.blocks.items():
            self.assertIn('id="selfcheck"', block["html"])
            self.assertIn(f'<option value="{key}" selected>', block["html"])
            self.assertEqual(block["data"]["livery"]["logos"], ["team"])
        self.assertEqual(self.page.count(LOGO), 1)                      # the logos once, for all of them
        self.assertEqual(len(re.findall(r'data-file="car\.tkm"', self.page)), 1)
        self.assertEqual(self.races[0]["data"]["livery"]["logos"], {"team": LOGO})      # its own data is untouched

    def test_menu_shows_what_is_not_here(self):
        html = self.blocks["monza"]["html"]
        self.assertIn('<option value="sao-paulo">São Paulo, Brazil (wet)</option>', html)
        self.assertIn('<option value="spa" disabled>Spa, Belgium (not here)</option>', html)
        self.assertIn("Spa, Belgium: a wet race, and the wet-race model cannot simulate it", html)
        self.assertNotIn("<img", html)
        self.assertNotIn("<img", self.page)

    def test_a_wet_race_on_the_same_script(self):
        wet, dry = self.blocks["sao-paulo"], self.blocks["monza"]
        self.assertEqual(wet["data"]["kind"], "wet")
        for k in ("rain", "wet"):                                       # one picture number per lap, 0 to 1
            self.assertEqual(len(wet["data"]["wet"][k]), wet["data"]["raceLaps"])
            self.assertTrue(all(0 <= x <= 1 for x in wet["data"]["wet"][k]))
        self.assertIn('<option value="sao-paulo" selected>São Paulo, Brazil (wet)</option>', wet["html"])
        self.assertIn('id="strip-msg"', wet["html"])                    # the wet layout, with the track view
        self.assertIn('id="tk-gl"', wet["html"])
        self.assertIn("each car runs alone", wet["html"])                # In traffic: off, and why
        self.assertNotIn('id="strip-msg"', dry["html"])
        self.assertEqual(self.page.count("<script>"), 1)                 # one script for both kinds
        self.assertEqual(self.page.count("function wtUpdate("), 1)

    def test_policy_allows_only_its_script(self):
        js = season_script()
        self.assertIn(f"script-src {_csp_hash(js)};", self.page)
        self.assertEqual(self.page.count(f"<script>{js}</script>"), 1)
        self.assertEqual(self.page.count("<script>"), 1)
        self.assertNotIn("</script", js)
        self.assertNotRegex(js, r"\bfetch\(|XMLHttpRequest|eval\(|Math\.random")

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_opening_a_race(self):
        got = json.loads(run_node(_OPEN % json.dumps({
            "boot": web_season._BOOT, "logos": {"team": LOGO, "other": "x"},
            "blocks": dict(re.findall(r'data-race="([^"]+)">([^<]+)<', self.page))})))
        self.assertEqual(got["first"], {"race": "monza", "logos": {"team": LOGO}, "view": "chase", "reloads": 0, "pages": 1})
        self.assertEqual(got["named"]["race"], "mexico-city")
        self.assertEqual(got["unknown"]["race"], "monza")
        self.assertEqual(got["proto"]["race"], "monza")
        self.assertEqual(got["picked"], {"hash": "race=mexico-city", "reloads": 1, "kept": "tv"})
        self.assertEqual(got["after"]["view"], "tv")
        self.assertEqual(got["same"], 0)                                # a new strategy of the same race loads nothing
        self.assertIn("too old", got["old"])


# A pretend page: just what the opening script touches
_OPEN = r"""
const I = %s;
async function load(hash, store, old) {
  const on = {}, boxes = {}, got = {pages: 0, reloads: 0}, handlers = [];
  const box = (id, values) => boxes[id] = {id, value: values[0], options: values.map(v => ({value: v})), on: {}, dispatchEvent() { got.told = true; }, addEventListener(k, f) { this.on[k] = f; }};
  const main = {innerHTML: "", kids: [], appendChild(k) { this.kids.push(k.textContent); }};
  const scripts = Object.keys(I.blocks).map(k => ({textContent: I.blocks[k], getAttribute: () => k}));
  const document = {querySelector: () => main, querySelectorAll: () => scripts, createElement: () => ({}), title: "",
    getElementById: id => id === "f1-logos" ? {textContent: JSON.stringify(I.logos)} : boxes[id] || null};
  const window = {location: {hash, reload() { got.reloads++; }}, atob, Response, DecompressionStream: old ? undefined : DecompressionStream,
    sessionStorage: {getItem: k => k in store ? store[k] : null, setItem: (k, v) => { store[k] = v; }}, addEventListener(k, f) { handlers.push(f); }};
  class Event { constructor(k) { this.type = k; } }
  let RACE = null;
  function page() { got.pages++; got.race = RACE.key; got.logos = RACE.livery.logos; box("tk-view", ["chase", "tv"]); box("tk-follow", ["mine", "real"]); box("race", ["monza"]); }
  eval(I.boot);
  for (let i = 0; i < 200 && !got.pages && !main.kids.length; i++) await new Promise(r => setTimeout(r, 5));
  await new Promise(r => setTimeout(r, 5));
  return {got, boxes, main, window, handlers, see: () => ({race: got.race, logos: got.logos, view: boxes["tk-view"].value, reloads: got.reloads, pages: got.pages})};
}
(async () => {
  const out = {}, store = {};
  let p = await load("", store); out.first = p.see();
  out.named = (await load("#race=Mexico-City&driver=D1", {})).see();
  out.unknown = (await load("#race=atlantis", {})).see();
  out.proto = (await load("#race=constructor", {})).see();
  p.boxes["tk-view"].value = "tv"; p.boxes.race.value = "mexico-city"; p.boxes.race.on.change.call(p.boxes.race);
  const hash = p.window.location.hash; p.window.location.hash = "#" + hash; p.handlers.forEach(f => f());
  out.picked = {hash, reloads: p.got.reloads, kept: store["f1-tk-view"]};
  p = await load("#race=mexico-city", store); out.after = p.see();
  p.window.location.hash = "#race=mexico-city&driver=D2&s=M-20-H"; p.handlers.forEach(f => f()); out.same = p.got.reloads;
  out.old = (await load("", {}, true)).main.kids.join(" ");
  console.log(JSON.stringify(out));
})();
"""


class CommandLine(unittest.TestCase):
    def run_main(self, *args):
        out, err = StringIO(), StringIO()
        with mock.patch.object(web_season, "build_season", lambda year, client, track, logos, say: RACES), \
                redirect_stdout(out), redirect_stderr(err):
            code = main(list(args))
        return code, out.getvalue(), err.getvalue()

    @classmethod
    def setUpClass(cls):
        global RACES
        RACES = season()[0]

    def test_write(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "2024.html"
            code, out, _ = self.run_main("2024", "all", "--html", str(path))
            self.assertEqual(code, 0)
            self.assertIn("do not commit it", out)
            self.assertIn("Try a strategy: 2024", path.read_text(encoding="utf-8"))
            self.assertNotEqual(self.run_main("2024", "all", "--html", str(path))[0], 0)      # not over a file

    def test_nothing_written_by_default(self):
        code, out, _ = self.run_main("2024", "ALL")
        self.assertEqual(code, 0)
        self.assertIn("Nothing written", out)


if __name__ == "__main__":
    unittest.main()
