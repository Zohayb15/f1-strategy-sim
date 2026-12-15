"""Offline tests for f1sim.track and the page's track view, on a made-up circuit.

The circuit is a circle with a hill; a fake client hands out positions as
OpenF1 does (4 a second, tenths of a metre). With node installed, the page's
own movement code runs here; the 3D picture itself is checked by eye.
"""

import json
import math
import os
import re
import shutil
import tempfile
import unittest
from datetime import datetime, timedelta

from f1sim.data import OpenF1Error
from f1sim.track import build_track, reference_laps
from f1sim.tyres import fit_tyre_model
from f1sim.web import build_page_data, render_page
from f1sim.web_track import TRACK_JS, track_section
from tests.test_compare import named
from tests.test_tyres import make_race, standard_plans
from tests.test_web_traffic import _HARNESS, run_node

RADIUS = 800.0
LANE = 20.0            # metres from the pit lane to the track
LENGTH = 2 * math.pi * RADIUS


def when(text):
    return datetime.fromisoformat(str(text).replace("Z", "+00:00")).replace(tzinfo=None)


class FakeClient:
    """Positions and speeds of cars driving the race's laps around the circle."""

    def __init__(self, race, silent=(), hide=None):
        self.race, self.silent, self.hide, self.calls = race, silent, hide, []
        self.pits = {(p["driver_number"], p["lap_number"]) for p in race.pit}

    def place(self, driver, t):
        for lap in self.race.laps:
            if lap["driver_number"] != driver:
                continue
            e, seconds = (t - when(lap["date_start"])).total_seconds(), lap["lap_duration"]
            if not 0 <= e < seconds:
                continue
            side, f = 0.0, e / seconds
            if (driver, lap["lap_number"]) in self.pits:          # into the lane 15 s before the line
                side = min(1.0, max(0.0, (e - (seconds - 15)) / 2))
            if (driver, lap["lap_number"] - 1) in self.pits:      # stands from 2 to 6 s, out by 14 s
                side = min(1.0, max(0.0, (14 - e) / 2))
                f = (e if e < 2 else max(2.0, e - 4)) / (seconds - 4)
            angle, r = 2 * math.pi * f, RADIUS - LANE * side
            return r * math.cos(angle) + 300, r * math.sin(angle) - 100, 50 + 10 * math.sin(angle)
        return None

    def get(self, endpoint, **q):
        self.calls.append(endpoint)
        driver, t, end = q["driver_number"], when(q["date>"]), when(q["date<"])
        rows = []
        while driver not in self.silent and t < end:
            p = self.place(driver, t)
            if p and not (self.hide and self.hide(t)):
                row = {"date": t.isoformat()}
                row.update({"speed": 200} if endpoint == "car_data"
                           else {k: round(v * 10) for k, v in zip("xyz", p)})
                rows.append(row)
            t += timedelta(seconds=0.25)
        return rows


def circle_race(**kwargs):
    return named(make_race(standard_plans(), **kwargs), {})


class BuildTrack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = circle_race()
        cls.track = build_track(cls.race, FakeClient(cls.race))

    def test_lap(self):
        t = self.track
        best = reference_laps(self.race)[0]
        self.assertEqual((t["seconds"], t["lapNumber"]), (best["lap_duration"], best["lap_number"]))
        self.assertEqual(len(t["lap"]), round(t["seconds"] / t["step"]) + 1)
        self.assertEqual(t["lap"][0][:3], t["lap"][-1][:3])
        self.assertAlmostEqual(t["length"], LENGTH, delta=LENGTH * 0.01)
        for x, y, h, speed in t["lap"]:
            self.assertAlmostEqual(math.hypot(x, y), RADIUS, delta=3)     # centred, in metres
            self.assertEqual(speed, 200)
        self.assertAlmostEqual(min(p[2] for p in t["lap"]), 0, delta=0.1)
        self.assertAlmostEqual(max(p[2] for p in t["lap"]), 20, delta=0.5)

    def test_pit_lane(self):
        pit = self.track["pit"]
        self.assertGreater(pit["entry"], 0.75)
        self.assertLess(pit["exit"], 0.2)
        self.assertEqual(pit["in"][-1], pit["out"][0])                     # split at the line
        self.assertAlmostEqual(math.hypot(*pit["out"][0][:2]), RADIUS - LANE, delta=3)
        for end in (pit["in"][0], pit["out"][-1]):                         # joins the track
            self.assertAlmostEqual(math.hypot(*end[:2]), RADIUS, delta=3)
        still = sum(math.dist(a, b) < 0.2 for a, b in zip(pit["out"], pit["out"][1:]))
        self.assertAlmostEqual(still * 0.2, 4, delta=0.8)                  # the stop itself

    def test_reference_lap_is_clean(self):
        stops = {(p["driver_number"], p["lap_number"]) for p in self.race.pit}
        for lap in reference_laps(self.race):
            key = (lap["driver_number"], lap["lap_number"])
            self.assertGreater(lap["lap_number"], 1)
            self.assertNotIn(key, stops)
            self.assertNotIn((key[0], key[1] - 1), stops)

    def test_next_driver_if_positions_are_missing(self):
        first = reference_laps(self.race)[0]["driver_number"]
        track = build_track(self.race, FakeClient(self.race, silent=(first,)))
        self.assertNotEqual(track["driver"], self.track["driver"])
        self.assertAlmostEqual(track["length"], LENGTH, delta=LENGTH * 0.01)

    def test_no_positions(self):
        client = FakeClient(self.race, silent=range(1, 30))
        with self.assertRaisesRegex(ValueError, "car positions"):
            build_track(self.race, client)
        self.assertLessEqual(len(client.calls), 3)

    def test_gap_in_the_lap(self):
        start = when(reference_laps(self.race)[0]["date_start"])
        hole = (start + timedelta(seconds=30), start + timedelta(seconds=35))
        with self.assertRaisesRegex(ValueError, "gap"):
            build_track(self.race, FakeClient(self.race, hide=lambda t: hole[0] < t < hole[1]), tries=1)

    def test_no_pit_stop(self):
        race = circle_race()
        race.pit.clear()
        self.assertIsNone(build_track(race, FakeClient(race))["pit"])


class Section(unittest.TestCase):
    def test_reason_is_escaped(self):
        html = track_section({"track": None, "trackNote": "<b>none</b>"})
        self.assertIn("Not available for this race: &lt;b&gt;none&lt;/b&gt;.", html)
        self.assertNotIn("canvas", html)

    def test_script_is_safe(self):
        for word in ("innerHTML", "fetch(", "Math.random", "eval(", "http"):
            self.assertNotIn(word, TRACK_JS)


# The movement code on its own: every lap runs from line to line without a jump.
_MOVES = r"""
const D = {track: %s};
%s
const row = (time, start, inLoss, outLoss) => ({time: time + start + inLoss + outLoss, base: time, start, inLoss, outLoss});
const rows = {plain: row(90, 0, 0, 0), start: row(90, 6, 0, 0), gain: row(90, -2, 0, 0), in: row(90, 0, 5, 0),
  out: row(90, 0, 0, 20), both: row(90, 0, 5, 20), startin: row(90, 6, 5, 0), free: row(90, 0, 0, 0)};
const out = {laps: {}};
for (const k in rows) {
  const r = rows[k]; let last = -1, jump = 0, back = 0, lane = 0, N = 4000;
  for (let i = 0; i <= N; i++) {
    const p = tkProgress(r, r.time * i / N);
    if (i) { jump = Math.max(jump, p.f - last); back = Math.max(back, last - p.f); }
    last = p.f; if (p.lane) lane += r.time / N;
  }
  out.laps[k] = {first: tkProgress(r, 0).f, last, jump, back, lane};
}
out.away = tkProgress(rows.start, 50).f;
const A = tkRun({laps: [rows.start, rows.plain, rows.in, rows.out, rows.plain]});
const B = tkRun({laps: [rows.start, rows.in, rows.out, rows.plain, rows.plain]});
out.gaps = [1, 96 + 45, 96 + 95, A.total + 50].map(t => tkGap(A, B, t));
out.same = tkGap(A, A, 200);
out.swap = tkGap(B, A, 96 + 95);
const line = tkLine(TK.lap, true, 4, 1, 6);
out.length = line.length;
const a = tkOn(line, 0.25), b = tkOn(line, tkBack(line, 0.25, 100));
out.back = a.s - b.s; out.wrap = tkBack(line, 0.001, 100);
if (TK.pit) {
  const lane = tkLine(TK.pit.in, false, 2, 2, 8); tkFit(lane, line, TK.pit.entry, true);
  const p = tkOn(lane, 0), q = tkOn(line, TK.pit.entry);
  out.join = Math.hypot(p.x - q.x, p.z - q.z, p.y - q.y);
}
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class TrackScript(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.race = circle_race()
        cls.track = build_track(cls.race, FakeClient(cls.race))

    def moves(self, track):
        pure = TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("/*TK-PURE-END*/")]
        return json.loads(run_node(_MOVES % (json.dumps(track), "var TK = D.track;\n" + pure)))

    def test_every_lap_runs_from_line_to_line(self):
        for track in (self.track, dict(self.track, pit=None)):
            for name, lap in self.moves(track)["laps"].items():
                with self.subTest(lap=name, pit=track["pit"] is not None):
                    self.assertAlmostEqual(lap["first"], 0)
                    self.assertAlmostEqual(lap["last"], 1)
                    self.assertLess(lap["jump"], 0.001)
                    self.assertLessEqual(lap["back"], 1e-12)
                    self.assertEqual(lap["lane"] > 0, bool(
                        track["pit"] and name in ("in", "out", "both", "startin")))

    def test_losses_and_gaps(self):
        got = self.moves(self.track)
        self.assertAlmostEqual(got["away"], (50 - 6) / 90)                 # the start costs its loss
        out_lap = 90 * self.track["pit"]["exit"] + 20
        self.assertAlmostEqual(got["laps"]["out"]["lane"], out_lap, delta=0.1)
        early, level, stopped, end = got["gaps"]
        self.assertAlmostEqual(early, 0, places=6)
        self.assertAlmostEqual(level, 0, places=6)                         # both still on the track
        self.assertAlmostEqual(stopped, -5, places=1)                      # the other lost its in-lap's 5 s
        self.assertAlmostEqual(got["swap"], 5, places=1)
        self.assertAlmostEqual(end, 0)                                     # the same stops, all told
        self.assertAlmostEqual(got["same"], 0, places=6)

    def test_line(self):
        got = self.moves(self.track)
        self.assertAlmostEqual(got["length"], LENGTH, delta=LENGTH * 0.01)
        self.assertAlmostEqual(got["back"], 100, delta=0.1)
        self.assertGreater(got["wrap"], 0.97)                              # back over the line
        self.assertLess(got["join"], 1.0)

    def test_page_shows_the_strategy(self):
        """The whole page with the map view (the stand-in has no WebGL)."""
        harness = _HARNESS.replace("setAttribute() {}", """setAttribute() {}, clientWidth: 600, clientHeight: 400,
    get childNodes() { return this.children; }, getContext: kind => kind === "2d" ? ctx : null""", 1)
        harness = harness.replace("const byId = {};", """const byId = {};
const ctx = new Proxy({}, {get: () => () => ({width: 10}), set: () => true});""", 1)
        harness = harness.replace("global.window = {", "global.window = {requestAnimationFrame: f => setTimeout(f, 1),", 1)
        harness = harness.replace("const out = {", """const out = {mine: text("tk-mine"), real: text("tk-real"),
      gap: text("tk-gap"), jumps: items("tk-jumps"), view: N("tk-view").value,""", 1)
        self.assertIn("jumps", harness)
        data = build_page_data(self.race, fit_tyre_model(self.race), track=self.track)
        with tempfile.TemporaryDirectory() as tmp:
            html = os.path.join(tmp, "page.html")
            with open(html, "w", encoding="utf-8") as fh:
                fh.write(render_page(data))
            got = json.loads(run_node(harness, html, "#driver=D01&s=M-17-H").strip().splitlines()[-1])
        self.assertEqual(got["view"], "map")
        self.assertIn("Lap 1 of 40", got["mine"])
        self.assertIn("MEDIUM, 0 laps old", got["mine"])
        self.assertEqual(got["gap"], "Level")
        real = [f"Real stop, lap {p['lap_number']}" for p in self.race.pit if p["driver_number"] == 1]
        self.assertEqual(got["jumps"], ["Jump to", "Start", "Your stop, lap 17"] + real + ["Finish"])
        self.assertEqual(got["check"], "check ok", got["text"])


if __name__ == "__main__":
    unittest.main()
