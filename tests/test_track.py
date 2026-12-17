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
from f1sim.track import APART, _apart, build_track, reference_laps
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

    def speed(self, driver, t):
        return 200

    def get(self, endpoint, **q):
        self.calls.append(endpoint)
        driver, t, end = q["driver_number"], when(q["date>"]), when(q["date<"])
        rows = []
        while driver not in self.silent and t < end:
            p = self.place(driver, t)
            if p and not (self.hide and self.hide(t)):
                row = {"date": t.isoformat()}
                row.update({"speed": self.speed(driver, t)} if endpoint == "car_data"
                           else {k: round(v * 10) for k, v in zip("xyz", p)})
                rows.append(row)
            t += timedelta(seconds=0.25)
        return rows


STRAIGHT, BEND, CORNER = 1700.0, 220.0, 45.0      # a made-up circuit: two straights, two half circles
SPAN = 2 * STRAIGHT + 2 * math.pi * BEND
LIMIT = 80 / 3.6
LANE_IN, LANE_OUT, BOX = 330.0, 260.0, 60.0        # metres of the lane before and after the line


def pace(s):
    """m/s at metre s: 80 on the straights, braking at 4 g and pulling away at 1 g."""
    to_bend = [(b - s) % SPAN for b in (STRAIGHT / 2, STRAIGHT * 1.5 + math.pi * BEND)]
    if max((s - b) % SPAN < math.pi * BEND
           for b in (STRAIGHT / 2, STRAIGHT * 1.5 + math.pi * BEND)):
        return CORNER
    since = min(STRAIGHT - d for d in to_bend if d <= STRAIGHT)
    return min(80.0, math.sqrt(CORNER ** 2 + 80 * (STRAIGHT - since)), math.sqrt(CORNER ** 2 + 20 * since))


class StraightClient(FakeClient):
    """Cars on that circuit. Into and out of the lane the signal hops sideways, as OpenF1's does."""

    clock = [0.0]
    for metre in range(round(SPAN)):
        clock.append(clock[-1] + SPAN / round(SPAN) / pace(metre * SPAN / round(SPAN)))

    def fast(self, f):
        """Metres round the lap at the share f (0 to 1) of its time."""
        t, lo, hi = f * self.clock[-1], 0, len(self.clock) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            lo, hi = (mid, hi) if self.clock[mid] <= t else (lo, mid - 1)
        u = (t - self.clock[lo]) / (self.clock[lo + 1] - self.clock[lo])
        return (lo + u) * SPAN / (len(self.clock) - 1)

    def share(self, s):
        return self.clock[round(s / SPAN * (len(self.clock) - 1))] / self.clock[-1]

    def drive(self, driver, t):
        """(metres round the lap, metres to the right of the line, km/h), or None."""
        for lap in self.race.laps:
            if lap["driver_number"] != driver:
                continue
            e, seconds = (t - when(lap["date_start"])).total_seconds(), lap["lap_duration"]
            if not 0 <= e < seconds:
                continue
            first, last = 0.0, seconds
            if (driver, lap["lap_number"]) in self.pits:
                last = seconds - LANE_IN / LIMIT
                if e > last:
                    s = SPAN - LANE_IN + (e - last) * LIMIT
                    return s, 16.0 if SPAN - s < LANE_IN - 25 else 0.0, 80
            if (driver, lap["lap_number"] - 1) in self.pits:
                first = LANE_OUT / LIMIT + 2.5
                if e < first:
                    s = min(e * LIMIT, BOX) + max(0.0, e - BOX / LIMIT - 2.5) * LIMIT
                    return s, 16.0 if s < LANE_OUT - 25 else 0.0, 80
            f0 = self.share(LANE_OUT) if first else 0.0
            f1 = self.share(SPAN - LANE_IN) if last < seconds else 1.0
            s = self.fast(min(f0 + (f1 - f0) * (e - first) / (last - first), 1 - 1e-9))
            return s, 0.0, round(pace(s) * 3.6)
        return None

    def speed(self, driver, t):
        return self.drive(driver, t)[2]

    def place(self, driver, t):
        at = self.drive(driver, t)
        if at is None:
            return None
        s, side = (at[0] + STRAIGHT / 2) % SPAN, at[1]         # the line is in the middle of a straight
        half = SPAN / 2
        turn, s = (1, s) if s < half else (-1, s - half)
        if s < STRAIGHT:
            x, y = s - STRAIGHT / 2, -BEND + side
        else:
            a = (s - STRAIGHT) / BEND
            x, y = STRAIGHT / 2 + (BEND - side) * math.sin(a), -(BEND - side) * math.cos(a)
        return turn * x, turn * y, 10 + 8 * math.sin(2 * math.pi * at[0] / SPAN)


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

    def test_roads_side_by_side_are_moved_apart(self):
        """Two parts of an avenue 9 m apart are drawn with room for a wall; nothing else moves."""
        def lap(gap, high=0.0):
            out = []                                    # two 600 m straights that close in on each other in the middle
            for i in range(121):
                x, side = (i * 10 - 300, -1) if i <= 60 else (300 - (i - 60) * 10, 1)
                near = max(0.0, 1 - max(0.0, abs(x) - 100) / 100)
                out.append([float(x), side * (gap / 2 + 40 * (1 - near) ** 2 * (3 - 2 * (1 - near))), high if side > 0 else 0.0])
            return out + [list(out[0])]
        pts = lap(9)
        moved = _apart(pts)
        middle = [p for p in moved if abs(p[0]) < 90]
        self.assertGreaterEqual(min(p[1] for p in middle if p[1] > 0) - max(p[1] for p in middle if p[1] < 0), APART - 0.05)
        self.assertLess(max(math.dist(a[:2], b[:2]) for a, b in zip(pts, moved)), (APART - 9) / 2 + 0.6)
        self.assertEqual(moved[0], moved[-1])
        self.assertEqual([p[2] for p in pts], [p[2] for p in moved])
        for same in (lap(20), lap(9, high=8.0)):        # room enough; one above the other
            self.assertIs(_apart(same), same)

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

    def test_pit_path(self):
        """One line from track to track with the box and the limit on it, whatever the signal's hops."""
        path = build_track(self.race, StraightClient(self.race))["pit"]["path"]
        steps = [math.dist(a, b) for a, b in zip(path["points"], path["points"][1:])]
        self.assertGreaterEqual(min(steps), 0.8)
        self.assertLess(max(steps), 12)
        turns = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(path["points"], path["points"][1:])]
        self.assertLess(max(abs(a) for a in turns), 0.1)               # no hop is left in it
        self.assertAlmostEqual(path["stop"] - path["line"], BOX, delta=3)
        self.assertAlmostEqual(path["stand"], 2.5, delta=0.6)
        self.assertEqual(path["limit"], 80)
        self.assertAlmostEqual(path["line"] - path["from"], LANE_IN, delta=25)
        self.assertAlmostEqual(path["to"] - path["line"], LANE_OUT, delta=25)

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
  const w = tkWorld(), p = tkAt(w.lane, 0), q = tkAt(w.line, w.lane.from);
  out.join = Math.hypot(p.x - q.x, p.z - q.z, p.y - q.y);
}
console.log(JSON.stringify(out));
"""


# Two strategies' cars at 60 pictures a second: how far anything moves from one picture to the next.
_RIDE = r"""
const D = {track: %s};
%s
const w = tkWorld(), l = w.lane, B = TK.seconds * 1.02, H = 1 / 60, out = {lane: !!l, runs: {}};
const row = (lap, base, start, inLoss, outLoss) => ({lap, base, start, inLoss, outLoss, time: base + start + inLoss + outLoss});
const race = (i, o, b) => tkRun({laps: [row(1, b + 1, 5, 0, 0), row(2, b, 0, i, 0), row(3, b + .4, 0, 0, o), row(4, b - .3, 0, 0, 0)]});
const turn = (a, b, c, d) => Math.abs(Math.atan2(a * d - b * c, a * c + b * d));
const look = c => { const e = [0, 1, 2].map(i => c.to[i] - c.eye[i]), n = Math.hypot(...e); return e.map(v => v / n); };
function ride(one, two) {
  const r = {speed: 0, g: 0, yaw: 0, camera: 0, eye: 0, fov: 0, steer: 0, tilt: 0, apart: 99, still: 0, over: 0, lane: 0, ends: 0, total: 0};
  const up = (k, v) => { if (!(v <= r[k])) r[k] = v; }, total = one.rows.reduce((t, q) => t + q.time, 0);
  r.total = Math.abs(one.total - total);
  one.rows.forEach((q, i) => {                       // at each lap's end the car is at the line
    const m = tkMove(w, one, one.starts[i] + q.time - 1e-9), s = m.lane ? m.s - l.start : (m.s + w.line.length / 2) %% w.line.length - w.line.length / 2;
    up("ends", Math.abs(s));
  });
  let last = null;
  for (let n = 0; n * H < one.total + 8; n++) {
    const T = n * H, a = tkMove(w, one, T), b = tkMove(w, two, T);
    tkFollow(w, a, b);
    const p = tkPose(w, a, 1.7, 0, l && l.box), q = tkPose(w, b, -1.7, 0, l && l.box), now = {p, views: {}};
    for (const v of ["chase", "onboard", "front", "high"]) now.views[v] = tkCamera(p, v, true);
    if (a.lane && b.lane) {                           // cars are 5.5 m long and 2 m wide
      const x = q.x - p.x, z = q.z - p.z, along = Math.abs(x * p.hx + z * p.hz), side = Math.abs(z * p.hx - x * p.hz);
      r.apart = Math.min(r.apart, Math.max(along - 5.5, side - 2));
    }
    if (a.lane) { r.lane += H; if (a.v < 0.01) r.still += H; if (a.s > l.limit0 && a.s < l.limit1) up("over", a.v - l.limit); }
    if (last) {
      const o = last.p, d = Math.hypot(p.x - o.x, p.z - o.z) / H; now.d = d;
      up("speed", d); up("yaw", turn(o.hx, o.hz, p.hx, p.hz) / H); up("steer", Math.abs(p.steer - o.steer) / H);
      up("tilt", Math.max(Math.abs(p.roll - o.roll), Math.abs(p.slope - o.slope)) / H);
      if (last.d !== undefined) up("g", Math.abs(d - last.d) / H / 9.81);
      for (const v in now.views) {
        const c = now.views[v], k = last.views[v], e = look(c), f = look(k);
        up("camera", Math.acos(Math.min(1, e[0] * f[0] + e[1] * f[1] + e[2] * f[2])) / H);
        up("eye", Math.hypot(...[0, 1, 2].map(i => c.eye[i] - k.eye[i])) / H); up("fov", Math.abs(c.fov - k.fov) / H);
      }
    }
    last = now;
  }
  return r;
}
const runs = {usual: [race(10, 14, B), race(0, 0, B)], together: [race(10, 14, B), race(10, 14, B)],
  first: [race(10, 14, B), race(10, 14, B + .4)], second: [race(10, 14, B), race(10, 14, B - .4)], later: [race(10, 14, B), race(10, 14, B - 1.5)],
  quick: [race(6, 9, B), race(0, 0, B)], slow: [race(14, 40, B), race(0, 0, B)],
  odd: [race(0, 24, B), race(0, 0, B)]};
for (const k in runs) out.runs[k] = ride(...runs[k]);
if (l) {
  out.order = [0, l.off, l.limit0, l.start, l.box, l.limit1, l.meet, l.length];
  out.side = Math.min(...l.side.filter((v, i) => i > l.road0 && i < l.road1).map(Math.abs)); out.right = l.side[Math.round(l.box)];
  const p = tkAt(l, l.wall0), q = tkAt(l, l.wall1); out.straight = turn(p.hx, p.hz, q.hx, q.hz);
  const c = tkPose(w, {lane: true, s: l.box, v: 0}, 0, 0, l.box), g = tkAt(l, l.box); out.parked = [turn(c.hx, c.hz, g.hx, g.hz), Math.hypot(c.x - g.x, c.z - g.z) - TK_BOX, c.steer];
}
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Ride(unittest.TestCase):
    """Nothing on the page jumps: cars and cameras, on the lap and through the pit lane."""

    @classmethod
    def setUpClass(cls):
        race = circle_race()
        cls.track = build_track(race, StraightClient(race))

    def ride(self, track):
        pure = TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("/*TK-PURE-END*/")]
        return json.loads(run_node(_RIDE % (json.dumps(track), "var TK = D.track;\n" + pure)))

    def check(self, got):
        for name, run in got["runs"].items():
            with self.subTest(run=name):
                self.assertLess(run["speed"], 95)            # m/s
                self.assertLess(run["g"], 6)
                self.assertLess(run["yaw"], 1.2)             # radians a second, as the rest of these
                self.assertLess(run["camera"], 1.5)
                self.assertLess(run["eye"], 130)
                self.assertLess(run["fov"], 0.5)
                self.assertLess(run["steer"], 2.5)
                self.assertLess(run["tilt"], 0.5)
                self.assertLess(run["ends"], 1e-6)           # every lap ends at the line, on time
                self.assertLess(run["total"], 1e-6)
                self.assertGreater(run["apart"], 0)          # never inside each other

    def test_lane(self):
        got = self.ride(self.track)
        self.check(got)
        self.assertEqual(got["order"], sorted(got["order"]))
        self.assertGreater(got["side"], 10)                  # beside the track, or on its line: never half on it
        self.assertAlmostEqual(abs(got["right"]), 16, delta=1)
        self.assertLess(got["straight"], 0.01)
        for value in got["parked"]:                          # straight, in the box, wheels straight
            self.assertAlmostEqual(value, 0, delta=0.02)
        for name in ("usual", "together", "first", "second", "later"):
            with self.subTest(run=name):
                # the last two wait behind the other car first, and their laps cost no more for it
                self.assertGreater(got["runs"][name]["still"], 1 if name in ("second", "later") else 1.9)
                self.assertLess(got["runs"][name]["still"], 3.6)
                self.assertLess(got["runs"][name]["over"], 0.3)      # m/s over the limit

    def test_older_data_and_no_lane(self):
        got = self.ride(dict(self.track, pit=dict(self.track["pit"], path=None)))
        self.assertTrue(got["lane"])
        self.check(got)
        got = self.ride(dict(self.track, pit=None))
        self.assertFalse(got["lane"])
        self.check(got)


# A red flag lap (1500 s) between ordinary ones, and one with a stop: where the car is through it.
_STOPPAGE = r"""
const D = {track: %s, hold: [3, 1.6]};
%s
const w = tkWorld(), L = w.line.length, B = TK.seconds;
const row = (lap, base, start, inLoss, outLoss) => ({lap, base, start, inLoss, outLoss, time: base + start + inLoss + outLoss});
const laps = () => [row(1, B, 5, 0, 0), row(2, B, 0, 0, 0), row(3, 1500, 0, 0, 0), row(4, B, 0, 0, 0), row(5, 1500, 0, 20, 0), row(6, B, 0, 0, 20)];
const run = tkRun({laps: laps()}), out = {hold: run.rows.map(r => r.hold), total: run.total, sum: run.rows.reduce((t, r) => t + r.time, 0)};
const H = 1 / 60, a = run.starts[2], b = run.starts[3], held = {stood: 0, drove: 0, far: 0, queue: 0};
let last = null, jump = 0;
for (let T = 0; T < run.starts[4]; T += H) {
  const m = tkMove(w, run, T);
  if (last && !m.lane && !last.lane) { const d = Math.abs(m.s - last.s); jump = Math.max(jump, Math.min(d, L - d) - m.v * H); }
  if (T >= a && T < b) {
    if (m.v < 0.01) { held.stood += H; const s = Math.min(m.s, L - m.s); held.far = Math.max(held.far, s); held.queue = m.queue; }
    else held.drove += H;
  }
  last = m;
}
out.held = held; out.jump = jump; out.restart = tkMove(w, run, b + 0.05).v;
D.hold = null; out.dry = tkRun({laps: laps()}).rows.map(r => r.hold || 0);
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

    def test_no_function_is_named_twice(self):
        """The page's script is one scope: of two functions with one name, only the last is ever called."""
        names = re.findall(r"^  (?:async )?function (\w+)\(", TRACK_JS, re.M)
        self.assertGreater(len(names), 50)
        self.assertEqual([n for n in set(names) if names.count(n) > 1], [])

    def test_neighbours(self):
        got = json.loads(run_node("""const D = {track: %s};\n%s
  const me = {n: 0, place: 10, main: true}, cars = [{n: 1, place: 60}, {n: 2, place: 990}, {n: 3, place: 400}, {n: 4, place: -120}, {n: 5, place: 12, main: true}, me];
  const say = o => Object.keys(o).map(k => o[k] && [k, o[k].car.n, o[k].gap]);
  console.log(JSON.stringify([say(tkNeighbours(cars, me, 1000)), say(tkNeighbours(cars, cars[0], 1000)), say(tkNeighbours([me], me, 1000))]));
""" % (json.dumps(self.track), "var TK = D.track;\n" + TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("/*TK-PURE-END*/")])))
        self.assertEqual(got[0], [["ahead", 1, 50], ["behind", 2, 20]])        # over the line behind, and not the other strategy's
        self.assertEqual(got[1], [["ahead", 3, 340], ["behind", 5, 48]])       # from another driver's car, the strategies' cars count
        self.assertEqual(got[2], [None, None])

    def test_red_flag(self):
        """A wet race's red flag (D.hold): the long lap is driven slowly, then the car stands at the line;
        the next lap is from a standstill. The clock time is the model's, so the total stays the same."""
        got = json.loads(run_node(_STOPPAGE % (json.dumps(self.track), "var TK = D.track;\n" + TRACK_JS[
            TRACK_JS.index("  // Where a car is"):TRACK_JS.index("/*TK-PURE-END*/")])))
        T = self.track["seconds"]
        held = got["held"]
        self.assertEqual(got["hold"], [0, 0, 1500 - 1.6 * T, 0, 0, 0])     # only the long lap, not one with a stop
        self.assertAlmostEqual(got["total"], got["sum"], places=6)
        self.assertGreater(held["stood"], 1500 - 1.6 * T - 1)               # stands for the rest of the long lap
        self.assertLess(held["drove"], 1.6 * T + 1)
        self.assertLess(held["far"], 1)                                     # stands at the line
        self.assertEqual(held["queue"], 1)
        self.assertLess(got["restart"], 1)                                  # the lap after it is from a standstill
        self.assertLess(got["jump"], 0.5)                                   # metres in a 60th of a second: no jumps
        self.assertEqual(got["dry"], [0, 0, 0, 0, 0, 0])                    # a dry race has no D.hold: nothing held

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
