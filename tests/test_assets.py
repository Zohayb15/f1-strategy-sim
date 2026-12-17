"""The track view's models in the page, and the world made around the circuit.

The packer and the page are tested with tiny model files; the mesh and the scenery
code runs in Node (skipped when Node is missing), without WebGL.
"""

import base64
import gzip
import hashlib
import json
import re
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from f1sim import assets
from f1sim.track import build_track
from f1sim.tyres import fit_tyre_model
from f1sim.web import build_page_data, render_page
from f1sim.web_track import TRACK_JS
from tests.test_track import FakeClient, circle_race
from tests.test_web_traffic import run_node


def tiny_model() -> bytes:
    head = json.dumps({"meshes": {}, "materials": {}}).encode()
    head += b" " * (-len(head) % 4)
    return assets.MAGIC + struct.pack("<I", len(head)) + head


class Packer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.addCleanup(assets.pack.cache_clear)

    def fill(self, **files):
        for name in assets.MODELS:
            (self.folder / name).write_bytes(tiny_model())
        for name, raw in files.items():
            (self.folder / name.replace("__", ".")).write_bytes(raw)

    def test_models_and_pictures(self):
        self.fill(world_grass__webp=b"RIFFpicture", notes__txt=b"no")
        got = assets.pack(self.folder)
        self.assertEqual(sorted(got), ["car.tkm", "world.tkm", "world_grass.webp"])
        self.assertEqual(gzip.decompress(base64.b64decode(got["car.tkm"])), tiny_model())
        self.assertEqual(base64.b64decode(got["world_grass.webp"]), b"RIFFpicture")
        html = assets.assets_html(self.folder)
        self.assertEqual(html.count("<script type=\"text/plain\" data-file="), 3)
        self.assertIn("data-file=\"car.tkm\"", html)

    def test_missing_files(self):
        self.assertEqual(assets.pack(self.folder / "nowhere"), {})
        self.assertEqual(assets.assets_html(self.folder), "")                # an empty folder
        (self.folder / "car.tkm").write_bytes(tiny_model())
        assets.pack.cache_clear()
        self.assertEqual(assets.pack(self.folder), {})                       # only one of the two

    def test_damaged_model(self):
        self.fill(world__tkm=b"not a model")
        self.assertEqual(assets.assets_html(self.folder), "")


class Page(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        race = circle_race()
        cls.data = build_page_data(race, fit_tyre_model(race), track=build_track(race, FakeClient(race)))

    def page(self, files):
        with mock.patch.object(assets, "pack", lambda folder=None: files):
            return render_page(self.data)

    def test_page_with_and_without_models(self):
        without, page = self.page({}), self.page({"car.tkm": "QUJD", "world.tkm": "REVG"})
        self.assertNotIn("data-file=\"", re.sub(r"<script>.*?</script>", "", without, flags=re.S))
        self.assertTrue(page.endswith("<script type=\"text/plain\" data-file=\"car.tkm\">QUJD</script>\n"
                                      "<script type=\"text/plain\" data-file=\"world.tkm\">REVG</script>\n"
                                      "</body>\n</html>\n"))
        self.assertEqual(page[:len(without) // 2], without[:len(without) // 2])

    def test_policy_allows_nothing_more(self):
        page = self.page({"car.tkm": "QUJD", "world.tkm": "REVG"})
        policy = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', page).group(1)
        code = re.findall(r"<script>(.*?)</script>", page, re.S)
        self.assertEqual(len(code), 1)
        digest = base64.b64encode(hashlib.sha256(code[0].encode("utf-8")).digest()).decode()
        self.assertIn(f"script-src 'sha256-{digest}';", policy)
        self.assertIn("default-src 'none'", policy)
        self.assertIn("img-src data:;", policy)            # logos; the models' pictures need not even that
        self.assertEqual(policy.count("data:"), 1)
        for word in ("unsafe", "blob:", "http"):
            self.assertNotIn(word, policy)

    def test_no_models_without_a_track(self):
        with mock.patch.object(assets, "pack", lambda folder=None: {"car.tkm": "QUJD", "world.tkm": "REVG"}):
            self.assertNotIn("QUJD", render_page(dict(self.data, track=None, trackNote="none")))

    def test_real_files_keep_the_page_small(self):
        assets.pack.cache_clear()
        self.assertLess(len(render_page(self.data).encode("utf-8")), assets.MAX_PAGE)


# The ground and the scenery round the test circuit, with numbers about them.
_WORLD = r"""
const D = {track: %s};
%s
const world = tkWorld(), line = world.line, bend = tkBend(line), lanes = world.lane ? [world.lane] : [];
const kmh = line.x.map((x, i) => 200 + 80 * Math.sin(i / 20));
if (!lanes.length) throw new Error("no pit lane");
const G = tkGround(line, lanes, bend, kmh), things = tkDress(line, lanes, bend, G), out = {};
out.same = JSON.stringify(tkDress(line, lanes, bend, G)) === JSON.stringify(things);
out.finite = G.verts.every(Number.isFinite) && things.every(o => [o.x, o.y, o.z, o.heading, o.slope].every(Number.isFinite));
out.corners = G.verts.length / TK_CORNER; out.last = G.index.reduce((a, b) => Math.max(a, b), 0);
out.covered = G.chunks.reduce((a, c) => a + c.count, 0) === G.index.length;
out.down = 0;
for (let i = 0; i < G.verts.length; i += TK_CORNER) if (G.verts[i + 4] < 0) out.down++;
out.count = {}; things.forEach(o => { out.count[o.mesh] = (out.count[o.mesh] || 0) + 1; });
const far = (o, l) => l.x.reduce((d, x, i) => Math.min(d, Math.hypot(x - o.x, l.z[i] - o.z)), 1e9);
const low = things.filter(o => o.mesh !== "gantry" && o.mesh !== "bridge");
out.road = Math.min(...low.map(o => far(o, line)));
out.lane = Math.min(...low.map(o => Math.min(...lanes.map(l => far(o, l)))));
out.height = Math.max(...line.x.map((x, i) => Math.abs(G.height(x, line.z[i]) - line.y[i])));
const p = G.at(40, 3, 0), q = G.near(p[0], p[2]); out.side = q.side;
const r = G.lane(lanes[0].x[60], lanes[0].z[60]); out.onLane = r.d;
console.log(JSON.stringify(out));
"""

# A circuit that crosses itself, as Suzuka does: a figure of eight, 8 m up one time and at 0 the other
_CROSS = r"""
const D = {track: %s};
%s
const points = [], N = 420, out = {};
for (let i = 0; i <= N; i++) { const t = i / N * 2 * Math.PI; points.push([600 * Math.sin(t), 400 * Math.sin(2 * t), 4 + 4 * Math.cos(t), 200]); }
const line = tkLine(points, true, 4, 1, 6);
const bend = tkBend(line), G = tkGround(line, [], bend, line.x.map(() => 200));
const walls = tkDress(line, [], bend, G).filter(o => ["armco", "fence"].includes(o.mesh)), near = walls.filter(o => Math.hypot(o.x, o.z) < 40);
out.slope = Math.max(...walls.map(o => Math.abs(o.slope)));
out.up = near.filter(o => o.y > 7 && o.y < 8.5).length; out.down = near.filter(o => o.y < 1 && o.y > -1).length; out.near = near.length;
out.under = 0;                           // the bridge's underside: corners that face down, over the road below
for (let i = 0; i < G.verts.length; i += TK_CORNER) if (G.verts[i + 4] < -0.9 && Math.hypot(G.verts[i], G.verts[i + 2]) < 12 && G.verts[i + 1] > 5) out.under++;
console.log(JSON.stringify(out));
"""

# The pit complex round the lane, and a crew through one stop: lane space for every part and person
_PIT = r"""
const D = {track: %s};
%s
const world = tkWorld(), line = world.line, l = world.lane, bend = tkBend(line);
const plan = tkPitPlan(line, l, 10), out = {bays: plan.bays.length, main: plan.bays[plan.main].s - l.box};
const near = tkNearest(line.x, line.z), laneSpace = (x, z) => {
  let best = 1e9, s = 0; for (let s0 = 0; s0 <= l.length; s0 += 0.25) { const p = tkAt(l, s0), d = Math.hypot(p.x - x, p.z - z); if (d < best) { best = d; s = s0; } }
  const p = tkAt(l, s); return {s: s, o: ((x - p.x) * -p.hz + (z - p.z) * p.hx) * plan.b};
};
out.track = Math.min(...plan.items.concat(plan.team).map(o => near(o.x, o.z).d));
out.wall = Math.max(...plan.wall.map(w => w.o));                 // the wall's face, on the track's side
const garage = plan.team.filter(o => o.mesh === "garage").map(o => laneSpace(o.x, o.z));
out.garage = [Math.min(...garage.map(g => g.o)), Math.max(...garage.map(g => g.o))];
out.steps = garage.slice(1).map((g, i) => +(g.s - garage[i].s).toFixed(2));
// a stop: in the box from 20 to 23 s
const car = {clock: 0, arrive: 20, leave: 23, boxS: l.box};
out.fastLane = 9; out.inPath = 0; out.people = 0;
for (let t = 10; t <= 30; t += 0.05) {
  car.clock = t; const crew = tkCrew(l, plan, car, {paint: [1, 0, 0]}, []);
  out.people = Math.max(out.people, crew.length);
  crew.forEach(m => {
    const q = laneSpace(m.x, m.z), along = q.s - l.box, o = q.o - TK_BOX;
    out.fastLane = Math.min(out.fastLane, q.o);
    // the car's body as it drives in (slowly: 8 m/s) and out (4 m/s), 1.3 m each side of its middle
    const mid = t < 20 ? -8 * (20 - t) : t > 23 ? 4 * (t - 23) : 0;
    if (Math.abs(o) < 1.3 && Math.abs(along - mid) < 3.2 && (t < 20 || t > 23)) out.inPath++;
  });
}
car.clock = 5; out.before = tkCrew(l, plan, car, {}, []).length; car.clock = 40; out.after = tkCrew(l, plan, car, {}, []).length;
console.log(JSON.stringify(out));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class World(unittest.TestCase):
    def test_ground_and_scenery(self):
        race = circle_race()
        track = build_track(race, FakeClient(race))
        world = TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("  var TK_SHADERS")]
        got = json.loads(run_node(_WORLD % (json.dumps(track), "var TK = D.track;\n" + world)))
        self.assertTrue(got["finite"] and got["covered"] and got["same"], got)
        self.assertLess(got["last"], got["corners"])
        self.assertEqual(got["down"], 0)                   # the ground faces up everywhere
        for name in ("armco", "fence", "gantry", "tree_a"):
            self.assertGreater(got["count"].get(name, 0), 0, name)
        self.assertGreater(got["road"], 7)                 # nothing stands on the road or in the pit lane
        self.assertGreater(got["lane"], 6)
        self.assertLess(got["height"], 0.3)
        self.assertAlmostEqual(got["side"], 3, delta=0.2)
        self.assertLess(got["onLane"], 1.5)

    def test_where_the_circuit_crosses_itself(self):
        race = circle_race()
        world = TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("  var TK_SHADERS")]
        got = json.loads(run_node(_CROSS % (json.dumps(build_track(race, FakeClient(race))), "var TK = D.track;\n" + world)))
        self.assertLess(got["slope"], 0.3)                 # no barrier hangs between the two roads
        self.assertGreater(got["up"], 10)                  # each road keeps its own
        self.assertGreater(got["down"], 4)
        self.assertEqual(got["up"] + got["down"], got["near"])
        self.assertGreater(got["under"], 0)

    def test_pit_complex(self):
        race = circle_race()
        track = build_track(race, FakeClient(race))
        world = TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("  var TK_SHADERS")]
        got = json.loads(run_node(_PIT % (json.dumps(track), "var TK = D.track;\n" + world)))
        self.assertGreaterEqual(got["bays"], 5)            # the circle's straight is short
        self.assertEqual(got["main"], 0)                   # the real box is a bay of the row
        self.assertEqual(set(got["steps"]), {12})
        self.assertGreater(got["track"], 7)                # nothing on the track
        self.assertLessEqual(got["wall"], -2.5)            # the wall leaves the fast lane free
        self.assertAlmostEqual(got["garage"][0], 8, delta=0.3)
        self.assertAlmostEqual(got["garage"][1], 8, delta=0.3)
        self.assertGreater(got["people"], 10)
        self.assertEqual((got["before"], got["after"]), (0, 0))
        self.assertGreater(got["fastLane"], 1.2)           # nobody stands where the other cars pass
        self.assertEqual(got["inPath"], 0)                 # nor where this one drives in or out


if __name__ == "__main__":
    unittest.main()
