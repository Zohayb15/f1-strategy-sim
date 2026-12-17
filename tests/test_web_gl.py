"""The 3D view's quality ladder (f1sim.web_gl tkPace) and its light by the hour, run with node."""

import json
import shutil
import unittest

from f1sim.web_gl import GL_JS, _FRAME as _SHADERS_FRAME, _SHADERS
from f1sim.web_track import _TRACK_JS as _TRACK
from f1sim.web_world import WORLD_JS
from tests.test_web_traffic import run_node

# The hour's light (tkHour) and the light map after dark (tkLightMap), on a made-up circuit: an oval
# about 1.3 km round with a pit lane beside part of it.
_LIGHT = "var TK_HALF = 6.5;\n" + _TRACK[_TRACK.index("  function tkUnit("):].split("\n")[0] + "\n" + WORLD_JS + GL_JS[GL_JS.index("  var TK_SUN"):GL_JS.index("  // Makes the renderer")] + r"""
var n = 1200, line = {n: n, x: [], y: [], z: [], s: []}, lane = {n: 150, x: [], y: [], z: [], s: []}, i;
for (i = 0; i < n; i++) { var t = i / n * 2 * Math.PI; line.x.push(250 * Math.cos(t)); line.z.push(140 * Math.sin(t)); line.y.push(3); line.s.push(i); }
for (i = 0; i < 150; i++) { lane.x.push(line.x[i] + 18); lane.z.push(line.z[i]); lane.y.push(3); lane.s.push(i); }
var m = tkLightMap(line, [lane], null), withMasts = tkLightMap(line, [lane], [[250, 0]]);
function at(map, x, z) { var a = Math.floor((x - map.at[0]) / map.span * map.size), b = Math.floor((z - map.at[1]) / map.span * map.size); return map.data[(b * map.size + a) * 2]; }
console.log(JSON.stringify({
  clamps: [undefined, null, NaN, "abc", -1, 0, 0.4, "0.5", 2, Infinity].map(tkClamp01),
  hours: [undefined, {}, {light: "day", around: "desert"}, {light: "dusk", around: "desert"}, {light: "night", around: "city", tall: 3}].map(tkHour),
  roof: (function () {
    var r = tkRoofMap([{x: 100, y: 4, z: 50, heading: Math.PI / 2, scale: 1}, {x: 110, y: 4, z: 50, heading: Math.PI / 2, scale: 1}]);
    function at(x, z) { var a = Math.floor((x - r.at[0]) / r.span * r.size), b = Math.floor((z - r.at[1]) / r.span * r.size); return Array.from(r.data.slice((b * r.size + a) * 4, (b * r.size + a) * 4 + 3)); }
    return {inside: at(105, 52), side: at(105, 59), past: at(122, 50), open: at(105, 44), shut: at(105, 56), size: r.size};
  })(),
  glows: ["white", "colour", "warm", undefined, "pink"].map(function (g) { return tkHour({light: "night", glow: g}).glow; }),
  size: m.size, road: at(m, -250, 0), lane: at(m, 268, 5), off20: at(m, -278, 0), off60: at(m, -318, 0), inside: at(m, 0, 0),
  height: m.data[1], mast: at(withMasts, 250, 0), noMast: at(m, 250, 0),
}));
"""

_PACE = GL_JS[GL_JS.index("  function tkPaceStart("):GL_JS.index("  function tkPause(")]

# Each machine: the middle frame time (ms) of a batch at each step, 0 the finest. A screen's
# refresh holds every frame to at least its own interval.
_SCRIPT = _PACE + r"""
function run(stored, cost, screen, batches) {
  var st = tkPaceStart(stored, 7), levels = [], changes = 0, was = st.level;
  for (var i = 0; i < batches; i++) {
    tkPace(st, Math.max(screen, cost[st.level]));
    if (st.level !== was) changes++;
    was = st.level; levels.push(st.level);
  }
  return {start: tkPaceStart(stored, 7).level, end: st.level, changes: changes, levels: levels};
}
var slow = [48, 44, 38, 34, 31, 28, 26, 24], fast = [9, 8, 7, 6, 6, 5, 5, 5], border = [27, 25, 23, 21.5, 19.5, 18, 17, 16];
console.log(JSON.stringify({
  slow: run("0", slow, 16.7, 400),
  fast60: run("6", fast, 16.7, 400),
  fast144: run("7", fast, 6.94, 400),
  border: run("4", border, 16.7, 2000),
  bad: ["3.7", "abc", "-5", "99", "Infinity", null, "", "1e400", "2"].map(function (v) { return tkPaceStart(v, 7).level; }),
}));
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Pace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = json.loads(run_node(_SCRIPT))

    def test_a_slow_pc_goes_down_and_stays(self):
        o = self.o["slow"]
        self.assertEqual(o["end"], 7)
        self.assertEqual(o["levels"][-200:], [7] * 200)

    def test_a_fast_60_hz_pc_climbs_back_to_full(self):
        o = self.o["fast60"]
        self.assertEqual(o["start"], 5)                      # one step finer than stored
        self.assertEqual(o["end"], 0)
        self.assertLess(o["levels"].index(0), 150)
        self.assertEqual(o["changes"], 5)                    # straight up, never back down

    def test_a_fast_high_refresh_pc_climbs_too(self):
        self.assertEqual(self.o["fast144"]["end"], 0)

    def test_a_borderline_pc_does_not_bounce(self):
        o = self.o["border"]
        self.assertEqual(o["end"], 4)                        # 19.5 ms holds; 21.5 ms is too slow
        self.assertLessEqual(o["changes"], 10)               # a few tries, further and further apart
        self.assertLessEqual(o["levels"].count(3), 5)          # each try lasts one batch
        tries = [i for i in range(1, len(o["levels"])) if o["levels"][i] == 3 and o["levels"][i - 1] == 4]
        self.assertTrue(all(b - a > 2 * (a - c) for c, a, b in zip(tries, tries[1:], tries[2:])), tries)

    def test_bad_stored_values_are_safe(self):
        self.assertEqual(self.o["bad"], [2, 0, 0, 6, 0, 0, 0, 0, 1])


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Hour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.o = json.loads(run_node(_LIGHT))

    def test_country_by_day_is_as_before(self):
        for h in self.o["hours"][:2]:
            self.assertEqual([h["light"], h["around"], h["lamps"], h["exposure"], h["haze"]], [0, 0, -1, 1.12, 0.0003])
            self.assertEqual(h["keyC"], [4.0, 3.68, 3.2])
            self.assertEqual(h["key"], h["sun"])

    def test_after_dark_the_lamps_light_from_above(self):
        desert, dusk, night = self.o["hours"][2:]
        self.assertEqual([desert["around"], desert["light"], desert["lamps"]], [1, 0, -1])
        self.assertGreater(desert["haze"], 0.0003)           # desert air
        for h in (dusk, night):
            self.assertGreater(h["key"][1], 0.99)            # straight above: soft shadows under the cars
            self.assertLess(h["sun"][1], 0)                  # the sun has set
            self.assertGreater(h["lamps"], 0)
        self.assertGreater(dusk["sun"][1], -0.1)             # only just
        self.assertEqual([night["around"], night["tall"]], [2, 1])

    def test_a_tunnel_covers_its_road_and_nothing_else(self):
        r = self.o["roof"]                                   # two modules along x, from x 95 to 115
        self.assertEqual(r["inside"][:2], [1, 4])             # covered, and the road's height
        self.assertEqual(r["side"][0], 0)                    # 9 m to the side: past its walls
        self.assertEqual(r["past"][0], 0)                    # 7 m past its end
        self.assertGreater(r["open"][2], 0.7)                # by the open columns (its +x, here -z): daylight
        self.assertEqual(r["shut"][2], 0)                    # by its closed wall: none
        self.assertLessEqual(r["size"], 1024)

    def test_each_city_has_its_own_window_light(self):
        self.assertEqual(self.o["glows"], [1, 2, 3, 0, 0])   # none or unknown: as before
        self.assertEqual(self.o["hours"][0]["glow"], 0)

    def test_the_road_is_lit_and_the_rest_falls_off_into_the_dark(self):
        o = self.o
        self.assertLessEqual(o["size"], 512)                 # cheap to work out and to hold
        self.assertGreater(o["road"], 0.75)
        self.assertGreater(o["lane"], 0.75)
        self.assertGreater(o["road"], o["off20"])
        self.assertGreater(o["off20"], o["off60"])
        self.assertLess(o["off60"], 0.1)
        self.assertLess(o["inside"], 0.05)                   # the middle of the oval, 140 m from any road
        self.assertEqual(o["height"], 3)
        self.assertGreater(o["mast"], o["noMast"])

    def test_rain_values_that_are_missing_or_bad_count_as_dry(self):
        self.assertEqual(self.o["clamps"], [0, 0, 0, 0, 0, 0, 0.4, 0.5, 1, 1])


class Wet(unittest.TestCase):
    """The rain (cam.rain, cam.wet) and the grey sky (overcast): read from the page's own text, since at 0
    every part of it must leave the picture as it was."""

    def test_the_frame_block_and_its_buffer_agree(self):
        block = _SHADERS_FRAME[_SHADERS_FRAME.index("{") + 1:_SHADERS_FRAME.index("}")]
        floats = sum(16 if part.strip().startswith("mat4") else 4 for part in block.split(";") if part.strip())
        self.assertEqual(floats, 76)
        self.assertIn("new Float32Array(76)", GL_JS)
        self.assertIn("gl.bufferData(gl.UNIFORM_BUFFER, 304,", GL_JS)
        self.assertIn("frame.set([wetR, wetW, wetG, 0], 72)", GL_JS)

    def test_every_wet_part_is_skipped_when_dry(self):
        text = GL_JS + "".join(_SHADERS.values())
        for gate in ("if (rain.z <= 0.0) return c;",              # the grey sky and light
                     "if (rain.y > 0.0 && K.z < 1.5) {",           # the wet road
                     "if (wetE.w > 0.5 && c.a > 0.5 && c.a < 0.995) {",   # its mirror
                     "if (rainA.x > 0.0) {",                       # the falling rain
                     "if (wetW > 0 && list.length) {",             # the spray
                     "if (wetG > 0) {", "if (wetR > 0) haze",
                     "flash = wetR > 0 ?"):                        # the rain light
            self.assertIn(gate, text)

    def test_the_spray_has_its_own_program_and_no_shadow_lookups(self):
        self.assertIn('spray: program("sprayV", "sprayF")', GL_JS)
        self.assertNotIn("shade0", _SHADERS["sprayF"])
        self.assertNotIn("discard", _SHADERS["sprayF"])


if __name__ == "__main__":
    unittest.main()
