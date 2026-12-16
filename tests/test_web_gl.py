"""The 3D view's quality ladder (f1sim.web_gl tkPace), run with node."""

import json
import shutil
import unittest

from f1sim.web_gl import GL_JS
from tests.test_web_traffic import run_node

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


if __name__ == "__main__":
    unittest.main()
