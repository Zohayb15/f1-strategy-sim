"""The scenery of the city and the desert (f1sim.web_world), run with node.

Open country must come out exactly as before; in a city no building may stand on the
road, in the pit lane, on another building or between a trackside camera and its road,
and none may float on a slope. The real circuits are checked too where their races are
in the local cache (data/); without it those tests are skipped.
"""

import json
import re
import shutil
import struct
import unittest
from pathlib import Path

from f1sim.data import OpenF1Client, load_race
from f1sim.track import build_track
from f1sim.web_setting import SETTINGS, setting_for
from f1sim.web_track import TRACK_JS
from f1sim.web_world import WORLD_JS
from tests.test_track import FakeClient, circle_race
from tests.test_web_traffic import run_node


def bare(circuit):
    """A real place's setting without its landmarks, for the made-up shapes."""
    return {**setting_for(circuit), "marks": []}


ROOT = Path(__file__).resolve().parent.parent
PURE = TRACK_JS[TRACK_JS.index("  // Where a car is"):TRACK_JS.index("  var TK_SHADERS")]

# What tkGround and tkDress made of the test circle with no setting before the city and the desert came
# (commit 949d253): open country must stay exactly that.
COUNTRY_GROUND, COUNTRY_DRESS = "831c9a0f", "eb3d0c7"

_CHECK = r"""
var D = {track: null}, TK;
__PURE__
// (what goes into a digest is rounded, the ground to the centimetre and the scenery to the millimetre: the last digits of a sine differ between versions of Node)
function digest(s) { var h = 2166136261; for (var i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); } return (h >>> 0).toString(16); }
// Exact distance from a point to a polyline, near the point the grid gives
function closest(l, near) {
  return function (x, z) {
    var q = near(x, z), best = 1e9, m = l.x.length;
    if (q.i < 0) return 1e9;
    for (var k = -4; k <= 4; k++) {
      var a = q.i + k, b = a + 1;
      if (l.closed) { a = (a + m) % m; b = (b + m) % m; } else if (a < 0 || b >= m) continue;
      var dx = l.x[b] - l.x[a], dz = l.z[b] - l.z[a], u = Math.max(0, Math.min(1, ((x - l.x[a]) * dx + (z - l.z[a]) * dz) / (dx * dx + dz * dz || 1)));
      best = Math.min(best, Math.hypot(x - l.x[a] - dx * u, z - l.z[a] - dz * u));
    }
    return best;
  };
}
function rect(o, size) {               // the corners of a footprint: front at x = 0, depth size[1] behind it, size[0] long
  var c = Math.cos(o.heading), s = Math.sin(o.heading), ax = [c, -s], az = [s, c], back = size[1] * (Array.isArray(o.scale) ? o.scale[0] : 1), ahead = size[2] || 0;
  return [[ahead, -size[0] / 2], [ahead, size[0] / 2], [-back, size[0] / 2], [-back, -size[0] / 2]].map(function (p) { return [o.x + ax[0] * p[0] + az[0] * p[1], o.z + ax[1] * p[0] + az[1] * p[1]]; });
}
function inside(r, x, z) {
  var sign = 0;
  for (var i = 0; i < 4; i++) {
    var a = r[i], b = r[(i + 1) % 4], c = (b[0] - a[0]) * (z - a[1]) - (b[1] - a[1]) * (x - a[0]);
    if (c * sign < 0) return false; if (c) sign = c;
  }
  return true;
}
function cross(p, q, a, b) {           // do segments pq and ab cross?
  function o(u, v, w) { return Math.sign((v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])); }
  return o(p, q, a) * o(p, q, b) < 0 && o(a, b, p) * o(a, b, q) < 0;
}
function hits(r, p, q) { return inside(r, p[0], p[1]) || inside(r, q[0], q[1]) || r.some(function (a, i) { return cross(p, q, a, r[(i + 1) % 4]); }); }
function overlap(r1, r2) { return r1.some(function (p) { return inside(r2, p[0], p[1]); }) || r2.some(function (p) { return inside(r1, p[0], p[1]); }) || r1.some(function (a, i) { return r2.some(function (b, j) { return cross(a, r1[(i + 1) % 4], b, r2[(j + 1) % 4]); }); }); }

// How many seconds of a lap each landmark is in the chase camera's picture with a clear line to it: from the
// camera to points up its middle, past the buildings, trees and other landmarks (as boxes, from BOUNDS: the
// models' own sizes) in the way; within 2.5 km. A landmark of several pieces counts once.
var BOUNDS = null, SIGHT = /^(sphere|lattice_tower|bigwheel|ferris|three_towers|casino|maiden_tower|flame_tower|marina_hotel)$/;
function sights(line, G, things, why) {      // why: a list to note, every 20 m, what hides each landmark
  var w = {line: line}, cams = tkCams(line, tkBend(line), null), boxes = {}, CELL = 40, out = {};
  function box(o) {                  // the model's bounds, turned and scaled, as a frame and half sizes
    var b = BOUNDS[o.mesh]; if (!b) return null;
    var sc = typeof o.scale === "number" ? [o.scale, o.scale, o.scale] : o.scale || [1, 1, 1], c = Math.cos(o.heading), s = Math.sin(o.heading);
    var mx = (b[0][0] + b[1][0]) / 2 * sc[0], mz = (b[0][2] + b[1][2]) / 2 * sc[2];
    return {o: o, x: o.x + mx * c + mz * s, z: o.z - mx * s + mz * c, y0: o.y + b[0][1] * sc[1], y1: o.y + b[1][1] * sc[1], c: c, s: s,
      hx: (b[1][0] - b[0][0]) / 2 * sc[0], hz: (b[1][2] - b[0][2]) / 2 * sc[2]};
  }
  things.forEach(function (o) {
    if (!(o.building || o.mark || /^(tree_|raintree|stand_)/.test(o.mesh)) || /^(tunnel|jetty|yacht|boat)/.test(o.mesh)) return;
    var b = box(o); if (!b) return;
    var r = tkFar(b.hx, b.hz);
    for (var a = Math.floor((b.x - r) / CELL); a <= Math.floor((b.x + r) / CELL); a++) for (var d = Math.floor((b.z - r) / CELL); d <= Math.floor((b.z + r) / CELL); d++) (boxes[a + "," + d] = boxes[a + "," + d] || []).push(b);
  });
  function blocked(e, t, self) {     // does a box other than the landmark's own stand between e and t?
    var dx = t[0] - e[0], dz = t[2] - e[2], len = tkFar(dx, dz), n = Math.ceil(len / (CELL / 2)), seen = [];
    for (var k = 0; k <= n; k++) {
      var key = Math.floor((e[0] + dx * k / n) / CELL) + "," + Math.floor((e[2] + dz * k / n) / CELL), list = boxes[key] || [];
      for (var j = 0; j < list.length; j++) {
        var b = list[j]; if (b.o === self || seen.indexOf(b) >= 0) continue; seen.push(b);
        // the line in the box's frame: x along (c, -s), z along (s, c); clip it to the box and the heights
        var px = (e[0] - b.x) * b.c - (e[2] - b.z) * b.s, pz = (e[0] - b.x) * b.s + (e[2] - b.z) * b.c, vx = dx * b.c - dz * b.s, vz = dx * b.s + dz * b.c, lo = 0, hi = 1;
        [[px, vx, b.hx], [pz, vz, b.hz], [e[1] - (b.y0 + b.y1) / 2, t[1] - e[1], (b.y1 - b.y0) / 2]].forEach(function (q) {
          if (Math.abs(q[1]) < 1e-9) { if (Math.abs(q[0]) > q[2]) hi = -1; return; }
          var u0 = (-q[2] - q[0]) / q[1], u1 = (q[2] - q[0]) / q[1]; lo = Math.max(lo, Math.min(u0, u1)); hi = Math.min(hi, Math.max(u0, u1));
        });
        if (lo < hi && hi > 0 && lo < 0.98) return b.o.mesh + "@" + Math.round(line.s[G.near(b.o.x, b.o.z).i]);
      }
    }
    return "";
  }
  var marks = things.filter(function (o) { return o.mark && SIGHT.test(o.mesh); }).map(box).filter(Boolean);
  marks.forEach(function (m) { out[m.o.mesh] = 0; });
  for (var s = 0; s < line.length; s += 2) {
    var i = tkIndex(line, s), v = line.v[i] / TK.seconds, p = tkPose(w, {s: s, v: v, lane: false}, 0, 0, null), c = tkCamera(p, "chase", true, cams);
    var e = c.eye, fx = c.to[0] - e[0], fy = c.to[1] - e[1], fz = c.to[2] - e[2], fl = Math.hypot(fx, fy, fz), half = Math.atan(Math.tan(c.fov / 2) * 16 / 9), got = {};
    fx /= fl; fy /= fl; fz /= fl;
    marks.forEach(function (m) {
      if (got[m.o.mesh]) return;
      for (var u = 0.3; u < 0.95; u += 0.2) {
        var t = [m.x, m.y0 + (m.y1 - m.y0) * u, m.z], dx = t[0] - e[0], dy = t[1] - e[1], dz = t[2] - e[2], d = Math.hypot(dx, dy, dz);
        if (d > 2500 || d < 1) continue;
        var ahead = (dx * fx + dz * fz) / Math.hypot(fx, fz), aside = Math.abs(dx * fz - dz * fx) / Math.hypot(fx, fz), up = dy / d;
        if (ahead <= 0 || Math.atan2(aside, ahead) > half * 0.92 || Math.abs(Math.asin(up) - Math.asin(fy)) > c.fov / 2 * 0.92) continue;
        var by = blocked(e, t, m.o);
        if (why && s % 20 === 0) why.push([s, m.o.mesh, Math.round(u * 10) / 10, by]);
        if (!by) { got[m.o.mesh] = true; out[m.o.mesh] += 2 / Math.max(v, 1); break; }
      }
    });
  }
  for (var k in out) out[k] = Math.round(out[k] * 10) / 10;
  return out;
}

function run(line, lanes, plan, setting) {
  var bend = tkBend(line), kmh = line.x.map(function () { return 200; });
  line.cams = null;
  var t0 = Date.now(), G = tkGround(line, lanes, bend, kmh, plan, setting), t1 = Date.now(), things = tkDress(line, lanes, bend, G, [], plan, setting), t2 = Date.now();
  LAST = things;
  var out = {ground: t1 - t0, dress: t2 - t1, total: things.length, count: {}, gd: digest(Array.from(G.verts, v => Math.round(v * 100)).join(",")), dd: digest(JSON.stringify(things, (k, v) => typeof v === "number" ? Math.round(v * 1000) / 1000 : v))};
  things.forEach(function (o) { out.count[o.mesh] = (out.count[o.mesh] || 0) + 1; });
  var road = closest(line, tkNearest(line.x, line.z)), lane = lanes.length ? closest(Object.assign({closed: false}, lanes[0]), tkNearest(lanes[0].x, lanes[0].z)) : function () { return 1e9; };
  // the buildings, and the small things that must not stand in a camera's way
  var rects = [], small = [];
  things.forEach(function (o) {
    var size = TK_BUILDINGS[o.mesh] ? [TK_BUILDINGS[o.mesh][0], TK_BUILDINGS[o.mesh][1], TK_BUILDINGS[o.mesh][3]] : TK_FOOT[o.mesh];
    if (size) rects.push({o: o, r: rect(o, size), building: !!TK_BUILDINGS[o.mesh], size: size});
    if (/^(floodmast|palm_|streetlamp)/.test(o.mesh)) small.push(rect(o, [1, 0.5, 0.5]));
    if (o.mesh === "raintree") small.push(rect(o, [16 * o.scale, 8 * o.scale, 8 * o.scale]));     // its crown
  });
  var houses = rects.filter(function (b) { return b.building; });
  out.buildings = houses.length; out.onRoad = 0; out.onLane = 0; out.inPit = 0; out.touching = 0; out.floating = 0; out.buried = 0; out.road = 1e9;
  houses.forEach(function (b) {
    var r = b.r, worst = 1e9;
    for (var u = 0; u <= 1; u += 0.1) for (var v = 0; v <= 1; v += 0.1) {
      var x = r[0][0] + (r[1][0] - r[0][0]) * v + (r[3][0] - r[0][0]) * u, z = r[0][1] + (r[1][1] - r[0][1]) * v + (r[3][1] - r[0][1]) * u;
      worst = Math.min(worst, road(x, z));
      if (lane(x, z) < 4.8 + 1) out.onLane++;
      if (plan && plan.covers(x, z)) out.inPit++;
    }
    out.road = Math.min(out.road, worst);
    if (worst < TK_HALF + 1.5) out.onRoad++;
    // stands on the land: the walls (2 m into it) reach the lowest corner, or a concrete base does
    var lo = 1e9;
    r.concat([[(r[0][0] + r[2][0]) / 2, (r[0][1] + r[2][1]) / 2]]).forEach(function (p) { lo = Math.min(lo, G.height(p[0], p[1])); });
    var base = things.some(function (s) { return s.mesh === "slab" && Math.hypot(s.x - (r[0][0] + r[2][0]) / 2, s.z - (r[0][1] + r[2][1]) / 2) < 0.5 && s.y >= b.o.y && s.y - s.scale[1] <= lo + 0.1; });
    if (b.o.y - 2 > lo + 0.1 && !base) out.floating++;
    if (b.o.y < lo - 0.1) out.buried++;
  });
  for (var i = 0; i < rects.length; i++) for (var j = i + 1; j < rects.length; j++) {
    var a = rects[i], b = rects[j];
    if (!a.building && !b.building) continue;
    if (Math.hypot(a.o.x - b.o.x, a.o.z - b.o.z) > 90) continue;
    if (overlap(a.r, b.r)) out.touching++;
  }
  // the cameras' lines of sight to their own stretch of road
  var cams = tkCams(line, bend, setting), hidden = 0, blockers = houses.map(function (b) { return b.r; }).concat(small);
  cams.forEach(function (m) {
    for (var i = 0; i < line.n; i++) {
      var d = Math.abs(m[3] - line.s[i] - 40) % line.length; d = Math.min(d, line.length - d);
      if (m.cover ? m[4][i] : d >= line.cams.every / 2 + 15) continue;      // (one with a cover films only that)
      var p = [m[0], m[2]], q = [line.x[i], line.z[i]];
      if (blockers.some(function (r) { return Math.abs(r[0][0] - p[0]) < 700 && hits(r, p, q); })) hidden++;
    }
  });
  out.hidden = hidden;
  // floodlight masts: their gaps along the lap
  var sea = tkSea(line, lanes, setting), wet = 0;
  out.inSea = sea ? things.filter(function (o) { return sea(o.x, o.z) > 0.5; }).length : 0;      // (past the quay, halfway up its ramp)
  for (var c = 0, land = 0; c < G.verts.length; c += TK_CORNER) if (G.verts[c + 6] === 99 && G.verts[c + 12] < 1.5) {      // the land's corners under water
    land++; if (G.water && G.water(G.verts[c], G.verts[c + 2]) < 0) wet++;
  }
  out.sea = wet / land;
  // the Strip's resorts along each side in lap order: no two neighbours washed or banded alike
  var near = tkNearest(line.x, line.z), hotels = things.filter(function (o) { return /^resort_/.test(o.mesh); }).map(function (o) { var q = near(o.x, o.z), dx = o.x - line.x[q.i], dz = o.z - line.z[q.i]; return {s: line.s[q.i], side: -dx * line.hz[q.i] + dz * line.hx[q.i] > 0, o: o}; });
  out.resorts = hotels.length; out.alike = 0;
  [true, false].forEach(function (side) {
    var row = hotels.filter(function (h) { return h.side === side; }).sort(function (a, b) { return a.s - b.s; });
    for (var i = 1; i < row.length; i++) if (String(row[i].o.second) === String(row[i - 1].o.second) || String(row[i].o.accent) === String(row[i - 1].o.accent)) out.alike++;
  });
  // in the streets: where along the road's edges there is no wall or rail (but where the pit lane meets
  // the road), and what solid stands in front of the wall
  out.gaps = []; out.inFront = [];
  if (setting && setting.around === "city") {
    var walls = things.filter(function (o) { return o.mesh === "fence" || o.mesh === "armco"; }), wnear = tkNearest(walls.map(function (o) { return o.x; }), walls.map(function (o) { return o.z; }));
    for (var k = 0; k < 2; k++) for (var i = 0, from = -1; i <= line.n; i++) {
      var r = i % line.n, p = G.at(r, (k ? 1 : -1) * G.edge[k][r], 0), miss = i < line.n && wnear(p[0], p[2]).d > 3 && lane(p[0], p[2]) > 9 && !(G.tunnel && G.tunnel(line.s[r]));     // (the pit wall stands by the lane)
      if (miss && from < 0) from = i;
      if (!miss && from >= 0) { if (line.s[r] - line.s[from] > 16) out.gaps.push([k, Math.round(line.s[from]), Math.round(line.s[r] - line.s[from])]); from = -1; }
    }
    things.forEach(function (o) {
      if (/^(fence|armco|tyrewall|hoarding|gantry|bridge|tunnel)/.test(o.mesh)) return;      // (gantries, bridges and tunnels span the road)
      var q = G.near(o.x, o.z), dx = o.x - line.x[q.i], dz = o.z - line.z[q.i], k = -dx * line.hz[q.i] + dz * line.hx[q.i] > 0 ? 1 : 0;
      if (q.d < G.edge[k][q.i] - 0.3 && lane(o.x, o.z) > 6.5) out.inFront.push(o.mesh + "@" + Math.round(line.s[q.i]));
    });
  }
  // the landmarks: none on the road or the pit lane (a tunnel spans it, its walls clear of the road all along),
  // and no water under the road, the lane or a building
  out.marks = 0; out.markOnRoad = []; out.tunnelWall = 1e9; out.wetRoad = 0; out.wetHouse = 0; out.wetCorner = 0;
  things.forEach(function (o) {
    if (!o.mark) return;
    out.marks++;
    var B = TK_MARKS[o.mesh], sx = typeof o.scale === "number" ? o.scale : Array.isArray(o.scale) ? o.scale[0] : 1, sz = Array.isArray(o.scale) ? o.scale[2] : sx;
    var sc = Math.max(sx, sz), c = Math.cos(o.heading), s = Math.sin(o.heading);      // (a garden may be [x, y, z])
    function place(mx, mz) { return [o.x + mx * sx * c + mz * sz * s, o.z - mx * sx * s + mz * sz * c]; }
    if (o.mesh === "tunnel") {
      for (var side = -1; side <= 1; side += 2) for (var mz = -5; mz <= 5; mz += 1) { var w = place(6.8 * side, mz); out.tunnelWall = Math.min(out.tunnelWall, road(w[0], w[1])); }
      return;
    }
    if (o.mesh === "tunnel_end") return;
    var nu = Math.ceil((B[1] - B[0]) * sc / 3), nv = Math.ceil((B[3] - B[2]) * sc / 3), bad = false;
    for (var u = 0; u <= nu; u++) for (var v = 0; v <= nv; v++) {
      var mx = B[0] + (B[1] - B[0]) * u / nu, mz = B[2] + (B[3] - B[2]) * v / nv, p = place(mx, mz);
      if (o.mesh === "sphere" && Math.hypot(mx, mz) > B[1]) continue;      // (round)
      if (o.mesh === "marina_hotel" && Math.abs(mx) < 13.5) continue;      // (the road runs between its blocks)
      if (road(p[0], p[1]) < TK_HALF + 1 || lane(p[0], p[1]) < 4.8 + 1) bad = true;
    }
    if (bad) out.markOnRoad.push(o.mesh + "@" + Math.round(line.s[G.near(o.x, o.z).i]));
    if (o.mesh === "marina_hotel") {   // across the road: its walls short of its blocks, nothing else under it
      out.hotel = {walls: 0, under: [], cams: []};
      tkCams(line, tkBend(line), setting).forEach(function (m) {       // no TV camera in its shell
        var dx = m[0] - o.x, dz = m[2] - o.z, ax = (dx * c - dz * s) / sc, az = (dx * s + dz * c) / sc;
        if (Math.abs(ax) < B[1] + 3 && Math.abs(az) < B[3] + 3) out.hotel.cams.push(Math.round(m[3]));
      });
      for (var i = 0; i < line.n; i++) for (var k = 0; k < 2; k++) {
        var e = G.at(i, (k ? 1 : -1) * G.edge[k][i], 0), dx = e[0] - o.x, dz = e[2] - o.z, ax = (dx * c - dz * s) / sc, az = (dx * s + dz * c) / sc;
        if (Math.abs(az) < B[3] + 2 && Math.abs(ax) > 12.8 && Math.abs(ax) < 40) out.hotel.walls++;
      }
      things.forEach(function (t) {
        if (t.mark || /^(armco|tyrewall)$/.test(t.mesh)) return;
        var dx = t.x - o.x, dz = t.z - o.z, ax = (dx * c - dz * s) / sc, az = (dx * s + dz * c) / sc;
        if (Math.abs(ax) < B[1] && Math.abs(az) < B[3]) out.hotel.under.push(t.mesh);
      });
    }
  });
  if (G.water) {
    for (var i = 0; i < line.n; i++) for (var k = -1; k <= 1; k += 2) { var e = G.at(i, k * (TK_HALF + 0.5), 0); if (G.water(e[0], e[2]) < 0) out.wetRoad++; }
    lanes.forEach(function (l) { for (var i = 0; i < l.x.length; i++) if (G.water(l.x[i], l.z[i]) < 0) out.wetRoad++; });
    houses.forEach(function (b) { b.r.forEach(function (p) { if (G.water(p[0], p[1]) < 0) out.wetHouse++; }); });
    for (var c = 0; c < G.verts.length; c += TK_CORNER) if (G.verts[c + 12] > 1.5 && (road(G.verts[c], G.verts[c + 2]) < TK_HALF + 1 || lane(G.verts[c], G.verts[c + 2]) < 4.8 + 1)) out.wetCorner++;
    // the shore behind the road's wall: how near the water comes (metres past the wall), and along how many
    // metres of road it is within 15 m of it
    out.shoreNear = 1e9; out.shoreRun = 0;
    for (var i = 0; i < line.n; i++) for (var k = 0; k < 2; k++) {
      for (var dw = G.edge[k][i]; dw < G.edge[k][i] + 80; dw += 0.5) {
        var w = G.at(i, (k ? 1 : -1) * dw, 0); if (G.water(w[0], w[2]) >= 0) continue;
        if (road(w[0], w[2]) > dw - 0.5) { out.shoreNear = Math.min(out.shoreNear, dw - G.edge[k][i]); if (dw - G.edge[k][i] <= 15) out.shoreRun += line.s[(i + 1) % line.n] - line.s[i] || 0; }
        break;
      }
    }
  }
  // how near the road the nearest tower stands (glass_*, flat_b)
  out.near = Math.min.apply(null, houses.filter(function (b) { return /^(glass_|flat_b)/.test(b.o.mesh); }).map(function (b) { return road(b.o.x, b.o.z); }).concat([1e9]));
  if (BOUNDS) out.sights = sights(line, G, things);
  out.masts = things.filter(function (o) { return o.mesh === "floodmast"; }).map(function (o) { return line.s[tkNearest(line.x, line.z)(o.x, o.z).i]; }).sort(function (a, b) { return a - b; });
  return out;
}
// The chase camera round the whole lap, both cars' places side by side: never beyond the road's walls (a
// tunnel's walls 6.8 m out), no wall or land between it and the car or where it looks, and no jumps
function chase(w, setting) {
  var line = w.line, G = line.ground, cams = tkCams(line, tkBend(line), setting), out = [];
  function across(s) { return tkMarks(line, setting).across.some(function (a) { var f = (s - a[0] + line.length) % line.length; return f <= a[1] - a[0]; }); }
  cams.forEach(function (m) { if (across(m[3])) out.push("tv " + Math.round(m[3])); });      // no TV camera in it
  function room(x, z, s) {         // metres inside the walls of the stretch at s (not of a bridge over it)
    var q = null;
    for (var a = s - 30; a < s + 10; a += 0.5) { var r = tkIndex(line, a), f = tkFar(x - line.x[r], z - line.z[r]); if (!q || f < q.d) q = {i: r, d: f, side: -(x - line.x[r]) * line.hz[r] + (z - line.z[r]) * line.hx[r]}; }
    var e = G.edge[q.side > 0 ? 1 : 0][q.i]; if (G.tunnel && G.tunnel(line.s[q.i])) e = Math.min(e, 6.8); return e - q.d;
  }
  for (var s = 0; s < line.length; s += 3) for (var side = -1.7; side <= 1.7; side += 3.4) {
    var i = tkIndex(line, s), p = tkPose(w, {s: s, v: line.v[i] / TK.seconds, lane: false}, side, 0, null), c = tkCamera(p, "chase", true, cams), e = c.eye, bad = false;
    if (room(p.x, p.z, p.place) < 0) continue;
    for (var u = 0.1; u <= 1.0001; u += 0.1) if (room(p.x + (e[0] - p.x) * u, p.z + (e[2] - p.z) * u, p.place) < 0) bad = true;
    var aims = [[p.x, p.y + 0.5, p.z], [c.to[0], Math.max(c.to[1], tkAt(line, p.place + 9).y + 0.5), c.to[2]]];
    [0, 15, 30].forEach(function (a) { var q = tkAt(line, p.place + a); [-2, 2].forEach(function (o) { aims.push([q.x - q.hz * o, q.y + 0.6, q.z + q.hx * o]); }); });
    aims.forEach(function (t) {      // the land between it and the car, where it looks, both cars' places on the road here and ahead
      for (var u = 0.05; u < 0.96; u += 0.05) if (G.over(e[0] + (t[0] - e[0]) * u, e[2] + (t[2] - e[2]) * u, e[1] + (t[1] - e[1]) * u) > 0) bad = true;
    });
    if (G.over(e[0], e[2], e[1] - 0.5) > 0) bad = true;      // at least 0.5 m over what is under it
    if (across(p.place) && e[1] > p.y + 7.5) bad = true;      // under a landmark across the road (its bridge 9 m up)
    if (bad && (!out.length || s - out[out.length - 1] > 30)) out.push(s);
  }
  // and it moves smoothly: over each half metre, at most 0.4 m more than it would with nothing in the way
  var last = null, last0 = null;
  for (s = 0; s < line.length; s += 0.5) {
    i = tkIndex(line, s); p = tkPose(w, {s: s, v: line.v[i] / TK.seconds, lane: false}, 0, 0, null);
    var e1 = tkCamera(p, "chase", true, cams).eye, e0 = tkCamera(p, "chase", true, null).eye;
    if (last && tkFar(tkFar(e1[0] - last[0] - e0[0] + last0[0], e1[2] - last[2] - e0[2] + last0[2]), e1[1] - last[1] - e0[1] + last0[1]) > 0.4) { out.push("jump " + s); break; }
    last = e1; last0 = e0;
  }
  return out;
}
// The TV cameras in a tunnel: inside it, against its closed wall (right; its columns are on the left), and
// the line to each car it films stays inside the tunnel
function tunnelTV(w, setting) {
  var line = w.line, cams = tkCams(line, tkBend(line), setting), out = [];
  tkMarks(line, setting).tunnels.forEach(function (t) {
    for (var s = t[0]; s < t[1] - 20; s += 2) {
      var i = tkIndex(line, s), p = tkPose(w, {s: s, v: line.v[i] / TK.seconds, lane: false}, 1.7, 0, null), e = tkCamera(p, "tv", true, cams).eye;
      function side(x, z) {          // metres right of the line, by the stretch round s
        var q = null;
        for (var a = s - 120; a < s + 120; a += 1) { var r = tkIndex(line, a), f = tkFar(x - line.x[r], z - line.z[r]); if (!q || f < q.d) q = {d: f, side: -(x - line.x[r]) * line.hz[r] + (z - line.z[r]) * line.hx[r]}; }
        return q.side;
      }
      var inside = e[1] - p.y < 5.5 && Math.abs(side(e[0], e[2])) < 6.5;
      if (!inside) continue;
      if (side(e[0], e[2]) < 4) out.push("lens by the columns " + s);
      for (var u = 0.05; u < 1; u += 0.05) if (Math.abs(side(e[0] + (p.x - e[0]) * u, e[2] + (p.z - e[2]) * u)) > 6.6) { out.push("car hidden " + s); break; }
    }
  });
  return out;
}
// The TV view round the lap, every 2 m: the line from its camera to the car never through a big landmark (its
// model's box; under the hotel the road between its blocks, below its bridges, is open)
var LAST = [];
function marksTV(w, setting) {
  var line = w.line, cams = tkCams(line, tkBend(line), setting), out = {};
  var big = LAST.filter(function (o) { return o.mark && SIGHT.test(o.mesh) && BOUNDS[o.mesh]; });
  if (!big.length) return out;
  for (var s = 0; s < line.length; s += 2) {
    var i = tkIndex(line, s), p = tkPose(w, {s: s, v: line.v[i] / TK.seconds, lane: false}, 1.7, 0, null), e = tkCamera(p, "tv", true, cams).eye;
    big.forEach(function (o) {
      var B = BOUNDS[o.mesh], sc = typeof o.scale === "number" ? o.scale : 1, c = Math.cos(o.heading), si = Math.sin(o.heading);
      for (var u = 0; u < 0.97; u += 0.01) {
        var x = e[0] + (p.x - e[0]) * u, z = e[2] + (p.z - e[2]) * u, y = e[1] + (p.y + 0.6 - e[1]) * u, dx = x - o.x, dz = z - o.z;
        var ax = (dx * c - dz * si) / sc, az = (dx * si + dz * c) / sc, ay = (y - o.y) / sc;
        if (ax < B[0][0] || ax > B[1][0] || az < B[0][2] || az > B[1][2] || ay < B[0][1] || ay > B[1][1]) continue;
        if (o.mesh === "marina_hotel" && Math.abs(ax) < 12.5 && ay < 5.4) continue;
        if (o.mesh === "sphere" && tkFar(tkFar(ax, az), ay - B[1][1] + B[1][0]) > B[1][0]) continue;      // (round)
        out[o.mesh] = (out[o.mesh] || []).concat([Math.round(s)]); break;
      }
    });
  }
  return out;
}
var res = {};
__CASES__
console.log(JSON.stringify(res));
"""

# the test circle (tests.test_track), with its pit lane
_CIRCLE = r"""
D.track = TK = __TRACK__;
(function () {
  var w = tkWorld(), plan = tkPitPlan(w.line, w.lane, 10), lanes = w.lane ? [w.lane] : [];
  __SETTINGS__.forEach(function (s, i) { res["circle" + i] = run(w.line, lanes, plan, s); });
})();
"""

# Two 900 m straights joined by half circles, "apart" metres between their middles, one "high" metres
# above the other near the middle: a circuit that doubles back on itself up a hill, as at Monaco
_HILL = r"""
D.track = TK = __TRACK__;
(function () {
  function circuit(apart, high) {
    var points = [], half = 450, r = apart / 2, end = Math.PI * r, all = 2 * (2 * half + end), N = 480;
    for (var i = 0; i <= N; i++) {
      var s = all * i / N, a = s < 900 ? 0 : s < 900 + end ? (s - 900) / r : s < 1800 + end ? Math.PI : Math.PI + (s - 1800 - end) / r;
      var x = s < 900 ? s - half : s < 900 + end ? half + r * Math.sin(a) : s < 1800 + end ? half - (s - 900 - end) : -half + r * Math.sin(a);
      var up = Math.max(0, Math.min(1, (x < 0 ? x + half : half - x) / 200));
      points.push([x, r - r * Math.cos(a), high / 2 + (s < 900 + end / 2 || s > all - end / 2 ? -1 : 1) * high / 2 * up, 200]);
    }
    return tkLine(points, true, 4, 1, 6);
  }
  res.hill = run(circuit(120, 30), [], null, __CITY__);
  res.close = run(circuit(34, 30), [], null, __CITY__);
})();
"""


def _js(cases: str) -> str:
    return _CHECK.replace("__PURE__", PURE).replace("__CASES__", cases)


def circle(settings: list) -> dict:
    race = circle_race()
    track = json.dumps(build_track(race, FakeClient(race)))
    case = _CIRCLE.replace("__TRACK__", track).replace("__SETTINGS__", json.dumps(settings))
    return json.loads(run_node(_js(case)))


class CacheOnly(OpenF1Client):
    """The local cache and nothing else: a race that is not in it is skipped."""

    def get(self, endpoint, refresh=False, **params):
        if not self._cache_path(endpoint, params).exists():
            raise unittest.SkipTest(f"{endpoint} is not in the local cache")
        return super().get(endpoint, **params)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Country(unittest.TestCase):
    def test_open_country_is_as_before(self):
        got = circle([None, setting_for("Monza")])
        for case in ("circle0", "circle1"):
            self.assertEqual((got[case]["gd"], got[case]["dd"]), (COUNTRY_GROUND, COUNTRY_DRESS), case)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Made(unittest.TestCase):
    """Made-up circuits: the test circle, and two roads close together up a hill."""

    @classmethod
    def setUpClass(cls):
        cls.city = {**bare("Monte Carlo"), "light": "night"}
        cls.got = circle([cls.city, bare("Sakhir"), bare("Miami"), bare("Jeddah")])
        race = circle_race()
        track = json.dumps(build_track(race, FakeClient(race)))
        cls.hill = json.loads(run_node(_js(_HILL.replace("__TRACK__", track).replace("__CITY__", json.dumps(bare("Monte Carlo"))))))

    def check_streets(self, o):
        self.assertGreater(o["buildings"], 50)
        self.assertLessEqual(o["buildings"], 1500)
        self.assertLessEqual(o["total"], 12500)
        self.assertEqual((o["onRoad"], o["onLane"], o["inPit"], o["touching"]), (0, 0, 0, 0), o)
        self.assertEqual((o["floating"], o["buried"]), (0, 0), o)
        self.assertEqual(o["hidden"], 0)
        self.assertNotIn("tree_a", o["count"])
        self.assertEqual((o["gaps"], o["inFront"]), ([], []))

    def test_city(self):
        o = self.got["circle0"]
        self.check_streets(o)
        self.assertGreater(o["count"].get("fence", 0), 100)
        self.assertNotIn("armco", o["count"])
        self.assertNotIn("lightpole", o["count"])
        self.assertLess(o["dress"], 1500)                 # (about 250 ms here; slower CI machines need room)

    def test_a_city_up_a_hill_and_back(self):
        for case in ("hill", "close"):
            with self.subTest(case=case):
                self.check_streets(self.hill[case])
        self.assertGreater(self.hill["hill"]["count"].get("slab", 0), 0)     # bases under some

    def test_a_low_town_by_the_sea(self):
        o = self.got["circle3"]
        self.check_streets(o)
        self.assertGreater(o["sea"], 0.1)                  # a plain of sea on one side,
        self.assertEqual(o["inSea"], 0)                    # with nothing on it
        low = sum(o["count"].get(m, 0) for m in ("low_a", "low_b"))
        self.assertGreater(low, 0.6 * o["buildings"])

    def test_desert(self):
        o = self.got["circle1"]
        for name in ("rock", "scrub", "palm_a", "floodmast"):
            self.assertGreater(o["count"].get(name, 0), 3, name)
        for name in ("tree_a", "bush", "lightpole"):
            self.assertNotIn(name, o["count"])
        self.assertEqual((o["onRoad"], o["touching"], o["hidden"]), (0, 0, 0), o)
        self.assertLessEqual(o["total"], 12500)

    def test_floodlights_are_evenly_spaced(self):
        for case in ("circle0", "circle1"):
            s = self.got[case]["masts"]
            self.assertGreater(len(s), 10)
            gaps = [b - a for a, b in zip(s, s[1:])]
            self.assertGreater(min(gaps), 45, case)
            self.assertLess(sorted(gaps)[len(gaps) // 2], 70, case)

    def test_miami_is_car_parks(self):
        o = self.got["circle2"]
        self.check_streets(o)
        palms = sum(o["count"].get(p, 0) for p in ("palm_a", "palm_b", "palm_c"))
        self.assertGreater(palms, 10)                      # a few palms,
        self.assertFalse([m for m in o["count"] if m.startswith("tree_") or m == "bush"])     # no woods
        low = sum(o["count"].get(m, 0) for m in ("low_a", "low_b", "flat_c"))
        self.assertGreater(low, 0.8 * o["buildings"])      # low buildings
        self.assertGreater(o["road"], 6.5 + 40)           # behind wide open ground


# real circuits, from the local cache
_REAL = r"""
D.track = TK = __TRACK__;
(function () {
  var w = tkWorld(), plan = tkPitPlan(w.line, w.lane, 10), lanes = w.lane ? [w.lane] : [];
  BOUNDS = __BOUNDS__;
  res.real = run(w.line, lanes, plan, __SETTING__);
  res.real.chase = chase(w, __SETTING__);
  res.real.tunnelTV = tunnelTV(w, __SETTING__);
  res.real.marksTV = marksTV(w, __SETTING__);
})();
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class Real(unittest.TestCase):
    def test_real_circuits(self):
        client = CacheOnly(cache_dir=ROOT / "data")
        found = 0
        for place in ("Monaco", "Baku", "Jeddah", "Singapore", "Las Vegas", "Sakhir", "Lusail", "Yas Marina", "Suzuka",
                      "Montreal", "Silverstone", "Sao Paulo"):
            with self.subTest(place=place):
                try:
                    race = load_race(2024, place, client)
                    track = build_track(race, client)
                except unittest.SkipTest:
                    continue
                found += 1
                setting = setting_for(str(race.session.get("circuit_short_name") or ""))
                bounds = {k: [m["lods"][0]["min"], m["lods"][0]["max"]] for k, m in _world_meshes().items()}
                case = _REAL.replace("__TRACK__", json.dumps(track)).replace("__SETTING__", json.dumps(setting)).replace("__BOUNDS__", json.dumps(bounds))
                o = json.loads(run_node(_js(case)))["real"]
                self.assertEqual((o["markOnRoad"], o["wetRoad"], o["wetHouse"], o["wetCorner"]), ([], 0, 0, 0))
                if any(m.get("mesh") == "marina_hotel" for m in setting["marks"]):
                    self.assertEqual(o["hotel"], {"walls": 0, "under": [], "cams": []})      # across the road, clear under it, no camera in it
                self.assertEqual(o["marks"] > 0, any(m.get("mesh") for m in setting["marks"]))
                self.assertEqual(o["chase"], [])      # the chase camera never in or behind a wall
                self.assertEqual(o["marksTV"], {})    # the TV view never through a big landmark
                for mark, seconds in o["sights"].items():      # every landmark in the picture, unhidden, 3 s of a lap
                    self.assertGreaterEqual(seconds, 3, (mark, o["sights"]))
                if any(m.get("mesh") == "tunnel" for m in setting["marks"]):
                    self.assertGreater(o["tunnelWall"], 6.5 + 0.1)      # the tunnel's walls clear of the road
                    self.assertEqual(o["tunnelTV"], [])      # its TV cameras inside, clear of its columns, cars in sight
                if setting.get("sea"):
                    self.assertGreater(o["shoreRun"], 1500)     # the sea close behind the corniche's wall, seen from the road
                if any(m.get("water") for m in setting["marks"]) or setting.get("sea"):
                    self.assertGreaterEqual(o["shoreNear"], 2)  # and never over the road, its run-off or its wall
                if setting["around"] == "country":
                    # the stands, pit building and town clear of the road and its run-off, on the ground
                    self.assertEqual((o["onRoad"], o["onLane"], o["inPit"], o["touching"]), (0, 0, 0, 0), o)
                    self.assertEqual((o["floating"], o["buried"]), (0, 0), o)
                    if setting["blocks"]:
                        self.assertGreater(o["buildings"], 100)      # a town round it
                    continue
                self.assertEqual((o["onRoad"], o["onLane"], o["inPit"], o["touching"]), (0, 0, 0, 0), o)
                self.assertEqual((o["floating"], o["buried"], o["hidden"]), (0, 0, 0), o)
                self.assertLessEqual(o["buildings"], 1500)
                self.assertLessEqual(o["total"], 12500)
                if setting["around"] == "city":
                    self.assertGreater(o["buildings"], 300)
                    self.assertEqual((o["gaps"], o["inFront"]), ([], []))     # a wall all along, nothing in front
                if setting["resorts"]:
                    self.assertGreater(o["resorts"], 10)
                    self.assertEqual(o["alike"], 0)
                if setting["town"]:
                    self.assertGreater(o["buildings"], 100)          # a desert town
                    self.assertGreater(o["near"], 250)               # its towers far off, none by the track
                if setting["raintrees"]:
                    palms = sum(o["count"].get(p, 0) for p in ("palm_a", "palm_b", "palm_c"))
                    self.assertGreater(o["count"].get("raintree", 0), max(palms, 20))
        if not found:
            self.skipTest("no circuit in the local cache")

    def test_the_wall_runs_round_monaco_hairpin_every_year(self):
        # 2025's lap turns the hairpin tighter: round its inside the wall's edge hardly moves, and it had a 25 m gap
        client = CacheOnly(cache_dir=ROOT / "data")
        for year in (2024, 2025):
            with self.subTest(year=year):
                try:
                    race = load_race(year, "Monaco", client)
                    track = build_track(race, client)
                except unittest.SkipTest:
                    continue
                setting = setting_for(str(race.session.get("circuit_short_name") or ""))
                bounds = {k: [m["lods"][0]["min"], m["lods"][0]["max"]] for k, m in _world_meshes().items()}
                case = _REAL.replace("__TRACK__", json.dumps(track)).replace("__SETTING__", json.dumps(setting)).replace("__BOUNDS__", json.dumps(bounds))
                o = json.loads(run_node(_js(case)))["real"]
                self.assertEqual((o["gaps"], o["inFront"], o["onRoad"]), ([], [], 0))


def _world_meshes() -> dict:
    data = (ROOT / "f1sim" / "assets" / "world.tkm").read_bytes()
    size = struct.unpack("<I", data[4:8])[0]
    return json.loads(data[8:8 + size])["meshes"]


def _table(name: str) -> dict:
    body = re.search(r"var %s = \{(.*?)\};" % name, WORLD_JS, re.S).group(1)
    return {k: json.loads(v) for k, v in re.findall(r"(\w+): (\[[^\]]*\])", body)}


class Sizes(unittest.TestCase):
    def test_the_table_matches_the_models(self):
        meshes = _world_meshes()
        for table in ("TK_BUILDINGS", "TK_FOOT"):
            for name, size in _table(table).items():
                if name not in meshes:
                    continue                 # not made yet: the page leaves it out
                with self.subTest(mesh=name):
                    lo, hi = meshes[name]["lods"][0]["min"], meshes[name]["lods"][0]["max"]
                    self.assertAlmostEqual(size[0], hi[2] - lo[2], delta=0.6)       # length along z, all of it
                    self.assertAlmostEqual(size[1], -lo[0], delta=0.6)              # depth behind the front
                    reach = size[3] if table == "TK_BUILDINGS" else size[2]
                    self.assertAlmostEqual(reach, max(0, hi[0]), delta=0.6)           # reach in front
                    if table == "TK_BUILDINGS":
                        self.assertAlmostEqual(size[2], hi[1], delta=0.1 * size[2])  # height

    def test_the_landmarks_match_their_models(self):
        meshes = _world_meshes()
        marks = _table("TK_MARKS")
        used = {m.get("mesh") for c in SETTINGS for m in setting_for(c)["marks"]} | {m.get("tower") for c in SETTINGS for m in setting_for(c)["marks"]}
        self.assertLessEqual(used - {None}, set(marks))      # every landmark used has a footprint
        for name, box in marks.items():
            with self.subTest(mesh=name):
                self.assertIn(name, meshes)
                lo, hi = meshes[name]["lods"][0]["min"], meshes[name]["lods"][0]["max"]
                for got, want in zip(box, (lo[0], hi[0], lo[2], hi[2], hi[1])):      # (and its height)
                    self.assertAlmostEqual(got, want, delta=0.6)

    def test_every_setting_has_its_buildings(self):
        names = set(_table("TK_BUILDINGS"))
        for kind in ("old", "flat", "glass", "low"):
            self.assertTrue(any(n.startswith(kind + "_") for n in names), kind)
        self.assertTrue(all(setting_for(c)["style"] in ("old", "modern", "glass", "low") for c in SETTINGS))


if __name__ == "__main__":
    unittest.main()
