"""The ground and the scenery of the page's track view (f1sim.web_track), as plain lists.

- tkGround: the road, its kerbs and edges, the land around it and the pit lane, as one
  mesh that knows at each corner how far it is from the road and from the lane;
- tkDress: what stands beside the road, as a list of {mesh, x, y, z, heading, ...}. The
  names are the models in ``f1sim/assets/world.tkm`` (``tools/blender/FORMAT.md``).

There is no WebGL in here; ``f1sim.web_gl`` draws it.
"""

from __future__ import annotations

WORLD_JS = r"""
  // ---- the world: ground and scenery (f1sim.web_gl)
  var TK_LANE = 4.8;      // half the drawn width of the pit lane, metres (the road's, TK_HALF, is set with the pit lane's numbers)
  function tkBend(line) {         // 1 / radius along the line, positive to the right
    var n = line.n, out = [];
    for (var i = 0; i < n; i++) {
      var a = (i - 6 + n) % n, b = (i + 6) % n, len = 0;
      for (var k = 0; k < 12; k++) { var p = (a + k) % n, q = (p + 1) % n; len += tkFar(line.x[q] - line.x[p], line.z[q] - line.z[p]); }
      var cross = line.hx[a] * line.hz[b] - line.hz[a] * line.hx[b];
      out.push(Math.asin(Math.max(-1, Math.min(1, cross))) / Math.max(len, 1));
    }
    return tkSmooth(out, n, 4, true);
  }
  function tkStep(a, b, v) { var t = Math.max(0, Math.min(1, (v - a) / (b - a))); return t * t * (3 - 2 * t); }
  function tkRandom(seed) { return function () { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }; }
  // smooth noise from 0 to 1 on a plane
  function tkNoise(x, z) {
    var a = Math.floor(x), b = Math.floor(z), u = x - a, v = z - b;
    function h(i, j) { var s = Math.sin(i * 127.1 + j * 311.7) * 43758.5453; return s - Math.floor(s); }
    u = u * u * (3 - 2 * u); v = v * v * (3 - 2 * v);
    return (h(a, b) * (1 - u) + h(a + 1, b) * u) * (1 - v) + (h(a, b + 1) * (1 - u) + h(a + 1, b + 1) * u) * v;
  }
  // Which of these points is nearest? Answered from a grid of 8 m squares filled in once, so it
  // is quick however many ask. Gives {i, d} (the point, and how far), with d = 1e9 when there are none.
  function tkNearest(xs, zs) {
    var C = 8, n = xs.length, i, j, k;
    if (!n) return function () { return {i: -1, d: 1e9}; };
    var pad = 320, x0 = Math.min.apply(null, xs) - pad, z0 = Math.min.apply(null, zs) - pad;
    var w = Math.ceil((Math.max.apply(null, xs) + pad - x0) / C), h = Math.ceil((Math.max.apply(null, zs) + pad - z0) / C);
    var own = new Int32Array(w * h).fill(-1);
    function far(c, at) { var dx = xs[at] - x0 - (c % w + 0.5) * C, dz = zs[at] - z0 - (Math.floor(c / w) + 0.5) * C; return dx * dx + dz * dz; }
    function offer(c, at) { if (at >= 0 && (own[c] < 0 || far(c, at) < far(c, own[c]))) own[c] = at; }
    for (i = 0; i < n; i++) offer(Math.floor((zs[i] - z0) / C) * w + Math.floor((xs[i] - x0) / C), i);
    for (k = 0; k < 2; k++) {            // pass the nearest point on, down the grid and back up
      for (j = 0; j < h; j++) {
        for (i = 0; i < w; i++) { var c = j * w + i; if (i) offer(c, own[c - 1]); if (j) { offer(c, own[c - w]); if (i) offer(c, own[c - w - 1]); if (i < w - 1) offer(c, own[c - w + 1]); } }
        for (i = w - 2; i >= 0; i--) offer(j * w + i, own[j * w + i + 1]);
      }
      for (j = h - 1; j >= 0; j--) {
        for (i = w - 1; i >= 0; i--) { c = j * w + i; if (i < w - 1) offer(c, own[c + 1]); if (j < h - 1) { offer(c, own[c + w]); if (i) offer(c, own[c + w - 1]); if (i < w - 1) offer(c, own[c + w + 1]); } }
        for (i = 1; i < w; i++) offer(j * w + i, own[j * w + i - 1]);
      }
    }
    return function (x, z) {
      var a = Math.max(0, Math.min(w - 1, Math.floor((x - x0) / C))), b = Math.max(0, Math.min(h - 1, Math.floor((z - z0) / C)));
      var at = own[b * w + a], best = 1e18, got = at;
      for (var q = Math.max(0, at - 4); q <= Math.min(n - 1, at + 4); q++) { var d = (xs[q] - x) * (xs[q] - x) + (zs[q] - z) * (zs[q] - z); if (d < best) { best = d; got = q; } }
      return {i: got, d: Math.sqrt(best)};
    };
  }

  // The ground. Its corners carry: place (3), normal (3), metres right of the road's middle and
  // along it (2), the same for the pit lane (2), and how much is gravel, tarmac or concrete beside
  // the road, braking, kerb, and paint (6). The shader draws from those, so where the pit lane
  // runs over the road or the grass they are one surface.
  // kmh: the real lap's speed at each point of the line.
  // The places (metres along it) where the line crosses itself.
  function tkCrossings(line) {
    var n = line.n, out = [];
    for (var i = 0; i < n; i++) {
      var i1 = (i + 1) % n, ax = line.x[i], az = line.z[i], bx = line.x[i1] - ax, bz = line.z[i1] - az, long = Math.abs(bx) + Math.abs(bz);
      for (var j = i + 2; j < n; j++) {
        var cx = line.x[j] - ax, cz = line.z[j] - az;
        if (Math.abs(cx) + Math.abs(cz) > 2 * long + 60) continue;
        var j1 = (j + 1) % n, dx = line.x[j1] - line.x[j], dz = line.z[j1] - line.z[j], det = bx * dz - bz * dx;
        if (j1 === i || Math.abs(det) < 1e-9) continue;
        var u = (cx * dz - cz * dx) / det, v = (cx * bz - cz * bx) / det;
        if (u >= 0 && u < 1 && v >= 0 && v < 1) out.push(line.s[i], line.s[j]);
      }
    }
    return out;
  }
  var TK_CORNER = 16;
  // A circuit with the sea on one side (setting.sea, f1sim.web_setting): it lies past the circuit's long side
  // away from the pits, its shore close behind the wall of the road on that side, following it. Gives how much is sea at
  // x, z (0 to 1), or null.
  function tkSea(line, lanes, setting) {
    if (!setting || !setting.sea) return null;
    var n = line.n, mx = 0, mz = 0, cxx = 0, czz = 0, cxz = 0, i;
    for (i = 0; i < n; i++) { mx += line.x[i] / n; mz += line.z[i] / n; }
    for (i = 0; i < n; i++) { var dx = line.x[i] - mx, dz = line.z[i] - mz; cxx += dx * dx; czz += dz * dz; cxz += dx * dz; }
    var a = 0.5 * Math.atan2(2 * cxz, cxx - czz), vx = -Math.sin(a), vz = Math.cos(a), far = -1e9;      // across the long axis
    if (lanes.length) {
      var l = lanes[0], lx = 0, lz = 0;
      for (i = 0; i < l.n; i++) { lx += l.x[i] / l.n; lz += l.z[i] / l.n; }
      if ((lx - mx) * vx + (lz - mz) * vz > 0) { vx = -vx; vz = -vz; }
    }
    for (i = 0; i < n; i++) far = Math.max(far, line.x[i] * vx + line.z[i] * vz);
    // the shore follows the road on that side, close behind its wall: R metres from every point of it (past
    // the road, its run-off and wall, and a promenade), a little smoothed along the coast (u, in cells of 4 m)
    var u0 = 1e9, u1 = -1e9, E = [], k, R = TK_HALF + 15, C = 4;
    for (i = 0; i < n; i++) { var u = line.x[i] * vz - line.z[i] * vx; u0 = Math.min(u0, u); u1 = Math.max(u1, u); }
    u0 -= 400; u1 += 400;
    for (k = 0; k <= (u1 - u0) / C; k++) E.push(-1e9);
    for (i = 0; i < n; i++) {
      var ui = line.x[i] * vz - line.z[i] * vx - u0, p = line.x[i] * vx + line.z[i] * vz;
      for (k = Math.max(0, Math.ceil((ui - R) / C)); k <= Math.min(E.length - 1, (ui + R) / C); k++) { var du = k * C - ui; E[k] = Math.max(E[k], p + Math.sqrt(Math.max(0, R * R - du * du))); }
    }
    E = E.map(function (e) { return e < -1e8 ? far + R : e; });
    E = E.map(function (e, j) { var s = 0, c = 0; for (k = Math.max(0, j - 4); k <= Math.min(E.length - 1, j + 4); k++) { s += Math.max(E[k], e); c++; } return s / c; });
    function edge(x, z) { var f = Math.max(0, Math.min(E.length - 1.001, (x * vz - z * vx - u0) / C)), j = Math.floor(f); return E[j] + (E[j + 1] - E[j]) * (f - j); }
    var sea = function (x, z) { var e = edge(x, z); return tkStep(e - 15, e + 15, x * vx + z * vz); };
    // as a body of water (tkMarks): its shore that quay
    sea.body = {level: Math.min.apply(null, line.y) - 1.5, near: function (x, z) {
      var d = edge(x, z) - (x * vx + z * vz);
      return {d: d, x: x + d * vx, z: z + d * vz, exact: true};
    }};
    return sea;
  }
  // The point of the line at metre s of the lap (s taken round the lap).
  function tkIndex(line, s) {
    s = ((s % line.length) + line.length) % line.length;
    var lo = 0, hi = line.n - 1;
    while (lo < hi) { var m = (lo + hi + 1) >> 1; if (line.s[m] <= s) lo = m; else hi = m - 1; }
    return lo;
  }
  // A closed outline (points [x, z]): near(x, z) gives {d, x, z, exact}: how far from its edge (below 0
  // inside), and the nearest point of the edge; exact is false (and d only says "at least R metres")
  // where no edge is within R. Answered from grids of cells, so it is quick for many points.
  function tkPoly(pts) {
    var R = 40, C = 24, B = 16, m = pts.length, i, segs = [], x0 = 1e9, z0 = 1e9, x1 = -1e9, z1 = -1e9;
    for (i = 0; i < m; i++) {
      var a = pts[i], b = pts[(i + 1) % m];
      segs.push([a[0], a[1], b[0], b[1]]);
      x0 = Math.min(x0, a[0]); z0 = Math.min(z0, a[1]); x1 = Math.max(x1, a[0]); z1 = Math.max(z1, a[1]);
    }
    var w = Math.ceil((x1 - x0 + 2 * R) / C) + 1, h = Math.ceil((z1 - z0 + 2 * R) / C) + 1, cells = [], rows = [], rh = Math.ceil((z1 - z0) / B) + 1;
    segs.forEach(function (sg, k) {
      var a0 = Math.floor((Math.min(sg[0], sg[2]) - x0) / C), a1 = Math.floor((Math.max(sg[0], sg[2]) - x0 + 2 * R) / C);
      var b0 = Math.floor((Math.min(sg[1], sg[3]) - z0) / C), b1 = Math.floor((Math.max(sg[1], sg[3]) - z0 + 2 * R) / C);
      for (var u = a0; u <= a1; u++) for (var v = b0; v <= b1; v++) (cells[v * w + u] = cells[v * w + u] || []).push(k);
      for (var r = Math.floor((Math.min(sg[1], sg[3]) - z0) / B); r <= Math.floor((Math.max(sg[1], sg[3]) - z0) / B); r++) (rows[r] = rows[r] || []).push(k);
    });
    function inside(x, z) {
      var r = Math.floor((z - z0) / B), c = false;
      if (r < 0 || r >= rh) return false;
      (rows[r] || []).forEach(function (k) {
        var sg = segs[k];
        if ((sg[1] > z) !== (sg[3] > z) && x < sg[0] + (z - sg[1]) / (sg[3] - sg[1]) * (sg[2] - sg[0])) c = !c;
      });
      return c;
    }
    return {box: [x0, z0, x1, z1], pts: pts, inside: inside, near: function (x, z) {
      if (x < x0 - R || x > x1 + R || z < z0 - R || z > z1 + R) return {d: Math.max(R, Math.max(x0 - x, x - x1, z0 - z, z - z1)), x: x, z: z, exact: false};
      var list = cells[(Math.floor((z - z0 + R) / C)) * w + Math.floor((x - x0 + R) / C)], best = 1e18, bx = x, bz = z;
      var sign = inside(x, z) ? -1 : 1;
      if (!list) return {d: sign * R, x: x, z: z, exact: false};
      list.forEach(function (k) {
        var sg = segs[k], dx = sg[2] - sg[0], dz = sg[3] - sg[1], u = Math.max(0, Math.min(1, ((x - sg[0]) * dx + (z - sg[1]) * dz) / (dx * dx + dz * dz || 1)));
        var px = sg[0] + dx * u, pz = sg[1] + dz * u, q = (px - x) * (px - x) + (pz - z) * (pz - z);
        if (q < best) { best = q; bx = px; bz = pz; }
      });
      best = Math.sqrt(best);
      return best > R ? {d: sign * R, x: x, z: z, exact: false} : {d: sign * best, x: bx, z: bz, exact: true};
    }};
  }
  // The circuit's landmarks (setting.marks, f1sim.web_setting), made concrete on this line: places in metres
  // along the lap, sides (+1 right, -1 left, as the cars drive), the tunnels' stretches and the bodies of
  // water (each {near, level, poly}). Kept on the line, as its cameras are.
  function tkMarks(line, setting) {
    var list = setting && setting.marks || [], key = JSON.stringify(list) + (setting && setting.sea ? "sea" : "");
    if (line.marked && line.marked.key === key) return line.marked.val;
    var L = line.length, out = {items: [], tunnels: [], water: [], across: []};
    function at(i, side) { return [line.x[i] - line.hz[i] * side, line.z[i] + line.hx[i] * side]; }
    function quay(m, f) {                // the quay's distance from the road's middle at share f
      if (typeof m.quay === "number") return m.quay;
      var q = m.quay, k;
      for (k = 1; k < q.length && q[k][0] < f; k++);
      if (k >= q.length) return q[q.length - 1][1];
      var a = q[k - 1], b = q[k];
      return a[1] + (b[1] - a[1]) * Math.max(0, Math.min(1, (f - a[0]) / (b[0] - a[0] || 1)));
    }
    list.forEach(function (m) {
      var sg = m.side === "left" ? -1 : 1, s0 = m.from * L, s1 = m.to * L;
      if (s1 < s0) s1 += L;
      if (m.water) {
        var pts = [], lo = 1e9, s;
        for (s = s0; s <= s1 + 0.01; s += Math.min(6, s1 - s || 6)) {
          var i = tkIndex(line, s); pts.push(at(i, sg * quay(m, s / L))); lo = Math.min(lo, line.y[i]);      // (shares past 1 go round again)
          if (s >= s1) break;
        }
        (m.far || []).forEach(function (p) { pts.push(at(tkIndex(line, p[0] * L), sg * p[1])); });
        var poly = tkPoly(pts);
        out.water.push({near: poly.near, poly: poly, level: lo + (m.level === undefined ? -1.6 : m.level), quay: m, sg: sg, from: s0, to: s1});
      } else if (m.mesh === "tunnel") out.tunnels.push([s0, s1]);
      var item = Object.assign({}, m, {s0: s0, s1: s1, sg: sg, s: (m.at || 0) * L}), b = TK_MARKS[m.mesh];
      if (m.off === 0 && b && b[0] < 0 && b[1] > 0) {         // across the road (off 0): along the chord of its length,
        var sc = typeof m.scale === "number" ? m.scale : 1, half = (b[3] - b[2]) / 2 * sc, s = item.s;      // the road's bends
        var a = tkAt(line, s - half), e = tkAt(line, s + half), ux = e.x - a.x, uz = e.z - a.z, d = tkFar(ux, uz) || 1, lo = 1e9, hi = -1e9;
        ux /= d; uz /= d;                                    // shared either side of its middle
        for (var t = -half; t <= half; t += 2) { var q = tkAt(line, s + t), lat = -(q.x - a.x) * uz + (q.z - a.z) * ux; lo = Math.min(lo, lat); hi = Math.max(hi, lat); }
        var mid = (lo + hi) / 2, c = tkAt(line, s);
        item.across = {x: (a.x + e.x) / 2 - uz * mid, z: (a.z + e.z) / 2 + ux * mid, h: Math.atan2(ux, uz), y: c.y, drift: (hi - lo) / 2};
        out.across.push([s - half - 10, s + half + 10]);
      }
      out.items.push(item);
    });
    out.quay = function (m, s) { return quay(m, s / L); };
    line.marked = {key: key, val: out};
    return out;
  }
  function tkGround(line, lanes, bend, kmh, plan, setting) {
    var n = line.n, i, j, k, s, G = {line: line, lanes: lanes, bend: bend};
    // a street circuit runs between walls close to the road, on paving; the desert's circuits have more
    // tarmac run-off and low dunes. Open country (no setting) is left exactly as it always was.
    var around = setting && setting.around || "country", walls = around === "city" ? (setting.walls === undefined ? 1 : setting.walls) : 0;
    var desert = around === "desert", paved = walls > 0 ? 1 : 0, sea = tkSea(line, lanes, setting), marks = tkMarks(line, setting);
    // water: the sea along one side, harbours and bays. Its level is flat, a little below the quay.
    var bodies = marks.water.concat(sea ? [sea.body] : []);
    function water(x, z) {               // the nearest body's {d, x, z, exact, level}; d below 0 in the water
      var best = null;
      bodies.forEach(function (b) { var q = b.near(x, z); if (!best || q.d < best.d) { best = q; q.level = b.level; } });
      return best;
    }
    G.water = bodies.length ? function (x, z) { return water(x, z).d; } : null;
    G.waterAt = water;
    function tunnel(s) { return marks.tunnels.some(function (t) { var f = (s - t[0] + line.length) % line.length; return f <= t[1] - t[0]; }); }
    G.tunnel = tunnel;
    var lx = [], lz = [], ly = [], lh = [], ls = [], before = 0, ends = [];
    lanes.forEach(function (l) {
      for (i = 0; i < l.n; i++) {
        if (i && l.s[i] - l.s[i - 1] < 0.3) continue;       // standing still in the box
        lx.push(l.x[i]); lz.push(l.z[i]); ly.push(l.y[i]); lh.push([l.hx[i], l.hz[i]]); ls.push(before + l.s[i]);
      }
      before += l.s[l.n - 1]; ends.push(lx.length);
    });
    var toLine = tkNearest(line.x, line.z), toLane = tkNearest(lx, lz);
    G.near = function (x, z) {           // {i, d, side: metres right of the line, along: metres past point i}
      var q = toLine(x, z), dx = x - line.x[q.i], dz = z - line.z[q.i];
      q.side = -dx * line.hz[q.i] + dz * line.hx[q.i]; q.along = dx * line.hx[q.i] + dz * line.hz[q.i];
      return q;
    };
    G.lane = function (x, z) {           // the same for the pit lane; d is 99 (and i -1) away from it
      var q = toLane(x, z);
      if (q.i < 0) return {i: -1, d: 99, side: 99, s: 0, y: 0};
      var h = lh[q.i], dx = x - lx[q.i], dz = z - lz[q.i], along = dx * h[0] + dz * h[1];
      q.side = -dx * h[1] + dz * h[0]; q.s = ls[q.i] + along; q.y = ly[q.i];
      if (q.d > 60 || (q.i === 0 && along < -3) || (q.i === lx.length - 1 && along > 3)) return {i: -1, d: 99, side: q.side < 0 ? -99 : 99, s: q.s, y: 0};
      return q;
    };
    function at(i, side, y) { return [line.x[i] - line.hz[i] * side, y, line.z[i] + line.hx[i] * side]; }
    G.at = at;

    // ---- how wide the verge is, where the gravel is, where the kerbs are
    var wide = [[], []], edge = [[], []], soft = [[], []], hard = [[], []], kerb = [[], []], deck = [], brake = [], above = [], twin = [];
    var crossed = tkCrossings(line);     // where the road goes over or under itself
    for (i = 0; i < n; i += 4) {
      var close = 1e9, up = 0, level = false;           // the nearest other stretch of track; how far this one is above any close by
      for (j = 0; j < n; j += 4) {
        var ds = Math.abs(line.s[j] - line.s[i]);
        if (Math.min(ds, line.length - ds) < 90) continue;
        var dq = Math.pow(line.x[j] - line.x[i], 2) + Math.pow(line.z[j] - line.z[i], 2);
        if (dq < close) { close = dq; level = Math.abs(line.y[i] - line.y[j]) < 3; } if (dq < 5600) up = Math.max(up, line.y[i] - line.y[j]);
      }
      close = Math.sqrt(close);
      var bridge = close < 22 && crossed.some(function (s0) { var f = Math.abs(line.s[i] - s0); return Math.min(f, line.length - f) < 90; });
      var w = Math.max(TK_HALF + 2, Math.min(32, 0.45 * close)), inner = Math.max(TK_HALF + 1.5, Math.min(w, 0.8 / Math.max(Math.abs(bend[i]), 1e-6)));
      for (k = i; k < Math.min(n, i + 4); k++) { deck[k] = bridge; twin[k] = level && close < 22; above[k] = tkStep(4, 8, up); wide[0][k] = bend[i] < 0 ? inner : w; wide[1][k] = bend[i] > 0 ? inner : w; }
    }
    for (i = 0; i < n; i++) {            // braking: how fast the speed drops over the next 30 m or so
      var ahead = kmh[(i + 8) % n], here = kmh[i];
      brake.push(Math.max(0, Math.min(1, (here - ahead) / 45)));
    }
    brake = tkSmooth(brake, n, 5, true);
    for (k = 0; k < 2; k++) {
      var out = k ? -1 : 1;              // a bend to the left (below 0) sends cars to the right side
      for (i = 0; i < n; i++) {
        var most = 0, turn = 0;          // the sharpest bend to this outside, from 25 points back to 12 ahead
        for (j = -25; j <= 12; j++) { var b = bend[(i + j + n) % n] * out; if (b > most) { most = b; turn = (i + j + n) % n; } }
        var off = Math.max(0, Math.min(1, (most - 1 / 300) * 400));
        var tar = most > 1 / 75 || tkNoise(Math.round(turn / 60) * 7.3, 3.7) > (desert ? 0.4 : 0.72);      // sharp corners have tarmac run-off
        soft[k].push(tar ? 0 : off); hard[k].push(tar ? off : 0);
        var p7 = at(i, (k ? 1 : -1) * (TK_HALF + 1), 0), lane = G.lane(p7[0], p7[2]);
        kerb[k].push(lane.d < 11 ? 0 : Math.abs(bend[i]) > 1 / 210 ? 1 : 0);
        if (!walls) { edge[k].push(13.5 + 9.5 * off); continue; }
        // in the streets the wall stands just behind the kerb; only the sharpest corners have a little
        // run-off, at the end of a straight (where it is braked for), and there is no gravel
        var room = most > 1 / 40 && tkNoise(Math.round(turn / 60) * 7.3, 3.7) > 0.35 ? 5.5 * off : 0;
        edge[k].push((13.5 + 9.5 * off) * (1 - walls) + (TK_HALF + 2.6 + room) * walls);
        soft[k][i] *= 1 - walls; hard[k][i] = hard[k][i] * (1 - walls) + walls;
      }
      wide[k] = tkSmooth(wide[k], n, 6, true); kerb[k] = tkSmooth(kerb[k], n, 3, true);
      // the verge stops short of the water, and in a tunnel there are no kerbs
      if (bodies.length) for (i = 0; i < n; i++) {
        for (var dw = TK_HALF + 1; dw < wide[k][i] + 3; dw += 1.5) {
          var pw = at(i, (k ? 1 : -1) * dw, 0);
          if (water(pw[0], pw[2]).d < 1) { wide[k][i] = Math.max(TK_HALF + 2, Math.min(wide[k][i], dw - 2)); break; }
        }
      }
      if (marks.tunnels.length) for (i = 0; i < n; i++) if (tunnel(line.s[i])) kerb[k][i] = 0;
      // on the inside of a hairpin the verge stops short of the bend's middle, or the road's sides fold over
      // the road coming out of it
      // under a landmark across the road its sides stop well short of its feet (13.5 m out)
      marks.across.forEach(function (a) { for (var s = a[0]; s <= a[1]; s += 1) { var r = tkIndex(line, s); wide[k][r] = Math.min(wide[k][r], 11); } });
      for (i = 0; i < n; i++) if ((bend[i] > 0) === (k === 1) && wide[k][i] * Math.abs(bend[i]) > 0.85) wide[k][i] = Math.max(TK_HALF + 0.4, 0.85 / Math.abs(bend[i]));
      // nor does it reach over another stretch of road near its height (the leg out of a hairpin; two level
      // roads side by side already share the room between them)
      for (i = 0; i < n; i++) if (!deck[i] && !twin[i]) for (var dv = TK_HALF + 1; dv < wide[k][i] + 2; dv += 1.5) {
        var pv = at(i, (k ? 1 : -1) * dv, 0), qv = toLine(pv[0], pv[2]), fv = Math.abs(line.s[qv.i] - line.s[i]);
        if (Math.min(fv, line.length - fv) > 20 && qv.d < TK_HALF + 3 && Math.abs(line.y[qv.i] - line.y[i]) < 5) { wide[k][i] = Math.max(TK_HALF + 0.4, Math.min(wide[k][i], dv - 3)); break; }
      }
      soft[k] = tkSmooth(soft[k], n, 6, true); hard[k] = tkSmooth(hard[k], n, 6, true);
      edge[k] = tkSmooth(edge[k], n, 10, true).map(function (e, i) { return Math.min(e, Math.max(wide[k][i] - 0.8, TK_HALF + 0.3)); });
    }
    above = tkSmooth(above, n, 6, true);
    G.twin = twin;                       // another road at the same height right beside it: only a wall fits between
    G.edge = edge; G.wide = wide; G.deck = deck; G.brake = brake; G.kerb = kerb; G.soft = soft; G.hard = hard;

    // ---- the land: a net that is fine near the track and coarse far away
    var hiy = Math.max.apply(null, line.y), loy = Math.min.apply(null, line.y), hills = 5 + 0.3 * (hiy - loy);
    function net(v) {                    // the places of its lines across one direction
      var lo = Math.min.apply(null, v) - 160, hi = Math.max.apply(null, v) + 160, m = Math.ceil((hi - lo) / 22), o = [], q, g;
      for (q = 0; q <= m; q++) o.push(lo + (hi - lo) * q / m);
      for (q = 0, g = 30; q < 15; q++, g *= 1.36) { o.unshift(o[0] - g); o.push(o[o.length - 1] + g); }
      return o;
    }
    var nx = net(line.x), nz = net(line.z), W = nx.length, H = nz.length, land = new Float32Array(W * H);
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
      var gx = nx[i], gz = nz[j], sum = 0, wt = 0, low = 1e9, q2, wgt, q1 = 1e18, q0 = 1e18;
      for (k = 0; k < n + 8; k += 4) {
        q2 = Math.pow(line.x[k % n] - gx, 2) + Math.pow(line.z[k % n] - gz, 2); wgt = 1 / (q2 * q2 + 1);
        sum += wgt * line.y[k % n]; wt += wgt;
        // each stretch of track that passes close by: no higher than it, then no steeper than a bank
        if (q1 <= q2 && q1 <= q0 && q1 < 6400) low = Math.min(low, line.y[(k - 4) % n] + 1.3 * Math.max(0, Math.sqrt(q1) - 33));
        q0 = q1; q1 = q2;
      }
      var d = Math.min(300, toLine(gx, gz).d), l = G.lane(gx, gz), roll = tkNoise(gx / 260, gz / 260) + 0.5 * tkNoise(gx / 110 + 9, gz / 110) - 0.62;
      if (l.d < 40) low = Math.min(low, l.y);
      // a city is built on level terraces, so it rolls less; the desert has low dunes, long ridges that wander
      var lift = hills * roll * tkStep(60, 300, d);
      if (walls) lift *= 1 - 0.7 * walls;
      if (desert) { var ridge = 1 - Math.abs(2 * tkNoise(gx / 55 + 2.2 * tkNoise(gz / 170, gx / 170), gz / 140 + 7) - 1); lift = lift * 0.5 + 3.2 * ridge * ridge * tkStep(45, 160, d); }
      land[j * W + i] = Math.min(sum / wt, low) - 0.35 - 0.75 * (1 - tkStep(36, 60, Math.min(d, l.d + 14))) + lift;
    }
    function find(a, v) { var lo = 0, hi = a.length - 2; while (lo < hi) { var m = (lo + hi + 1) >> 1; if (a[m] <= v) lo = m; else hi = m - 1; } return lo; }
    function landAt(x, z) {
      var a = find(nx, x), b = find(nz, z), u = Math.max(0, Math.min(1, (x - nx[a]) / (nx[a + 1] - nx[a]))), v = Math.max(0, Math.min(1, (z - nz[b]) / (nz[b + 1] - nz[b]))), o = b * W + a;
      return (land[o] * (1 - u) + land[o + 1] * u) * (1 - v) + (land[o + W] * (1 - u) + land[o + W + 1] * u) * v;
    }

    // ---- the mesh
    var verts = [], index = [], chunks = [];
    function corner(p, look) { verts.push(p[0], p[1], p[2], 0, 1, 0, look[0], look[1], look[2], look[3], look[4], look[5], look[6], look[7], look[8], look[9]); return verts.length / TK_CORNER - 1; }
    function chunk(from, over) { if (index.length > from) chunks.push({first: from, count: index.length - from, deck: !!over}); }     // over: part of it is a bridge
    // across one side of the road: [side, height above the road, is kerb]
    var ACROSS = [0, 0.1, 0.22, 0.36, 0.5, 0.64, 0.8, 1], SKIRT = 5 + ACROSS.length, heights = [[], []], sides = [[], []], tall = [];
    var ring = 2 * (SKIRT + 1), rows = [];
    for (i = 0; i <= n; i++) {
      var r = i % n, along = i === n ? line.length : line.s[r], row = [];
      for (k = 0; k < 2; k++) {
        var sg = k ? 1 : -1, kk = kerb[k][r], wd = wide[k][r], kw = TK_HALF + 1.45 * kk, from = kw + 0.15, cut = [[TK_HALF, 0, 0], [TK_HALF + 0.25 * kk, 0.025 * kk, 1], [TK_HALF + 1.2 * kk, 0.07 * kk, 1], [kw, 0.055 * kk, 1]];
        ACROSS.forEach(function (f) { cut.push([from + (Math.max(wd, from + 0.5) - from) * f, -0.015, 0]); });
        // a road well above another one close by stands on a retaining wall, not on a cliff of grass (but in a
        // bowl of grass banks, setting.banks, on a bank)
        var foot = at(r, sg * wd, 0), ground0 = landAt(foot[0], foot[2]), wall = deck[r] || setting && setting.banks ? 0 : above[r] * tkStep(2.5, 5, line.y[r] - ground0);
        var hs = [], ss = [];
        cut.forEach(function (c, at0) {
          var p = at(r, sg * c[0], line.y[r] + c[1]), lane = G.lane(p[0], p[2]), e = edge[k][r];
          if (at0 > 3) {
            if (!deck[r]) p[1] += (landAt(p[0], p[2]) - 0.5 - p[1]) * tkStep(e + 1.2, Math.max(wd, e + 1.3), c[0]) * (1 - wall);
            if (lane.i >= 0) p[1] += (lane.y - 0.035 - p[1]) * (1 - tkStep(7, 13, lane.d));
          }
          hs.push(p[1] - line.y[r]); ss.push(c[0]);
          var run = tkStep(kw + 0.8, kw + 4.5, c[0]) * (1 - tkStep(e - 0.5, e + 2, c[0])), behind = 0;
          // tarmac up to the wall, a pavement behind it; past that the ground's shader makes streets and squares
          if (paved) { run = 1 - tkStep(e - 0.2, e + 0.6, c[0]); behind = (1 - run) * (1 - tkStep(e + 4.6, e + 5.4, c[0])); }
          row.push(corner(p, [sg * c[0], along, lane.side, lane.s, soft[k][r] * run, hard[k][r] * run, behind, brake[r], c[2] && kk > 0.02 ? kk : 0, 0]));
        });
        heights[k].push(hs); sides[k].push(ss);
        // a skirt down, or the side of the bridge, or the retaining wall
        var top = at(r, sg * wd, line.y[r] + hs[hs.length - 1]), q = top.slice(), face = [99, along, 99, 0, 0, 0, deck[r] ? 1 : tkStep(0.02, 0.2, wall), 0, 0, 0];
        q[1] -= deck[r] ? 1.7 : Math.max(1.2, wall > 0.02 ? top[1] - ground0 + 1 : 0); if (wall > 0.02) tall[r] = true;
        row.push(corner(top, face), corner(q, face));
      }
      rows.push(row);
    }
    var mark = index.length, over = false;
    for (i = 0; i < n; i++) {
      var a = rows[i], b2 = rows[i + 1];
      index.push(a[0], a[SKIRT + 1], b2[SKIRT + 1], a[0], b2[SKIRT + 1], b2[0]);       // the road
      for (s = 0; s < SKIRT; s++) {
        index.push(a[s + 1], a[s], b2[s], a[s + 1], b2[s], b2[s + 1]);
        s += SKIRT + 1; index.push(a[s], a[s + 1], b2[s + 1], a[s], b2[s + 1], b2[s]); s -= SKIRT + 1;
      }
      if (deck[i] && deck[(i + 1) % n]) {                      // the underside of a bridge, seen from the road below
        var under = [a[SKIRT], a[ring - 1], b2[SKIRT], b2[ring - 1]].map(function (v) {
          v *= TK_CORNER; return corner(verts.slice(v, v + 3), verts.slice(v + 6, v + TK_CORNER)); });
        index.push(under[0], under[3], under[1], under[0], under[2], under[3]);
      }
      over = over || deck[i] || tall[i];
      if (i % 24 === 23 || i === n - 1) { chunk(mark, over); mark = index.length; over = false; }
    }
    lanes.forEach(function (l) {          // the pit lane where it leaves the verge; on the road it lies just under it
      var last = null, was = 0, start = index.length, b = plan ? plan.b : 1;
      for (i = 0; i < l.n; i++) {
        if (last && (l.x[i] - l.x[was]) * l.hx[was] + (l.z[i] - l.z[was]) * l.hz[was] < 0.5) continue;      // standing in the box
        was = i;
        // on the garages' side it reaches under them along the row
        var more = plan && plan.pave ? (TK_FRONT + 1.2 - 5.2) * tkBetween3(l.s[i], plan.pave[0] - 30, plan.pave[0], plan.pave[1], plan.pave[1] + 30) : 0;
        var across = b > 0 ? [-6.4, -5.2, -2.6, 0, 2.6, 5.2, 5.2 + more, 6.4 + more] : [-6.4 - more, -5.2 - more, -5.2, -2.6, 0, 2.6, 5.2, 6.4];
        var strip = across.map(function (side, c) {
          var p = [l.x[i] - l.hz[i] * side, l.y[i] - 0.02, l.z[i] + l.hx[i] * side], q = G.near(p[0], p[2]), lane = G.lane(p[0], p[2]), road = line.y[q.i];
          if (Math.abs(q.side) < TK_HALF + 1.6) p[1] = Math.min(p[1], road - 0.06);
          if (c === 0 || c === across.length - 1) p[1] -= 0.9;
          return corner(p, [q.d < 60 ? q.side : 99, line.s[q.i] + q.along, lane.i < 0 ? side : lane.side, lane.i < 0 ? l.s[i] : lane.s, 0, 0, 0, 0, 0, 0]);
        });
        if (last) for (s = 0; s < across.length - 1; s++) index.push(last[s], last[s + 1], strip[s + 1], last[s], strip[s + 1], strip[s]);
        last = strip;
      }
      chunk(start);
    });
    // the painted line across the road and the grid, a little above it
    function paint(s0, s1, a, b, amount) {
      function spot(s, side) {
        var q = tkOn(line, tkBack(line, 0, -s));
        return corner([q.x - q.hz * side, q.y + 0.012, q.z + q.hx * side], [side, (s + line.length) % line.length, 99, 0, 0, 0, 0, 0, 0, amount]);
      }
      var v = [spot(s0, a), spot(s0, b), spot(s1, b), spot(s1, a)];
      index.push(v[0], v[1], v[2], v[0], v[2], v[3]);
    }
    mark = index.length;
    lanes.forEach(function (l) {          // the speed limit's two lines across the lane
      [l.limit0, l.limit1].forEach(function (s0) {
        if (s0 === undefined) return;
        var v = [[s0 - 0.25, -3.3], [s0 - 0.25, 3.3], [s0 + 0.25, 3.3], [s0 + 0.25, -3.3]].map(function (a) {
          var q = tkAt(l, a[0]), side = a[1] * (plan ? plan.b : 1), p = [q.x - q.hz * side, q.y - 0.008, q.z + q.hx * side];
          return corner(p, [99, 0, side, a[0], 0, 0, 0, 0, 0, 0.92]);
        });
        if (!plan || plan.b > 0) index.push(v[0], v[1], v[2], v[0], v[2], v[3]); else index.push(v[0], v[2], v[1], v[0], v[3], v[2]);
      });
    });
    paint(-0.5, 0.5, -TK_HALF, TK_HALF, 1);
    for (k = 0; k < 20; k++) {           // twenty boxes, 8 m apart, left and right in turn
      var c0 = k % 2 ? 2.9 : -2.9, s0 = -2.5 - 8 * k;
      paint(s0 - 0.18, s0, c0 - 1.35, c0 + 1.35, 0.92); paint(s0 - 1.9, s0, c0 - 1.35, c0 - 1.2, 0.92); paint(s0 - 1.9, s0, c0 + 1.2, c0 + 1.35, 0.92);
    }
    chunk(mark);
    // the land, in blocks so that those out of sight can be left out
    var base = verts.length / TK_CORNER;
    // By the water the land's corners within most of a square of the shore move onto it, so that the shore is
    // the quay's own line, not steps of the net; the land under the water drops well below it, so the quay
    // stands as a wall; and the land just ashore stays above the water.
    var shore = bodies.length ? new Uint8Array(W * H) : null, sx = shore && new Float64Array(W * H), sz = shore && new Float64Array(W * H);     // shore: 1 ashore, 2 on the quay, 3 in the water
    function size(i, j) { return Math.max(nx[Math.min(W - 1, i + 1)] - nx[i], nx[i] - nx[Math.max(0, i - 1)], nz[Math.min(H - 1, j + 1)] - nz[j], nz[j] - nz[Math.max(0, j - 1)]); }
    // a park (setting.marks {"park": true}): a lawn under it (gravel -1, which f1sim.web_gl draws as grass), not
    // the town's paving, in 4 m squares
    var parked = {};
    marks.items.forEach(function (m) {
      if (!m.park) return;
      for (var s = m.s0; s <= m.s1; s += 2) for (var off = m.off[0] - 3; off <= m.off[1] + 3; off += 2) {
        var p = at(tkIndex(line, s), m.sg * off, 0); parked[Math.floor(p[0] / 4) + "," + Math.floor(p[2] / 4)] = 1;
      }
    });
    for (j = 0; j < H; j++) for (i = 0; i < W; i++) {
      var px = nx[i], pz = nz[j], py = land[j * W + i], stone = 0, earth = -(parked[Math.floor(px / 4) + "," + Math.floor(pz / 4)] || 0);
      if (shore) {
        var cs = size(i, j), wq = water(px, pz), o1 = j * W + i;
        shore[o1] = 1;
        if (wq.exact && Math.abs(wq.d) < 0.75 * cs) { px = wq.x; pz = wq.z; py = Math.max(landAt(px, pz), wq.level + 1); stone = 1; shore[o1] = 2; }
        else if (wq.d < 0) { py = wq.level - 10; stone = 1; shore[o1] = 3; }
        else if (wq.d < 2.6 * cs) py = Math.max(py, wq.level + 1);
        sx[o1] = px; sz[o1] = pz;
      }
      corner([px, py, pz], [99, 0, 99, 0, stone ? 0 : earth, 0, stone, 0, 0, 0]);
    }
    for (var bj = 0; bj < H - 1; bj += 14) for (var bi = 0; bi < W - 1; bi += 14) {
      mark = index.length;
      for (j = bj; j < Math.min(H - 1, bj + 14); j++) for (i = bi; i < Math.min(W - 1, bi + 14); i++) {
        var o = base + j * W + i; index.push(o, o + W, o + W + 1, o, o + W + 1, o + 1);
      }
      chunk(mark);
    }
    // the water: flat, over every square of the net that is in it or on its quay, so its edge is the quay's
    // line; its corners carry 2 as the stone channel, which f1sim.web_gl draws as water
    if (shore) {
      var wet = {};
      function wc(i, j) { var o = j * W + i; if (wet[o] === undefined) wet[o] = corner([sx[o], water(sx[o], sz[o]).level, sz[o]], [99, 0, 99, 0, 0, 0, 2, 0, 0, 0]); return wet[o]; }
      for (bj = 0; bj < H - 1; bj += 14) for (bi = 0; bi < W - 1; bi += 14) {
        mark = index.length;
        for (j = bj; j < Math.min(H - 1, bj + 14); j++) for (i = bi; i < Math.min(W - 1, bi + 14); i++) {
          var o2 = j * W + i;
          var sh = [shore[o2], shore[o2 + 1], shore[o2 + W], shore[o2 + W + 1]];
          if (sh.indexOf(1) >= 0 || sh.indexOf(3) < 0) continue;
          var c00 = wc(i, j), c01 = wc(i, j + 1), c11 = wc(i + 1, j + 1), c10 = wc(i + 1, j);
          index.push(c00, c01, c11, c00, c11, c10);
        }
        chunk(mark);
      }
    }
    verts = new Float32Array(verts); index = new Uint32Array(index);
    // smooth normals, and a ball round each block
    function V(a, b) { return verts[a * TK_CORNER + b]; }
    for (i = 0; i < index.length; i += 3) {
      var A = index[i], B = index[i + 1], D = index[i + 2], ux = V(B, 0) - V(A, 0), uy = V(B, 1) - V(A, 1), uz = V(B, 2) - V(A, 2), vx = V(D, 0) - V(A, 0), vy = V(D, 1) - V(A, 1), vz = V(D, 2) - V(A, 2);
      var N = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
      [A, B, D].forEach(function (v) { for (k = 0; k < 3; k++) verts[v * TK_CORNER + 3 + k] += N[k]; });
    }
    for (i = 0; i < verts.length; i += TK_CORNER) { var u = tkUnit([verts[i + 3], verts[i + 4] - 1, verts[i + 5]]); for (k = 0; k < 3; k++) verts[i + 3 + k] = u[k]; }
    chunks.forEach(function (c) {
      var lo = [1e9, 1e9, 1e9], hi = [-1e9, -1e9, -1e9];
      for (i = c.first; i < c.first + c.count; i++) for (k = 0; k < 3; k++) { var v = V(index[i], k); lo[k] = Math.min(lo[k], v); hi[k] = Math.max(hi[k], v); }
      c.at = [0, 1, 2].map(function (k) { return (lo[k] + hi[k]) / 2; });
      c.r = tkFar(tkFar(hi[0] - lo[0], hi[1] - lo[1]), hi[2] - lo[2]) / 2;
    });
    G.verts = verts; G.index = index; G.chunks = chunks;
    G.land = landAt;                     // the land's alone, without the verges
    G.height = function (x, z) {         // the ground's height anywhere
      var q = G.near(x, z), k = q.side > 0 ? 1 : 0, a = Math.abs(q.side);
      if (q.d > 60 || a > wide[k][q.i]) return landAt(x, z);
      var ss = sides[k][q.i], hs = heights[k][q.i], next = (q.i + 1) % n, step = Math.max(1, tkFar(line.x[next] - line.x[q.i], line.z[next] - line.z[q.i]));
      var road = line.y[q.i] + (line.y[next] - line.y[q.i]) / step * q.along;
      if (a <= ss[0]) return road;
      for (var c = 1; c < ss.length; c++) if (a <= ss[c]) return road + hs[c - 1] + (hs[c] - hs[c - 1]) * (a - ss[c - 1]) / Math.max(ss[c] - ss[c - 1], 1e-3);
      return landAt(x, z);
    };
    // How far what is drawn stands above y at x, z (below 0: clear), for the chase camera's lines of sight. The road
    // and its sides, walls and skirts as drawn, on a net of 1 m (made the first time it is asked): each square keeps
    // the spans of height they fill (a road, and a bridge 6 m over it, are two), so a line under a bridge passes and
    // one by a retaining wall of a road above does not, wherever the road nearest is; elsewhere the land.
    var solid = null;
    G.over = function (x, z, y) {
      if (!solid) {
        solid = new Map();
        var put = function (px, pz, py) {
          var key = Math.floor(px) * 131072 + Math.floor(pz), c = solid.get(key);
          if (!c) { solid.set(key, [py, py]); return; }
          for (var h = 0; h < c.length; h += 2) if (py > c[h] - 1.2 && py < c[h + 1] + 1.2) { if (py < c[h]) c[h] = py; if (py > c[h + 1]) c[h + 1] = py; return; }
          c.push(py, py);
        };
        for (var t = 0; t < index.length; t += 3) {
          var a = index[t] * TK_CORNER, b = index[t + 1] * TK_CORNER, c = index[t + 2] * TK_CORNER;
          if (verts[a + 6] === 99 && verts[b + 6] === 99 && verts[c + 6] === 99) continue;      // (the land net: below)
          if (verts[a + 12] > 1.5) continue;                                                       // (water)
          var P = [[verts[a], verts[a + 1], verts[a + 2]], [verts[b], verts[b + 1], verts[b + 2]], [verts[c], verts[c + 1], verts[c + 2]]];
          for (var e = 0; e < 3; e++) {        // its sides, so that a wall standing upright is there too
            var p0 = P[e], p1 = P[(e + 1) % 3], m = Math.max(1, Math.ceil(tkFar(p1[0] - p0[0], p1[2] - p0[2]) / 0.5), Math.ceil(Math.abs(p1[1] - p0[1]) / 0.8));
            for (var u = 0; u <= m; u++) put(p0[0] + (p1[0] - p0[0]) * u / m, p0[2] + (p1[2] - p0[2]) * u / m, p0[1] + (p1[1] - p0[1]) * u / m);
          }
          var x0 = Math.floor(Math.min(P[0][0], P[1][0], P[2][0])), x1 = Math.max(P[0][0], P[1][0], P[2][0]), z0 = Math.floor(Math.min(P[0][2], P[1][2], P[2][2])), z1 = Math.max(P[0][2], P[1][2], P[2][2]);
          var det = (P[1][2] - P[2][2]) * (P[0][0] - P[2][0]) + (P[2][0] - P[1][0]) * (P[0][2] - P[2][2]);
          if (Math.abs(det) < 1e-6) continue;
          for (var cx = x0 + 0.5; cx < x1; cx += 1) for (var cz = z0 + 0.5; cz < z1; cz += 1) {
            var l1 = ((P[1][2] - P[2][2]) * (cx - P[2][0]) + (P[2][0] - P[1][0]) * (cz - P[2][2])) / det, l2 = ((P[2][2] - P[0][2]) * (cx - P[2][0]) + (P[0][0] - P[2][0]) * (cz - P[2][2])) / det;
            if (l1 >= 0 && l2 >= 0 && l1 + l2 <= 1) put(cx, cz, l1 * P[0][1] + l2 * P[1][1] + (1 - l1 - l2) * P[2][1]);
          }
        }
        solid.forEach(function (c) {           // spans that grew into each other become one
          if (c.length < 4) return;
          var o = [], q = [];
          for (var h = 0; h < c.length; h += 2) q.push([c[h], c[h + 1]]);
          q.sort(function (a, b) { return a[0] - b[0]; }).forEach(function (r) {
            if (o.length && r[0] < o[o.length - 1] + 1.2) o[o.length - 1] = Math.max(o[o.length - 1], r[1]); else o.push(r[0], r[1]);
          });
          c.length = 0; c.push.apply(c, o);
        });
      }
      var s = solid.get(Math.floor(x) * 131072 + Math.floor(z)), most = -1;
      if (s && y > s[0] - 0.3) { for (var h = 0; h < s.length; h += 2) if (y > s[h] - 0.3) most = Math.max(most, s[h + 1] - y); return most; }
      return landAt(x, z) - y;
    };
    line.ground = G;                     // (the chase camera keeps to the room between the road's walls)
    return G;
  }

  // ---- the pit complex: decoration round the real pit lane
  // The lane's path, where a car stops and the speed limit's lines are the race's own (tkLane in
  // f1sim.web_track); the garages, the wall, the boxes' paint and the crew are put round them.
  // Lane space: s metres along the lane, o metres from the middle of the fast lane towards the
  // garages (the track is on the other side). The boxes are TK_BOX from it, the garages' front wall
  // TK_FRONT, the pit wall's face TK_WALL on the track's side (as tools/blender/world_pit.py).
  var TK_FRONT = 8, TK_WALL = 3.75;
  // {b (the garages' side, as lane.boxSide), bays: [{s, j (12 m steps from the box), deep (share of a
  // garage's depth that fits)}], main (the bay of lane.box), wall: [{s, o}], items (fixed parts, as
  // tkDress's), team (parts in a bay's colours: {.., bay}), pave [s0, s1] (the apron in front of the
  // garages), lines [entry from, entry to, exit from, exit to] (lane metres where the track's edge
  // line stays painted), covers(x, z) (is that place part of the complex)} or null without a lane.
  // count: how many teams there are.
  function tkPitPlan(line, l, count) {
    if (!l || !l.boxes) return null;
    var b = l.boxSide, plan = {b: b, bays: [], main: -1, wall: [], items: [], team: []}, j, k;
    var toTrack = tkNearest(line.x, line.z), toLane = tkNearest(l.x, l.z);
    function spot(s) { return tkAt(l, Math.max(0, Math.min(l.length, s))); }
    function place(s, o, along) { var p = spot(s); return [p.x - p.hz * o * b + p.hx * along, p.z + p.hx * o * b + p.hz * along]; }
    // is the rectangle o0..o1 across, a0..a1 along, at least "road" metres from the track's middle,
    // and clear of the lane's other stretches?
    function free(s, o0, o1, a0, a1, road) {
      for (var u = 0; u <= 6; u++) for (var v = 0; v <= 3; v++) {
        var q = place(s, o0 + (o1 - o0) * u / 6, a0 + (a1 - a0) * v / 3), t = toTrack(q[0], q[1]), w = toLane(q[0], q[1]);
        if (t.d < road || (w.d < 9 && Math.abs(l.s[w.i] - s) > 30)) return false;
      }
      return true;
    }
    // headings: +x of the model towards the lane (from the garages' side), or towards the garages,
    // or against the way the cars come; the slope follows the lane under the model's +z
    function facing(p, way) { return way === "lane" ? Math.atan2(b * p.hx, b * p.hz) : way === "garages" ? Math.atan2(-b * p.hx, -b * p.hz) : Math.atan2(p.hz, -p.hx); }
    function add(list, mesh, s, o, along, way, more) {
      var p = spot(s + along), q = place(s, o, along), h = facing(spot(s), way), o2 = {mesh: mesh, x: q[0], y: p.y - 0.02, z: q[1], heading: h, slope: p.slope * (Math.sin(h) * p.hx + Math.cos(h) * p.hz), scale: 1, tint: null, pit: true};
      for (var key in more || {}) o2[key] = more[key];
      list.push(o2); return o2;
    }
    // the bays: every 12 m from the box, where the lane runs nearly straight and a garage (or a
    // shallower one) fits; as many in a row as there are teams
    var ok = {};
    for (j = -16; j <= 16; j++) {
      var s = l.box + 12 * j, flat = true;
      if (s - 6 < l.road0 + 6 || s + 6 > l.road1 - 6) continue;
      for (k = -6; k <= 6; k += 2) if (Math.abs(spot(s + k).k) > 1 / 260) flat = false;
      if (!flat && j) continue;
      for (var deep = 1; deep > 0.5; deep -= 0.15) if (free(s, TK_FRONT - 2.7 * deep, TK_FRONT + 14.3 * deep + 1, -6.2, 6.2, TK_HALF + 3)) { ok[j] = deep; break; }
    }
    if (ok[0]) {
      var lo = 0, hi = 0, want = Math.max(count || 0, 10);
      while (hi - lo + 1 < want) {
        var up = ok[hi + 1] !== undefined, down = ok[lo - 1] !== undefined;
        if (up && (!down || hi <= -lo)) hi++; else if (down) lo--; else break;
      }
      for (j = lo; j <= hi; j++) plan.bays.push({s: l.box + 12 * j, j: j, deep: ok[j]});
      plan.main = -lo;
    }
    // the pit wall all along the lane's own road, as near the fast lane as the room to the track asks
    for (s = l.road0 + 2; s <= l.road1 - 2; s += 4) {
      var room = toTrack.apply(null, place(s, -TK_WALL - 0.7, 0)).d - TK_HALF - 1.2, face = TK_WALL + Math.min(0, room);
      if (face >= 2.5 && free(s, -face - 0.7, -face + 0.4, -2, 2, TK_HALF + 0.9)) plan.wall.push({s: s, o: -face});
    }
    // one unbroken wall: each piece reaches from the joint before it to the joint after it (two
    // neighbours meet halfway between their offsets), 2 cm longer, so no sky shows between pieces
    // where the lane bends or the wall steps; the boards on two pieces keep their few centimetres apart
    plan.wall.forEach(function (w, i) {
      function joint(n, sg) { return place(w.s + 2 * sg, n && Math.abs(n.s - w.s) < 4.01 ? (n.o + w.o) / 2 : w.o, 0); }
      var p = joint(plan.wall[i - 1], -1), q = joint(plan.wall[i + 1], 1), o2 = add(plan.items, "pitwall", w.s, w.o, 0, "garages");
      o2.x = (p[0] + q[0]) / 2; o2.z = (p[1] + q[1]) / 2; o2.heading = Math.atan2(-b * (q[0] - p[0]), -b * (q[1] - p[1]));
      o2.scale = [1, 1, (tkFar(q[0] - p[0], q[1] - p[1]) + 0.02) / 4];
    });
    function wallAt(s) { var o = null; plan.wall.forEach(function (w) { if (Math.abs(w.s - s) <= 2.01) o = w.o; }); return o; }
    // a bay: the garage, its box, the gantry over it, the team's stand on the wall, tyres and a trolley
    plan.bays.forEach(function (bay, i) {
      var s = bay.s;
      add(plan.team, "garage", s, TK_FRONT, 0, "lane", {scale: [bay.deep, 1, 1], bay: i});
      add(plan.items, "pitbox", s, TK_BOX, 0, "lane");
      add(plan.team, "pitgantry", s, TK_BOX, 0, "lane", {bay: i});
      add(plan.team, "trolley", s, TK_BOX + 3.4, 4.8, "lane", {bay: i});
      add(plan.items, "tyrerack", s, TK_BOX + 3.0, -5.3, "lane", {tyre: [[0.9, 0.16, 0.18], [0.97, 0.8, 0.12], [0.95, 0.95, 0.95]][(i + 3) % 3]});
      var w = wallAt(s); if (w !== null && w < -3.4) add(plan.team, "pitstand", s, w, 0, "garages", {bay: i});      // it reaches 2.2 m over the lane
    });
    if (plan.bays.length) {
      var first = plan.bays[0], last = plan.bays[plan.bays.length - 1], tower = 0;
      add(plan.items, "garage_end", first.s - 6.6, TK_FRONT, 0, "lane", {scale: [first.deep, 1, 1]});
      add(plan.items, "garage_end", last.s + 6.6, TK_FRONT, 0, "lane", {scale: [last.deep, 1, 1]});
      // race control: at the end of the row towards the exit, else the other one
      [[last.s + 15.2, 1], [first.s - 15.2, -1]].some(function (t) {
        if (!free(t[0], TK_FRONT - 2.2, TK_FRONT + 13.6, -7.4, 7.4, TK_HALF + 3)) return false;
        add(plan.items, "tower", t[0], TK_FRONT + 0.4, 0, "lane"); tower = t[1];
        return true;
      });
      plan.pave = [first.s - 7 - (tower < 0 ? 16 : 0), last.s + 7 + (tower > 0 ? 16 : 0)];
    }
    // the speed limit's signs where it begins and ends, and the light at the end of the lane
    function aside(mesh, s) {
      var w = wallAt(s);
      for (var o = w === null ? -2.9 : w + 0.45, n = 0; n < 2; n++, o = 2.9) if (free(s, o - 0.4, o + 0.4, -0.6, 0.6, TK_HALF + 0.8)) { add(plan.items, mesh, s, o, 0, "back"); return; }
    }
    aside("pitsign", l.limit0); aside("pitsign", l.limit1); aside("pitlight", Math.min(l.limit1 + 12, l.road1 - 3));
    // the track's edge line stays painted where the lane runs beside it, up to where a car crosses it
    var sa = null, sb = null;
    for (k = 0; k < l.n; k++) if (Math.abs(l.side[k]) > TK_HALF) { if (sa === null) sa = l.s[k]; sb = l.s[k]; }
    plan.lines = sa === null ? [0, 0, 0, 0] : [sa, l.road0 + 6, l.road1 - 6, sb];
    // what the complex covers, so that nothing else is put there
    var s0 = plan.wall.length ? plan.wall[0].s : l.box, s1 = plan.wall.length ? plan.wall[plan.wall.length - 1].s : l.box;
    if (plan.pave) { s0 = Math.min(s0, plan.pave[0]); s1 = Math.max(s1, plan.pave[1]); }
    // for the paddock behind the building (tkDress): a place, a free rectangle, the heading towards the lane
    plan.place = place; plan.free = free; plan.lane = function (s) { return facing(spot(s), "lane"); };
    plan.back = plan.bays.length ? TK_FRONT + 14.3 * Math.min.apply(null, plan.bays.map(function (y) { return y.deep; })) + 2 : 0;
    plan.covers = function (x, z, more) {
      var w = toLane(x, z); if (w.d > Math.max(40, (plan.yard || 0) + 10)) return false;
      var p = spot(l.s[w.i]), o = ((x - p.x) * -p.hz + (z - p.z) * p.hx) * b, s = l.s[w.i];
      return s > s0 - 12 && s < s1 + 12 && o > -TK_WALL - 3 - (more || 0) && o < (plan.pave && s > plan.pave[0] - 4 && s < plan.pave[1] + 4 ? plan.yard || TK_FRONT + 16 : 8) + (more || 0);
    };
    return plan;
  }

  // The crew of one stop (decoration) round the box at car.boxS: out of the garage some seconds
  // before the car comes, waiting beside the box, at the wheels while it stands, stepping back as it
  // leaves, then in again. Nobody stands where a car drives: the lane's side keeps to the edge of
  // the fast lane, the jacks wait out of the way. Places in the car's frame at its box: w metres
  // towards the garages from its middle, z forward; look: what each one faces.
  var TK_CREW = (function () {
    var c = [];
    [1.8, -1.8].forEach(function (zz) {
      [1, -1].forEach(function (sg) {
        var lane = sg < 0;
        function step(p, g) { return lane ? [p[0], p[1] - 0.7] : g; }
        c.push({work: "crew_gun", wait: "crew_gun", after: "crew_stand", at: [sg * 1.78, zz], ready: lane ? [-1.85, zz + 0.3] : [2.5, zz + 0.3], look: [sg * 0.8, zz]});
        c.push({work: "crew_wheel", wait: "crew_wheel", after: "crew_wheel", at: [sg * (lane ? 2.05 : 2.2), zz - sg * 0.95], ready: lane ? [-2.05, zz + 0.95 + 0.6] : [2.9, zz - 0.95 + 0.6], look: [sg * 0.8, zz]});
        c.push({work: "crew_kneel", wait: "crew_stand", after: "crew_stand", at: [sg * (lane ? 1.95 : 2.0), zz + sg * 0.8], ready: lane ? [-2.05, zz - 0.8 - 0.4] : [3.0, zz + 0.8], look: [sg * 0.8, zz]});
        c.slice(-3).forEach(function (m) { m.out = step(m.at, m.ready); });
      });
    });
    c.push({work: "crew_jack", wait: "crew_jack", after: "crew_jack", at: [0, 4.45], ready: [0, 4.6], out: [2.3, 5.4], look: [0, 0]});
    c.push({work: "crew_jack", wait: "crew_jack", after: "crew_jack", at: [0, -4.0], ready: [1.9, -4.6], out: [1.9, -4.6], look: [0, 0], aside: [1.9, 0]});
    c.push({work: "crew_stand", wait: "crew_stand", after: "crew_stand", at: [1.6, 0.1], ready: [2.2, 0.1], out: [2.2, 0.1], look: [0, 0.1]});
    return c;
  })();
  // car: {clock (its own clock time), arrive and leave (clock times in the box), boxS (lane metres)};
  // look: {paint, second, accent}. Adds the crew to out, as tkDress's list.
  function tkCrew(l, plan, car, look, out) {
    var t = car.clock, A = car.arrive, L = car.leave;
    if (!(A > 0) || !(L >= A) || t < A - 7 || t > L + 4.5) return out;
    var p = tkAt(l, car.boxS), b = plan.b, door = TK_FRONT - TK_BOX - 0.9;
    function world(q) { var o = TK_BOX + q[0]; return [p.x - p.hz * o * b + p.hx * q[1], p.z + p.hx * o * b + p.hz * q[1]]; }
    function mix(a, c, u) { return [a[0] + (c[0] - a[0]) * u, a[1] + (c[1] - a[1]) * u]; }
    TK_CREW.forEach(function (m, i) {
      var d = (i % 5) * 0.08, home = [door, m.ready[1] * 0.6], at, mesh, face = m.look, u;
      if (t < A - 4.4 + d) { u = tkEase((t - A + 7 - d) / 2.6); at = mix(home, m.ready, u); mesh = u < 1 ? "crew_stand" : m.wait; if (u < 1) face = m.ready; }
      else if (t < A + 0.15 + d) { at = m.ready; mesh = m.wait; if (m.aside) face = m.aside; }
      else if (t < L - 0.7) { u = tkEase((t - A - 0.15 - d) / 0.45); at = mix(m.ready, m.at, u); mesh = u > 0.5 ? m.work : m.wait; }
      else if (t < L + 1.3) { u = tkEase((t - L + 0.7) / 0.5); at = mix(m.at, m.out, u); mesh = u > 0.5 ? m.after : m.work; if (m.aside && u > 0.5) face = m.aside; }
      else { u = tkEase((t - L - 1.3 - d) / 2.6); at = mix(m.out, home, u); mesh = "crew_stand"; face = home; }
      if (tkFar(face[0] - at[0], face[1] - at[1]) < 0.05) face = m.look;
      var q = world(at), f = world(face);
      out.push({mesh: mesh, x: q[0], y: p.y - 0.02 + p.slope * at[1], z: q[1], heading: Math.atan2(-(f[1] - q[1]), f[0] - q[0]), slope: 0, scale: 1,
        paint: look.paint, second: look.second, accent: look.accent, pit: true});
    });
    return out;
  }

  // The city's and the desert's buildings (tools/blender/FORMAT.md, "The city and the desert"), in metres, as
  // the models in world.tkm measure (tests/test_web_world.py checks): [length along z, depth behind the front
  // wall, height, reach in front of it (cornices, balconies, awnings)].
  var TK_BUILDINGS = {
    old_a: [19.2, 12.6, 24.9, 1.7], old_b: [26.6, 13.3, 32.3, 0.9], old_c: [25, 12.5, 23.8, 1.7],
    flat_a: [22.2, 14.7, 35, 1.4], flat_b: [27.6, 18.3, 57.1, 0.3], flat_c: [22.2, 14.7, 26, 0.6],
    glass_a: [36.6, 30.3, 164, 1.72], glass_b: [39.6, 31.8, 115, 1.72], glass_c: [35.8, 32.3, 206.4, 1.72],
    low_a: [24.7, 16.3, 9.3, 1.8], low_b: [21.9, 17.7, 12.5, 0.1],
    resort_a: [72, 52.1, 143, 1.6], resort_b: [72, 58.1, 152, 1.6], resort_c: [72, 46.1, 116.5, 1.6]
  };
  // The landmarks' footprints, as their models in world.tkm measure (tests/test_web_world.py checks): [x from, x to,
  // z from, z to, height] in the model's own space (+x its front, z along it)
  var TK_MARKS = {
    sphere: [-78.5, 78.5, -78.5, 78.5, 112], lattice_tower: [-31.1, 31.1, -31.1, 31.1, 165], bigwheel: [-16, 16, -80.2, 80.2, 168.2],
    ferris: [-15, 19.6, -23.5, 23.5, 48.9], three_towers: [-60, 0, -125, 215, 201], tunnel: [-7.8, 7.8, -5, 5, 17.5], tunnel_end: [-10.8, 10.8, -1.7, 0.3, 9.5],
    yacht_a: [-4.4, 4.4, -24.1, 22.5, 15.9], yacht_b: [-3.1, 3.1, -14.1, 12.5, 6.6], boat: [-1.5, 1.5, -5.1, 4.5, 2.5], jetty: [-1.5, 1.5, -10, 10, 1.4],
    casino: [-32.5, 1.6, -30.8, 30.8, 36.5], oldwall: [-3, 0.6, -4, 4, 10.2], oldwall_tower: [-7.1, 4.1, -5.6, 5.6, 13.7], maiden_tower: [-8.5, 12.2, -8.5, 8.5, 29],
    flame_tower: [-27, 28.2, -27, 27, 182], marina_hotel: [-46, 46, -100, 100, 60],
    garden: [-15, 15, -20, 20, 4], pool: [-15.2, 15.2, -30.2, 30.2, 4.9]
  };
  // what else a building keeps clear of: [length along z, depth behind the front, reach in front of it]
  var TK_FOOT = {stand_a: [20, 16.5, 1.6], stand_b: [20, 10.4, 0], screen: [9.6, 1.5, 0.6], marshal: [3.2, 2.2, 0.9]};
  // What stands around the circuit: a list of {mesh, x, y, z, heading, slope, scale, tint}.
  // heading: 0 looks along +z, in radians towards +x; scale: a number or [x, y, z]; tint: [r, g, b].
  // Parts in a team's colours take paint, second, accent and tyre ([r, g, b] each) and, for their
  // numbers and logos, car (a team's car from teams, or a dressed car: f1sim.web_livery).
  // Each kind of thing is one small function; add another and call it at the end.
  // ground: tkGround's answer (near, lane, height, edge, ...). plan: tkPitPlan's, or null.
  // teams: [{name, key, look, numbers, car}] from tkLivery, in the race's order; may be empty.
  // setting: where the circuit lies (f1sim.web_setting), or nothing for open country by day.
  function tkDress(line, lanes, bend, ground, teams, plan, setting) {
    var out = [], rnd = tkRandom(20247), n = line.n;
    var around = setting && setting.around || "country", city = around === "city", sand = around === "desert";
    var masts = !!setting && setting.light !== undefined && setting.light !== "day", palms = setting && setting.palms || 0;
    var wet = ground.water ? function (x, z) { return ground.water(x, z) < 2 ? 1 : 0; } : null;     // (water: tkGround)
    function put(mesh, x, z, heading, more) {
      var o = {mesh: mesh, x: x, y: ground.height(x, z), z: z, heading: heading, slope: 0, scale: 1, tint: null};
      for (var k in more || {}) o[k] = more[k];
      if (!wet || !wet(x, z)) out.push(o);          // nothing stands in the sea
      return o;
    }
    function clear(x, z, road, lane) { return ground.near(x, z).d > road && ground.lane(x, z).d > lane; }
    function heading(i) { return Math.atan2(line.hx[i], line.hz[i]); }
    function index(s) { return Math.floor(tkBack(line, 0, -s) * n) % n; }
    function noise(s, seed) { return tkNoise(s / 260 + seed * 17.3, seed * 5.1); }

    // The trackside cameras of f1sim.web_track: no high fence in front of them, and no tree, stand or
    // screen between them and the stretch of road that each one films.
    var cams = tkCams(line, bend, setting).map(function (m) {
      var sight = [m[0], m[2]], reach = 0, ys = sight.ys = [m[1]];
      for (var i = 0; i < n; i++) {
        var d = Math.abs(m[3] - line.s[i] - 40) % line.length; d = Math.min(d, line.length - d);
        if (m.cover ? (line.s[i] - m.cover[0] + 2 * line.length) % line.length > m.cover[1] - m.cover[0] : d >= line.cams.every / 2 + 15) continue;
        sight.push(line.x[i], line.z[i]); ys.push(line.y[i]); reach = Math.max(reach, tkFar(line.x[i] - m[0], line.z[i] - m[2]));
      }
      if (m.target) { sight.push(m.target[0], m.target[1]); ys.push(1e9); reach = Math.max(reach, tkFar(m.target[0] - m[0], m.target[1] - m[2])); }      // (and its landmark)
      sight.reach = reach; return sight;
    });
    function inSight(x, z, room) {       // is it within room metres of a line from a camera to its road?
      return cams.some(function (m) {
        var px = x - m[0], pz = z - m[1];
        if (tkFar(px, pz) > m.reach + room) return false;
        for (var i = 2; i < m.length; i += 2) {
          var dx = m[i] - m[0], dz = m[i + 1] - m[1], u = Math.max(0, Math.min(1, (px * dx + pz * dz) / (dx * dx + dz * dz)));
          if (tkFar(px - dx * u, pz - dz * u) < room) return true;
        }
        return false;
      });
    }
    function below(x, z, top, room) {     // within room metres of a camera's lines, is a thing top metres up low enough under them all?
      return cams.every(function (m, k) {
        var px = x - m[0], pz = z - m[1];
        if (tkFar(px, pz) > m.reach + room) return true;
        for (var i = 2; i < m.length; i += 2) {
          var dx = m[i] - m[0], dz = m[i + 1] - m[1], u = Math.max(0, Math.min(1, (px * dx + pz * dz) / (dx * dx + dz * dz)));
          if (tkFar(px - dx * u, pz - dz * u) < room && m.ys[0] + (m.ys[i / 2] + 0.6 - m.ys[0]) * u < top + 1.5) return false;
        }
        return true;
      });
    }
    function filmed(x, z) { return cams.some(function (p) { return tkFar(p[0] - x, p[1] - z) < 40; }); }

    // Where the circuit crosses itself, is the road nearest to x, z another stretch, well above or
    // below the one at point r? (its height is not this stretch's height there)
    function other(x, z, r) {
      var q = ground.near(x, z).i, far = Math.abs(line.s[q] - line.s[r]);
      return Math.min(far, line.length - far) > 90 && Math.abs(line.y[q] - line.y[r]) > 2.5;
    }
    // Barriers on both sides: pieces of exactly 4 m from one point of the edge to the next.
    function walledAt(s) {               // a stretch walled in on both sides ("wallsAt": [[from, to], ...] shares of the lap)
      return (setting && setting.wallsAt || []).some(function (w) { var f = s / line.length; return f >= w[0] && f <= w[1]; });
    }
    function barriers() {
      for (var k = 0; k < 2; k++) {
        var sg = k ? 1 : -1, path = [], i;
        for (i = 0; i <= n; i++) path.push(ground.at(i % n, sg * ground.edge[k][i % n], 0));
        var p = path[0], s = 0, pi = 0;
        for (i = 1; i <= n;) {
          var dx = path[i][0] - p[0], dz = path[i][2] - p[2], d = tkFar(dx, dz);
          // round the inside of a hairpin the edge hardly moves while the road turns: in the streets a shorter
          // piece every 6 m of road there, so that the wall runs on round it
          var tight = city && d >= 1 && d < 4 && line.s[i % n] - line.s[pi % n] > 6 && line.s[i % n] > line.s[pi % n];
          if (d < 4 && !tight) { i++; continue; }
          // the point 4 m away on the way to path[i]
          var a = path[i - 1], u = 1, lo = 0, hi = 1;
          for (var t = 0; t < 12 && !tight; t++) { u = (lo + hi) / 2; if (tkFar(a[0] + (path[i][0] - a[0]) * u - p[0], a[2] + (path[i][2] - a[2]) * u - p[2]) < 4) lo = u; else hi = u; }
          var q = [a[0] + (path[i][0] - a[0]) * u, 0, a[2] + (path[i][2] - a[2]) * u], mx = (p[0] + q[0]) / 2, mz = (p[2] + q[2]) / 2, len = tight ? d : 4;
          var r = i % n, over0 = other(p[0], p[2], r), over1 = other(q[0], q[2], r), crossing = over0 || over1 || other(mx, mz, r);
          var y0 = over0 ? line.y[r] : ground.height(p[0], p[2]), y1 = over1 ? line.y[r] : ground.height(q[0], q[2]);
          // (in the streets, where the ground there is another stretch's, the wall stands at this road's height)
          if (city && Math.abs(y0 - line.y[r]) > 1.5) y0 = line.y[r];
          if (city && Math.abs(y1 - line.y[r]) > 1.5) y1 = line.y[r];
          s += len; pi = i;
          // (a piece that would still stand steeper than any road is left out)
          // (in the streets a wall runs wherever the road has an edge, but where the pit lane meets it)
          if (ground.edge[k][r] > TK_HALF + (city ? 0.5 : ground.twin[r] ? 0.9 : 1.2) && Math.abs(y1 - y0) < 0.3 * len && (crossing || clear(mx, mz, TK_HALF + (city ? 0.4 : 1), city ? 6.5 : 12))) {
            // (in the streets it is all walls and fences: their cameras stand higher)
            var h = Math.atan2(q[0] - p[0], q[2] - p[2]), wall = city || (noise(s, k + 1) > 0.52 || s < 400 || s > line.length - 500 || walledAt(line.s[r])) && !filmed(mx, mz);
            if (wall && shoreAt(k, r)) wall = false;          // by the water a low rail, so the water is seen over it
            if (!k) h += Math.PI;
            // a little over 4 m long, so that the posts and walls of two pieces meet with no sky between them
            put(wall ? "fence" : "armco", mx, mz, h, {y: (y0 + y1) / 2 - 0.03, slope: (y1 - y0) / len * (k ? 1 : -1), scale: [1, 1, (len + 0.28) / 4]});
            if (Math.max(ground.soft[k][r], ground.hard[k][r]) > 0.75 && Math.abs(bend[r]) > 1 / 130 && (!city || ground.edge[k][r] > TK_HALF + 4.5))
              put("tyrewall", mx - sg * -line.hz[r] * 1.45, mz - sg * line.hx[r] * 1.45, h, {y: (y0 + y1) / 2 - 0.02, slope: (y1 - y0) / 4 * (k ? 1 : -1)});
            // advertising boards in runs in front of the barrier, one kind to a run
            else if (noise(s, k + 9) > 0.6 && ground.edge[k][r] > TK_HALF + 2.6 && ++extra)
              put(HOARDINGS[Math.floor(s / 48 + k * 2) % 4], mx + sg * line.hz[r] * 0.95, mz - sg * line.hx[r] * 0.95, h, {y: (y0 + y1) / 2 - 0.02, slope: (y1 - y0) / 4 * (k ? 1 : -1), scale: [1, 1, 1.04]});
          }
          p = q;
        }
      }
    }
    var HOARDINGS = ["hoarding", "hoarding_b", "hoarding_c", "hoarding_d"], extra = 0;     // extra: boards and masts, on top of the trees' share
    // Floodlight masts at uneven gaps well behind the barriers, and a big screen across from some stands.
    function lights() {
      for (var s = 40 + 60 * rnd(); s < line.length - 40 && !masts && !city; s += 70 + 90 * rnd()) {      // (streets have their own lamps)
        var r = index(s), sg = rnd() < 0.5 ? -1 : 1, e = ground.edge[sg > 0 ? 1 : 0][r] + 9 + 8 * rnd(), p = ground.at(r, sg * e, 0);
        // the lamps' shadow (18 m up, with the sun of f1sim.web_gl) must not fall on the road, where it reads as a car's
        if (clear(p[0], p[2], TK_HALF + 8, 16) && clear(p[0] - 14.8, p[2] - 12.4, TK_HALF + 4, 6)) { put("lightpole", p[0], p[2], heading(r) + (sg > 0 ? 0 : Math.PI)); extra++; }
      }
      screens.forEach(function (c) {
        var r = c[0], sg = -c[1], e = ground.edge[sg > 0 ? 1 : 0][r] + 11, p = ground.at(r, sg * e, 0);
        if (clear(p[0], p[2], TK_HALF + 8, 24) && !inSight(p[0], p[2], 7)) { put("screen", p[0], p[2], heading(r) + (sg > 0 ? 0 : Math.PI)); taken.push([p[0], p[2]]); }
      });
    }
    // Woods: where a slow noise is high, clumps of trees of one sort with bushes under them, clearings
    // between; out in the open a few small groups. All of it well back from the barriers.
    // Woods and groups of trees ("woods": metres from the road's middle where they may start, nearer than the
    // usual 35 but never on the run-off; "trees": the share of them that grow, 0..1). Round a town ("blocks": how
    // many, 0..2), blocks of flats and offices stand first, all round beyond the trees; a "skyline" far off.
    function trees() {
      var st = setting || {}, kinds = ["tree_a", "tree_b", "tree_c", "tree_d", "tree_e", "tree_f"], near = st.woods || 0, share = st.trees == null ? 1 : st.trees;
      if (st.blocks) town(st.blocks);
      if (st.skyline) skyline(st.skyline);
      function tree(kind, x, z, size) {
        if (!clear(x, z, near ? near : 35 + 3 * rnd(), 34) || inSight(x, z, 5) || blocksView(foot(x, z, 0, 10 * size, 5 * size, 5 * size), ground.height(x, z), 16 * size)) return;
        if (near) { var q = ground.near(x, z); if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 3 + 5 * size) return; }
        if (st.blocks && !roomFor(foot(x, z, 0, 6 * size, 3 * size, 3 * size), 0.5)) return;
        var tone = 0.82 + 0.3 * rnd(), mesh = kinds[kind];
        if (palms && rnd() < palms) { mesh = ["palm_a", "palm_b", "palm_c"][Math.floor(rnd() * 3)]; size = 0.6 + 0.5 * size; }      // (Miami)
        put(mesh, x, z, rnd() * 6.28, {scale: size, tint: [tone, tone * (0.94 + 0.1 * rnd()), tone * 0.92]}).y -= 0.15;
      }
      for (var t = 0; t < 12000 && out.length < 12000 + extra; t++) {
        var i = Math.floor(rnd() * n), side = rnd() < 0.5 ? -1 : 1, away = (near ? near - 3 : 32) + 200 * Math.pow(rnd(), 2.2), p = ground.at(i, side * away, 0);
        if (share < 1 && rnd() > share) continue;
        var wood = tkNoise(p[0] / 95, p[2] / 95) * 0.7 + tkNoise(p[0] / 31, p[2] / 31) * 0.3, pick = tkNoise(p[0] / 140 + 50, p[2] / 140);
        // (where palms grow there are no deep woods, only groups)
        var kind = Math.min(5, Math.floor((pick * 0.75 + rnd() * 0.32) * 6)), open = wood < 0.4 + 0.08 * rnd() + 0.3 * palms;
        if (open && rnd() > 0.05) continue;
        var many = open ? 1 + Math.floor(rnd() * 3) : 3 + Math.floor(rnd() * 5), reach = open ? 5 : 4 + 7 * rnd();
        for (var k = 0; k < many; k++) {
          var a = rnd() * 6.28, r = k ? reach * Math.sqrt(rnd()) : 0, x = p[0] + Math.cos(a) * r, z = p[2] + Math.sin(a) * r;
          tree(rnd() < 0.8 ? kind : Math.floor(rnd() * 6), x, z, 0.55 + 0.75 * rnd() * rnd() + 0.25 * rnd());
          if (!open && rnd() < 0.15 && clear(x, z, 34, 34)) put("bush", x + 4 * rnd() - 2, z + 4 * rnd() - 2, rnd() * 6.28, {scale: 0.7 + 0.9 * rnd()});
        }
      }
    }
    // Rows of stands: opposite the pits at the line, and outside the sharpest corners.
    var taken = [], screens = [];
    function stand(i, sg, count, mesh) {
      var k = sg > 0 ? 1 : 0;
      for (var c = 0; c < count; c++) {
        var r = index(line.s[i] + (c - (count - 1) / 2) * 20.4), e = ground.edge[k][r] + 9, p = ground.at(r, sg * e, 0), h = heading(r) + (k ? 0 : Math.PI);
        var ok = clear(p[0], p[2], e - 2, 26);
        for (var m = -1; m <= 1; m += 2) { var f = ground.at(r, sg * (e + 12), 0); if (!clear(f[0] + m * 10 * line.hx[r], f[2] + m * 10 * line.hz[r], e, 26) || inSight(p[0] + m * 6 * line.hx[r], p[2] + m * 6 * line.hz[r], 5)) ok = false; }
        if (ok) { put(mesh, p[0], p[2], h, {y: ground.at(r, 0, line.y[r])[1] - 0.6}); taken.push([p[0], p[2]]); }
      }
    }
    function stands() {
      var mid = ground.at(0, 20, 0), pitRight = ground.lane(mid[0], mid[2]).d < 20, side = pitRight ? -1 : 1;
      var big = setting && setting.stands || 1;      // ("stands": 2 for twice as many, and longer)
      stand(index(30), side, 9 * big, "stand_a");
      var corners = [], i;
      for (i = 0; i < n; i++) if (Math.abs(bend[i]) > 1 / 120 && Math.abs(bend[i]) >= Math.max(Math.abs(bend[(i + 1) % n]), Math.abs(bend[(i + n - 1) % n]))) corners.push(i);
      corners.sort(function (a, b) { return Math.abs(bend[b]) - Math.abs(bend[a]); });
      var done = [];
      corners.forEach(function (c) {
        if (done.length > 6 * big - 1 || done.some(function (o) { return Math.abs(line.s[o] - line.s[c]) < 350 / big; })) return;
        done.push(c); stand(c, bend[c] > 0 ? -1 : 1, (3 + done.length % 3) * big, done.length % 2 ? "stand_b" : "stand_a");
        if (done.length % 2) screens.push([c, bend[c] > 0 ? -1 : 1]);
      });
    }
    function corner() {                  // braking boards before the corners, marshal posts
      var last = -1e9;
      for (var i = 0; i < n; i++) {
        if (ground.brake[i] < 0.5 || line.s[i] - last < 350) continue;
        last = line.s[i];
        var j = i; while (Math.abs(bend[j % n]) < 1 / 160 && j < i + 120) j++;       // where the corner begins
        var sg = bend[j % n] > 0 ? -1 : 1;
        [[150, "board_150"], [100, "board_100"], [50, "board_50"]].forEach(function (b) {
          var r = index(line.s[j % n] - b[0]), p = ground.at(r, sg * (TK_HALF + 3), 0);
          if (clear(p[0], p[2], TK_HALF + 1, 9)) put(b[1], p[0], p[2], heading(r) + Math.PI / 2);
        });
        var m = index(line.s[j % n] + 30), q = ground.at(m, sg * (ground.edge[sg > 0 ? 1 : 0][m] + 3), 0);
        if (clear(q[0], q[2], TK_HALF + 5, 16)) put("marshal", q[0], q[2], heading(m) + (sg > 0 ? 0 : Math.PI));
      }
    }
    function over() {                    // the gantry at the line, a bridge on the longest straight away from it
      put("gantry", line.x[index(1)], line.z[index(1)], heading(index(1)), {y: line.y[0]});
      var best = 0, at = -1;
      for (var i = 0; i < n; i += 5) {
        var turn = 0, p = ground.at(i, 0, 0);
        for (var j = -40; j <= 40; j += 4) turn = Math.max(turn, Math.abs(bend[(i + j + n) % n]));
        if (line.s[i] > 700 && line.s[i] < line.length - 700 && ground.lane(p[0], p[2]).d > 40 && ground.edge[0][i] > 12.5 && ground.edge[1][i] > 12.5 && 1 / (turn + 1e-4) > best) { best = 1 / (turn + 1e-4); at = i; }
      }
      if (at >= 0) put("bridge", line.x[at], line.z[at], heading(at), {y: line.y[at]});
    }
    // The paddock behind the pit building: paved, a truck backed up to each bay, motorhomes behind them
    // (plain blocks; colours white, silver and dark, no team's). Only where the land is flat enough.
    function paddock() {
      if (!plan || !plan.bays.length) return;
      var o0 = plan.back, rows = [], tints = [[1, 1, 1], [0.75, 0.77, 0.8], [0.25, 0.26, 0.28], [0.95, 0.95, 0.93], [0.12, 0.12, 0.13]];
      plan.bays.forEach(function (bay, i) {
        if (!plan.free(bay.s, o0, o0 + 40, -6.5, 6.5, TK_HALF + 9)) return;
        var hs = [], k, q;
        for (k = 0; k <= 4; k++) for (var m = -1; m <= 1; m++) { q = plan.place(bay.s, o0 + k * 10, m * 6); hs.push(ground.height(q[0], q[1])); }
        var top = Math.max.apply(null, hs), low = Math.min.apply(null, hs);
        if (top - low > 3.5) return;
        rows.push(bay.s);
        var h = plan.lane(bay.s), c = plan.place(bay.s, o0 + 20, 0), tint = tints[(i * 3 + 1) % tints.length];
        put("slab", c[0], c[1], h, {y: top + 0.03, scale: [41, top - low + 1.2, 12.4]});
        q = plan.place(bay.s, o0 + 7.4, (i % 2 ? 1.8 : -1.8)); put("truck", q[0], q[1], h, {y: top + 0.03, tint: tint});
        if (i % 3 !== 1) { q = plan.place(bay.s, o0 + 32, 0); put("motorhome", q[0], q[1], h + Math.PI, {y: top + 0.03, tint: tints[(i + 3) % tints.length]}); }
      });
      if (rows.length) plan.yard = o0 + 44;
    }
    // ---- the city and the desert
    // The cameras' lines of sight as a grid of 3 m squares (each line widened by 3 to 4.5 m), so that the
    // many things of a city or a desert can be checked quickly; inSight is kept for the rest.
    var sight = null, S3 = 3;
    function seen(x, z) {
      if (!sight) {
        var x0 = Math.min.apply(null, line.x) - 700, z0 = Math.min.apply(null, line.z) - 700;
        sight = {x0: x0, z0: z0, w: Math.ceil((Math.max.apply(null, line.x) + 700 - x0) / S3), h: Math.ceil((Math.max.apply(null, line.z) + 700 - z0) / S3)};
        sight.on = new Uint8Array(sight.w * sight.h);
        cams.forEach(function (m) {
          for (var i = 2; i < m.length; i += 2) {
            var dx = m[i] - m[0], dz = m[i + 1] - m[1], steps = Math.ceil(tkFar(dx, dz) / 1.5);
            for (var t = 0; t <= steps; t++) {
              var a = Math.floor((m[0] + dx * t / steps - x0) / S3), b = Math.floor((m[1] + dz * t / steps - z0) / S3);
              for (var u = a - 1; u <= a + 1; u++) for (var v = b - 1; v <= b + 1; v++) if (u >= 0 && v >= 0 && u < sight.w && v < sight.h) sight.on[v * sight.w + u] = 1;
            }
          }
        });
      }
      var a = Math.floor((x - sight.x0) / S3), b = Math.floor((z - sight.z0) / S3);
      return a >= 0 && b >= 0 && a < sight.w && b < sight.h && sight.on[b * sight.w + a] === 1;
    }
    // Footprints: a rectangle from "back" metres behind the front (x = 0 of the model) to "ahead" in front of it,
    // "long" metres along its z. Kept in squares of 48 m, so that a new one is checked only against its neighbours.
    var feet = {}, FEET = 48;
    function foot(x, z, h, long, back, ahead) {
      var ax = [Math.cos(h), -Math.sin(h)], az = [Math.sin(h), Math.cos(h)], mid = (ahead - back) / 2;
      var f = {x: x, z: z, h: h, ax: ax, az: az, cx: x + ax[0] * mid, cz: z + ax[1] * mid, hx: (ahead + back) / 2, hz: long / 2};
      f.r = tkFar(f.hx, f.hz); return f;
    }
    function apart(a, b, gap) {          // two rectangles more than gap apart? (separating axes)
      var dx = b.cx - a.cx, dz = b.cz - a.cz;
      if (tkFar(dx, dz) > a.r + b.r + gap) return true;
      return [a.ax, a.az, b.ax, b.az].some(function (u) {
        var reach = a.hx * Math.abs(a.ax[0] * u[0] + a.ax[1] * u[1]) + a.hz * Math.abs(a.az[0] * u[0] + a.az[1] * u[1]) + b.hx * Math.abs(b.ax[0] * u[0] + b.ax[1] * u[1]) + b.hz * Math.abs(b.az[0] * u[0] + b.az[1] * u[1]);
        return Math.abs(dx * u[0] + dz * u[1]) > reach + gap;
      });
    }
    function cellsOf(f, gap, each) {
      var r = f.r + gap;
      for (var a = Math.floor((f.cx - r) / FEET); a <= Math.floor((f.cx + r) / FEET); a++) for (var b = Math.floor((f.cz - r) / FEET); b <= Math.floor((f.cz + r) / FEET); b++) if (each(a + "," + b) === false) return false;
      return true;
    }
    function roomFor(f, gap) { return cellsOf(f, gap, function (c) { return !(feet[c] || []).some(function (g) { return !apart(f, g, gap); }); }); }
    function keep(f) { cellsOf(f, 0, function (c) { (feet[c] = feet[c] || []).push(f); }); return f; }
    // the footprints of what is already there: stands, screens, marshals' posts
    function keepPlaced() {
      out.forEach(function (o) { var s = TK_FOOT[o.mesh]; if (s) keep(foot(o.x, o.z, o.heading, s[0], s[1], s[2])); });
    }
    // Does a footprint stand on land of its own: every part at least "need" metres behind the wall of the
    // road nearest it, off the pit lane and its complex, and out of the cameras' sight? Gives how many metres
    // too close it is (0 or less: far enough), or 99 where it can never stand.
    function short(f, need) {
      var worst = -99, nu = Math.max(1, Math.ceil(f.hx / 3)), nv = Math.max(1, Math.ceil(f.hz / 3));
      for (var u = -nu; u <= nu; u++) for (var v = -nv; v <= nv; v++) {
        if (Math.abs(u) !== nu && Math.abs(v) !== nv && (u + v) % 2) continue;      // the rim, and half of the inside
        var x = f.cx + f.ax[0] * f.hx * u / nu + f.az[0] * f.hz * v / nv, z = f.cz + f.ax[1] * f.hx * u / nu + f.az[1] * f.hz * v / nv;
        if (seen(x, z) || ground.lane(x, z).d < 9 || (plan && plan.covers(x, z, 2)) || (wet && wet(x, z) > 0)) return 99;
        var q = ground.near(x, z);
        worst = Math.max(worst, ground.edge[q.side > 0 ? 1 : 0][q.i] + need - q.d);
      }
      return worst;
    }
    // How high it stands: on a slope its walls (2 m into the ground) reach the lowest corner and the high side
    // is dug in by up to a floor; on a steeper one it stands on a concrete base. Null where it is a cliff.
    function level(f) {
      var lo = 1e9, hi = -1e9;
      [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]].forEach(function (c) {
        var y = ground.height(f.cx + f.ax[0] * f.hx * c[0] + f.az[0] * f.hz * c[1], f.cz + f.ax[1] * f.hx * c[0] + f.az[1] * f.hz * c[1]);
        lo = Math.min(lo, y); hi = Math.max(hi, y);
      });
      if (hi - lo > 14) return null;
      return {y: hi - lo <= 1.7 ? hi : Math.max(lo + 1.7, hi - 2.8), lo: lo, hi: hi};
    }
    var built = 0, BUILT = 1500;
    // Puts up one building whose front's middle is at x, z, looking along heading's +x; null if it does not fit.
    function building(kind, x, z, h, need, more) {
      var size = TK_BUILDINGS[kind], f = foot(x, z, h, size[0], size[1], size[3]);
      if (built >= BUILT || !roomFor(f, 0.4) || onShore(f)) return null;
      var tall = size[2] * (more && Array.isArray(more.scale) ? more.scale[1] : 1);
      var miss = short(f, need);
      if (miss > 0 && miss < 9) { x -= f.ax[0] * (miss + 0.3); z -= f.ax[1] * (miss + 0.3); f = foot(x, z, h, size[0], size[1], size[3]); if (!roomFor(f, 0.4)) return null; miss = short(f, need); }
      if (miss > 0) return null;
      var at = level(f);
      if (!at || blocksView(f, at.y, tall)) return null;
      if (at.y - at.lo > 1.95) put("slab", f.cx, f.cz, h, {y: at.y + 0.05, scale: [f.hx * 2 + 0.6, at.y - at.lo + 0.6, f.hz * 2 + 0.6], tint: [0.9, 0.88, 0.84]});
      keep(f); built++;
      return put(kind, x, z, h, Object.assign({y: at.y, building: true}, more || {}));
    }
    var TINTS = {
      old: [[0.97, 0.91, 0.8], [0.94, 0.81, 0.64], [0.96, 0.86, 0.8], [0.99, 0.96, 0.9], [0.9, 0.73, 0.6], [0.98, 0.89, 0.7], [0.93, 0.9, 0.84]],
      flat: [[0.96, 0.96, 0.94], [0.86, 0.86, 0.84], [0.93, 0.89, 0.81], [0.77, 0.78, 0.8], [0.99, 0.97, 0.94], [0.88, 0.84, 0.78]],
      glass: [[0.82, 0.88, 0.93], [0.72, 0.78, 0.84], [0.9, 0.91, 0.93], [0.64, 0.7, 0.75], [0.86, 0.86, 0.82]],
      low: [[0.94, 0.88, 0.76], [0.97, 0.95, 0.9], [0.86, 0.81, 0.71], [0.9, 0.9, 0.88]],
      // pale cream limestone (Baku's old town and boulevard), for "old" and "low" where the setting's stone is limestone
      limestone: [[0.97, 0.93, 0.84], [0.94, 0.9, 0.8], [0.99, 0.96, 0.88], [0.92, 0.88, 0.78], [0.96, 0.92, 0.85], [0.98, 0.94, 0.86]]
    };
    var lastTint = -1;
    function tint(kind) {
      var group = kind.replace(/_.*/, ""), list = TINTS[setting.stone === "limestone" && (group === "old" || group === "low") ? "limestone" : group], k = Math.floor(rnd() * list.length);
      if (k === lastTint) k = (k + 1) % list.length;
      lastTint = k; var t = list[k], m = 0.95 + 0.08 * rnd();
      return [t[0] * m, t[1] * m, t[2] * m];
    }
    // which building: the setting's own kind near the road, a few of the others mixed in, cheaper ones far out
    function pick(row, last) {
      var style = setting.style, tall = setting.tall || 0, u = rnd(), far = row >= 3, kinds;
      // (towers mostly stand a street or two back, so that the road is not a canyon)
      if (style === "glass" && !row) kinds = u < 0.1 + 0.15 * tall ? ["glass_a", "glass_b", "glass_c"] : ["flat_a", "flat_b", "flat_c"];     // (at the street: modern blocks and towers on podiums, their shops lit)
      else if (style === "glass") kinds = u < (far ? 0.12 * tall : 0.25 + 0.35 * tall) ? ["glass_a", "glass_c"] : far && u < 0.75 ? ["flat_c", "low_a", "flat_a"] : ["flat_a", "flat_c"];     // (the cool towers)
      else if (style === "low") kinds = u < 0.8 ? ["low_a", "low_b"] : u < 0.97 ? ["flat_c", "low_b"] : ["flat_a", "flat_c"];
      else if (style === "old") kinds = u < (far ? 0.35 : row ? 0.62 : 0.86) ? (setting.stone === "limestone" ? ["old_b", "old_a", "old_b", "old_c"] : ["old_a", "old_b", "old_c"]) : u < 1 - 0.5 * tall * (row ? 1 : 0.3) ? ["flat_a", "flat_c", "old_c", "low_b"] : ["flat_b", "flat_a"];
      else kinds = u < (far ? 0.6 : 0.08) ? ["flat_c", "low_a", "low_b", "old_c"] : u < 1 - 0.6 * tall ? ["flat_a", "flat_c", "flat_b"] : ["flat_b", "glass_b"];
      var k = kinds[Math.floor(rnd() * kinds.length)];
      return k === last ? kinds[(kinds.indexOf(k) + 1) % kinds.length] : k;
    }
    // One row of buildings along a side of the road: fronts towards it, "front" metres from its middle (a
    // number for each point of the line), side by side with small gaps and now and then a side street.
    function row(k, r, front, keepShare) {
      var sg = k ? 1 : -1, pts = [], acc = [0], i;
      for (i = 0; i <= n; i++) {
        var p = ground.at(i % n, sg * front(i % n), 0); pts.push(p);
        if (i) acc.push(acc[i - 1] + tkFar(p[0] - pts[i - 1][0], p[2] - pts[i - 1][2]));
      }
      var j = 0;
      function point(a) {                // the place a metres along the row
        while (j > 0 && acc[j] > a) j--;
        while (j < n - 1 && acc[j + 1] < a) j++;
        var u = Math.max(0, Math.min(1, (a - acc[j]) / Math.max(acc[j + 1] - acc[j], 1e-6)));
        return [pts[j][0] + (pts[j + 1][0] - pts[j][0]) * u, pts[j][2] + (pts[j + 1][2] - pts[j][2]) * u];
      }
      var a = 12 * rnd(), last = null, block = 0, end = acc[n] - 6;
      while (a < end && built < BUILT) {
        var kind = pick(r, last), L = TK_BUILDINGS[kind][0], p0 = point(a), p1 = point(a + L), tx = p1[0] - p0[0], tz = p1[1] - p0[1], len = tkFar(tx, tz);
        if (len < 0.8 * L) { a += 4; continue; }          // round the inside of a tight bend: no straight front fits
        if (rnd() > keepShare) { a += L + 3; continue; }  // an empty lot
        if (strip && fromStrip(p0[0], p0[1]) > 260) {       // away from the Strip: low buildings among wide car parks
          if (r > 2 || rnd() < 0.5) { a += L + 12 + 30 * rnd(); continue; }
          kind = rnd() < 0.5 ? "low_a" : "low_b"; L = TK_BUILDINGS[kind][0]; p1 = point(a + L); tx = p1[0] - p0[0]; tz = p1[1] - p0[1];
        }
        // set back from the pavement: hardly at all in an old town, more in a modern one, a plaza before a tower
        var h = k ? Math.atan2(tx, tz) : Math.atan2(-tx, -tz), back = (r ? 2.5 : setting.style === "old" ? 1.2 * rnd() : 4) * rnd() + (/^glass/.test(kind) ? 3 + 6 * rnd() : 0);
        var x = (p0[0] + p1[0]) / 2 - Math.cos(h) * back, z = (p0[1] + p1[1]) / 2 + Math.sin(h) * back;
        var b = building(kind, x, z, h, front.need + back, {tint: tint(kind), scale: [1, 0.86 + 0.24 * rnd() + 0.2 * (setting.tall || 0) * rnd(), 1]});
        if (!b) { a += 3; continue; }
        last = kind; block++;
        // terraced in the old towns, a little apart elsewhere; a side street every few
        a += L * 1.02 + (block > 2 + 4 * rnd() ? (block = 0, 8 + 6 * rnd()) : setting.style === "old" ? 0.5 + 0.8 * rnd() : 1.5 + 3 * rnd());
      }
    }
    // Street lamps (and palms) on the pavement just behind the wall; at night, rows of floodlight masts.
    // back: metres behind the wall; lamps: false for a row of palms alone (across open ground before the buildings)
    function pavement(back, lamps) {
      var PALMS = ["palm_a", "palm_b", "palm_c"];
      for (var k = 0; k < 2; k++) {
        var sg = k ? 1 : -1, s0 = 10 * rnd();
        for (var s = s0, c = 0, steep = false; s < line.length - 8; s += steep ? 7 + 3 * rnd() : 14 + 4 * rnd(), c++) {
          var r = index(s), p = ground.at(r, sg * (ground.edge[k][r] + back), 0), q = ground.near(p[0], p[2]), rise = 0;
          // where the land rises hard behind the wall (a blank face of concrete), a close row of tall palms
          // and lamps before it (trunks and posts are thin: only the cameras' own lines of sight keep them away)
          for (var o = 6; o <= 26 && lamps && palms; o += 5) { var up = ground.at(r, sg * (ground.edge[k][r] + o), 0); rise = Math.max(rise, ground.height(up[0], up[2]) - ground.height(p[0], p[2])); }
          steep = rise > 5;
          var lamp = lamps && c % 2 === 0, mesh = lamp ? "streetlamp" : PALMS[Math.floor(rnd() * 3)];
          if (!lamp && !steep && rnd() > palms) continue;
          if (masts && lamp) continue;                    // at night the masts light the road
          // a rain tree stands further back, its wide crown clear of the wall and of the cameras' view
          var rain = !lamp && rnd() < (setting.raintrees || 0), size = 0.6 + 0.2 * rnd();      // (crown 16 m across at full size)
          if (rain) { p = ground.at(r, sg * (ground.edge[k][r] + 7.2), 0); q = ground.near(p[0], p[2]); }
          var f = rain ? foot(p[0], p[2], heading(r) + (k ? 0 : Math.PI), 16 * size, 8 * size, 8 * size) : foot(p[0], p[2], heading(r) + (k ? 0 : Math.PI), 1.2, 1.2, 0);
          if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + (rain ? 7.2 : back) - 0.6 || (steep ? inSight(p[0], p[2], 1.5) : seen(p[0], p[2])) || (rain && inSight(p[0], p[2], 11.4 * size)) || ground.lane(p[0], p[2]).d < (rain ? 14 : 8) || (plan && plan.covers(p[0], p[2], rain ? 8 : 2)) || !roomFor(f, 0.5) || (rain && blocksView(f, ground.height(p[0], p[2]), 13 * size))) continue;
          keep(f);
          if (rain) { put("raintree", p[0], p[2], rnd() * 6.28, {scale: size, tint: [0.9 + 0.12 * rnd(), 0.95 + 0.08 * rnd(), 0.88]}); continue; }
          put(mesh, p[0], p[2], lamp ? f.h : rnd() * 6.28, lamp ? null : {scale: steep ? 1.05 + 0.3 * rnd() : 0.8 + 0.4 * rnd(), tint: [0.92 + 0.12 * rnd(), 0.95 + 0.08 * rnd(), 0.9]});
        }
      }
    }
    function floodlights() {             // evenly spaced, one side of the road at a time, leaning over it
      var s = 25, gap = 55;
      while (s < line.length - 25) {
        var r = index(s), first = noise(s, 31) > 0.5 ? 1 : 0;
        for (var t = 0; t < 2; t++) {
          var k = t ? 1 - first : first, sg = k ? 1 : -1, e = ground.edge[k][r] + (city ? 1.0 : 2.4), p = ground.at(r, sg * e, 0), q = ground.near(p[0], p[2]);
          var other = Math.abs(line.s[q.i] - line.s[r]), f = foot(p[0], p[2], heading(r) + (k ? 0 : Math.PI), 2.4, 1.6, 0.8);
          if (Math.min(other, line.length - other) > 40 || q.d < e - 1 || seen(p[0], p[2]) || ground.lane(p[0], p[2]).d < 9 || (plan && plan.covers(p[0], p[2], 3)) || !roomFor(f, 1)) continue;
          keep(f); put("floodmast", p[0], p[2], f.h); extra++;
          break;
        }
        s += gap + 4 * rnd();
      }
    }
    // Where the street is cut into a hill (setting.terrace) and the land rises hard just behind the wall: a row of
    // old buildings at the foot of the slope, their fronts on the pavement, their backs dug into it, tall
    // enough to hide the bare face, and only as deep as the foot leaves room for
    function terraces() {
      var KINDS = ["old_b", "old_a", "old_c", "old_b"];
      // (as short(), but a camera's line of sight only counts where it passes: one standing on the pavement in
      // front looks over the building's foot to the road, away from it)
      function fits(f) {
        var nu = Math.max(1, Math.ceil(f.hx / 3)), nv = Math.max(1, Math.ceil(f.hz / 3));
        for (var u = -nu; u <= nu; u++) for (var v = -nv; v <= nv; v++) {
          var x = f.cx + f.ax[0] * f.hx * u / nu + f.az[0] * f.hz * v / nv, z = f.cz + f.ax[1] * f.hx * u / nu + f.az[1] * f.hz * v / nv, q = ground.near(x, z);
          if (inSight(x, z, 1.5) || ground.lane(x, z).d < 9 || (plan && plan.covers(x, z, 2)) || (wet && wet(x, z) > 0)) return false;
          if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 0.6) return false;
        }
        return true;
      }
      for (var k = 0; k < 2; k++) {
        var sg = k ? 1 : -1;
        for (var s = 0; s < line.length - 30; ) {
          var r = index(s), e = ground.edge[k][r] + 1.2, p = ground.at(r, sg * e, 0), y0 = ground.height(p[0], p[2]), rise = 0, room = 0;
          for (var o = 2; o <= 26; o += 2) {
            var u = ground.at(r, sg * (e + o), 0), up = ground.height(u[0], u[2]) - y0;
            if (up < 3 && room === o - 2) room = o;
            rise = Math.max(rise, up);
          }
          if (rise < 8) { s += 6; continue; }
          var kind = KINDS[Math.floor(rnd() * KINDS.length)], B = TK_BUILDINGS[kind], q = ground.at(index(s + B[0]), sg * e, 0);
          var tx = q[0] - p[0], tz = q[2] - p[2], h = k ? Math.atan2(tx, tz) : Math.atan2(-tx, -tz), deep = Math.max(0.45, Math.min(1, (room + 3) / B[1]));
          var x = (p[0] + q[0]) / 2 - Math.cos(h) * B[3], z = (p[2] + q[2]) / 2 + Math.sin(h) * B[3], f = foot(x, z, h, B[0], B[1] * deep, B[3]), lo = 1e9;
          while (deep > 0.5 && !fits(f)) { deep = Math.max(0.45, deep * 0.8); f = foot(x, z, h, B[0], B[1] * deep, B[3]); }      // shallower where the slope's top is near
          if (tkFar(tx, tz) < 0.8 * B[0] || !roomFor(f, 0.4) || !fits(f)) { s += 4; continue; }
          [[-1, -1], [-1, 1], [1, -1], [1, 1], [0, 0]].forEach(function (c) { lo = Math.min(lo, ground.height(f.cx + f.ax[0] * f.hx * c[0] + f.az[0] * f.hz * c[1], f.cz + f.ax[1] * f.hx * c[0] + f.az[1] * f.hz * c[1])); });
          keep(f); built++;
          put(kind, x, z, h, {y: lo, building: true, tint: tint(kind), scale: [deep, Math.max(1, Math.min(1.5, (rise + 4) / B[2])), 1]});
          s += B[0] + 0.5;
        }
      }
    }
    // A seafront: where the water comes within 160 m of the road on one side, with no other stretch between,
    // nothing is built between them (shore). A promenade runs along the water: lamps, and palms or rain trees.
    var shores = {};
    function onShore(f) { return !cellsOf(f, 0, function (c) { return !(shores[c] || []).some(function (g) { return !apart(f, g, 0); }); }); }
    function shoreAt(k, r) {             // metres from the road's middle to the water on side k at point r, or 0
      if (!wet) return 0;
      var sg = k ? 1 : -1;
      for (var d = ground.edge[k][r] + 2; d < 160; d += 3) {
        var p = ground.at(r, sg * d, 0), q = ground.near(p[0], p[2]), f = Math.abs(line.s[q.i] - line.s[r]);
        if (ground.water(p[0], p[2]) < 0) return d;
        if (Math.min(f, line.length - f) > 40) return 0;
      }
      return 0;
    }
    function shore() {
      var PALMS = ["palm_a", "palm_b", "palm_c"];
      for (var k = 0; k < 2; k++) {
        var sg = k ? 1 : -1, c = 0;
        for (var s = 0; s < line.length; s += 4) {
          var r = index(s), e = ground.edge[k][r], dw = shoreAt(k, r), h = heading(r) + (k ? 0 : Math.PI);
          if (!dw) continue;
          var w = ground.at(r, sg * dw, 0), g = foot(w[0], w[2], h, 7, 3, dw - e - 1);
          g.r = tkFar(g.hx, g.hz); cellsOf(g, 0, function (cell) { (shores[cell] = shores[cell] || []).push(g); });
          if ((s / 4) % 4 || dw - e < 6) continue;             // the promenade, 4 m in from the water
          var p = ground.at(r, sg * (dw - 4), 0), lamp = c++ % 2 === 0, f = foot(p[0], p[2], h, 1.2, 1.2, 0);
          if (seen(p[0], p[2]) || ground.lane(p[0], p[2]).d < 8 || (plan && plan.covers(p[0], p[2], 2)) || !roomFor(f, 0.5)) continue;
          keep(f);
          if (lamp) put("streetlamp", p[0], p[2], h + Math.PI);
          else if (dw - e > 16 && rnd() < (setting.raintrees || 0)) put("raintree", p[0], p[2], rnd() * 6.28, {scale: 0.45 + 0.15 * rnd(), tint: [0.9 + 0.12 * rnd(), 0.95 + 0.08 * rnd(), 0.88]});
          else put(PALMS[Math.floor(rnd() * 3)], p[0], p[2], rnd() * 6.28, {scale: 0.85 + 0.4 * rnd(), tint: [0.92 + 0.12 * rnd(), 0.95 + 0.08 * rnd(), 0.9]});
        }
      }
    }
    // Parks (setting.marks {"park": true, "from", "to", "side", "off": [near, far], "palms": share}): ground left
    // empty inside a hairpin or on a quay, planted as a public garden: palms, trees and bushes, lawns and paths
    // left open between them; none by the road or in a camera's sight, none hiding a landmark
    function parks() {
      var PALMS = ["palm_a", "palm_b", "palm_c"], TREES = ["tree_a", "tree_b", "tree_c", "tree_d", "tree_e", "tree_f"], LOW = ["bush", "bush", "scrub"];
      var CORNERS = ["palm_a", "palm_b", "tree_c", "tree_d", "bush"], BEDS = [null, [1, 0.82, 0.76], [0.96, 0.88, 0.7], [0.8, 0.85, 0.92], [0.78, 0.62, 0.5]];
      marked.items.forEach(function (m) {
        if (!m.park) return;
        // first terraced gardens, stepping down the slope (low enough to stand under the cameras' lines)
        // (each its own: long or wide, its beds' gravel tinted, and at its corners a pair or four of palms or trees)
        // (then small ones, lawns a few metres across, where the slope or the cameras' lines leave no room for more)
        for (var pass = 0; pass < 2; pass++) for (var s = m.s0 + 10; s <= m.s1 - 10; s += pass ? 7 : 12) for (var off = m.off[0] + 7; off <= m.off[1]; off += pass ? 6 : 10) {
          if (rnd() < (pass ? 0.2 : 0.4)) continue;  // (not a grid of them: some ground left for trees)
          var r = index(s + 6 * rnd() - 3), p = ground.at(r, m.sg * (off + 4 * rnd() - 2), 0), h = heading(r) + (m.sg > 0 ? 0 : Math.PI) + (rnd() < 0.3 ? Math.PI / 2 : 0) + 0.3 * rnd() - 0.15;
          if (pass && !inSight(p[0], p[2], 4)) continue;      // (small ones only under the cameras' lines, where no tree may stand)
          var sc = pass ? 0.14 + 0.1 * rnd() : 0.28 + 0.26 * rnd(), aspect = 0.6 + 0.95 * rnd(), size = [sc * aspect, sc, sc / aspect], f = markFoot("garden", p[0], p[2], h, size), ok = true, lo = 1e9, hi = -1e9;
          if (!roomFor(f, 1.5)) continue;
          for (var a = -1; a <= 1 && ok; a += 0.5) for (var b = -1; b <= 1 && ok; b += 0.5) {
            var x = f.cx + f.ax[0] * f.hx * a + f.az[0] * f.hz * b, z = f.cz + f.ax[1] * f.hx * a + f.az[1] * f.hz * b, q = ground.near(x, z), y = ground.height(x, z);
            if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 3 || ground.lane(x, z).d < 10 || (ground.water && ground.water(x, z) < 2) || (plan && plan.covers(x, z, 4))) ok = false;
            lo = Math.min(lo, y); hi = Math.max(hi, y);
          }
          if (!ok || hi - lo > 6 || !below(f.cx, f.cz, hi + 4 * sc, f.r)) continue;      // (on a stone terrace where the ground falls)
          var palms = CORNERS[Math.floor(rnd() * CORNERS.length)];      // (trees at its corners only where no camera looks past them)
          corners(f, function (a, b) { if (inSight(a, b, 3)) palms = palms === "bush" ? palms : false; });
          terrace(landmark("garden", p[0], p[2], h, {scale: size, tint: BEDS[Math.floor(rnd() * BEDS.length)]}), palms);
        }
        for (var s = m.s0; s <= m.s1; s += 5.5) for (var off = m.off[0]; off <= m.off[1]; off += 5.5) {
          if (rnd() < 0.2) continue;                 // (lawns and paths)
          var r = index(s + 4 * rnd() - 2), p = ground.at(r, m.sg * (off + 4 * rnd() - 2), 0), x = p[0], z = p[2], q = ground.near(x, z);
          if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 5 || ground.lane(x, z).d < 10 || (ground.water && ground.water(x, z) < 3) || (plan && plan.covers(x, z, 8))) continue;
          var size = 0.7 + 0.5 * rnd(), u = rnd(), mesh = u < (m.palms || 0.5) ? PALMS[Math.floor(rnd() * 3)] : u < 0.9 ? TREES[Math.floor(rnd() * TREES.length)] : "bush";
          if (inSight(x, z, 4)) {                    // under a camera's line: only something low (bushes, scrub),
            mesh = LOW[Math.floor(rnd() * LOW.length)];      // and only where it stays below it
            if (!below(x, z, ground.height(x, z) + 3.2, 4)) { mesh = "scrub"; if (!below(x, z, ground.height(x, z) + 1.6, 3)) continue; }
          }
          var low = mesh === "bush" || mesh === "scrub", sc = low ? 0.9 + 0.8 * rnd() : size, half = low ? 0.9 * sc : 3 * size, f = foot(x, z, 0, 2 * half, half, half);
          if (!roomFor(f, low ? 0 : 0.5) || blocksView(f, ground.height(x, z), low ? 2 * sc : 14 * size)) continue;      // (a bush takes only its own ground)
          keep(f);
          put(mesh, x, z, rnd() * 6.28, {scale: sc, tint: [0.88 + 0.12 * rnd(), 0.94 + 0.08 * rnd(), 0.86]}).y -= 0.15;
        }
      });
    }
    function streets() {
      var pitch = setting.style === "glass" ? 46 : setting.style === "old" ? 26 : 31, open = setting.open || 0;
      keepPlaced();
      shore();
      parks();
      if (masts) floodlights();
      if (setting.terrace) terraces();
      pavement(1.4, true);
      if (open > 8) pavement(4.3 + open * (0.35 + 0.3 * rnd()), false);
      if (setting.resorts) resorts(open);
      // the first row hard behind the pavement; then rows further back, fewer and fewer far out. After the
      // second, smaller ones fill what is left between two stretches of road close together.
      // A low town ("low") is open: plots stand empty between its buildings, and it soon thins out.
      var low = setting.style === "low";
      for (var r = 0; r < (low ? 5 : 12) && built < BUILT; r++) for (var k = 0; k < 2; k++) {
        var front = function (i) { return ground.edge[k][i] + 4.3 + open + r * pitch; };
        front.need = 4.3 + open + r * pitch - 0.6;
        row(k, r, front, low ? [0.6, 0.45, 0.3, 0.2, 0.15][r] : r < 2 ? 1 : Math.max(0.2, 1 - 0.16 * (r - 1)));
        if (r === 1 && k === 1) fill(100 + open);
      }
      skyline(setting.skyline || 0);
    }
    // The Strip: on the longest straight away from the pit lane, resort hotels side by side on both sides, set back
    // behind their forecourts, each washed in its own colour of light (second) with LED bands in another (accent).
    var GLOWS = [[0.58, 0.22, 0.95], [1, 0.32, 0.68], [0.22, 0.46, 1], [1, 0.74, 0.26], [0.2, 0.88, 0.84]];
    var strip = null;                    // the Strip's two ends, once resorts() has found it
    function fromStrip(x, z) {
      var dx = strip[2] - strip[0], dz = strip[3] - strip[1], u = Math.max(0, Math.min(1, ((x - strip[0]) * dx + (z - strip[1]) * dz) / (dx * dx + dz * dz)));
      return tkFar(x - strip[0] - dx * u, z - strip[1] - dz * u);
    }
    function resorts(open) {
      var best = null, from = -1, i;
      for (i = 0; i <= n; i++) {
        var p = ground.at(i % n, 0, 0), straight = i < n && Math.abs(bend[i]) < 1 / 700 && ground.lane(p[0], p[2]).d > 40;
        if (straight && from < 0) from = i;
        if (!straight && from >= 0) { if (!best || line.s[i - 1] - line.s[from] > best[1] - best[0]) best = [line.s[from], line.s[i - 1]]; from = -1; }
      }
      if (!best || best[1] - best[0] < 300) return;
      var a = tkAt(line, best[0]), b = tkAt(line, best[1]); strip = [a.x, a.z, b.x, b.z];
      var kinds = ["resort_a", "resort_b", "resort_c"];
      for (var k = 0; k < 2; k++) {
        var lastWash = -1, lastBand = -1, lastKind = -1;
        for (var s = best[0] + 30 + 40 * rnd(); s < best[1] - 110; ) {
          var kind = Math.floor(rnd() * 3); if (kind === lastKind) kind = (kind + 1) % 3;
          var L = TK_BUILDINGS[kinds[kind]][0], r = index(s + L / 2), sg = k ? 1 : -1, p = ground.at(r, sg * (ground.edge[k][r] + 4.3 + open + 4 * rnd()), 0), h = heading(r) + (k ? 0 : Math.PI);
          var wash = Math.floor(rnd() * 5); if (wash === lastWash) wash = (wash + 1) % 5;
          var band = Math.floor(rnd() * 5); while (band === wash || band === lastBand) band = (band + 1) % 5;
          if (building(kinds[kind], p[0], p[2], h, 4.3 + open - 0.6, {tint: [0.97, 0.95, 0.9], scale: [1, 0.9 + 0.2 * rnd(), 1], second: GLOWS[wash], accent: GLOWS[band]})) {
            lastKind = kind; lastWash = wash; lastBand = band; s += L + 16 + 20 * rnd();
          } else s += 8;
        }
      }
    }
    // A town round a country circuit: blocks in groups all round, 90 to 400 m out, lower near the road
    function town(much) {
      var groups = 0, many = Math.round(line.length / 120 * much), kinds = ["flat_a", "flat_c", "low_a", "flat_b", "flat_a", "glass_b", "low_b"];
      for (var t = 0; t < 60 * many && groups < many; t++) {
        var i = Math.floor(rnd() * n), k = rnd() < 0.5 ? 0 : 1, sg = k ? 1 : -1, away = ground.edge[k][i] + 90 + 310 * rnd(), h = heading(i) + (k ? 0 : Math.PI), placed = 0;
        for (var c = 0; c < 2 + Math.floor(rnd() * 4); c++) {
          var kind = kinds[Math.floor(rnd() * (away < 200 ? 4 : kinds.length))], p = ground.at(i, sg * (away + 30 * (c % 2)), 0), along = (Math.floor(c / 2) - 0.5) * 34;
          if (wet && wet(p[0], p[2])) continue;
          if (building(kind, p[0] + Math.sin(h) * along, p[2] + Math.cos(h) * along, h, 60, {tint: tint(kind), scale: [1, 0.8 + 0.5 * rnd(), 1]})) placed++;
        }
        if (placed) groups++;
      }
    }
    // A few towers far off, close together, as a town's centre seen across open ground; not in the sea
    // ("skylineAt": the way to it, in degrees, from +x towards +z).
    function skyline(count) {
      var mx = 0, mz = 0, R = 0, i, placed = 0, kinds = setting.glow === "white" ? ["glass_a", "glass_c"] : ["glass_b", "flat_b"];     // (cool or warm glass)
      if (!count) return;
      for (i = 0; i < n; i++) { mx += line.x[i] / n; mz += line.z[i] / n; }
      for (i = 0; i < n; i++) R = Math.max(R, tkFar(line.x[i] - mx, line.z[i] - mz));
      var toward = 6.283 * rnd();
      if (setting.skylineAt != null) toward = setting.skylineAt * Math.PI / 180;
      if (setting.skylineAt == null && wet && wet(mx + Math.cos(toward) * (R + 500), mz + Math.sin(toward) * (R + 500))) toward += Math.PI;
      for (var t = 0; t < count * 25 && placed < count; t++) {
        var a = toward + 0.6 * (rnd() - 0.5), d = R + 350 + 300 * rnd(), x = mx + Math.cos(a) * d, z = mz + Math.sin(a) * d, kind = kinds[Math.floor(rnd() * kinds.length)];
        if (wet && wet(x, z)) continue;
        if (building(kind, x, z, Math.atan2(-(mz - z), mx - x), 200, {tint: tint(kind), scale: [1, 0.7 + 0.5 * rnd(), 1]})) placed++;
      }
    }
    function fill(reach) {               // on a grid of 11 m, a small building facing the nearest road, where one fits
      var open = setting.open || 0;
      var x0 = Math.min.apply(null, line.x) - reach, z0 = Math.min.apply(null, line.z) - reach, x1 = Math.max.apply(null, line.x) + reach, z1 = Math.max.apply(null, line.z) + reach;
      var small = setting.style === "low" ? ["low_a", "low_b", "low_b", "flat_c"] : setting.style === "old" ? ["old_c", "old_a", "flat_c", "low_b"] : setting.style === "glass" ? ["flat_c", "flat_a", "low_a", "glass_c"] : ["flat_c", "low_b", "flat_a", "low_a"], last = null;
      for (var x = x0; x < x1; x += 11) for (var z = z0; z < z1; z += 11) {
        var px = x + 6 * rnd() - 3, pz = z + 6 * rnd() - 3, q = ground.near(px, pz);
        if (setting.style === "low" && rnd() < 0.6) continue;
        if (q.d > reach || q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 6 + open) continue;
        var vx = line.x[q.i] - px, vz = line.z[q.i] - pz, kind = small[Math.floor(rnd() * small.length)];
        if (kind === last) kind = small[(small.indexOf(kind) + 1) % small.length];
        if (strip && fromStrip(px, pz) > 260) { if (rnd() < 0.75) continue; kind = rnd() < 0.5 ? "low_a" : "low_b"; }      // (car parks)
        if (building(kind, px, pz, Math.atan2(-vz, vx), 3.7 + open, {tint: tint(kind), scale: [1, 0.86 + 0.24 * rnd(), 1]})) last = kind;
      }
    }
    // The desert: sand and low dunes (tkGround), rocks and dry bushes, palms round the stands and the paddock,
    // and a few low buildings.
    function desert() {
      var PALMS = ["palm_a", "palm_b", "palm_c"], i, k;
      keepPlaced();
      if (masts) floodlights();
      function palm(x, z) {
        var q = ground.near(x, z), f = foot(x, z, 0, 2, 1, 1);
        if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 4 || seen(x, z) || ground.lane(x, z).d < 10 || (plan && plan.covers(x, z, 3)) || !roomFor(f, 0.5)) return;
        keep(f); put(PALMS[Math.floor(rnd() * 3)], x, z, rnd() * 6.28, {scale: 0.75 + 0.5 * rnd(), tint: [0.9 + 0.15 * rnd(), 0.95 + 0.1 * rnd(), 0.88]});
      }
      // groups round the ends and the backs of the stands
      out.filter(function (o) { return o.mesh === "stand_a" || o.mesh === "stand_b"; }).forEach(function (o) {
        var f = foot(o.x, o.z, o.heading, 20, TK_FOOT[o.mesh][1], 0);
        for (var c = 0; c < 4; c++) {
          var u = rnd() * 2 - 1, back = f.hx * 2 + 3 + 6 * rnd(), x = o.x - f.ax[0] * back + f.az[0] * u * 12, z = o.z - f.ax[1] * back + f.az[1] * u * 12;
          palm(x, z);
          if (c < 2) { var end = (c ? 1 : -1) * (10 + 3 + 3 * rnd()), d = f.hx * 2 * rnd(); palm(o.x - f.ax[0] * d + f.az[0] * end, o.z - f.ax[1] * d + f.az[1] * end); }
        }
      });
      // a row along the back of the paddock
      if (plan && plan.bays.length) plan.bays.forEach(function (bay) {
        for (var m = -1; m <= 1; m += 2) { var q = plan.place(bay.s, (plan.yard || plan.back) + 5 + 2 * rnd(), m * 3); palm(q[0], q[1]); }
      });
      // a few low buildings in twos and threes (never a tower: one alone in the sand stands out); a desert town
      // ("town") has many more, low and modern, and its centre's towers stand far off
      var town = setting.town || 0, groups = 0, many = Math.round(Math.max(6, Math.round(line.length / 600)) * (1 + 5 * town));
      for (var t = 0; t < 400 * (1 + 5 * town) && groups < many; t++) {
        i = Math.floor(rnd() * n); k = rnd() < 0.5 ? 0 : 1;
        var sg = k ? 1 : -1, away = ground.edge[k][i] + 40 + (town ? 130 : 220) * rnd(), placed = 0, h = heading(i) + (k ? 0 : Math.PI);
        for (var c = 0; c < 2 + Math.floor(rnd() * 3); c++) {
          // (a town's towers are its skyline, far off, never beside the track)
          if (!town) rnd();
          var kind = town ? ["low_a", "low_b", "flat_c", "flat_a", "low_a"][Math.floor(rnd() * 5)] : rnd() < 0.5 ? "low_a" : "low_b";
          var p = ground.at(i, sg * away, 0), along = (c - 1) * 26;
          if (building(kind, p[0] + Math.sin(h) * along, p[2] + Math.cos(h) * along, h, 30, {tint: tint(town ? kind : "low"), scale: [1, 0.85 + 0.3 * rnd(), 1]})) placed++;
        }
        if (placed) groups++;
      }
      skyline(setting.skyline || 0);
      // rocks and dry bushes, in loose patches where a slow noise says so, well behind the barriers
      var bushes = 0, rocks = 0;
      for (t = 0; t < 30000 && bushes < 4200; t++) {
        i = Math.floor(rnd() * n); k = rnd() < 0.5 ? 0 : 1;
        var e = ground.edge[k][i] + 4 + 320 * Math.pow(rnd(), 1.7), p2 = ground.at(i, (k ? 1 : -1) * e, 0), patch = tkNoise(p2[0] / 70, p2[2] / 70);
        if (patch < 0.38) continue;
        for (c = 0; c < 1 + Math.floor(rnd() * 4); c++) {
          var x = p2[0] + 9 * (rnd() - 0.5), z = p2[2] + 9 * (rnd() - 0.5), q = ground.near(x, z);
          if (q.d < ground.edge[q.side > 0 ? 1 : 0][q.i] + 3 || ground.lane(x, z).d < 12 || (plan && plan.covers(x, z, 4))) continue;
          var rock = tkNoise(x / 23 + 40, z / 23) > 0.62 && rocks < 1500;
          if (rock) rocks++; else bushes++;
          var tone = 0.85 + 0.25 * rnd();
          put(rock ? "rock" : "scrub", x, z, rnd() * 6.28, {scale: rock ? 0.5 + 1.1 * rnd() * rnd() : 0.6 + 0.8 * rnd(), tint: rock ? [tone, tone * 0.95, tone * 0.88] : [tone, tone, tone * 0.9]});
        }
      }
    }
    // ---- the landmarks (setting.marks, tkMarks), each where the table puts it, its footprint kept free of all
    // else; in the water jetties with yachts moored along them, and small boats
    var marked = tkMarks(line, setting), landmarks = [], zones = {}, mrnd = tkRandom(4243);
    function markFoot(mesh, x, z, h, sc) {
      var b = TK_MARKS[mesh], sx = typeof sc === "number" ? sc : sc[0], sz = typeof sc === "number" ? sc : sc[2];      // (sc: one number, or [x, y, z])
      var f = foot(x, z, h, (b[3] - b[2]) * sz, -b[0] * sx, b[1] * sx), mid = (b[2] + b[3]) / 2 * sz;
      f.cx += f.az[0] * mid; f.cz += f.az[1] * mid; return f;
    }
    function corners(f, each) { [[-1, -1], [1, -1], [1, 1], [-1, 1], [0, 0]].forEach(function (c) { each(f.cx + f.ax[0] * f.hx * c[0] + f.az[0] * f.hz * c[1], f.cz + f.ax[1] * f.hx * c[0] + f.az[1] * f.hz * c[1]); }); }
    function landmark(mesh, x, z, h, more, y, pad) {
      var sc = more && (typeof more.scale === "number" || Array.isArray(more.scale)) ? more.scale : 1, f = markFoot(mesh, x, z, h, sc), lo = 1e9;
      if (y === undefined) corners(f, function (a, b) { lo = Math.min(lo, ground.height(a, b)); });
      var o = {mesh: mesh, x: x, y: y === undefined ? lo : y, z: z, heading: h, slope: 0, scale: sc, tint: null, mark: true};
      for (var k in more || {}) if (k !== "scale" && k !== "across" && more[k] !== undefined) o[k] = more[k];
      landmarks.push(o); keep(f);
      var g = Object.assign({}, f, {hx: f.hx + (pad === undefined ? 2 : pad), hz: f.hz + (pad === undefined ? 2 : pad)});
      g.r = tkFar(g.hx, g.hz); g.over = /^tunnel/.test(mesh); g.across = !!(more && more.across); cellsOf(g, 0, function (c) { (zones[c] = zones[c] || []).push(g); });
      return o;
    }
    function looks(m) { return {scale: m.scale, tint: m.tint, second: m.second, accent: m.accent}; }
    // From wherever the road runs towards a landmark (it within 30 degrees ahead, 30 m to 1.6 km off), the line
    // from the chase camera to its middle is kept clear: no building or tree taller than that line stands on it
    var views = {};
    function viewsOf(o, f, low) {        // (low: to its foot, so nothing at all stands in front of it)
      var top = TK_MARKS[o.mesh][4] * (typeof o.scale === "number" ? o.scale : o.scale[1]), ty = o.y + (low ? 3 : 0.5 * top);
      for (var s = 0; s < line.length; s += 8) {
        var r = index(s), ex = line.x[r] - line.hx[r] * 7, ez = line.z[r] - line.hz[r] * 7, vx = f.cx - ex, vz = f.cz - ez, d = tkFar(vx, vz);
        if (d < 30 || d > 1600 || (vx * line.hx[r] + vz * line.hz[r]) / d < Math.cos(0.52)) continue;
        sightLine(ex, ez, line.y[r] + 2.2, f, ty);
      }
      line.cams.forEach(function (m) { if (m.aim === o.mesh) sightLine(m[0], m[2], m[1], f, o.y + 0.5 * top); });      // (a camera with it behind the cars)
    }
    function sightLine(ex, ez, ey, f, ty) {     // from an eye to a landmark's footprint f, ty metres up at its middle
      var vx = f.cx - ex, vz = f.cz - ez, d = tkFar(vx, vz), len = d - Math.min(f.hx, f.hz), g = foot(ex + vx / d * len / 2, ez + vz / d * len / 2, Math.atan2(vx, vz), len, 3, 3);
      g.ray = [ex, ez, ey, vx / d, vz / d, len, (ty - ey) / d];
      cellsOf(g, 0, function (c) { (views[c] = views[c] || []).push(g); });
    }
    function blocksView(f, y, height) {  // would a footprint standing height metres up from y stand in such a line?
      return !cellsOf(f, 0, function (c) {
        return !(views[c] || []).some(function (g) {
          if (apart(f, g, 0)) return false;
          var a = g.ray, u = Math.max(0, Math.min(a[5], (f.cx - a[0]) * a[3] + (f.cz - a[1]) * a[4]));
          return y + height > a[2] + a[6] * u - 1;
        });
      });
    }
    function inWater(f, by) { var ok = true; corners(f, function (a, b) { ok = ok && ground.water(a, b) < -by; }); return ok; }
    function placeMarks() {
      marked.items.forEach(function (m) {
        var q, i, h;
        if (m.water || m.camera || m.park) return;
        if (m.mesh === "tunnel") {         // modules of 10 m over the road, a portal at each end
          var count = Math.max(1, Math.round((m.s1 - m.s0) / 10));
          for (var c = 0; c < count; c++) { q = tkAt(line, m.s0 + 5 + 10 * c); landmark("tunnel", q.x, q.z, Math.atan2(q.hx, q.hz), looks(m), q.y, 4.8); }
          q = tkAt(line, m.s0); landmark("tunnel_end", q.x, q.z, Math.atan2(q.hx, q.hz) + Math.PI, null, q.y, 1);
          q = tkAt(line, m.s0 + 10 * count); landmark("tunnel_end", q.x, q.z, Math.atan2(q.hx, q.hz), null, q.y, 1);
        } else if (m.mesh === "jetty") jetties(m);
        else if (m.from !== undefined) {   // a wall along the road "off" metres from its middle, its front to the road
          var pts = [], s, len = 0, next = 4, made = 0, period = m.every ? m.every[0] : 0;
          for (s = m.s0; s <= m.s1; s += 1) {      // (never inside the road's own wall)
            q = tkAt(line, s); var d = Math.max(m.off, ground.edge[m.sg > 0 ? 1 : 0][tkIndex(line, s)] + (m.tower ? 5.2 : 1.6));
            pts.push([q.x - q.hz * m.sg * d, q.z + q.hx * m.sg * d]);
          }
          for (i = 1; i < pts.length; i++) {
            var step = tkFar(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
            len += step;
            if (len < next) continue;
            var a = pts[Math.max(0, i - 4)], b = pts[Math.min(pts.length - 1, i + 4)], mesh = m.mesh;
            h = Math.atan2(b[0] - a[0], b[1] - a[1]) + (m.sg > 0 ? 0 : Math.PI);
            if (m.tower && made === period) { mesh = m.tower; made = 0; period = m.every[0] + Math.floor(mrnd() * (m.every[1] - m.every[0] + 1)); }
            else made++;
            landmark(mesh, pts[i][0], pts[i][1], h, looks(m), undefined, 1.5);
            next += 8;
          }
        } else if (m.across) {             // across the road, at the road's height
          landmark(m.mesh, m.across.x, m.across.z, m.across.h, Object.assign(looks(m), {across: true}), m.across.y);
        } else {                            // one, "off" metres from the road's middle, facing it
          i = tkIndex(line, m.s); q = ground.at(i, m.sg * m.off, 0);
          h = Math.atan2(line.hx[i], line.hz[i]) + (m.sg > 0 ? 0 : Math.PI) + (m.turn || 0) * Math.PI / 180;
          var o = landmark(m.mesh, q[0], q[2], h, looks(m));
          o.y += m.y || 0;
          if (TK_MARKS[m.mesh][4] > 25) viewsOf(o, markFoot(m.mesh, o.x, o.z, h, o.scale), m.clear);
          if (m.mesh === "garden" || m.mesh === "pool") terrace(o, true);
        }
      });
    }
    // A garden or the pool flat on top, its lawns or its water (0.3 m down, in x 0 to 15) clear of the ground: where
    // the ground falls away under it, a stone terrace (a slab) holds it up. A garden has palms at its corners (palms:
    // false where they would stand in a camera's line).
    function terrace(o, palms) {
      var h = o.heading, B = TK_MARKS[o.mesh], top = -1e9, lo = 1e9, x0 = o.mesh === "pool" ? 0 : B[0], z0 = o.mesh === "pool" ? 25 : B[3];
      var sx = typeof o.scale === "number" ? o.scale : o.scale[0], sz = typeof o.scale === "number" ? o.scale : o.scale[2];
      for (var u = 0; u <= 6; u++) for (var v = 0; v <= 6; v++) {
        var mx = (x0 + (B[1] - x0) * u / 6) * sx, mz = (-z0 + 2 * z0 * v / 6) * sz;
        top = Math.max(top, ground.height(o.x + mx * Math.cos(h) + mz * Math.sin(h), o.z - mx * Math.sin(h) + mz * Math.cos(h)));
      }
      o.y = top + (o.mesh === "pool" ? 0.3 : 0.05);
      corners(markFoot(o.mesh, o.x, o.z, h, o.scale), function (a, b) { lo = Math.min(lo, ground.height(a, b)); });
      if (o.y - lo > 0.3) landmarks.push({mesh: "slab", x: o.x, y: o.y - 0.03, z: o.z, heading: h, slope: 0, scale: [(B[1] - B[0] + 0.4) * sx, o.y - lo + 0.6, (B[3] - B[2] + 0.4) * sz], tint: [0.9, 0.87, 0.8]});
      // at its corners palms (palms true, or "palm_a" and the like); in a park a pair or all four, or other trees
      var corner = palms === true ? "palm_a" : palms, all = o.mesh !== "garden" || palms === true || rnd() < 0.5;
      if (o.mesh === "garden" && corner) [[-14.3, -19.3], [14.3, 19.3], [14.3, -19.3], [-14.3, 19.3]].forEach(function (a, j) {
        if (!all && j > 1) return;
        var c = Math.cos(h), sn = Math.sin(h), px = o.x + a[0] * sx * c + a[1] * sz * sn, pz = o.z + a[1] * sz * c - a[0] * sx * sn;
        landmarks.push({mesh: corner, x: px, y: o.y, z: pz, heading: h + j, slope: 0, scale: (0.8 + 0.1 * j) * Math.min(1, (sx + sz) / 2 + 0.2), tint: null});
      });
      return o;
    }
    // Jetties every "every" metres out from the quay into the water, "long" metres; yachts moored side by side
    // along both sides of each, their sterns to it; small boats by the quay.
    function jetties(m) {
      for (var s = m.s0 + 10; s < m.s1 - 10; s += m.every) {
        var q = tkAt(line, s), nx = -q.hz * m.sg, nz = q.hx * m.sg, h = Math.atan2(nx, nz), r0 = TK_HALF + 2, w;
        while (r0 < 120 && ground.water(q.x + nx * r0, q.z + nz * r0) > -2) r0 += 1;
        if (r0 >= 120) continue;
        w = ground.waterAt(q.x + nx * r0, q.z + nz * r0).level;
        var long = m.long[0] + (m.long[1] - m.long[0]) * mrnd(), count = 0;
        for (var r = r0 + 10; r <= r0 + long; r += 20) {
          var f = markFoot("jetty", q.x + nx * r, q.z + nz * r, h, 1);
          if (!inWater(f, 2) || (!count && !roomFor(f, 3))) break;
          landmark("jetty", q.x + nx * r, q.z + nz * r, h, null, w, 0); count++;
        }
        if (!m.yachts) continue;
        for (var t = r0 + 4; t < r0 + 20 * count - 3; ) {
          var big = mrnd() < 0.4, kind = big ? "yacht_a" : "yacht_b", B = TK_MARKS[kind], beam = B[1] - B[0], placed = 0;
          for (var side = -1; side <= 1; side += 2) {
            var off = 1.5 + 1.2 - B[2], px = q.x + nx * (t + beam / 2) - nz * side * off, pz = q.z + nz * (t + beam / 2) + nx * side * off;
            var hy = Math.atan2(-nz * side, nx * side), fy = markFoot(kind, px, pz, hy, 1);
            if (!inWater(fy, 0.8) || !roomFor(fy, 0.8)) continue;
            landmark(kind, px, pz, hy, {tint: [0.97 + 0.03 * mrnd(), 0.97, 0.96]}, w, 0); placed++;
          }
          t += beam + 1.6;
        }
      }
      // between the jetties, big yachts moored stern-to along the quay itself, close under the road
      if (m.yachts) for (var sq = m.s0 + 14; sq < m.s1 - 14; ) {
        var qq = tkAt(line, sq), ux0 = -qq.hz * m.sg, uz0 = qq.hx * m.sg, r1 = TK_HALF + 2;
        while (r1 < 60 && ground.water(qq.x + ux0 * r1, qq.z + uz0 * r1) > -1) r1 += 0.5;
        var yk = mrnd() < 0.6 ? "yacht_a" : "yacht_b", sc = yk === "yacht_a" ? 1.1 + 0.25 * mrnd() : 1.3 + 0.2 * mrnd(), YB = TK_MARKS[yk];
        var back = 2 - YB[2] * sc, yx = qq.x + ux0 * (r1 + back), yz = qq.z + uz0 * (r1 + back), hq = Math.atan2(ux0, uz0), fq = markFoot(yk, yx, yz, hq, sc);
        if (r1 < 60 && mrnd() < 0.8 && inWater(fq, 0.6) && roomFor(fq, 1.2)) {
          landmark(yk, yx, yz, hq, {scale: sc, tint: [0.98 + 0.02 * mrnd(), 0.98, 0.97]}, ground.waterAt(yx, yz).level, 0.6);
          sq += (YB[1] - YB[0]) * sc + 2.5;
        } else sq += 6;
      }
      for (var b = 0, boats = 0; b < 6 * (m.boats || 0) && boats < m.boats; b++) {      // small boats by the quay
        var qb = tkAt(line, m.s0 + (m.s1 - m.s0) * mrnd()), ux = -qb.hz * m.sg, uz = qb.hx * m.sg, d = TK_HALF + 2;
        while (d < 120 && ground.water(qb.x + ux * d, qb.z + uz * d) > -2) d += 1;
        d += 3 + 25 * mrnd();
        var bx = qb.x + ux * d, bz = qb.z + uz * d, hb = Math.atan2(qb.hx, qb.hz) + (mrnd() < 0.5 ? 0 : Math.PI) + 0.3 * (mrnd() - 0.5), fb = markFoot("boat", bx, bz, hb, 1);
        if (!inWater(fb, 0.6) || !roomFor(fb, 1)) continue;
        landmark("boat", bx, bz, hb, {tint: [0.9 + 0.1 * mrnd(), 0.92 + 0.08 * mrnd(), 0.95]}, ground.waterAt(bx, bz).level, 0); boats++;
      }
    }
    barriers(); stands(); corner(); over(); lights(); paddock();
    placeMarks();
    if (city) streets(); else if (sand) desert(); else trees();
    if (landmarks.length) out = out.filter(function (o) {      // nothing else on a landmark's ground; the road's
      var wall = /^(fence|armco|tyrewall|hoarding|gantry|bridge)/.test(o.mesh), B = TK_BUILDINGS[o.mesh], f = B ? foot(o.x, o.z, o.heading, B[0], B[1], B[3]) : foot(o.x, o.z, 0, 1, 0.5, 0.5);
      return cellsOf(f, 0, function (c) { return !(zones[c] || []).some(function (g) { return (g.over || !wall || g.across && !/^(armco|tyrewall)/.test(o.mesh)) && !apart(f, g, 0); }); });      // own walls give way only to a tunnel; under a landmark across the road only low barriers
    }).concat(landmarks);
    out = out.filter(function (o) {      // no tree inside a stand, nothing inside the pit complex
      var tree = /^(tree|bush)/.test(o.mesh);
      if (/^(slab|truck|motorhome)$/.test(o.mesh) || o.building || o.mark) return true;
      if (plan && plan.covers(o.x, o.z, tree ? 8 : o.mesh === "stand_a" || o.mesh === "stand_b" ? 14 : o.mesh === "screen" || o.mesh === "lightpole" ? 6 : 1)) return false;
      return !tree || !taken.some(function (t) { return tkFar(t[0] - o.x, t[1] - o.z) < 24; });
    });
    return plan ? out.concat(plan.items) : out;
  }
"""
