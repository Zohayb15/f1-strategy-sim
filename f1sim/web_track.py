"""The "On track" view of the strategy page: both cars drive the real circuit.

``f1sim.track`` gives the circuit's shape, one real lap and one real pit stop.
The script here moves the cars with the page's own simulated laps: each lap is
the real lap stretched to the simulated lap time, the pit loss is spent in the
pit lane and the start loss in getting away from the line. So the view changes
with everything that changes the result: stops, tyres and track temperature.

It is drawn with WebGL, with no libraries; without WebGL the page draws a map.
"""

from __future__ import annotations

from f1sim.compare import _esc

TRACK_CSS = """
#tk-frame { height: 480px; }
.tk { position: relative; height: 100%; border-radius: 8px; overflow: hidden; background: #10141a;
  color: #f2f2f2; }
.tk canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
.tk-card { position: absolute; top: 10px; width: 190px; padding: 6px 10px 8px; border-radius: 6px;
  background: rgba(14, 17, 22, 0.8); font-size: 0.8rem; line-height: 1.35;
  font-variant-numeric: tabular-nums; border-top: 3px solid; pointer-events: none; }
.tk-card b { display: block; font-size: 0.85rem; }
.tk-card .kmh { font-size: 1.5rem; font-weight: 700; line-height: 1.15; }
#tk-mine { left: 10px; border-color: #e76624; }
#tk-real { right: 10px; border-color: #338ced; }
#tk-gap { position: absolute; left: 50%; top: 10px; transform: translateX(-50%); padding: 5px 12px;
  border-radius: 6px; background: rgba(14, 17, 22, 0.8); font-weight: 700; text-align: center;
  font-variant-numeric: tabular-nums; pointer-events: none; }
.tk-row { display: flex; flex-wrap: wrap; align-items: center; gap: 6px 12px; margin: 8px 0; }
.tk-row label { display: inline-flex; align-items: center; gap: 6px; margin: 0; }
.tk-row input[type=checkbox] { margin: 0; }
.tk-row input[type=range] { flex: 1 1 240px; }
/* in the corner while it plays and the controls are on screen instead */
.tk.mini { position: fixed; right: 12px; bottom: 12px; z-index: 5; width: 430px; height: 260px;
  box-shadow: 0 4px 24px rgba(0, 0, 0, 0.5); }
.tk.mini .tk-card { width: 128px; font-size: 0.68rem; padding: 4px 8px 5px; }
.tk.mini .tk-card .kmh { font-size: 1.05rem; }
.tk.mini #tk-gap { top: auto; bottom: 8px; left: 8px; transform: none; font-size: 0.85rem; }
#tk-back { position: absolute; right: 8px; bottom: 8px; padding: 3px 9px; font-size: 0.8rem; }
#tk-play { min-width: 5.5em; font-weight: 700; }
@media (max-width: 600px) {
  #tk-frame { height: 420px; }
  .tk.mini { width: 250px; height: 165px; }
  .tk.mini .tk-card { display: none; }
  .tk-card { width: 138px; font-size: 0.72rem; }
  .tk-card .kmh { font-size: 1.15rem; }
  #tk-gap { top: auto; bottom: 10px; left: 10px; transform: none; font-size: 0.85rem; }
}
"""


def track_section(data: dict) -> str:
    """The "On track" block, inside the page's result."""
    t = data.get("track")
    if not t:
        why = data.get("trackNote") or "no car positions"
        return ("<h2>On track</h2>\n<p class=\"note\">Not available for this race: "
                f"{_esc(why)}.</p>\n")
    pit = ("The pit lane is one real stop's path. " if t["pit"] else
           "No real stop shows the pit lane here, so a stop is drawn as a slow lap. ")
    return (
        "<h2>On track</h2>\n"
        "<div id=\"tk-frame\"><div class=\"tk\" id=\"tk\"><canvas id=\"tk-gl\" role=\"img\" aria-label=\"Both "
        "strategies driving the circuit\"></canvas><canvas id=\"tk-over\" aria-hidden=\"true\">"
        "</canvas><div class=\"tk-card\" id=\"tk-mine\"></div>"
        "<div class=\"tk-card\" id=\"tk-real\"></div><div id=\"tk-gap\"></div>"
        "<button type=\"button\" id=\"tk-back\" hidden>Pause</button></div></div>\n"
        "<div class=\"tk-row\"><button type=\"button\" id=\"tk-play\">Play</button>"
        "<label for=\"tk-time\">Race time</label><input type=\"range\" id=\"tk-time\" min=\"0\" "
        "max=\"1\" step=\"0.1\" value=\"0\"></div>\n"
        "<div class=\"tk-row\"><label for=\"tk-speed\">Speed</label><select id=\"tk-speed\">"
        "<option value=\"1\">1x (real time)</option><option value=\"2\">2x</option>"
        "<option value=\"5\">5x</option><option value=\"20\">20x</option>"
        "<option value=\"60\">60x</option></select>"
        "<label for=\"tk-view\">View</label><select id=\"tk-view\">"
        "<option value=\"chase\">Behind the car</option><option value=\"tv\">Trackside</option>"
        "<option value=\"high\">From above</option><option value=\"map\">Map</option></select>"
        "<label for=\"tk-follow\">Follow</label><select id=\"tk-follow\">"
        "<option value=\"mine\">Your strategy</option><option value=\"real\">Real strategy"
        "</option><option value=\"both\">Side by side</option></select>"
        "<label><input type=\"checkbox\" id=\"tk-field\" checked> Other cars</label></div>\n"
        "<div class=\"tk-row\" id=\"tk-jumps\"></div>\n"
        "<p class=\"note\">Orange is your strategy, blue the real one, both simulated. They move "
        "with the simulated lap times, so a change to the stops, tyres or track temperature "
        "changes the drive. The circuit and the shape of a lap come from "
        f"{_esc(t['driver'])}'s real lap {t['lapNumber']} ({t['seconds']:.3f} s), stretched "
        f"evenly to each simulated lap time. {pit}The grey cars keep the gaps they really had to "
        "the real car; nobody is held up here (In traffic covers that). Track width, kerbs, "
        "barriers and trees are decoration.</p>\n")


TRACK_JS = r"""
  // ---- on track (f1sim.track): the cars drive the real circuit with the simulated laps
  var TK = D.track || null;
  var tk = null;

  // Where a car is, e seconds into a lap: f is the share of the reference lap done (by
  // time), lane says which half of the pit lane it is in (u: how far), or null on the track.
  // row: {time, base (the lap without its losses), start, inLoss, outLoss}
  function tkProgress(row, e) {
    var ref = TK.seconds, pit = TK.pit, k = row.base / ref;
    e = Math.max(0, Math.min(row.time, e));
    var plain = {f: row.time > 0 ? e / row.time : 1, lane: null, u: 0, rate: ref / row.time};
    if (!(row.base > 0)) return plain;
    var t0 = 0, f0 = 0, t1 = row.time, f1 = 1, L = row.start;
    if (row.outLoss || row.inLoss) {
      if (!pit) return plain;
      if (row.outLoss) {
        f0 = pit.exit; t0 = row.base * f0 + row.outLoss;
        if (t0 < 1) return plain;
      }
      if (row.inLoss) {
        f1 = pit.entry; t1 = row.time - row.base * (1 - f1) - row.inLoss;
        if (row.time - t1 < 1) return plain;
      }
      if (t1 <= t0) return plain;
      if (e < t0) return {f: f0 * e / t0, lane: "out", u: e / t0, rate: 0, span: t0};
      if (e > t1) {
        var u = (e - t1) / (row.time - t1);
        return {f: f1 + (1 - f1) * u, lane: "in", u: u, rate: 0, span: row.time - t1};
      }
    }
    if (L) {           // away from a standstill: up to pace over 2L seconds, which costs L
      if (L < 0 || t0 > 0 || 2 * L > t1) return plain;
      if (e < 2 * L) return {f: e * e / (4 * L) / row.base, lane: null, u: 0, rate: e / (2 * L) / k};
      return {f: (e - L) / row.base, lane: null, u: 0, rate: 1 / k};
    }
    return {f: f0 + (e - t0) / (t1 - t0) * (f1 - f0), lane: null, u: 0, rate: 1 / k};
  }
  // A run with the clock time each lap starts at.
  function tkRun(result) {
    var at = 0, starts = result.laps.map(function (r) { var s = at; at += r.time; return s; });
    return {rows: result.laps, starts: starts, total: at};
  }
  function tkLapAt(run, T) {
    var lo = 0, hi = run.rows.length - 1;
    while (lo < hi) { var m = (lo + hi + 1) >> 1; if (run.starts[m] <= T) lo = m; else hi = m - 1; }
    return lo;
  }
  function tkWhere(run, T) {
    var i = tkLapAt(run, T), p = tkProgress(run.rows[i], T - run.starts[i]);
    p.i = i; p.row = run.rows[i]; p.e = T - run.starts[i]; p.done = T >= run.total;
    return p;
  }
  // The clock time at which a run had done i laps and the share f of the next.
  function tkWhen(run, i, f) {
    var row = run.rows[i], a = 0, b = row.time;
    for (var n = 0; n < 40; n++) {
      var m = (a + b) / 2;
      if (tkProgress(row, m).f < f) a = m; else b = m;
    }
    return run.starts[i] + (a + b) / 2;
  }
  // Seconds yours is behind the real one (negative: ahead) at clock time T.
  function tkGap(mine, real, T) {
    var a = tkWhere(mine, T), b = tkWhere(real, T);
    if (a.done && b.done) return mine.total - real.total;
    if (b.done || (!a.done && a.i + a.f < b.i + b.f)) return T - tkWhen(real, a.i, a.f);
    return tkWhen(mine, b.i, b.f) - T;
  }

  // ---- the circuit, in metres: x right, y up, z towards you
  function tkSmooth(a, n, r, closed) {
    var out = [];
    for (var i = 0; i < n; i++) {
      var s = 0, c = 0, reach = closed ? r : Math.min(r, i, n - 1 - i);      // an open line keeps its ends
      for (var j = -reach; j <= reach; j++) {
        var w = reach + 1 - Math.abs(j); s += a[(i + j + n * 4) % n] * w; c += w;
      }
      out.push(s / c);
    }
    return out;
  }
  function tkCurve(a, i, u, closed) {       // Catmull-Rom
    var n = a.length;
    function g(k) { return closed ? a[(k + n) % n] : a[Math.max(0, Math.min(n - 1, k))]; }
    var p0 = g(i - 1), p1 = g(i), p2 = g(i + 1), p3 = g(i + 2);
    return 0.5 * (2 * p1 + (p2 - p0) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u
      + (3 * p1 - p0 - 3 * p2 + p3) * u * u * u);
  }
  // points: [x, y, height, ...] at equal time steps, "per" pieces between each two
  function tkLine(points, closed, per, rx, rh) {
    var n = closed ? points.length - 1 : points.length, i;
    function column(f, r) { return tkSmooth(points.map(f), n, r, closed); }
    var xs = column(function (p) { return p[0]; }, rx);
    var zs = column(function (p) { return -p[1]; }, rx);
    var ys = column(function (p) { return p[2]; }, rh);
    var X = [], Y = [], Z = [], HX = [], HZ = [], S = [0], m = closed ? n * per : (n - 1) * per + 1;
    for (i = 0; i < m; i++) {
      var k = Math.floor(i / per), u = (i % per) / per;
      X.push(tkCurve(xs, k, u, closed)); Y.push(tkCurve(ys, k, u, closed)); Z.push(tkCurve(zs, k, u, closed));
    }
    var hx = 0, hz = 1;
    for (i = 0; i < m; i++) {      // heading: over 2 metres at least, kept while standing still
      var dx = 0, dz = 0;
      for (var s = 1; s <= per * 3; s++) {
        var a = closed ? (i - s + m) % m : Math.max(0, i - s), b = closed ? (i + s) % m : Math.min(m - 1, i + s);
        dx = X[b] - X[a]; dz = Z[b] - Z[a];
        if (dx * dx + dz * dz > 4) break;
      }
      var d = Math.sqrt(dx * dx + dz * dz);
      if (d > 1) { hx = dx / d; hz = dz / d; }
      HX.push(hx); HZ.push(hz);
      if (i) S.push(S[i - 1] + tkFar(X[i] - X[i - 1], Z[i] - Z[i - 1]));
    }
    return {n: m, closed: closed, x: X, y: Y, z: Z, hx: HX, hz: HZ, s: S,
      length: S[m - 1] + (closed ? tkFar(X[0] - X[m - 1], Z[0] - Z[m - 1]) : 0)};
  }
  function tkFar(x, z) { return Math.sqrt(x * x + z * z); }
  function tkOn(line, f) {        // a place on a line, f from 0 to 1 (a closed line wraps)
    var n = line.n, v = line.closed ? (f - Math.floor(f)) * n : Math.max(0, Math.min(1, f)) * (n - 1);
    var i = Math.min(Math.floor(v), n - 1), j = line.closed ? (i + 1) % n : Math.min(i + 1, n - 1), u = v - i;
    function mix(a) { return a[i] + (a[j] - a[i]) * u; }
    var hx = mix(line.hx), hz = mix(line.hz), d = tkFar(hx, hz) || 1;
    var step = tkFar(line.x[j] - line.x[i], line.z[j] - line.z[i]);
    return {x: mix(line.x), y: mix(line.y), z: mix(line.z), hx: hx / d, hz: hz / d, i: i,
      s: line.s[i] + step * u, slope: step > 0.2 ? Math.max(-0.3, Math.min(0.3, (line.y[j] - line.y[i]) / step)) : 0};
  }
  // Fit the pit lane to the track: its height is that of the track beside it, and the end
  // where the car leaves or joins the track is moved onto the lap's line.
  function tkFit(lane, line, f, atStart) {
    var p = tkOn(line, f), e = atStart ? 0 : lane.n - 1, dx = p.x - lane.x[e], dz = p.z - lane.z[e], end = lane.s[lane.n - 1], ys = [];
    for (var i = 0; i < lane.n; i++) {
      var w = Math.max(0, 1 - (atStart ? lane.s[i] : end - lane.s[i]) / Math.max(end * 0.3, 1));
      w = w * w * (3 - 2 * w); lane.x[i] += dx * w; lane.z[i] += dz * w;
      var sum = 0, wt = 0;
      for (var j = 0; j < line.n; j += 2) {
        var d = Math.pow(line.x[j] - lane.x[i], 2) + Math.pow(line.z[j] - lane.z[i], 2), g = 1 / Math.pow(d + 4, 2);
        sum += g * line.y[j]; wt += g;
      }
      ys.push(sum / wt);
    }
    lane.y = tkSmooth(ys, lane.n, 4, false);
  }
  function tkBack(line, f, metres) {        // the share of the lap that is so many metres earlier
    if (!metres) return f;
    var s = tkOn(line, f).s - metres, lo = 0, hi = line.n - 1;
    s = (s % line.length + line.length) % line.length;
    while (lo < hi) { var m = (lo + hi + 1) >> 1; if (line.s[m] <= s) lo = m; else hi = m - 1; }
    var end = lo + 1 < line.n ? line.s[lo + 1] : line.length;
    return (lo + (s - line.s[lo]) / Math.max(end - line.s[lo], 0.01)) / line.n;
  }
/*TK-PURE-END*/

  // ---- small 4x4 matrices (column by column, as WebGL wants them)
  function tkMul(a, b) {
    var o = new Float32Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }
  function tkUnit(v) { var d = Math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) || 1; return [v[0] / d, v[1] / d, v[2] / d]; }
  function tkLook(eye, to, fov, aspect) {
    var near = 0.4, far = 9000, t = 1 / Math.tan(fov / 2);
    var P = [t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (far + near) / (near - far), -1, 0, 0, 2 * far * near / (near - far), 0];
    var f = tkUnit([to[0] - eye[0], to[1] - eye[1], to[2] - eye[2]]), s = tkUnit([-f[2], 0, f[0]]);
    var u = [s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]];
    function dot(a) { return a[0] * eye[0] + a[1] * eye[1] + a[2] * eye[2]; }
    return tkMul(P, [s[0], u[0], -f[0], 0, s[1], u[1], -f[1], 0, s[2], u[2], -f[2], 0, -dot(s), -dot(u), dot(f), 1]);
  }
  // car space: x to the car's left, y up, z forward; a positive roll lifts the left side
  function tkPlace(p) {
    var c = 1 / Math.sqrt(1 + p.slope * p.slope), F = [p.hx * c, p.slope * c, p.hz * c], R = [p.hz, 0, -p.hx];
    var U = [F[1] * R[2] - F[2] * R[1], F[2] * R[0] - F[0] * R[2], F[0] * R[1] - F[1] * R[0]];
    var a = Math.cos(p.roll), b = Math.sin(p.roll);
    return new Float32Array([R[0] * a + U[0] * b, R[1] * a + U[1] * b, R[2] * a + U[2] * b, 0,
      U[0] * a - R[0] * b, U[1] * a - R[1] * b, U[2] * a - R[2] * b, 0, F[0], F[1], F[2], 0, p.x, p.y, p.z, 1]);
  }

  // ---- shapes: each corner is place, normal, colour and paint (0 its colour, 1 car, 2 tyre)
  function tkMesh() {
    var v = [];
    function tri(a, b, c, col, paint) {
      var ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], wx = c[0] - a[0], wy = c[1] - a[1], wz = c[2] - a[2];
      var n = tkUnit([uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx]), p = [a, b, c];
      for (var i = 0; i < 3; i++) v.push(p[i][0], p[i][1], p[i][2], n[0], n[1], n[2], col[0], col[1], col[2], paint || 0);
    }
    function quad(a, b, c, d, col, paint) { tri(a, b, c, col, paint); tri(a, c, d, col, paint); }
    // a block from z0 to z1 with its own [left, right, bottom, top] at each end
    function block(z0, e0, z1, e1, col, paint) {
      function ring(z, e) { return [[e[0], e[2], z], [e[1], e[2], z], [e[1], e[3], z], [e[0], e[3], z]]; }
      var a = ring(z0, e0), b = ring(z1, e1);
      quad(a[3], a[2], a[1], a[0], col, paint); quad(b[0], b[1], b[2], b[3], col, paint);
      for (var i = 0; i < 4; i++) { var j = (i + 1) % 4; quad(a[i], a[j], b[j], b[i], col, paint); }
    }
    return {v: v, tri: tri, quad: quad, block: block};
  }
  function tkCarMesh() {
    var m = tkMesh(), dark = [0.07, 0.07, 0.08], carbon = [0.13, 0.13, 0.15], w = [1, 1, 1];
    m.block(-2.15, [-0.5, 0.5, 0.07, 0.14], 1.2, [-0.72, 0.72, 0.07, 0.13], carbon);              // floor
    m.block(0.85, [-0.28, 0.28, 0.16, 0.62], 2.7, [-0.09, 0.09, 0.17, 0.3], w, 1);                // nose
    m.block(-0.35, [-0.37, 0.37, 0.12, 0.66], 0.85, [-0.28, 0.28, 0.16, 0.62], w, 1);             // cockpit
    m.block(-2.1, [-0.08, 0.08, 0.2, 0.5], -0.35, [-0.2, 0.2, 0.16, 0.98], w, 1);                 // engine cover
    m.block(-2.0, [-0.2, 0.2, 0.14, 0.34], -0.35, [-0.37, 0.37, 0.12, 0.62], w, 1);
    [-1, 1].forEach(function (s) {
      function side(a, b, c, d) { return s > 0 ? [a, b, c, d] : [-b, -a, c, d]; }
      m.block(-1.5, side(0.2, 0.45, 0.14, 0.3), 0.25, side(0.3, 0.78, 0.2, 0.58), w, 1);          // sidepod
      m.block(2.3, side(0.9, 0.95, 0.08, 0.32), 2.85, side(0.9, 0.95, 0.08, 0.26), dark);         // wing ends
      m.block(-2.55, side(0.47, 0.51, 0.35, 0.96), -2.0, side(0.47, 0.51, 0.35, 0.9), dark);
      m.block(-0.35, side(0.24, 0.29, 0.86, 0.91), 0.5, side(0.05, 0.1, 0.9, 0.95), dark);        // halo
      [[1.75, 0.8], [-1.75, 0.78]].forEach(function (a) {                                         // suspension
        m.block(a[0] - 0.03, side(0.1, a[1], 0.3, 0.33), a[0] + 0.03, side(0.1, a[1], 0.3, 0.33), dark);
        m.block(a[0] - 0.22, side(0.1, a[1], 0.42, 0.45), a[0] - 0.16, side(0.1, a[1], 0.42, 0.45), dark);
      });
    });
    m.block(0.5, [-0.05, 0.05, 0.6, 0.95], 0.56, [-0.04, 0.04, 0.6, 0.95], dark);
    m.block(-0.2, [-0.25, 0.25, 0.655, 0.672], 0.5, [-0.2, 0.2, 0.645, 0.655], dark);
    m.block(-0.12, [-0.12, 0.12, 0.6, 0.85], 0.16, [-0.11, 0.11, 0.6, 0.83], [0.95, 0.95, 0.9]);  // helmet
    m.block(0.1, [-0.115, 0.115, 0.7, 0.78], 0.17, [-0.1, 0.1, 0.7, 0.77], dark);
    m.block(2.4, [-0.95, 0.95, 0.09, 0.15], 2.85, [-0.95, 0.95, 0.08, 0.11], w, 1);               // front wing
    m.block(2.3, [-0.9, 0.9, 0.17, 0.22], 2.5, [-0.9, 0.9, 0.14, 0.18], dark);
    m.block(-2.5, [-0.48, 0.48, 0.88, 0.95], -2.2, [-0.48, 0.48, 0.8, 0.84], w, 1);               // rear wing
    m.block(-2.4, [-0.04, 0.04, 0.3, 0.85], -2.25, [-0.04, 0.04, 0.3, 0.82], dark);
    m.block(-2.56, [-0.06, 0.06, 0.3, 0.42], -2.5, [-0.06, 0.06, 0.3, 0.42], [0.8, 0.08, 0.08]);
    return new Float32Array(m.v);
  }
  function tkWheelMesh() {       // radius 1, x from -0.5 to 0.5; scaled for front and rear
    var m = tkMesh(), n = 20, black = [0.08, 0.08, 0.08];
    function at(x, r, a) { return [x, r * Math.cos(a), r * Math.sin(a)]; }
    for (var i = 0; i < n; i++) {
      var a = i / n * 2 * Math.PI, b = (i + 1) / n * 2 * Math.PI, g = i % 5 === 0 ? 0.15 : 0.085;
      m.quad(at(-0.5, 1, a), at(0.5, 1, a), at(0.5, 1, b), at(-0.5, 1, b), [g, g, g]);
      var rings = [[1, 0.9, black, 0], [0.9, 0.74, [1, 1, 1], 2], [0.74, 0.6, black, 0],
        [0.6, 0, i % 4 < 2 ? [0.3, 0.3, 0.32] : [0.13, 0.13, 0.14], 0]];
      for (var s = -0.5; s <= 0.5; s += 1) for (var k = 0; k < 4; k++) {
        var r = rings[k];
        m.quad(at(s, r[0], a), at(s, r[0], b), at(s, r[1], b), at(s, r[1], a), r[2], r[3]);
      }
    }
    return new Float32Array(m.v);
  }

  var TK_HALF = 6.5;              // half the drawn track width, metres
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
  function tkWorldMesh(line, lanes, bend) {
    var m = tkMesh(), n = line.n, i, j, k, seed = 11;
    function rnd() { seed = (seed * 16807) % 2147483647; return seed / 2147483647; }
    function near(x, z, skip, from) {      // distance to the track, leaving out the stretch around "from"
      var best = 1e9;
      for (var j = 0; j < n; j += 4) {
        if (skip) { var d = Math.abs(line.s[j] - line.s[from]); if (Math.min(d, line.length - d) < skip) continue; }
        var dx = line.x[j] - x, dz = line.z[j] - z; best = Math.min(best, dx * dx + dz * dz);
      }
      return Math.sqrt(best);
    }
    function nearLane(x, z) {
      var best = 1e9;
      lanes.forEach(function (l) {
        for (var j = 0; j < l.n; j += 3) { var dx = l.x[j] - x, dz = l.z[j] - z; best = Math.min(best, dx * dx + dz * dz); }
      });
      return Math.sqrt(best);
    }
    // how far the grass reaches on each side: less inside a tight bend or next to more track
    var left = [], right = [], bank = [];
    for (i = 0; i < n; i += 4) {
      var close = near(line.x[i], line.z[i], 90, i), w = Math.max(TK_HALF + 2, Math.min(30, 0.45 * close));
      var inner = Math.max(TK_HALF + 1.5, Math.min(w, 0.8 / Math.max(Math.abs(bend[i]), 1e-6)));
      for (k = i; k < Math.min(n, i + 4); k++) { bank[k] = close < 22 ? 1.8 : 14; left[k] = bend[i] < 0 ? inner : w; right[k] = bend[i] > 0 ? inner : w; }
    }
    var dip = [];       // the grass beside the kerb: flat, but lower where the pit lane runs over it
    for (i = 0; i < n; i++) dip.push(lanes.length && nearLane(line.x[i], line.z[i]) < 45 ? 0.5 : 0.04);
    dip = tkSmooth(dip, n, 5, true);
    left = tkSmooth(left, n, 6, true); right = tkSmooth(right, n, 6, true);
    function pt(j, side, drop) {           // side: metres to the right of the line
      return [line.x[j] - line.hz[j] * side, line.y[j] - drop, line.z[j] + line.hx[j] * side];
    }
    var white = [0.88, 0.88, 0.86], red = [0.75, 0.13, 0.12], grass = [0.3, 0.42, 0.22], grass2 = [0.27, 0.385, 0.2];
    for (i = 0; i < n; i++) {
      j = (i + 1) % n;
      var s = line.s[i], g = Math.floor(s / 14) % 2 ? grass : grass2, road = Math.floor(s / 6) % 2 ? [0.235, 0.24, 0.26] : [0.228, 0.233, 0.252];
      var kc = Math.abs(bend[i]) > 1 / 190 ? (Math.floor(s / 3) % 2 ? red : white) : g;
      // across the track: [side here, at the next point, drop here, at the next, colour up to the next one]
      var cuts = [[-left[i], -left[j], 1.5, 1.5, g], [-TK_HALF - 1.5, -TK_HALF - 1.5, dip[i], dip[j], g], [-TK_HALF - 1.3, -TK_HALF - 1.3, 0.04, 0.04, kc],
        [-TK_HALF, -TK_HALF, 0, 0, white], [-TK_HALF + 0.2, -TK_HALF + 0.2, 0, 0, road], [TK_HALF - 0.2, TK_HALF - 0.2, 0, 0, white], [TK_HALF, TK_HALF, 0, 0, kc],
        [TK_HALF + 1.3, TK_HALF + 1.3, 0.04, 0.04, g], [TK_HALF + 1.5, TK_HALF + 1.5, dip[i], dip[j], g], [right[i], right[j], 1.5, 1.5, null]];
      for (k = 0; k < cuts.length - 1; k++) {
        var u0 = cuts[k], u1 = cuts[k + 1];
        m.quad(pt(i, u0[0], u0[2]), pt(i, u1[0], u1[2]), pt(j, u1[1], u1[3]), pt(j, u0[1], u0[3]), u0[4]);
      }
      // the bank down to the land; a thin deck where the track crosses itself (Suzuka)
      m.quad(pt(i, -left[i], bank[i]), pt(i, -left[i], 1.5), pt(j, -left[j], 1.5), pt(j, -left[j], bank[i]), grass2);
      m.quad(pt(i, right[i], 1.5), pt(i, right[i], bank[i]), pt(j, right[j], bank[i]), pt(j, right[j], 1.5), grass2);
      for (k = -1; k <= 1; k += 2) {       // barriers, open where the pit lane is
        var e0 = Math.min(17, (k < 0 ? left[i] : right[i]) - 0.6), e1 = Math.min(17, (k < 0 ? left[j] : right[j]) - 0.6);
        if (e0 < TK_HALF + 2 || e1 < TK_HALF + 2) continue;
        var p0 = pt(i, k * e0, 1.2), p1 = pt(j, k * e1, 1.2), h = 2.2;
        if (lanes.length && nearLane(p0[0], p0[2]) < 13) continue;
        m.quad(p0, p1, [p1[0], p1[1] + h, p1[2]], [p0[0], p0[1] + h, p0[2]], Math.floor(s / 24) % 2 ? [0.62, 0.65, 0.69] : [0.34, 0.37, 0.42]);
      }
    }
    lanes.forEach(function (l) {            // the pit lane, just below the road where they meet
      function lp(q, side, drop) { return [l.x[q] - l.hz[q] * side, l.y[q] - drop, l.z[q] + l.hx[q] * side]; }
      function strip(q, a, da, b, db, col) { m.quad(lp(q, a, da), lp(q, b, db), lp(q + 1, b, db), lp(q + 1, a, da), col); }
      for (var q = 0; q < l.n - 1; q++) {
        if (l.s[q + 1] - l.s[q] < 0.02) continue;
        strip(q, -4.5, 0.05, 4.5, 0.05, [0.33, 0.335, 0.35]);
        strip(q, 4.5, 0.05, 8, 2.5, [0.42, 0.43, 0.44]); strip(q, -8, 2.5, -4.5, 0.05, [0.42, 0.43, 0.44]);
      }
    });
    // the line: two rows of squares, and a gantry just after it
    var hx = line.hx[0], hz = line.hz[0];
    function by(side, on, up) { return [line.x[0] - hz * side + hx * on, line.y[0] + up, line.z[0] + hx * side + hz * on]; }
    for (k = 0; k < 13; k++) for (i = 0; i < 2; i++)
      m.quad(by(k - 6.5, i, 0.03), by(k - 5.5, i, 0.03), by(k - 5.5, i + 1, 0.03), by(k - 6.5, i + 1, 0.03), (k + i) % 2 ? [0.95, 0.95, 0.95] : [0.06, 0.06, 0.06]);
    [[-8.4, -7.8, -1, 8], [7.8, 8.4, -1, 8], [-8.4, 8.4, 6.6, 8]].forEach(function (b, at) {
      var c = at < 2 ? [0.2, 0.22, 0.25] : [0.13, 0.14, 0.17], p = [[b[0], 2], [b[1], 2], [b[1], 2.8], [b[0], 2.8]];
      for (var e = 0; e < 4; e++) { var o = p[e], t = p[(e + 1) % 4]; m.quad(by(o[0], o[1], b[2]), by(t[0], t[1], b[2]), by(t[0], t[1], b[3]), by(o[0], o[1], b[3]), c); }
      for (e = 2; e < 4; e++) m.quad(by(p[0][0], 2, b[e]), by(p[1][0], 2, b[e]), by(p[2][0], 2.8, b[e]), by(p[3][0], 2.8, b[e]), c);
    });
    // the land around, below the lowest track nearby
    var G = 84, pad = 900, lox = Math.min.apply(null, line.x) - pad, loz = Math.min.apply(null, line.z) - pad;
    var dx = (Math.max.apply(null, line.x) + pad - lox) / G, dz = (Math.max.apply(null, line.z) + pad - loz) / G;
    var reach = Math.pow(Math.max(dx, dz) * 1.6, 2), land = [];
    for (k = 0; k <= G; k++) for (i = 0; i <= G; i++) {
      var gx = lox + i * dx, gz = loz + k * dz, sum = 0, wt = 0, low = 1e9;
      for (j = 0; j < n; j += 8) {
        var qx = line.x[j] - gx, qz = line.z[j] - gz, q2 = qx * qx + qz * qz, wgt = 1 / (q2 * q2 + 1);
        sum += wgt * line.y[j]; wt += wgt;
        if (q2 < reach) low = Math.min(low, line.y[j]);
      }
      land.push(Math.min(sum / wt, low) - 2.2);
    }
    function landAt(x, z) {
      var u = (x - lox) / dx, v = (z - loz) / dz, a = Math.floor(u), b = Math.floor(v), o = b * (G + 1) + a;
      u -= a; v -= b;
      return (land[o] * (1 - u) + land[o + 1] * u) * (1 - v) + (land[o + G + 1] * (1 - u) + land[o + G + 2] * u) * v;
    }
    for (k = 0; k < G; k++) for (i = 0; i < G; i++) {
      var X0 = lox + i * dx, Z0 = loz + k * dz, o2 = k * (G + 1) + i, tone = 0.94 + 0.1 * rnd();
      m.quad([X0, land[o2], Z0], [X0, land[o2 + G + 1], Z0 + dz], [X0 + dx, land[o2 + G + 2], Z0 + dz], [X0 + dx, land[o2 + 1], Z0], [0.28 * tone, 0.39 * tone, 0.21 * tone]);
    }
    for (k = 0; k < 900; k++) {            // trees
      i = Math.floor(rnd() * n);
      var tp = pt(i, (rnd() < 0.5 ? -1 : 1) * (36 + 110 * rnd() * rnd()), 0), ht = 6 + 8 * rnd(), t0 = 0.8 + 0.4 * rnd();
      if (near(tp[0], tp[2]) < 33 || (lanes.length && nearLane(tp[0], tp[2]) < 25)) continue;
      var y0 = landAt(tp[0], tp[2]) - 0.5, rd = ht * 0.3;
      for (j = 0; j < 6; j++) {
        var a0 = j / 6 * 6.2832, a1 = (j + 1) / 6 * 6.2832;
        m.tri([tp[0] + rd * Math.cos(a1), y0, tp[2] + rd * Math.sin(a1)], [tp[0] + rd * Math.cos(a0), y0, tp[2] + rd * Math.sin(a0)],
          [tp[0], y0 + ht, tp[2]], [0.13 * t0, 0.27 * t0, 0.14 * t0]);
      }
    }
    return new Float32Array(m.v);
  }

  var TK_SKY = [0.66, 0.76, 0.86];
  function tkRenderer(canvas, line, lanes, bend) {
    var gl = canvas.getContext("webgl", {antialias: true, alpha: false});
    if (!gl) return null;
    var prog = gl.createProgram();
    function shader(type, src) {
      var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error("track view: " + gl.getShaderInfoLog(s));
      gl.attachShader(prog, s);
    }
    shader(gl.VERTEX_SHADER, "attribute vec3 p; attribute vec3 n; attribute vec4 c; uniform mat4 view, model; uniform vec3 car, tyre, eye;" +
      "varying vec3 col; varying float far; void main() { vec4 w = model * vec4(p, 1.0); vec3 N = normalize((model * vec4(n, 0.0)).xyz);" +
      "vec3 b = c.a < 0.5 ? c.rgb : (c.a < 1.5 ? car : tyre); vec3 E = normalize(eye - w.xyz); if (dot(N, E) < 0.0) N = -N;" +
      "vec3 S = normalize(vec3(0.45, 0.8, 0.35)); float shine = c.a > 0.5 && c.a < 1.5 ? 0.35 * pow(max(dot(N, normalize(E + S)), 0.0), 24.0) : 0.0;" +
      "col = b * (0.5 + 0.18 * N.y + 0.5 * max(dot(N, S), 0.0)) + shine; far = distance(w.xyz, eye); gl_Position = view * w; }");
    shader(gl.FRAGMENT_SHADER, "precision mediump float; varying vec3 col; varying float far; uniform vec3 sky; uniform float fog, alpha;" +
      "void main() { gl_FragColor = vec4(mix(col, sky, 1.0 - exp(-far * fog)), alpha); }");
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error("track view: " + gl.getProgramInfoLog(prog));
    gl.useProgram(prog);
    var U = {}, A = {};
    ["view", "model", "car", "tyre", "eye", "sky", "fog", "alpha"].forEach(function (k) { U[k] = gl.getUniformLocation(prog, k); });
    ["p", "n", "c"].forEach(function (k) { A[k] = gl.getAttribLocation(prog, k); gl.enableVertexAttribArray(A[k]); });
    function buffer(v) {
      var b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.bufferData(gl.ARRAY_BUFFER, v, gl.STATIC_DRAW);
      return {b: b, n: v.length / 10};
    }
    var shade = tkMesh();
    shade.quad([-1, 0.035, -2.6], [-1, 0.035, 2.7], [1, 0.035, 2.7], [1, 0.035, -2.6], [0.03, 0.03, 0.04]);
    var world = buffer(tkWorldMesh(line, lanes, bend)), car = buffer(tkCarMesh()), wheel = buffer(tkWheelMesh()), under = buffer(new Float32Array(shade.v));
    function draw(b, model) {
      gl.bindBuffer(gl.ARRAY_BUFFER, b.b);
      gl.vertexAttribPointer(A.p, 3, gl.FLOAT, false, 40, 0);
      gl.vertexAttribPointer(A.n, 3, gl.FLOAT, false, 40, 12);
      gl.vertexAttribPointer(A.c, 4, gl.FLOAT, false, 40, 24);
      gl.uniformMatrix4fv(U.model, false, model); gl.drawArrays(gl.TRIANGLES, 0, b.n);
    }
    var same = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.SCISSOR_TEST); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    return function (box, cam, cars) {       // draws one picture and returns its view matrix
      gl.viewport(box[0], box[1], box[2], box[3]); gl.scissor(box[0], box[1], box[2], box[3]);
      gl.clearColor(TK_SKY[0], TK_SKY[1], TK_SKY[2], 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      var view = tkLook(cam.eye, cam.to, cam.fov, box[2] / box[3]);
      gl.uniformMatrix4fv(U.view, false, view); gl.uniform3fv(U.eye, cam.eye); gl.uniform3fv(U.sky, TK_SKY);
      gl.uniform1f(U.fog, cam.fog); gl.uniform1f(U.alpha, 1);
      draw(world, same);
      cars.forEach(function (c) {
        if (tkFar(c.x - cam.eye[0], c.z - cam.eye[2]) > 2000) return;
        var M = tkPlace(c), steer = [Math.cos(c.steer), Math.sin(c.steer)], ca = Math.cos(c.spin) * 0.36, sa = Math.sin(c.spin) * 0.36;
        gl.enable(gl.BLEND); gl.uniform1f(U.alpha, 0.5); draw(under, M); gl.disable(gl.BLEND); gl.uniform1f(U.alpha, 1);
        gl.uniform3fv(U.car, c.paint); gl.uniform3fv(U.tyre, c.tyre);
        draw(car, M);
        [[0.79, 1.75, 0.3], [-0.79, 1.75, 0.3], [0.76, -1.75, 0.4], [-0.76, -1.75, 0.4]].forEach(function (w) {
          var cs = w[1] > 0 ? steer[0] : 1, ss = w[1] > 0 ? steer[1] : 0;
          draw(wheel, tkMul(M, [cs * w[2], 0, -ss * w[2], 0, ss * sa, ca, cs * sa, 0, ss * ca, -sa, cs * ca, 0, w[0], 0.36, w[1], 1]));
        });
      });
      return view;
    };
  }

  function tkStart() {
    if (!TK) return;
    var line = tkLine(TK.lap, true, 4, 1, 6), bend = tkBend(line), lanes = {}, list = [];
    if (TK.pit) ["in", "out"].forEach(function (k) { 
      lanes[k] = tkLine(TK.pit[k], false, 2, 2, 8);
      tkFit(lanes[k], line, k === "in" ? TK.pit.entry : TK.pit.exit, k === "in"); list.push(lanes[k]);
    });
    var box = $("tk"), glCanvas = $("tk-gl"), over = $("tk-over"), ctx = over.getContext("2d"), bar = $("tk-time"), play = $("tk-play");
    var paint = null;
    try { paint = tkRenderer(glCanvas, line, list, bend); } catch (e) { paint = null; }
    if (!paint) { $("tk-view").value = "map"; $("tk-view").disabled = true; }
    glCanvas.addEventListener("webglcontextlost", function () { paint = null; ask(); });
    var cams = [], count = Math.max(4, Math.round(line.length / 320));
    for (var c = 0; c < count; c++) {          // trackside cameras, outside of the bend
      var at = tkBack(line, 0, line.length * (1 - (c + 0.5) / count)), q = Math.floor(at * line.n) % line.n, sd = bend[q] > 0 ? -1 : 1;
      cams.push([line.x[q] - line.hz[q] * sd * 14, line.y[q] + 4.5, line.z[q] + line.hx[q] * sd * 14]);
    }
    var TYRES = {SOFT: [0.9, 0.16, 0.18], MEDIUM: [0.97, 0.8, 0.12], HARD: [0.95, 0.95, 0.95], INTERMEDIATE: [0.2, 0.68, 0.33], WET: [0.16, 0.42, 0.85]};
    var ORANGE = [0.93, 0.38, 0.1], BLUE = [0.14, 0.47, 0.88], GREY = [0.55, 0.57, 0.6];
    var T = 0, end = 1, playing = false, last = 0, run = null, queued = false, seen = true, mini = false;

    function speedAt(f) {
      var v = (f - Math.floor(f)) * (TK.lap.length - 1), i = Math.floor(v);
      return TK.lap[i][3] + (TK.lap[i + 1][3] - TK.lap[i][3]) * (v - i);
    }
    // the place, speed and attitude of a car: side metres right of the line, back metres behind
    function pose(w, side, back) {
      var p, travelled;
      if (w.lane) {
        var l = lanes[w.lane], u0 = Math.max(0, w.u - 0.01), u1 = Math.min(1, w.u + 0.01), a = tkOn(l, u0), b = tkOn(l, u1);
        p = tkOn(l, w.u); p.lane = true;
        p.kmh = (b.s - a.s) / ((u1 - u0) * w.span) * 3.6;
        p.roll = 0; p.steer = 0; travelled = p.s;
        p.y -= 0.05; side *= 0.8;
      } else {
        p = tkOn(line, tkBack(line, w.f, back)); p.kmh = speedAt(w.f) * w.rate; travelled = p.s;
        var k = bend[p.i];
        p.roll = -Math.max(-0.035, Math.min(0.035, k * Math.pow(p.kmh / 3.6, 2) / 9.81 * 0.009));
        p.steer = Math.max(-0.35, Math.min(0.35, -k * 5));
      }
      p.x -= p.hz * side; p.z += p.hx * side;
      if (w.done) p.kmh = 0;
      p.spin = travelled / 0.36 % 6.283185;
      return p;
    }
    function ghost(number) {
      var found = null;
      if (D.traffic) D.traffic.ghosts.forEach(function (g) { if (g.n === number) found = g; });
      return found;
    }
    function grid(g) {               // metres behind the front on lap 1: the order after that lap
      var r = 0;
      if (!g || !g.cross[1]) return 0;
      D.traffic.ghosts.forEach(function (o) { if (o.cross[1] && o.cross[1] < g.cross[1]) r++; });
      return 8 * r;
    }
    function ownGrid(w) { return w.row.lap === 1 ? grid(ghost(run.drv.n)) * (1 - w.f) : 0; }
    // The other cars keep their real gaps to the real car, so they are drawn at the real
    // time at which the real car was where the simulated one is now.
    function field(real) {
      var out = [], me = ghost(run.drv.n);
      if (!me || !$("tk-field").checked || real.done) return out;
      var n = real.row.lap, b = me.cross[n], a = n === 1 && b ? b - real.row.time : me.cross[n - 1];
      if (!a || !b) return out;
      var now = a + (b - a) * real.e / real.row.time;
      D.traffic.ghosts.forEach(function (g) {
        if (g === me) return;
        for (var k = Math.max(1, n - 4); k <= Math.min(g.cross.length - 1, n + 4); k++) {
          var s = k === 1 && n === 1 ? a : g.cross[k - 1], e = g.cross[k];
          if (!s || !e || now < s || now >= e) continue;
          var row = {lap: k, time: e - s, start: k === 1 ? Math.max(0, D.start) : 0,
            inLoss: g.ins.indexOf(k) >= 0 ? D.pit.inLap : 0, outLoss: g.ins.indexOf(k - 1) >= 0 ? D.pit.outLap : 0};
          row.base = row.time - row.start - row.inLoss - row.outLoss;
          var w = tkProgress(row, now - s); w.row = row;
          var p = pose(w, ((g.n * 7) % 5 - 2) * 1.5, k === 1 ? grid(g) * (1 - w.f) : 0);
          p.paint = GREY; p.tyre = [0.4, 0.4, 0.42]; p.label = g.code; out.push(p);
          return;
        }
      });
      return out;
    }
    function camera(p, view) {
      var y = p.y;
      if (view === "high") return {eye: [p.x - p.hx * 34, y + 72, p.z - p.hz * 34], to: [p.x + p.hx * 14, y, p.z + p.hz * 14], fov: 0.85, fog: 0.0002};
      if (view === "tv") {
        var best = null, d0 = 1e12;
        cams.forEach(function (m) { var d = tkFar(m[0] - p.x - p.hx * 40, m[2] - p.z - p.hz * 40); if (d < d0) { d0 = d; best = m; } });
        return {eye: best, to: [p.x, y + 0.6, p.z], fov: Math.max(0.09, Math.min(0.95, 13 / Math.max(tkFar(best[0] - p.x, best[2] - p.z), 10))), fog: 0.0004};
      }
      var ahead = p.lane ? p : tkOn(line, (p.i + 5) / line.n), hx = p.hx + ahead.hx, hz = p.hz + ahead.hz, d = tkFar(hx, hz) || 1;
      var fast = Math.min(1, p.kmh / 330), behind = 8.2 + fast;
      hx /= d; hz /= d;
      return {eye: [p.x - hx * behind, y + 2.9 - 8 * p.slope, p.z - hz * behind], to: [p.x + hx * 9, y + 0.9 + 9 * p.slope, p.z + hz * 9], fov: 0.85 + 0.2 * fast, fog: 0.0009};
    }
    function fit() {
      var r = Math.min(window.devicePixelRatio || 1, 2), w = Math.max(1, Math.round(box.clientWidth * r)), h = Math.max(1, Math.round(box.clientHeight * r));
      [glCanvas, over].forEach(function (c) { if (c.width !== w || c.height !== h) { c.width = w; c.height = h; } });
      return {r: r, w: w, h: h};
    }
    function rgb(c) { return "rgb(" + c.map(function (v) { return Math.round(v * 255); }).join(",") + ")"; }
    function drawMap(x, y, w, h, size, cars, names) {
      var lox = Math.min.apply(null, line.x), hix = Math.max.apply(null, line.x), loz = Math.min.apply(null, line.z), hiz = Math.max.apply(null, line.z);
      var k = Math.min(w / (hix - lox), h / (hiz - loz)), ox = x + (w - k * (hix - lox)) / 2, oz = y + (h - k * (hiz - loz)) / 2;
      function X(v) { return ox + (v - lox) * k; }
      function Z(v) { return oz + (v - loz) * k; }
      function stroke(l, color, width) {
        ctx.beginPath();
        for (var i = 0; i < l.n; i++) ctx.lineTo(X(l.x[i]), Z(l.z[i]));
        if (l.closed) ctx.closePath();
        ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.stroke();
      }
      list.forEach(function (l) { stroke(l, "rgba(255,255,255,0.45)", size * 0.25); });
      stroke(line, "rgba(0,0,0,0.6)", size * 0.95); stroke(line, "#e8e8e8", size * 0.5);
      var pair = cars.filter(function (c) { return c.main; }), west = pair[0].x < pair[1].x ? pair[0] : pair[1];
      cars.forEach(function (c) {
        ctx.beginPath(); ctx.arc(X(c.x), Z(c.z), size * (c.main ? 0.95 : 0.55), 0, 7);
        ctx.fillStyle = rgb(c.paint); ctx.fill();
        ctx.strokeStyle = c.main ? "#fff" : "#222"; ctx.lineWidth = size * 0.2; ctx.stroke();
        if (!names) return;
        ctx.font = (c.main ? "bold " : "") + size * 1.7 + "px system-ui, sans-serif"; ctx.textAlign = c === west ? "right" : "left";
        ctx.fillStyle = c.main ? "#fff" : "#b9bdc4"; ctx.fillText(c.label, X(c.x) + size * (c === west ? -1.3 : 1.3), Z(c.z) - size * (c.main ? 1 : 0.4));
      });
    }
    function tags(view, r, cars, cam, scale) {
      cars.forEach(function (c) {
        var o = [0, 1, 3].map(function (i) { return view[i] * c.x + view[4 + i] * (c.y + 1.7) + view[8 + i] * c.z + view[12 + i]; });
        if (o[2] < 1 || o[2] * cam.fov > 260 || Math.abs(o[0] / o[2]) > 1 || Math.abs(o[1] / o[2]) > 1) return;
        var x = r[0] + (o[0] / o[2] + 1) / 2 * r[2], y = r[1] + (1 - o[1] / o[2]) / 2 * r[3];
        ctx.font = "bold " + 12 * scale + "px system-ui, sans-serif"; ctx.textAlign = "center";
        var w = ctx.measureText(c.label).width + 10 * scale;
        ctx.fillStyle = c.main ? rgb(c.paint) : "rgba(20,24,30,0.75)"; ctx.fillRect(x - w / 2, y - 17 * scale, w, 17 * scale);
        ctx.fillStyle = "#fff"; ctx.fillText(c.label, x, y - 4 * scale);
      });
    }
    function card(node, title, w, p) {
      var row = w.row, rows = [title, w.done ? "Finished" : Math.round(p.kmh) + " km/h",
        "Lap " + row.lap + " of " + run.drv.laps + (w.lane ? ", in the pit lane" : ""),
        row.compound + ", " + plural(row.age, "lap") + " old", "This lap: " + row.time.toFixed(2) + " s",
        "Tyre wear costs " + row.worn.toFixed(2) + " s"];
      while (node.childNodes.length < rows.length) node.appendChild(el(node.childNodes.length ? "div" : "b", node.childNodes.length === 1 ? "kmh" : null));
      rows.forEach(function (t, i) { if (node.childNodes[i].textContent !== t) node.childNodes[i].textContent = t; });
      node.childNodes[3].style.color = rgb((TYRES[row.compound] || GREY).map(function (v) { return 0.35 + 0.65 * v; }));
    }
    function draw() {
      queued = false;
      if (!run || box.clientWidth === 0) return;
      var size = fit(), s = size.r, a = tkWhere(run.mine, T), b = tkWhere(run.real, T), view = $("tk-view").value, follow = $("tk-follow").value;
      var A = pose(a, 1.7, ownGrid(a)), R = pose(b, -1.7, ownGrid(b)), cars = field(b).concat([R, A]);
      A.paint = ORANGE; R.paint = BLUE; A.main = R.main = true; A.label = "Yours"; R.label = "Real";
      A.tyre = TYRES[a.row.compound] || GREY; R.tyre = TYRES[b.row.compound] || GREY;
      card($("tk-mine"), "Your strategy", a, A); card($("tk-real"), "Real strategy", b, R);
      var gap = tkGap(run.mine, run.real, T), text = Math.abs(gap) < 0.05 ? "Level" : "Yours " + Math.abs(gap).toFixed(1) + " s " + (gap > 0 ? "behind" : "ahead");
      $("tk-gap").textContent = text;
      ctx.clearRect(0, 0, size.w, size.h);
      if (view === "map" || !paint) {
        ctx.fillStyle = "#161b22"; ctx.fillRect(0, 0, size.w, size.h);
        if (mini) drawMap(130 * s, 15 * s, size.w - 260 * s, size.h - 30 * s, 5 * s, cars, false);
        else drawMap(30 * s, 140 * s, size.w - 80 * s, size.h - 165 * s, 6 * s, cars, true);
      } else {
        var half = Math.floor(size.w / 2), panes = follow === "both" ? [[A, 0, half], [R, half, size.w - half]] : [[follow === "real" ? R : A, 0, size.w]];
        panes.forEach(function (q) {
          var cam = camera(q[0], view), r = [q[1], 0, q[2], size.h], m = paint(r, cam, cars);
          tags(m, r, cars.filter(function (c) { return c !== q[0] || view !== "chase"; }), cam, s);
        });
        if (follow === "both") { ctx.fillStyle = "#10141a"; ctx.fillRect(half - s, 0, 2 * s, size.h); }
        // the small map, on the side away from the other car
        if (!mini) {
          var mw = Math.min(190 * s, size.w * 0.34), mx = follow === "mine" || size.w < 600 * s ? size.w - mw - 10 * s : 10 * s;
          ctx.fillStyle = "rgba(14,17,22,0.72)"; ctx.fillRect(mx, size.h - 140 * s, mw, 130 * s);
          drawMap(mx + 12 * s, size.h - 128 * s, mw - 24 * s, 106 * s, 3.6 * s, cars, false);
        }
      }
      bar.value = String(T);
      bar.setAttribute("aria-valuetext", "Lap " + a.row.lap + ", " + text);
    }
    function ask() { if (!queued) { queued = true; window.requestAnimationFrame(draw); } }
    function tick(now) {
      if (!playing) return;
      T = Math.min(end, T + Math.max(0, Math.min(0.1, (now - last) / 1000)) * Number($("tk-speed").value)); last = now;
      draw();
      if (T >= end) setPlaying(false); else window.requestAnimationFrame(tick);
    }
    function setPlaying(on) {
      if (on === playing) return;
      playing = on; play.textContent = on ? "Pause" : "Play";
      dock();
      if (on) { if (T >= end) T = 0; last = window.performance.now(); window.requestAnimationFrame(tick); }
    }
    // Playing but scrolled away: keep it in the corner, so a change above is seen on the cars.
    function dock() {
      var on = playing && !seen;
      if (on === mini) return;
      mini = on; box.className = on ? "tk mini" : "tk"; $("tk-back").hidden = !on; ask();
    }
    if (window.IntersectionObserver) new window.IntersectionObserver(function (e) {
      seen = e[e.length - 1].intersectionRatio > 0.25; dock();
    }, {threshold: [0, 0.25, 0.5]}).observe($("tk-frame"));
    function jumps() {
      var row = $("tk-jumps"); clear(row); row.appendChild(el("b", null, "Jump to"));
      function add(text, t) {
        var b = el("button", null, text); b.type = "button";
        b.addEventListener("click", function () { T = Math.max(0, Math.min(end, t)); ask(); setPlaying(true); });
        row.appendChild(b);
      }
      function stops(r, name) {          // a few seconds before the car turns into the pit lane
        r.rows.forEach(function (x, i) {
          if (x.inLoss) add(name + " stop, lap " + x.lap, r.starts[i] + x.time - x.inLoss - x.base * (TK.pit ? 1 - TK.pit.entry : 0) - 4);
        });
      }
      add("Start", 0); stops(run.mine, "Your"); stops(run.real, "Real"); add("Finish", Math.min(run.mine.total, run.real.total) - 10);
    }
    play.addEventListener("click", function () { setPlaying(!playing); });
    $("tk-back").addEventListener("click", function () { setPlaying(false); });
    bar.addEventListener("input", function () { T = Number(bar.value); ask(); });
    ["tk-view", "tk-follow", "tk-field"].forEach(function (id) { $(id).addEventListener("change", ask); });
    window.addEventListener("resize", ask);
    tk = {
      show: function (r) {
        var old = run, w = old ? tkWhere(old.mine, T) : null;
        run = {drv: r.drv, mine: tkRun(r.mine), real: tkRun(r.real)};
        end = Math.max(run.mine.total, run.real.total) + 2; bar.max = String(end);
        if (!old || old.drv !== r.drv) { T = 0; setPlaying(false); }
        else if (w.i < run.mine.rows.length) T = Math.min(end, tkWhen(run.mine, w.i, w.f));     // your car stays where it was
        $("tk").hidden = false; jumps(); ask();
      },
      hide: function () { setPlaying(false); },
      at: function (t) { setPlaying(false); T = Math.max(0, Math.min(end, t)); draw(); }
    };
  }
  function tkChanged() { if (tk && lastRun) tk.show(lastRun); }
  function tkHide() { if (tk) tk.hide(); }
"""
