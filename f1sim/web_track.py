"""The "On track" view of the strategy page: both cars drive the real circuit.

``f1sim.track`` gives the circuit's shape, one real lap and one real pit stop.
The script here moves the cars with the page's own simulated laps: each lap is
the real lap stretched to the simulated lap time, the pit loss is spent in the
pit lane and the start loss in getting away from the line. So the view changes
with everything that changes the result: stops, tyres and track temperature.

It is drawn with WebGL2, with no libraries (``f1sim.web_gl``); until its models are
unpacked, and where a browser cannot, the page draws a map.
"""

from __future__ import annotations

from f1sim.compare import _esc
from f1sim.web_gl import GL_JS
from f1sim.web_livery import LIVERY_JS

TRACK_CSS = """
#tk-frame { height: min(62vh, 660px); min-height: 400px; }
.tk { position: relative; height: 100%; border-radius: 12px; overflow: hidden; background: #10141a;
  color: #f2f2f2; }
.tk canvas { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
.tk-card { position: absolute; top: 14px; width: 176px; padding: 9px 13px 11px; border-radius: 10px;
  background: rgba(10, 10, 11, 0.78); font-size: 0.8rem; line-height: 1.45; color: #cfcdc8;
  font-variant-numeric: tabular-nums; pointer-events: none; }
.tk-card b { display: block; font-size: 0.85rem; font-weight: 600; }
#tk-mine b { color: #ff8a4a; } #tk-real b { color: #6fb0ff; }
.tk-card .kmh { font-family: var(--display); font-stretch: 85%; font-size: 1.9rem; font-weight: 600;
  line-height: 1.15; color: #fff; }
#tk-mine { left: 14px; }
#tk-real { right: 14px; }
#tk-gap { position: absolute; left: 50%; top: 14px; transform: translateX(-50%); padding: 6px 15px;
  border-radius: 10px; background: rgba(10, 10, 11, 0.78); font-weight: 600; text-align: center;
  font-variant-numeric: tabular-nums; pointer-events: none; }
.tk-row { display: flex; flex-wrap: wrap; align-items: center; gap: 8px 14px; margin: 10px 0; }
.tk-row label { display: inline-flex; align-items: center; gap: 6px; margin: 0; color: var(--muted); }
.tk-row input[type=checkbox] { margin: 0; min-height: 0; width: 16px; height: 16px; accent-color: var(--s2); }
.tk-row input[type=range] { flex: 1 1 200px; accent-color: var(--text); }
#tk-jumps button, #tk-near button { min-height: 30px; padding: 3px 12px; font-size: 0.86rem; }
#tk-jumps b, #tk-near b { font-weight: 400; color: var(--muted); }
/* in the corner while it plays and the controls are on screen instead */
.tk.mini { position: fixed; right: 14px; bottom: 14px; z-index: 5; width: 430px; height: 260px;
  box-shadow: 0 8px 32px rgba(0, 0, 0, 0.6); }
.tk.mini .tk-card { width: 128px; top: 10px; font-size: 0.68rem; padding: 5px 9px 6px; }
.tk.mini #tk-mine { left: 10px; } .tk.mini #tk-real { right: 10px; }
.tk.mini .tk-card .kmh { font-size: 1.1rem; }
.tk.mini #tk-gap { top: auto; bottom: 10px; left: 10px; transform: none; font-size: 0.85rem; }
#tk-back { position: absolute; right: 10px; bottom: 10px; padding: 3px 11px; font-size: 0.8rem; }
#tk-play { min-width: 6em; font-weight: 600; background: var(--text); color: #0a0a0b; }
@media (max-width: 600px) {
  #tk-frame { height: 420px; }
  .tk.mini { width: 250px; height: 165px; }
  .tk.mini .tk-card { display: none; }
  .tk-card { width: 132px; font-size: 0.72rem; padding: 7px 10px; }
  .tk-card .kmh { font-size: 1.3rem; }
  #tk-mine { left: 8px; } #tk-real { right: 8px; }
  #tk-gap { top: auto; bottom: 10px; left: 10px; transform: none; font-size: 0.85rem; }
}
"""


# the race as a strip of laps (drawStrip in f1sim.web); the number boxes do the same for a keyboard
STRIP = "<div id=\"strip\" aria-hidden=\"true\"></div>\n"


def track_section(data: dict) -> str:
    """The "On track" block, inside the page's result. A wet race (``f1sim.web_wet``) gets a
    line under the strip for a refused stop, and its own words on how the cars move."""
    t = data.get("track")
    wet = data.get("kind") == "wet"
    strip = STRIP + ("<p id=\"strip-msg\" class=\"error\" role=\"status\" hidden></p>\n" if wet else "")
    if not t:
        why = data.get("trackNote") or "no car positions"
        return (f"{strip}<p class=\"note\"><b>Track view.</b> Not available for this race: "
                f"{_esc(why)}.</p>\n")
    pit = ("The pit lane is one real stop's path, and both cars stop where that car stopped. " if t["pit"] else
           "No real stop shows the pit lane here, so a stop is drawn as a slow lap. ")
    if wet:
        from f1sim.web_wet import _laps_text, stoppage
        held = stoppage(data)[1]
        how = ("both simulated by the wet-race model. They move with its lap times, so a change to the "
               "stops or tyres changes the drive. ")
        alone = ("Nobody is held up here. Safety car and VSC laps take the field's median lap time, so "
                 "the cars drive them slowly. " + (f"During the red flag, {_laps_text(held)} holds the "
                 "stoppage: the cars drive it at about a safety car's pace, then stand in a queue at the "
                 "line until the restart (in reality they waited in the pit lane); the lap "
                 "times are unchanged. " if held else "") + "The rain and the wet road are an illustration from "
                 "OpenF1's rain readings and the share of cars on inters or wets, not measured. ")
    else:
        how = ("both simulated. They move "
               "with the simulated lap times, so a change to the stops, tyres or track temperature "
               "changes the drive. ")
        alone = "Nobody is held up here (In traffic covers that). "
    return (
        "<div id=\"tk-frame\"><div class=\"tk\" id=\"tk\"><canvas id=\"tk-gl\" role=\"img\" aria-label=\"Both "
        "strategies driving the circuit\"></canvas><canvas id=\"tk-over\" aria-hidden=\"true\">"
        "</canvas><div class=\"tk-card\" id=\"tk-mine\"></div>"
        "<div class=\"tk-card\" id=\"tk-real\"></div><div id=\"tk-gap\"></div>"
        "<button type=\"button\" id=\"tk-back\" hidden>Pause</button></div></div>\n"
        "<div class=\"tk-row\"><button type=\"button\" id=\"tk-play\">Play</button>"
        "<input type=\"range\" id=\"tk-time\" aria-label=\"Race time\" min=\"0\" "
        "max=\"1\" step=\"0.1\" value=\"0\">"
        "<label>Speed <select id=\"tk-speed\">"
        "<option value=\"1\">1x</option><option value=\"2\">2x</option>"
        "<option value=\"5\">5x</option><option value=\"20\">20x</option>"
        "<option value=\"60\">60x</option></select></label>"
        "<label>View <select id=\"tk-view\">"
        "<option value=\"chase\">Behind the car</option><option value=\"front\">Front of the car</option>"
        "<option value=\"onboard\">Onboard</option><option value=\"tv\">Trackside</option>"
        "<option value=\"high\">From above</option><option value=\"map\">Map</option></select></label>"
        "<label>Follow <select id=\"tk-follow\">"
        "<option value=\"mine\">Your strategy</option><option value=\"real\">Real strategy"
        "</option><option value=\"both\">Side by side</option>"
        "<optgroup id=\"tk-riders\" label=\"Another car\"></optgroup></select></label>"
        "<label><input type=\"checkbox\" id=\"tk-field\" checked> Other cars</label></div>\n"
        "<div class=\"tk-row\" id=\"tk-near\" hidden><b id=\"tk-says\">Nearest on the road</b><button type=\"button\" "
        "id=\"tk-ahead\"></button><button type=\"button\" id=\"tk-behind\"></button></div>\n"
        f"{strip}<div class=\"tk-row\" id=\"tk-jumps\"></div>\n"
        "<details class=\"quiet\"><summary>How the cars move, and what is decoration</summary>"
        f"<p>Orange is your strategy, blue the real one, {how}The circuit and the shape of a lap come from "
        f"{_esc(t['driver'])}'s real lap {t['lapNumber']} ({t['seconds']:.3f} s), stretched "
        f"evenly to each simulated lap time. {pit}The other cars keep the gaps they really had to "
        "the real car, so a race leader has them all behind, out of the picture: choose one under Follow, or "
        f"press its button under the picture, to ride with it. {_esc(alone)}Numbers and teams are "
        "the race's own. The paint is a likeness of each team's colours, and the cars' shape, "
        "the track width, kerbs, barriers, buildings, trees, sky and the hour's light are decoration. "
        "The surroundings are the right kind of place (a city, a desert, open country), not a copy "
        "of the real one; at some circuits a few landmarks stand roughly where the real ones do, "
        "simplified. Made up too is everything beside the track and round the pit lane: "
        "grandstands and crowds, big screens, bridges, floodlights, marshal posts and race control, the garages and their order, the crews and "
        "how they move, the pit wall, stands, signs and boards. They show what the place is like, "
        "not where anything or any team really was, and the names on the boards are invented."
        "</p></details>\n")


_TRACK_JS = r"""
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
    if (D.hold) result.laps.forEach(function (r) { r.hold = r.inLoss || r.outLoss ? 0 : tkHoldOf(r.time); });
    return {rows: result.laps, starts: starts, total: at};
  }
  // A wet race's red flag (f1sim.web_wet, D.hold): a lap D.hold[0] times the reference lap or more holds the
  // stoppage. Its car drives it in D.hold[1] reference laps, about a safety car's pace, and stands for the rest.
  function tkHoldOf(time) { return D.hold && time > D.hold[0] * TK.seconds ? time - D.hold[1] * TK.seconds : 0; }
  // a lap's rain or wet road (0 to 1, D.wet) at x laps done, eased from the middle of one lap to the next
  function tkWetAt(a, x) {
    if (!a || !a.length || !(x >= 0)) return 0;
    var y = x - 0.5, i = Math.floor(y), u = tkEase(y - i), top = a.length - 1;
    var lo = a[Math.max(0, Math.min(top, i))], hi = a[Math.max(0, Math.min(top, i + 1))];
    return lo + (hi - lo) * u;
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
  function tkFar(x, z) { return Math.sqrt(x * x + z * z); }
  function tkEase(x) { x = Math.max(0, Math.min(1, x)); return x * x * x * (10 + x * (6 * x - 15)); }       // 0 to 1, with no kink in speed or turn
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
  // from a (slope da) to b (slope db) over a stretch h, at u of it: [value, slope]
  function tkSpan(a, b, da, db, h, u) {
    var v = 1 - u;
    return [a * v * v * (1 + 2 * u) + b * u * u * (3 - 2 * u) + h * u * v * (da * v - db * u),
      6 * u * v * (b - a) / h + da * v * (1 - 3 * u) + db * u * (3 * u - 2)];
  }
  // A smooth path through points, with a place about every "gap" metres: {x, z, s (metres run),
  // at (metres at each given point), hx, hz (its direction), k (1 / radius, positive to the right)}
  function tkPath(xs, zs, closed, gap, r) {
    var n = xs.length, i, j, m = closed ? n : n - 1, run = [0], x = [], z = [];
    for (i = 0; i < m; i++) { j = (i + 1) % n; run.push(run[i] + tkFar(xs[j] - xs[i], zs[j] - zs[i])); }
    var count = Math.max(2, Math.round(run[m] / gap)), step = run[m] / count, size = closed ? count : count + 1;
    function knot(q) {
      if (closed) return [xs[(q + n) % n], zs[(q + n) % n], run[(q + n) % n] + Math.floor(q / n) * run[m]];
      q = Math.max(0, Math.min(n - 1, q)); return [xs[q], zs[q], run[q]];
    }
    for (i = 0, j = 0; i < size; i++) {
      var d = Math.min(i * step, run[m]);
      while (j < m - 1 && run[j + 1] <= d) j++;
      var a = knot(j - 1), b = knot(j), c = knot(j + 1), e = knot(j + 2), h = Math.max(c[2] - b[2], 1e-6), u = (d - b[2]) / h;
      [0, 1].forEach(function (q) {
        (q ? z : x).push(tkSpan(b[q], c[q], (c[q] - a[q]) / Math.max(c[2] - a[2], 1e-6), (e[q] - b[q]) / Math.max(e[2] - b[2], 1e-6), h, u)[0]);
      });
    }
    var w = Math.round(r / step);
    x = tkSmooth(x, size, w, closed); z = tkSmooth(z, size, w, closed);
    var out = tkShape({x: x, z: z, n: size, closed: closed});
    out.at = run.slice(0, n).map(function (v) { var q = v / step, g = Math.min(Math.floor(q), size - 1); return out.s[g] + (q - g) * step; });
    return out;
  }
  // the direction, turn and running length of a path from its places
  function tkShape(o) {
    var n = o.n, i, x = o.x, z = o.z;
    function to(i, d) { i += d; return o.closed ? (i + n) % n : Math.max(0, Math.min(n - 1, i)); }
    o.s = [0]; o.hx = []; o.hz = []; o.k = [];
    for (i = 1; i < n; i++) o.s.push(o.s[i - 1] + tkFar(x[i] - x[i - 1], z[i] - z[i - 1]));
    o.length = o.s[n - 1] + (o.closed ? tkFar(x[0] - x[n - 1], z[0] - z[n - 1]) : 0);
    for (i = 0; i < n; i++) {
      var a = to(i, -1), b = to(i, 1), d = tkFar(x[b] - x[a], z[b] - z[a]) || 1;
      o.hx.push((x[b] - x[a]) / d); o.hz.push((z[b] - z[a]) / d);
    }
    for (i = 0; i < n; i++) {
      a = to(i, -2); b = to(i, 2); d = o.s[b] - o.s[a]; if (d < 0) d += o.length;
      o.k.push(Math.asin(Math.max(-1, Math.min(1, o.hx[a] * o.hz[b] - o.hz[a] * o.hx[b]))) / Math.max(d, 0.1));
    }
    o.k = tkSmooth(o.k, n, 2, o.closed);
    return o;
  }
  // which piece of a line holds a distance along it, and how far into that piece: [piece, 0 to 1]
  function tkFind(line, s) {
    if (line.closed) s = (s % line.length + line.length) % line.length;
    var lo = 0, hi = line.n - (line.closed ? 1 : 2);
    while (lo < hi) { var m = (lo + hi + 1) >> 1; if (line.s[m] <= s) lo = m; else hi = m - 1; }
    var end = lo + 1 < line.n ? line.s[lo + 1] : line.length;
    return [lo, Math.max(0, Math.min(1, (s - line.s[lo]) / Math.max(end - line.s[lo], 1e-6)))];
  }
  // The place u into piece i: {x, y, z, hx, hz (direction), k (turn), slope, s (metres), i}
  function tkSpot(line, i, u) {
    var j = line.closed ? (i + 1) % line.n : Math.min(i + 1, line.n - 1), h = (j > i ? line.s[j] : line.length) - line.s[i];
    function mix(a) { return a[i] + (a[j] - a[i]) * u; }
    var hx = mix(line.hx), hz = mix(line.hz), d = tkFar(hx, hz) || 1;
    return {x: tkSpan(line.x[i], line.x[j], line.hx[i], line.hx[j], h || 1, u)[0], z: tkSpan(line.z[i], line.z[j], line.hz[i], line.hz[j], h || 1, u)[0],
      y: mix(line.y), hx: hx / d, hz: hz / d, k: mix(line.k), slope: mix(line.slope), s: line.s[i] + h * u, i: i};
  }
  function tkAt(line, s) { var p = tkFind(line, s); return tkSpot(line, p[0], p[1]); }
  function tkHeights(line, ys) {       // heights at each place, and how steep it is there
    line.y = ys; line.slope = [];
    for (var i = 0; i < line.n; i++) {
      var a = line.closed ? (i - 2 + line.n) % line.n : Math.max(0, i - 2), b = line.closed ? (i + 2) % line.n : Math.min(line.n - 1, i + 2);
      var d = line.s[b] - line.s[a]; if (d < 0) d += line.length;
      line.slope.push(Math.max(-0.3, Math.min(0.3, (ys[b] - ys[a]) / Math.max(d, 1))));
    }
    line.slope = tkSmooth(line.slope, line.n, 2, line.closed);
  }
  // The lap as a line: points [x, y, height, km/h] at equal time steps, the last one the first
  // again; "per" places between each two; rx and rh: how many points to smooth over. Place i is
  // where the car is at the share i / n of the lap's TIME. OpenF1's positions are exact about
  // where the road is but not about when the car was there, so the distance run comes from the
  // speeds (line.v: metres per lap time at each place), held to the positions over some seconds.
  function tkLine(points, closed, per, rx, rh) {
    var n = points.length - 1, i, m = n * per;
    function column(f, r) { return tkSmooth(points.map(f), n, r, true); }
    var path = tkPath(column(function (p) { return p[0]; }, rx), column(function (p) { return -p[1]; }, rx), true, 1.5, 9);
    var ys = column(function (p) { return p[2]; }, rh), raw = column(function (p) { return Math.max(p[3], 20); }, 1), best = null;
    for (var late = -3; late <= 3; late++) {        // the speeds can be up to 0.6 s early or late
      var v = [], sum = 0, off = [], mean = 0, miss = 0;
      for (i = 0; i < n; i++) { v.push(raw[(i + late + n) % n]); sum += v[i]; }
      for (i = 0; i < n; i++) v[i] *= path.length * n / sum;         // metres per lap time
      for (i = 0, sum = 0; i < n; i++) { off.push(path.at[i] - sum / n); mean += off[i] / n; sum += (v[i] + v[(i + 1) % n]) / 2; }
      off.forEach(function (d) { miss += (d - mean) * (d - mean); });
      if (!best || miss < best.miss) best = {miss: miss, v: v, off: off};
    }
    var fix = tkSmooth(best.off, n, 9, true), at = [0], rate = [];
    for (i = 0; i < n; i++) {
      var q = (i + 1) % n;
      at.push(at[i] + (best.v[i] + best.v[q]) / 2 / n + fix[q] - fix[i]);
      rate.push(Math.max(best.v[i] + (fix[q] - fix[(i + n - 1) % n]) / 2 * n, best.v[i] / 2));
    }
    var line = {n: m, closed: true, x: [], z: [], hx: [], hz: [], k: [], s: [], v: [], length: path.length}, y = [], start = fix[0];
    path.y = path.slope = path.x;
    for (i = 0; i < m; i++) {
      var k = Math.floor(i / per), o = tkSpan(at[k], at[k + 1], rate[k], rate[(k + 1) % n], 1 / n, (i % per) / per), p = tkAt(path, start + o[0]);
      line.s.push(o[0]); line.v.push(o[1]);
      ["x", "z", "hx", "hz", "k"].forEach(function (c) { line[c].push(p[c]); });
      y.push(tkCurve(ys, k, (i % per) / per, true));
    }
    tkHeights(line, y);
    return line;
  }
  // how far round a car is at the share f of the lap's time: [metres (more than a lap if f is), metres per lap time]
  function tkRunTo(line, f) {
    var laps = Math.floor(f), v = (f - laps) * line.n, i = Math.min(Math.floor(v), line.n - 1), j = (i + 1) % line.n;
    var o = tkSpan(line.s[i], j ? line.s[j] : line.length, line.v[i], line.v[j], 1 / line.n, v - i);
    return [o[0] + laps * line.length, o[1]];
  }
  function tkShare(line, s) {          // the share of the lap's time at a distance: tkRunTo backwards
    var laps = Math.floor(s / line.length), p = tkFind(line, s), a = p[0] / line.n, b = (p[0] + 1) / line.n;
    s -= laps * line.length;
    for (var n = 0; n < 44; n++) { var m = (a + b) / 2; if (tkRunTo(line, m)[0] < s) a = m; else b = m; }
    return laps + (a + b) / 2;
  }
  function tkOn(line, f) { return tkAt(line, tkRunTo(line, f)[0]); }         // a place on the lap, f from 0 to 1 (and on)
  function tkBack(line, f, metres) {        // the share of the lap that is so many metres earlier
    if (!metres) return f;
    var g = tkShare(line, tkRunTo(line, f)[0] - metres);
    return g - Math.floor(g);
  }

  // ---- the pit lane
  var TK_HALF = 6.5;              // half the drawn track width, metres
  var TK_CLEAR = TK_HALF + 4.2;   // the lane's middle is at least this far from the track's, where it is a road of its own
  var TK_BOX = 3.6;               // metres from the lane's middle to the middle of the boxes
  function tkNear(line, x, z) {          // the nearest place of the lap: {s, side (metres, positive to the right), y, i}
    var best = 1e18, at = 0;
    for (var j = 0; j < line.n; j++) { var dx = x - line.x[j], dz = z - line.z[j], d = dx * dx + dz * dz; if (d < best) { best = d; at = j; } }
    var on = (x - line.x[at]) * line.hx[at] + (z - line.z[at]) * line.hz[at];
    var p = tkAt(line, line.s[at] + on);
    return {s: p.s, y: p.y, i: at, side: (z - p.z) * p.hx - (x - p.x) * p.hz};
  }
  // a curve from one place and direction to another that starts and ends with their turn (quintic)
  function tkJoin(p, q, gap) {
    var L = tkFar(q.x - p.x, q.z - p.z) * 1.04, out = [];
    function axis(a, b, va, vb, aa, ab) {
      va *= L; vb *= L; aa *= L * L; ab *= L * L; var d = b - a;
      var c3 = 10 * d - 6 * va - 4 * vb - 1.5 * aa + 0.5 * ab, c4 = -15 * d + 8 * va + 7 * vb + 1.5 * aa - ab, c5 = 6 * d - 3 * va - 3 * vb - 0.5 * aa + 0.5 * ab;
      return function (u) { return a + u * (va + u * (aa / 2 + u * (c3 + u * (c4 + u * c5)))); };
    }
    var X = axis(p.x, q.x, p.hx, q.hx, -p.hz * p.k, -q.hz * q.k), Z = axis(p.z, q.z, p.hz, q.hz, p.hx * p.k, q.hx * q.k), n = Math.max(2, Math.round(L / gap));
    for (var i = 1; i < n; i++) out.push([X(i / n), Z(i / n)]);
    return out;
  }
  // What is known of the lane: {points, stop, line, from, to (metres along them), limit (km/h)}.
  // Older data has only the stop's two halves, whose ends were moved onto the track.
  function tkLaneData(pit) {
    if (pit.path) return pit.path;
    var ease = Math.min(10, Math.floor((pit["in"].length + pit.out.length - 2) / 4));
    var all = pit["in"].slice(ease).concat(pit.out.slice(1, -ease)), pts = [], s = 0, best = [0, 0], first = 0, line = 0;
    all.forEach(function (p, i) {
      var q = pts[pts.length - 1], d = q ? tkFar(p[0] - q[0], p[1] - q[1]) : 9;
      if (i === pit["in"].length - 1 - ease) line = s;
      if (d < 1) { if (i - first > best[0]) best = [i - first, s]; return; }
      if (q) s += d;
      pts.push(p); first = i;
    });
    return {points: pts, stop: best[1], line: line, from: 0, to: s, limit: 80};
  }
  // The pit lane as one line from before the car leaves the track to after it is back on it, a place
  // every metre (null if it cannot be drawn). It is an open line like tkLine's (x, y, z, hx, hz, k, s,
  // slope, n, length) along the MIDDLE OF THE FAST LANE, with, in metres along it (its s):
  //   off, meet    0 .. off and meet .. length lie exactly on the lap's line; from off the lane peels away
  //   road0, road1 between these the lane is a road of its own, beside the track; outside them its
  //                tarmac and the track's run together (cut the lane off at the track's edge there)
  //   wall0, wall1 the straight part along the garages
  //   box          where a car stands: boxSide * TK_BOX metres to the right of the line, along it
  //   boxes        all teams' boxes, this one first, 12 m apart
  //   queue        where a second car waits behind it, boxSide * TK_BOX too
  //   limit0, limit1, limit   the speed limit's two lines, and the limit in m/s
  //   start        the place at which the in-lap ends and the out-lap starts
  //   boxSide      the side of the garages: 1 right of the lane, -1 left. The track is on the other side.
  //   side[i]      metres from the lap's line to place i, positive if the lane is to the right of the track
  //   trackS[i]    the lap's line's metres beside place i
  //   from, to     the metres along the lap at the lane's two ends
  function tkLane(line, pit) {
    var d = tkLaneData(pit), i, j, best;
    if (d.points.length < 10) return null;
    var raw = tkPath(tkSmooth(d.points.map(function (p) { return p[0]; }), d.points.length, 1, false),
      tkSmooth(d.points.map(function (p) { return -p[1]; }), d.points.length, 1, false), false, 1, 10);
    function moved(s) {                    // from metres along the given points to metres along the path
      var run = 0, p = d.points;
      for (var i = 1; i < p.length; i++) {
        var step = tkFar(p[i][0] - p[i - 1][0], p[i][1] - p[i - 1][1]);
        if (run + step >= s || i === p.length - 1) return raw.at[i - 1] + (raw.at[i] - raw.at[i - 1]) * (s - run) / step;
        run += step;
      }
    }
    var marks = {box: moved(d.stop), start: moved(d.line), limit0: moved(d.from), limit1: moved(d.to)};
        // a road of its own keeps clear of the track; the joins take over at its two ends
    var near = [], i0 = -1, i1 = -1;
    for (i = 0; i < raw.n; i++) { near.push(tkNear(line, raw.x[i], raw.z[i])); if (Math.abs(near[i].side) >= TK_CLEAR) { if (i0 < 0) i0 = i; i1 = i; } }
    if (i0 < 0 || i1 - i0 < 40) return null;
    i0 = Math.max(i0, 14); i1 = Math.min(i1, raw.n - 15);      // the first metres after a hop of the signal are rough
    var push = near.map(function (p, i) { return i < i0 || i > i1 ? 0 : Math.max(0, TK_CLEAR + 0.5 - Math.abs(p.side)); });
    push = tkSmooth(push.map(function (v, i) { for (var j = Math.max(0, i - 30); j <= Math.min(raw.n - 1, i + 30); j++) v = Math.max(v, push[j]); return v; }), raw.n, 30, false);
    for (i = 0; i < raw.n; i++) {
      var p = near[i], g = line.hx[p.i], h = line.hz[p.i], sd = p.side < 0 ? -1 : 1;
      raw.x[i] -= h * sd * push[i]; raw.z[i] += g * sd * push[i];
    }
    // straight along the garages: the longest stretch round the box that a straight line fits
    var c = Math.round(marks.box), wall = null;
    for (var reach = 160; reach >= 20 && !wall; reach -= 10) {
      var a = Math.max(0, c - reach), b = Math.min(raw.n - 1, c + reach), mx = 0, mz = 0, xx = 0, xz = 0, zz = 0, bad = 0;
      for (i = a; i <= b; i++) { mx += raw.x[i] / (b - a + 1); mz += raw.z[i] / (b - a + 1); }
      for (i = a; i <= b; i++) { var ex = raw.x[i] - mx, ez = raw.z[i] - mz; xx += ex * ex; xz += ex * ez; zz += ez * ez; }
      var t = 0.5 * Math.atan2(2 * xz, xx - zz), ux = Math.cos(t), uz = Math.sin(t);
      for (i = a; i <= b; i++) bad = Math.max(bad, Math.abs((raw.x[i] - mx) * uz - (raw.z[i] - mz) * ux));
      if (bad < 0.5 || reach === 20) wall = [a, b, mx, mz, ux, uz];
    }
    for (i = 0; i < raw.n; i++) {
      var w = tkEase((i - wall[0] + 25) / 25) * tkEase((wall[1] + 25 - i) / 25);
      if (!w) continue;
      var out = (raw.x[i] - wall[2]) * wall[5] - (raw.z[i] - wall[3]) * wall[4];
      raw.x[i] -= out * wall[5] * w; raw.z[i] += out * wall[4] * w;
    }
    tkShape(raw);
    // the joins: long enough for the speed there, no longer than needed
    function place(i) {
      var a = Math.max(0, i - 7), b = Math.min(raw.n - 1, i + 7), dx = raw.x[b] - raw.x[a], dz = raw.z[b] - raw.z[a], d = tkFar(dx, dz);
      return {x: raw.x[i], z: raw.z[i], hx: dx / d, hz: dz / d, k: Math.asin(raw.hx[a] * raw.hz[b] - raw.hz[a] * raw.hx[b]) / (raw.s[b] - raw.s[a])};
    }
    function join(at, way) {
      var o = place(at), home = tkNear(line, o.x, o.z), best = null;
      for (var L = 50; L <= 300; L += 10) {
        var p = tkAt(line, home.s + way * L), curve = way < 0 ? tkJoin(p, o, 2) : tkJoin(o, p, 2), turn = 0, stray = 0, wide = 0;
        curve = way < 0 ? [[p.x, p.z]].concat(curve, [[o.x, o.z]]) : [[o.x, o.z]].concat(curve, [[p.x, p.z]]);
        for (var j = 1; j < curve.length - 1; j++) {
          var ax = curve[j][0] - curve[j - 1][0], az = curve[j][1] - curve[j - 1][1], bx = curve[j + 1][0] - curve[j][0], bz = curve[j + 1][1] - curve[j][1];
          turn = Math.max(turn, Math.abs(ax * bz - az * bx) / (tkFar(ax, az) * tkFar(bx, bz) * tkFar(ax + bx, az + bz) / 2));
          if (j % 4) continue;         // ever further from the lap's line, and never over to its other side
          var side = tkNear(line, curve[way < 0 ? j : curve.length - 1 - j][0], curve[way < 0 ? j : curve.length - 1 - j][1]).side * (home.side < 0 ? -1 : 1);
          wide = Math.max(wide, side); stray = Math.max(stray, -side, wide - side);
        }
        var cost = turn * 80 + L / 250 + Math.max(0, stray - 1);
        if (!best || cost < best.cost) best = {cost: cost, s: home.s + way * L, curve: curve, worst: turn, L: L};
      }
      return best;
    }
    var from = join(i0, -1), to = join(i1, 1), lead = 60, X = [], Z = [];
    function add(p) { X.push(p[0]); Z.push(p[1]); }
    function track(a, b) { for (var s = a; s <= b + 1e-9; s += 1) { var p = tkAt(line, s); add([p.x, p.z]); } }
    track(from.s - lead, from.s - 1); from.curve.forEach(add);
    for (i = i0 + 1; i < i1; i++) add([raw.x[i], raw.z[i]]);
    to.curve.forEach(add); track(to.s + 1, to.s + lead);
    var l = tkPath(X, Z, false, 1, 4), start = lead + tkJoined(from.curve), len = l.length;
    l.closed = false; delete l.at;
    function mark(s) {                     // a place of the raw path on the finished one
      if (s < i0) return start + (s - raw.s[i0]);
      var k = Math.min(raw.n - 1, Math.max(0, Math.round(s))), p = null, b = 1e18;
      for (var i = 0; i < l.n; i++) { var q = Math.pow(l.x[i] - raw.x[k], 2) + Math.pow(l.z[i] - raw.z[k], 2); if (q < b) { b = q; p = i; } }
      return l.s[p];
    }
    for (var q in marks) l[q] = mark(marks[q]);
    l.off = lead; l.meet = len - lead; l.wall0 = mark(wall[0]); l.wall1 = mark(wall[1]);
    l.limit = d.limit / 3.6; l.from = from.s - lead; l.to = to.s + lead;
    // heights: those of the track beside it
    l.side = []; l.trackS = []; var ys = [];
    for (i = 0; i < l.n; i++) {
      var o = tkNear(line, l.x[i], l.z[i]), sum = 0, wt = 0;
      for (j = 0; j < line.n; j += 3) {
        var e = Math.pow(line.x[j] - l.x[i], 2) + Math.pow(line.z[j] - l.z[i], 2); if (e > 40000) continue;
        g = 1 / Math.pow(e + 4, 2); sum += g * line.y[j]; wt += g;
      }
      l.side.push(o.side); l.trackS.push(o.s); w = tkEase((Math.abs(o.side) - 3) / 7);
      ys.push(wt ? o.y * (1 - w) + sum / wt * w : o.y);
    }
    tkHeights(l, tkSmooth(ys, l.n, 6, false));
    for (i = 0; i < l.n && Math.abs(l.side[i]) < TK_CLEAR; i++) l.road0 = l.s[i];
    for (i = l.n - 1; i >= 0 && Math.abs(l.side[i]) < TK_CLEAR; i--) l.road1 = l.s[i];
    l.limit0 = Math.min(Math.max(l.limit0, l.road0 + 4), l.box - 45); l.limit1 = Math.max(Math.min(l.limit1, l.road1 - 4), l.box + 45);
    l.boxSide = l.side[Math.round(l.box / len * (l.n - 1))] < 0 ? -1 : 1; l.queue = l.box - 8;
    // boxes for the other teams, 12 metres apart along the garages on the same side of the line
    l.boxes = [l.box];
    // (as many as fit before the box: the cars of the field stop there, out of the way of a car leaving it)
    for (j = -1; j < 20; j = j < 0 && j > -20 ? j - 1 : Math.max(0, j) + 1) [l.box + 12 * j].forEach(function (b) {
      if (l.boxes.length < 11 && b > l.wall0 + 8 && b < l.wall1 - 8 && (b - l.start) * (l.box - l.start) > 0 && Math.abs(b - l.start) > 15) l.boxes.push(b);
    });
    return l;
  }
  function tkJoined(curve) { var s = 0; for (var i = 1; i < curve.length; i++) s += tkFar(curve[i][0] - curve[i - 1][0], curve[i][1] - curve[i - 1][1]); return s; }

  // ---- driving
  // The route through the pit lane counts metres as the lane does, and goes on along the track on
  // both sides of it (below 0, above its length). The car leaves the lap's timing at lane.join0, well
  // before the lane, and is back in it at lane.join1, so the times at both and at the line stay the
  // page's own and only the speeds between them are worked out here.
  function tkRouteTrack(lane, s) { return s < lane.length / 2 ? lane.from + s : lane.to + s - lane.length; }     // metres along the lap's line
  // The speed limit of the road at s, m/s: what the bends, the pit limit and the lap itself allow.
  // rate: lap time shares per second.
  function tkCaps(w, rate) {
    var l = w.lane, caps = [], s = Math.floor(l.join0), end = Math.ceil(l.join1);
    caps.from = s;
    for (; s <= end; s++) {
      var i = Math.max(0, Math.min(l.n - 1, Math.round(s))), v = 120, side = s < 0 || s > l.length ? 0 : Math.abs(l.side[i]);
      if (side < TK_CLEAR) v = w.line.v[tkFind(w.line, s < 0 || s > l.length ? tkRouteTrack(l, s) : l.trackS[i])[0]] * rate;
      if (s > l.off && s < l.meet) v = Math.min(v, Math.sqrt(25 / Math.max(Math.abs(l.k[i]), 1e-4)));
      if (s >= l.limit0 - 1 && s <= l.limit1 + 1) v = Math.min(v, l.limit);
      caps.push(v);
    }
    return caps;
  }
  // Drive from metre a to metre b of the route in T seconds, with speed va at a and vb at b, standing
  // at "box" if that is between them. Returns {s, v, t} at a place about every metre. A drive that
  // cannot be that quick (limit kept, 2 s standing) or that slow takes its own time, "time" seconds.
  // Without T: an ordinary drive.
  function tkDrive(w, a, b, T, va, vb, box, rate) {
    var n, i, s = [], stop = -1, stops = box > a && box < b, cap = tkCaps(w, rate), free = [];
    n = Math.max(2, Math.ceil((stops ? box : b) - a));
    for (i = 0; i <= n; i++) s.push(a + ((stops ? box : b) - a) * i / n);
    if (stops) { stop = n; n = Math.max(2, Math.ceil(b - box)); for (i = 1; i <= n; i++) s.push(box + (b - box) * i / n); }
    n = s.length;
    for (i = 0; i < n; i++) {
      var q = Math.max(0, Math.min(cap.length - 1.001, s[i] - cap.from)), k = Math.floor(q);
      free.push(cap[k] + (cap[k + 1] - cap[k]) * (q - k));
    }
    // x from -1 (in a hurry) to 1 (taking it easy): first the braking and the pulling away change,
    // then the speed all along
    function go(x) {
      var hurry = Math.max(0, -x), slow = Math.min(1, Math.max(0, x) / 0.5), easy = 0.65 * Math.max(0, (x - 0.5) / 0.5);
      var brake = 38 + 10 * hurry - 28 * slow, soft = 10 + 3 * hurry, pull = 9 + 3 * hurry, v = [], t = [0];
      for (var i = 0; i < n; i++) v.push(free[i] * (1 - easy * tkBetween3(s[i], a, a + 100, b - 100, b)));
      v[0] = va; v[n - 1] = vb; if (stops) v[stop] = 0;
      for (i = 1; i < n; i++) {        // pulling away: grip, then the engine against the air
        var u = v[i - 1], acc = Math.min(pull, 620 / Math.max(u, 1)) - 0.0008 * u * u;
        v[i] = Math.min(v[i], Math.sqrt(u * u + 2 * Math.max(acc, 1.5) * (s[i] - s[i - 1])));
      }
      for (i = n - 2; i >= 0; i--) {
        var near = stops && i < stop && v[i + 1] * v[i + 1] <= 2 * soft * (s[stop] - s[i + 1]) + 1e-6;
        v[i] = Math.min(v[i], Math.sqrt(v[i + 1] * v[i + 1] + 2 * (near ? soft : brake) * (s[i + 1] - s[i])));
      }
      // in any case no harder than 5 g from the speed it comes with, and 2 g to the one it leaves with
      for (i = 0; i < n; i++) if (i !== stop) v[i] = Math.max(v[i], Math.sqrt(Math.max(0, va * va - 96 * (s[i] - a), vb * vb - 40 * (b - s[i]))));
      for (i = 1; i < n; i++) t.push(t[i - 1] + 2 * (s[i] - s[i - 1]) / Math.max(v[i] + v[i - 1], 0.01));
      return {s: s, v: v, t: t, stop: stop, stand: stops ? 2.6 + 0.8 * Math.max(0, x) / 0.6 - 0.6 * hurry : 0};
    }
    function all(d) { return d.t[n - 1] + d.stand; }
    var lo = -1, hi = stops ? 0.6 : 1, d;
    if (T === null) d = go(0); else if (all(go(lo)) >= T) d = go(lo); else if (all(go(hi)) <= T) d = go(hi);
    else {
      for (i = 0; i < 50; i++) { var m = (lo + hi) / 2; if (all(go(m)) < T) lo = m; else hi = m; }
      d = go((lo + hi) / 2);
      if (!stops) d.t[n - 1] = T;
    }
    if (stops && T > all(d) - 1e-3) d.stand = T - d.t[n - 1];             // a long stop: it just stands there
    for (i = stop + 1; stops && i < n; i++) d.t[i] += d.stand;
    d.time = d.t[n - 1];
    return d;
  }
  function tkDriven(d, e) {             // {s, v} at e seconds into a drive
    var lo = 0, hi = d.s.length - 2;
    while (lo < hi) { var m = (lo + hi + 1) >> 1; if (d.t[m] <= e) lo = m; else hi = m - 1; }
    if (lo === d.stop) { if (e <= d.t[lo] + d.stand) return {s: d.s[lo], v: 0}; e -= d.stand; }
    var h = d.t[lo + 1] - d.t[lo] - (lo === d.stop ? d.stand : 0), u = Math.max(0, Math.min(h, e - d.t[lo])), v = d.v[lo];
    return {s: d.s[lo] + v * u + (d.v[lo + 1] - v) / h * u * u / 2, v: v + (d.v[lo + 1] - v) * u / h};
  }
  // Everything that says where a car can be: the lap's line, the lane (or null) and the boxes.
  function tkWorld() {
    var w = {line: tkLine(TK.lap, true, 4, 1, 6), lane: null}, l;
    if (TK.pit) w.lane = l = tkLane(w.line, TK.pit);
    if (!l) return w;
    // long enough to brake gently before the limit, and to be back at the lap's speed
    l.join0 = Math.min(l.limit0 - 380, l.off - 80); l.join1 = l.meet + 60;
    var v = l.limit, s = l.limit1;
    while (s < l.limit1 + 1200) {
      var i = Math.min(l.n - 1, Math.round(s)), side = s > l.length ? 0 : Math.abs(l.side[i]), track = w.line.v[tkFind(w.line, s > l.length ? tkRouteTrack(l, s) : l.trackS[i])[0]] / TK.seconds;
      if (side < 1 && v >= track && s > l.join1) break;
      v = Math.sqrt(v * v + 2 * Math.max(1.5, Math.min(9, 620 / v) - 0.0008 * v * v)); s++;
      if (side < TK_CLEAR) v = Math.min(v, track);
    }
    l.join1 = Math.max(l.join1, s + 60);
    l.share0 = tkShare(w.line, tkRouteTrack(l, l.join0)); l.share1 = tkShare(w.line, tkRouteTrack(l, l.join1));
    if (l.share0 < 0) l.share0 += 1; l.share1 -= Math.floor(l.share1);
    if (l.share0 < 0.5 || l.share1 > 0.5) { w.lane = null; return w; }
    // an ordinary stop, for the speed at the line and for what each half of it costs
    l.through = {}; tkThrough(w, l.box);
    return w;
  }
  // the speed at the line of an ordinary stop at "box": both halves of every stop meet there
  function tkThrough(w, box) {
    var l = w.lane, r = 1 / TK.seconds;
    if (!l.through[box]) {
      var d = tkDrive(w, l.join0, l.join1, null, tkRunTo(w.line, l.share0)[1] * r, tkRunTo(w.line, l.share1)[1] * r, box, r), i = 0;
      while (d.s[i + 1] < l.start) i++;
      l.through[box] = Math.max(1, d.v[i]);
      if (box === l.box) { l.lossIn = d.t[i] - (1 - l.share0) * TK.seconds; l.lossOut = d.time - d.t[i] - l.share1 * TK.seconds; }
    }
    return l.through[box];
  }

  // ---- a whole run: where the car is at every moment of it
  var TK_EASE = 3;                // seconds over which a lap's pace turns into the next one's
  // Is there a stop after lap i, driven through the lane? Not if the page charges so much less for it
  // than a real one takes (over 7 s on a lap) that the car would have to fly round the rest of the lap.
  function tkStops(w, run, i) {
    var a = run.rows[i], b = run.rows[i + 1], least = 0.6 * TK.seconds;
    return !!(w.lane && a && b && (a.inLoss || b.outLoss) && !(a.hold > 0 || b.hold > 0) && a.inLoss > w.lane.lossIn - 7 && b.outLoss > w.lane.lossOut - 7 && a.base > 0 && b.base > 0 && a.time > least && b.time > least);
  }
  // How a lap is driven: on the track from the share f0 at t0 to f1 at t1 at "rate" (shares a second),
  // and in the lane before t0 (out) and after t1 (in). away: seconds lost getting off the line.
  function tkPlan(w, run, i) {
    var plans = run.plans || (run.plans = []), p = plans[i];
    if (p) return p;
    var row = run.rows[i], l = w.lane, enter = tkStops(w, run, i), leave = tkStops(w, run, i - 1);
    p = plans[i] = {t0: 0, f0: 0, t1: row.time, f1: 1, away: 0, halt: 0, out: null, "in": null};
    if (enter) { p.f1 = l.share0; p.t1 = row.time - row.base * (1 - l.share0) - row.inLoss; }
    if (leave) { p.f0 = l.share1; p.t0 = p.t1 - row.base * (p.f1 - l.share1) - (enter ? 0 : row.inLoss) ; }
    // a stoppage: the lap is driven in its first part, braking to a stand over 2 x halt seconds, then held
    if (row.hold > 0 && !enter && !leave) { p.t1 = row.time - row.hold; p.halt = Math.min(6, p.t1 / 4); }
    // the first lap and a restart are from a standstill (so is the lap after a stoppage); a shorter loss than a
    // real start is made up on the lap
    if (!leave && (i === 0 || row.start > 0.5 || (i > 0 && run.rows[i - 1].hold > 0))) p.away = Math.min((p.t1 - p.t0) / 3, Math.max(4, row.start));
    // The page's losses nearly always fit a drive at the pit limit with a stop of 2 to 3 seconds. One
    // that does not takes its own time, and the rest of the lap makes up for it.
    var box = run.box || (l && l.box), mid = l && (enter || leave) && tkThrough(w, box);
    for (var n = 0; n < 4; n++) {
      p.rate = (p.f1 - p.f0) / Math.max(p.t1 - p.t0 - p.away - p.halt, 1);
      var t0 = p.t0, t1 = p.t1;
      if (enter) { p["in"] = tkDrive(w, l.join0, l.start, row.time - p.t1, tkRunTo(w.line, l.share0)[1] * p.rate, mid, box, p.rate); p.t1 = row.time - p["in"].time; }
      if (leave) { p.out = tkDrive(w, l.start, l.join1, p.t0, mid, tkRunTo(w.line, l.share1)[1] * p.rate, box, p.rate); p.t0 = p.out.time; }
      if (Math.abs(p.t0 - t0) + Math.abs(p.t1 - t1) < 1e-6) break;
    }
    p.rate = (p.f1 - p.f0) / Math.max(p.t1 - p.t0 - p.away - p.halt, 1);
    return p;
  }
  // Where a run's car is at clock time T: on the lap {lane: false, s: metres round it, v: m/s} or on
  // the way through the lane {lane: true, s: metres of the route, v, pass: the clock time it came in at,
  // arrive and leave: the clock times between which it stands in its box}.
  function tkMove(w, run, T) {
    var i = tkLapAt(run, T), row = run.rows[i], e = T - run.starts[i], p = tkPlan(w, run, i), d, o, half = p["in"] && e > p.t1 && e <= row.time ? "in" : p.out && e < p.t0 ? "out" : null;
    if (half) {
      var first = half === "in" ? i : i - 1, pass = run.starts[first] + tkPlan(w, run, first).t1;
      d = p[half]; o = tkDriven(d, half === "in" ? e - p.t1 : Math.max(0, e)); o.lane = true; o.pass = pass;
      if (d.stop < 0) { d = half === "in" ? tkPlan(w, run, i + 1).out : tkPlan(w, run, i - 1)["in"]; half = half === "in" ? "out" : "in"; }
      o.arrive = d.t[d.stop] + (half === "in" ? pass : run.starts[first + 1]); o.leave = o.arrive + d.stand;
      return o;
    }
    var late = Math.max(0, e - row.time), t = Math.min(e, row.time) - p.t0, f = p.f0, v = p.rate, last = p["in"] ? null : tkPlan(w, run, Math.min(i + 1, run.rows.length - 1));
    if (p.halt && t > p.t1 - p.t0 - 2 * p.halt) {      // braking to a stand for a stoppage, then standing in the queue
      var r = Math.max(0, p.t1 - p.t0 - t);
      d = tkRunTo(w.line, p.f1 - p.rate * r * r / (4 * p.halt));
      return {lane: false, s: d[0], v: d[1] * p.rate * r / (2 * p.halt), queue: tkEase(1 - r / (2 * p.halt)), queueLap: row.lap};
    }
    if (p.away && t < 2 * p.away) { f += p.rate * t * t / (4 * p.away); v *= t / (2 * p.away); } else f += p.rate * (t - p.away);
    // the pace turns gently into that of the lap before and after, with no time won or lost
    function ease(x, span, dv, sign) { var u = x / span; if (u < 1) { f += sign * dv * x * (1 - u) * (1 - u); v += dv * (1 - u) * (1 - 3 * u); } }
    if (i && !p.out && !p.away) ease(t, TK_EASE, (tkPlan(w, run, i - 1).rate - p.rate) / 2, 1);
    if (i + 1 < run.rows.length && !p["in"]) {
      if (last.away) ease(row.time - p.t0 - t, 12, -p.rate, -1); else ease(row.time - p.t0 - t, TK_EASE, (last.rate - p.rate) / 2, -1);
    }
    if (late) {                  // over the line for the last time: on, and gently down to half the pace
      o = Math.min(late, 10); f += p.rate * (late - o * o / 40 - (late - o) / 2); v = p.rate * (1 - o / 20);
    }
    d = tkRunTo(w.line, f);
    o = {lane: false, s: d[0], v: d[1] * v};
    // away from a stoppage's queue: the queue thins out over the lap, as a grid does
    if (i > 0 && run.rows[i - 1].hold > 0) { o.queue = 1 - tkEase((f - p.f0) / 0.9); o.queueLap = run.rows[i - 1].lap; }
    return o;
  }
  // the clock time at which the car turns off the track for the stop on lap i, null if it does not
  function tkTurnIn(w, run, i) {
    var p = tkPlan(w, run, i), d = p["in"], j = 0;
    if (!d) return null;
    while (d.s[j + 1] < w.lane.off) j++;
    return run.starts[i] + p.t1 + d.t[j];
  }
  // ---- a car's place and attitude
  function tkBetween3(x, a, b, c, d) { return tkEase((x - a) / (b - a)) * tkEase((d - x) / (d - c)); }      // 0 up to a, 1 from b to c, 0 from d
  // The place at metre s of the route: as tkAt, with "away": 0 on the track to 1 where the lane is clear of it
  function tkRoute(w, s) {
    var l = w.lane, edge = Math.min(s - 5, l.length - 5 - s), on = edge < 35 ? tkAt(w.line, tkRouteTrack(l, s)) : null;
    if (edge <= 0) { on.away = 0; return on; }
    var p = tkAt(l, s), u = Math.min(1, edge / 35), j = Math.min(p.i + 1, l.n - 1), side = l.side[p.i] + (l.side[j] - l.side[p.i]) * (s - l.s[p.i]) / Math.max(l.s[j] - l.s[p.i], 1e-6);
    if (on) { u = tkEase(u); ["x", "y", "z", "hx", "hz", "k", "slope"].forEach(function (c) { p[c] = on[c] + (p[c] - on[c]) * u; }); }
    p.away = tkEase((Math.abs(side) - 2) / (TK_HALF + 1 - 2)); p.y -= 0.05 * p.away;        // the lane's tarmac is 5 cm lower
    return p;
  }
  // m: from tkMove; side: metres right of the line; back: metres behind; box: where it stops.
  // {x, y, z, hx, hz, roll, steer, slope (road and nose-dive), road (the road alone), v (m/s), kmh, spin,
  // ahead (directions ahead, for the cameras), route (metre of the route, or null on the lap), away (0 on the
  // track to 1 in the lane), lane (is it in the lane), arrive and leave (clock times in the box, as tkMove)}
  function tkPose(w, m, side, back, box) {
    var l = w.lane, s = m.s - (m.lane ? 0 : back || 0), p;
    function at(s) { return m.lane ? tkRoute(w, s) : tkAt(w.line, s); }
    // metres to the right: side by side on the track, one line in the lane, and into the box
    function out(s) {
      return m.lane ? side * tkAside(l, s) + l.boxSide * TK_BOX * tkBetween3(s, box - 30, box - 9, box + 1, box + 21) : side;
    }
    p = at(s);
    var q = out(s), dq = out(s + 0.5) - out(s - 0.5), turn = p.k + out(s + 1) - 2 * q + out(s - 1), hx = p.hx, hz = p.hz, d = tkFar(1, dq);
    p.x -= hz * q; p.z += hx * q; p.hx = (hx - hz * dq) / d; p.hz = (hz + hx * dq) / d;
    p.lane = m.lane && p.away > 0.5; p.away = p.away || 0; p.route = m.lane ? s : null; p.s = m.lane ? p.away < 1 ? tkNear(w.line, p.x, p.z).s : null : p.s;
    p.place = p.s === null ? tkRouteTrack(l, s) : p.s;        // metres round the lap, in the lane too
    p.arrive = m.arrive; p.leave = m.leave; p.v = m.v; p.kmh = m.v * 3.6; p.spin = s / 0.36 % 6.283185;
    var lean = turn * m.v * m.v / 9.81 * 0.009 / 0.035, pull = (m.a || 0) / 9.81, road = p.slope;
    p.roll = -0.035 * lean / Math.sqrt(1 + lean * lean);
    p.steer = -0.4 * turn * 12 / Math.sqrt(1 + turn * turn * 144);
    p.road = road; p.slope = road + 0.0035 * pull;             // the nose goes down on the brakes
    var ahead = at(s + 3 + 0.22 * m.v), far = at(s + 8 + 0.45 * m.v);
    p.ahead = [ahead.hx, ahead.hz, far.hx, far.hz, far.slope];
    return p;
  }
  // The second of two cars in the lane keeps "gap" metres behind the first, so it waits behind the box
  function tkFollow(w, a, b) {
    if (!a.lane || !b.lane) return;
    var l = w.lane, first = a.arrive <= b.arrive ? a : b, next = first === a ? b : a;
    function hold(m) { return tkBetween3(m.s, l.off - 50, l.off + 45, l.meet - 60, l.meet + 30); }
    var gap = first.s - (l.box - l.queue) * hold(first) - next.s, soft = 1.5, u = gap / soft;       // above 0: room enough
    var move = u > 30 ? 0 : u < -30 ? gap : -soft * Math.log(1 + Math.exp(-u));
    move *= hold(next); next.v = next.v + (first.v - next.v) * (u > 30 ? 0 : 1 / (1 + Math.exp(Math.max(-30, u)))) * hold(next); next.s += move;
  }
  // the cars nearest to one on the road, whatever lap they are on: {ahead, behind}, each {car, gap} with the gap
  // in metres along the road, or null. The two strategies' cars (main) do not count for each other
  function tkNeighbours(cars, me, around) {
    var out = {ahead: null, behind: null};
    cars.forEach(function (c) {
      if (c === me || c.main && me.main) return;
      var d = ((c.place - me.place) % around + around) % around, on = d <= around / 2, gap = on ? d : around - d, side = on ? "ahead" : "behind";
      if (!out[side] || gap <= out[side].gap) out[side] = {car: c, gap: gap};
    });
    return out;
  }
  // How much of its own side offset a car at metre s of the route has: one line in the lane itself
  function tkAside(l, s) { return 1 - tkBetween3(s, l.off + 25, l.off + 105, l.meet - 105, l.meet - 25); }
  // Sideways places of cars on the track, so that none drives through another. list, from left to
  // right: {s, d (metres right of the car's path), path (metres of that right of the lap's line), bend (0 to 1:
  // how much of d it takes), fixed, part (0 to 1: how much it is on the track)}
  function tkSpread(w, list) {
    function need(a, b) {
      var gap = Math.abs(a.s - b.s) % w.line.length; gap = Math.min(gap, w.line.length - gap);
      return gap < 120 ? 2.5 * tkEase((120 - gap) / 110) * a.part * b.part : 0;
    }
    for (var n = 0; n < 8; n++) for (var i = 0; i < list.length; i++) for (var j = i + 1; j < list.length; j++) {
      var a = list[i], b = list[j], m = a.fixed && b.fixed ? 0 : need(a, b);
      if (!m) continue;
      var over = m - (6 + 1.5 * Math.abs(a.path - b.path)) * (1 - m / 2.5) - (b.path + b.d * b.bend - a.path - a.d * a.bend);         // far apart: no matter who is on which side
      if (over <= -1.5) continue;
      over = 0.3 * Math.log(1 + Math.exp(over / 0.3));        // begins gently
      if (!a.fixed) a.d -= b.fixed ? over : over / 2;
      if (!b.fixed) b.d += a.fixed ? over : over / 2;
      a.d = Math.max(-5.3, a.d); b.d = Math.min(5.3, b.d);
    }
  }
  // 0 to 1: is this run's car on its way through the pit lane at T, a few seconds more on both sides?
  function tkPitting(w, run, T) {
    var i = tkLapAt(run, T), most = 0;
    for (var k = Math.max(0, i - 1); k <= i && k + 1 < run.rows.length; k++) {
      var p = tkPlan(w, run, k), q = p["in"] && tkPlan(w, run, k + 1);
      if (q) most = Math.max(most, tkEase((T - run.starts[k] - p.t1 + 5) / 5) * tkEase((run.starts[k + 1] + q.t0 + 6 - T) / 5));
    }
    return most;
  }
  // A car of the field in the lane keeps clear of the two strategies' cars there (mains): behind them or
  // ahead of them, whichever it will be when they are out of the box. later(seconds): where it is then.
  function tkDodge(w, mains, car, box, T, later) {
    mains = mains.filter(function (m) { return m.lane; });
    if (!mains.length || !car.lane) return;
    var l = w.lane;
    function hold(s) { return tkBetween3(s, l.off - 50, l.off + 45, l.meet - 60, l.meet + 30); }
    function by(s, box) { return 1 - tkBetween3(s, box - 45, box - 12, box + 4, box + 30); }
    mains.sort(function (a, b) { return a.s - b.s; });
    var lead = mains[mains.length - 1], out = lead.leave + 2.2 - T, side = car.s < lead.s ? -1 : 1, then;
    if (out > 0 && out < 5 && Math.abs(car.s - lead.s) < 140) { then = later(out); side = then.lane && then.s < l.box + 21 ? -1 : 1; }
    if (side < 0) mains.reverse();
    mains.forEach(function (m) {
      var gap = (car.s - m.s) * side, going = T < m.leave + 2.5 ? tkEase((T - m.leave + 2.5) / 2.5) : 0;
      if (gap < 16) car.s += side * Math.max(0, 8 - gap / 2) * hold(car.s) * by(car.s, box) * hold(m.s) * Math.max(going, by(m.s, l.box));
    });
  }
  // The trackside cameras, about one every 320 m on the outside of the bend: [x, y, z, metres round the lap,
  // the points of the line that it cannot see because a higher road and its wall are in between]. One more
  // close to the road for a stretch that none of them sees. In a city's streets (setting: f1sim.web_setting)
  // they look down from 20 m up, as from a balcony, over the fences that bend round in front of them, and
  // hang between the kerb and the wall, where no building stands.
  function tkCams(line, bend, setting) {
    if (line.cams) return line.cams;
    var cams = line.cams = [], count = Math.max(4, Math.round(line.length / (setting && setting.around === "desert" ? 220 : 320))), n = line.n, city = !!setting && setting.around === "city", sand = !!setting && setting.around === "desert";
    // a tunnel (tkMarks) has its own cameras: low inside against its closed wall (its right, the -x of the
    // model; the columns are on its left), every 40 m, each filming the cars as they draw away down it towards
    // the bright exit, and one past its exit looking back in; none looks down on its roof
    var marked = tkMarks(line, setting), tunnels = marked.tunnels.concat(marked.across);      // (and none in a landmark across the road)
    function under(s, a, b) { return tunnels.some(function (t) { var f = (s - t[0] + a + line.length) % line.length; return f <= t[1] - t[0] + a + b; }); }
    function add(q, out) {
      var sd = bend[q] > 0 ? -1 : 1, up = city ? 20 : sand ? 7 : 4.5;      // (in the desert, over the wide run-off and its fence)
      if (city) out = TK_HALF + 1.6;
      if (under(line.s[q], 30, 50)) return;
      var m = [line.x[q] - line.hz[q] * sd * out, line.y[q] + up, line.z[q] + line.hx[q] * sd * out, line.s[q], []]; look(m); cams.push(m);
    }
    marked.tunnels.forEach(function (t) {
      var count = Math.max(1, Math.round((t[1] - t[0]) / 10)), end = t[0] + 10 * count;
      for (var s = t[0] + 10; s < end - 25; s += 40) {     // (inside, by its closed wall, looking down it to the exit)
        var p = tkAt(line, s), out = 5.2;
        var m = [p.x - p.hz * out, p.y + 2.4, p.z + p.hx * out, s + 60, []]; m.cover = [s - 5, s + 40]; cams.push(m);
      }
      p = tkAt(line, t[0] - 55);                         // and one before its mouth, as they go in
      m = [p.x - p.hz * (TK_HALF + 1.2), p.y + 3.2, p.z + p.hx * (TK_HALF + 1.2), t[0] - 15, []]; m.cover = [t[0] - 70, t[0] + 10]; cams.push(m);
      p = tkAt(line, end + 40);
      m = [p.x + p.hz * (TK_HALF + 1.2), p.y + 3.2, p.z - p.hx * (TK_HALF + 1.2), end + 30, []]; look(m); cams.push(m);
    });
    // low cameras with a backdrop (setting.marks {"camera": "low"}), each filming only its own stretch, on the
    // long lens: "toward" a landmark, by the road's far edge from it, where the line to it runs past the cars 40 to
    // 100 m off, so that it rises behind them; or at "at" on "side", looking back "back" metres down a straight
    marked.items.forEach(function (c) {
      if (c.camera !== "low") return;
      var e = TK_HALF + 1.6, m, p, q, s;
      if (c.across) {                    // across the road from "side", "off" metres out (less where another road is
        p = tkAt(line, c.at * line.length); s = p.s; var sa = c.side === "left" ? -1 : 1, o;      // nearer), "up" metres up
        for (o = c.off; o > TK_HALF + 3; o -= 1) {
          var ax = p.x - p.hz * sa * o, az = p.z + p.hx * sa * o, clear = true;
          for (var j = 0; j < n && clear; j += 2) if (tkFar(line.x[j] - ax, line.z[j] - az) < TK_HALF + 3) clear = false;
          if (clear) break;
        }
        m = [p.x - p.hz * sa * o, p.y + c.up, p.z + p.hx * sa * o, s + 40, []]; m.cover = [s - c.span, s + c.span]; cams.push(m);
        return;
      }
      if (!c.toward) {
        p = tkAt(line, c.at * line.length); s = p.s === undefined ? c.at * line.length : p.s; var sg = c.side === "left" ? -1 : 1;
        m = [p.x - p.hz * sg * e, p.y + 2.6, p.z + p.hx * sg * e, s - c.back / 2 + 40, []]; m.cover = [s - c.back, s - 30]; cams.push(m);
        return;
      }
      var mk = marked.items.filter(function (o) { return o.mesh === c.toward; })[0], best = null;
      if (!mk) return;
      q = tkAt(line, mk.s);
      var tx = q.x - q.hz * mk.sg * mk.off, tz = q.z + q.hx * mk.sg * mk.off;
      for (s = 0; s < line.length; s += 5) {
        p = tkAt(line, s);
        var side = (tx - p.x) * -p.hz + (tz - p.z) * p.hx > 0 ? -1 : 1, cx = p.x - p.hz * side * e, cz = p.z + p.hx * side * e;
        var dx = tx - cx, dz = tz - cz, d = tkFar(dx, dz), ok = d > 250 && d < 900;
        for (var i = 0; ok && i < n; i += 2) if (tkFar(line.x[i] - cx, line.z[i] - cz) < e - 0.5) ok = false;      // (no other road by it)
        if (!ok) continue;
        for (var a = -120; a <= 120; a += 4) {      // the stretch the line to it passes over
          if (Math.abs(a) < 40) continue;
          var r = tkAt(line, s + a), u = (r.x - cx) * dx / d + (r.z - cz) * dz / d, off = Math.abs((r.x - cx) * dz / d - (r.z - cz) * dx / d);
          if (u < 40 || u > 100 || off > 2) continue;
          var score = Math.abs(d - 550) / 550 + Math.abs(u - 60) / 60;
          if (!best || score < best[0]) best = [score, cx, p.y + 2.6, cz, s + a];
        }
      }
      if (!best) return;
      m = [best[1], best[2], best[3], best[4] + 40, []]; m.cover = [best[4] - 50, best[4] + 30]; m.aim = c.toward; m.target = [tx, tz]; cams.push(m);
    });
    marked.across.forEach(function (a) {   // a landmark across the road: one camera low before its near end, filming the cars
      var p = tkAt(line, a[0] - 5), m = [p.x - p.hz * (TK_HALF + 1.6), p.y + 2.2, p.z + p.hx * (TK_HALF + 1.6), a[0] - 5, []];      // as they draw away under it
      m.cover = [a[0] - 5, a[1]]; cams.push(m);      // (under its bridges, between its blocks; from past its far end it is a wall of glass)
    });
    var tall = marked.items.filter(function (c) {
      var B = typeof TK_MARKS !== "undefined" && TK_MARKS[c.mesh];
      return B && B[4] > 25 && !c.across && c.from === undefined && c.off > 0;
    }).map(function (c) {
      var B = TK_MARKS[c.mesh], sc = typeof c.scale === "number" ? c.scale : 1, i = tkIndex(line, c.s);
      return {x: line.x[i] - line.hz[i] * c.sg * c.off, z: line.z[i] + line.hx[i] * c.sg * c.off, r: 0.9 * sc * Math.min(-B[0], B[1], -B[2], B[3]), top: line.y[i] + B[4] * sc};
    });
    cams.around = line.length; cams.line = line;
    cams.frame = sand ? 8.5 : 13;        // how many metres high its picture is at the car (in the desert tighter: less sand in front)
    cams.at = function (s) { return Math.floor(tkBack(line, 0, -s) * n) % n; };       // the line's point at metre s
    cams.forEach(function (m) {          // a tunnel's cameras film only their own stretch: elsewhere the car is hidden
      if (m.cover) for (var i = 0; i < n; i++) { var f = (line.s[i] - m.cover[0] + 2 * line.length) % line.length; m[4][i] = f > m.cover[1] - m.cover[0]; }
      else tall.forEach(function (t) {    // nor through a tall landmark beside the road (a circle inside its model, below its top)
        for (var i = 0; i < n; i++) {
          if (m[4][i]) continue;
          var dx = line.x[i] - m[0], dz = line.z[i] - m[2], L = dx * dx + dz * dz || 1, u = Math.max(0, Math.min(1, ((t.x - m[0]) * dx + (t.z - m[2]) * dz) / L));
          if (tkFar(m[0] + dx * u - t.x, m[2] + dz * u - t.z) < t.r && m[1] + (line.y[i] + 0.6 - m[1]) * u < t.top) m[4][i] = true;
        }
      });
    });
    function apart(a, b) { var d = Math.abs(a - b); return Math.min(d, line.length - d); }
    var hilly = Math.max.apply(null, line.y) - Math.min.apply(null, line.y) > 6;
    var verge = line.x.map(function (x, i) {        // how far each side of the road its own ground reaches (as tkGround)
      var close = 1e9;
      for (var j = 0; hilly && j < n; j += 2) if (apart(line.s[i], line.s[j]) > 90) close = Math.min(close, tkFar(line.x[j] - x, line.z[j] - line.z[i]));
      return Math.max(TK_HALF + 2, Math.min(12, 0.45 * close));
    });
    function look(m) {
      for (var i = 0; hilly && i < n; i++) {
        if (apart(m[3], line.s[i]) > 700) continue;
        var dx = line.x[i] - m[0], dz = line.z[i] - m[2], y0 = line.y[i] + 0.6;
        for (var j = 0; j < n && !m[4][i]; j++) {
          if (Math.max(line.y[j], line.y[(j + 1) % n]) < Math.min(m[1], y0)) continue;
          for (var e = -1; e <= 1; e++) {              // a road's middle and the edges of its verge
            var side = e * verge[j];
            if (!e && apart(line.s[i], line.s[j]) < 40) continue;
            var k = (j + 1) % n, ax = line.x[j] - line.hz[j] * side, az = line.z[j] + line.hx[j] * side, bx = line.x[k] - line.hz[k] * side - ax, bz = line.z[k] + line.hx[k] * side - az;
            var det = dx * bz - dz * bx, u = ((ax - m[0]) * bz - (az - m[2]) * bx) / det, v = ((ax - m[0]) * dz - (az - m[2]) * dx) / det;
            if (u > 0.02 && u < 0.98 && v >= 0 && v <= 1 && line.y[j] > m[1] + (y0 - m[1]) * u) m[4][i] = true;
          }
        }
      }
    }
    for (var c = 0; c < count; c++) add(Math.floor(tkBack(line, 0, line.length * (1 - (c + 0.5) / count)) * n) % n, 14);
    for (var i = 0, from = -1; i <= n; i++) {
      var dark = i < n && !cams.some(function (m) { return !m[4][i] && apart(m[3], line.s[i]) < 300; });
      if (dark && from < 0) from = i;
      if (!dark && from >= 0) { add(Math.floor((from + i) / 2), 8.5); from = -1; }
    }
    cams.every = line.length / count;
    return cams;
  }
  function tkCamera(p, view, wide, cams, eye) {
    var y = p.y, road = p.road, fast = Math.min(1, p.v / 92);
    // at the box the crew stands round the car: the low cameras rise over them and keep to the lane's side
    var box = p.route === null || p.route === undefined || p.boxS === undefined ? 0 : tkEase(1 - Math.abs(p.route - p.boxS) / 30);
    if (view === "high") return {eye: [p.x - p.hx * 34, y + 72, p.z - p.hz * 34], to: [p.x + p.hx * 14, y, p.z + p.hz * 14], fov: 0.85, fog: 0.0002};
    if (view === "front") {       // low, ahead of the car and to one side, looking back at it
      var w = 2.6 * (1 - p.away) + 2.1 * (p.pitSide || 1) * p.away, f = 5.2 + 2.2 * box;
      return {eye: [p.x + p.hx * f + p.hz * w, y + 1.15 + 2.3 * box + f * road, p.z + p.hz * f - p.hx * w], to: [p.x + p.hx * 0.3, y + 0.42, p.z + p.hz * 0.3], fov: wide ? 0.7 : 1.1, fog: 0.0007};
    }
    if (view === "onboard") {     // from the driver's eyes, a little into the bend
      eye = eye || [0, 0.75, 0.1];
      var gx = 2 * p.hx + p.ahead[2], gz = 2 * p.hz + p.ahead[3], g = tkFar(gx, gz) || 1, from = [p.x + p.hx * eye[2] + p.hz * eye[0], y + eye[1] + eye[2] * p.slope, p.z + p.hz * eye[2] - p.hx * eye[0]];
      return {eye: from, to: [from[0] + gx / g * 20, from[1] - 0.9 + 20 * (p.slope + p.ahead[4]) / 2, from[2] + gz / g * 20], fov: (wide ? 0.95 : 1.15) + 0.12 * fast, fog: 0.0007, near: 0.05};
    }
    if (view === "tv") {
      // the nearest one along the road: one beside another stretch may have a stand or a hill in between
      var best = null, d0 = 1e12, at = cams.at(p.place);
      cams.forEach(function (m) { var d = Math.abs(m[3] - p.place - 40) % cams.around; d = Math.min(d, cams.around - d) + (m[4][at] ? cams.around : m.cover ? -cams.around : 0); if (d < d0) { d0 = d; best = m; } });
      return {eye: best, to: [p.x, y + 0.6, p.z], fov: Math.max(0.09, Math.min(0.95, (cams.frame || 13) / Math.max(tkFar(best[0] - p.x, best[2] - p.z), 10))), fog: 0.0004};
    }
    var c = tkChaseAim(p, box), up = tkClear(cams && cams.line, p, c.from), u = Math.min(0.5, up / 10);
    // risen over something, it looks down a little nearer the car, so that the car stays in the picture
    if (up > 0) c.to = [c.to[0] + (p.x - c.to[0]) * u, c.to[1] + (p.y + 0.4 - c.to[1]) * u, c.to[2] + (p.z - c.to[2]) * u];
    return {eye: c.from, to: c.to, fov: 0.82 + 0.2 * fast, fog: 0.0007};
  }
  // where the chase camera stands and looks before tkClear: behind the car, along the road a little ahead
  function tkChaseAim(p, box) {
    var y = p.y, road = p.road, fast = Math.min(1, p.v / 92);
    var hx = p.hx + p.ahead[0], hz = p.hz + p.ahead[1], d = tkFar(hx, hz) || 1, behind = 6.4 + 0.8 * fast;
    hx /= d; hz /= d;
    // in the box: up over the rear jack man's head and a little to the lane's side, looking down at the car
    var side = 0.7 * box * (p.pitSide || 1), ahead = 9 - 5 * box;
    return {from: [p.x - hx * behind + p.hz * side, y + 2.05 + 1.9 * box - behind * road, p.z - hz * behind - p.hx * side],
      to: [p.x + hx * ahead, y + 0.35 + ahead * road, p.z + hz * ahead]};
  }
  // The chase camera never stands in or behind a wall, a building, a stand or a tunnel's wall: everything solid
  // stands beyond the road's walls (ground.edge; a tunnel's walls 6.8 m out), so where the line from the car to
  // the camera would leave that room it comes in along it, and rises as it does. Where something drawn stands
  // in the way (the inside of a hairpin, a retaining wall), it comes nearer and rises, so that its lines to the
  // car, to where it looks and to the road 15 and 30 m ahead stay clear. How near and how high is worked out once
  // for each metre of the lap (cars 3 m either side of the line, the worst of them), then spread 8 m either way
  // and softened, so that the camera eases in and out instead of jumping.
  function tkClearAt(line, G, p, eye, to) {        // [how much of its distance it keeps, metres up] for one pose
    var i0 = tkIndex(line, p.place - 30), i1 = tkIndex(line, p.place + 10), e = eye.slice(), keep = 1, rise = 0;
    function room(x, z) {                // metres inside the walls, by the stretch the car is on (not a bridge over it)
      var q = null;
      for (var r = i0; r !== i1; r = (r + 1) % line.n) {
        var f = tkFar(x - line.x[r], z - line.z[r]);
        if (!q || f < q.d) q = {i: r, d: f, side: -(x - line.x[r]) * line.hz[r] + (z - line.z[r]) * line.hx[r]};
      }
      var w = G.edge[q.side > 0 ? 1 : 0][q.i] - 0.6;
      if (G.tunnel && G.tunnel(line.s[q.i])) w = Math.min(w, 6.2);
      return w - q.d;
    }
    var dx = eye[0] - p.x, dz = eye[2] - p.z, lo = 0, hi = -1, u;
    for (var j = 1; j <= 10; j++) { u = j / 10; if (room(p.x + dx * u, p.z + dz * u) < 0) { hi = u; break; } lo = u; }
    if (hi > 0) {
      for (var k = 0; k < 6; k++) { u = (lo + hi) / 2; if (room(p.x + dx * u, p.z + dz * u) < 0) hi = u; else lo = u; }
      keep = lo; rise = 2.4 * (1 - lo); e = [p.x + dx * lo, eye[1] + rise, p.z + dz * lo];
    }
    var aims = [[p.x, p.y + 0.5, p.z], [to[0], Math.max(to[1], tkAt(line, p.place + 9).y + 0.5), to[2]]];      // (where it looks, not under the road)
    [0, 15, 30].forEach(function (a) {
      var q = tkAt(line, p.place + a);
      [-2, 2].forEach(function (o) { aims.push([q.x - q.hz * o, q.y + 0.6, q.z + q.hx * o]); });
    });
    function lift(e) {                   // how much higher it must stand to see all of them
      var most = Math.max(0, G.over(e[0], e[2], e[1] - 0.9));
      aims.forEach(function (t) {
        for (var j = 1; j < 20; j++) {
          var u = j / 20, over = G.over(e[0] + (t[0] - e[0]) * u, e[2] + (t[2] - e[2]) * u, e[1] + (t[1] - e[1]) * u) + 0.4;
          if (over > 0) most = Math.max(most, over / (1 - u));
        }
      });
      return most;
    }
    var up = lift(e), near = 1 - Math.min(0.45, up / 10);      // a little nearer the more it would have to rise, then up
    if (near < 1) { e = [p.x + (e[0] - p.x) * near, e[1], p.z + (e[2] - p.z) * near]; up = lift(e); keep *= near; }
    return [keep, rise + Math.min(up, 12)];
  }
  function tkClearLap(line) {
    if (line.clear) return line.clear;
    var G = line.ground, L = Math.ceil(line.length), keep = new Float32Array(L), rise = new Float32Array(L), w = {line: line}, s;
    for (s = 0; s < L; s++) {
      keep[s] = 1;
      for (var o = -3; o <= 3; o += 3) {
        var i = tkIndex(line, s), p = tkPose(w, {s: s, v: TK && TK.seconds ? line.v[i] / TK.seconds : 70, lane: false}, o, 0, null), c = tkChaseAim(p, 0), r = tkClearAt(line, G, p, c.from, c.to);
        keep[s] = Math.min(keep[s], r[0]); rise[s] = Math.max(rise[s], r[1]);
      }
    }
    function spread(a, most) {           // the worst within 8 m, then a tent 8 m either way
      var b = new Float32Array(L), c = new Float32Array(L), j, k;
      for (j = 0; j < L; j++) { var v = a[j]; for (k = -8; k <= 8; k++) { var x = a[(j + k + L) % L]; v = most ? Math.max(v, x) : Math.min(v, x); } b[j] = v; }
      for (j = 0; j < L; j++) { var sum = 0, wt = 0; for (k = -8; k <= 8; k++) { var f = 9 - Math.abs(k); sum += b[(j + k + L) % L] * f; wt += f; } c[j] = sum / wt; }
      return c;
    }
    return (line.clear = {keep: spread(keep, false), rise: spread(rise, true), n: L});
  }
  function tkClear(line, p, eye) {
    if (!line || !line.ground || p.place === undefined || p.place === null) return 0;
    var c = tkClearLap(line), s = ((p.place % c.n) + c.n) % c.n, j = Math.floor(s), f = s - j, k = (j + 1) % c.n;
    var keep = c.keep[j] + (c.keep[k] - c.keep[j]) * f, rise = c.rise[j] + (c.rise[k] - c.rise[j]) * f;
    eye[0] = p.x + (eye[0] - p.x) * keep; eye[2] = p.z + (eye[2] - p.z) * keep; eye[1] += rise;
    return rise;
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

/*GL*/
/*LIVERY*/
  function tkStart() {
    if (!TK) return;
    var world = tkWorld(), line = world.line, bend = tkBend(line), list = world.lane ? [world.lane] : [];
    var box = $("tk"), glCanvas = $("tk-gl"), over = $("tk-over"), ctx = over.getContext("2d"), bar = $("tk-time"), play = $("tk-play");
    // the 3D picture: the map stands in for it until it is ready, and where there is none
    var paint = null, waiting = true, drawn = false, kmh = [];
    var ORANGE = [0.98, 0.47, 0.05], BLUE = [0.07, 0.38, 0.92], GREY = [0.5, 0.52, 0.55];
    var livery = tkLivery(D.livery, {mine: ORANGE, real: BLUE}, ask), plan = tkPitPlan(line, world.lane, livery.teams.length);
    function ready(p) {
      if (p && line.ground) tkClearLap(line);      // the chase camera's room round the lap, before the first picture
      paint = p; waiting = false;
      if (!p) { $("tk-view").value = "map"; $("tk-view").disabled = true; box.setAttribute("data-ready", "map"); }
      ask();
    }
    box.setAttribute("data-ready", "0");       // "1" once the 3D picture is there, "map" where there is none
    for (var k = 0; k < line.n; k++) kmh.push(line.v[k] / TK.seconds * 3.6);
    if (!window.DecompressionStream || !tkFile("car.tkm") && document.readyState !== "loading") ready(null);
    else tkGL(glCanvas, line, list, bend, kmh, livery.teams, plan, D.setting).then(ready, function (e) { if (window.console) window.console.warn(String(e)); ready(null); });
    glCanvas.addEventListener("webglcontextlost", function () { paint = null; ask(); });
    var cams = tkCams(line, bend, D.setting);
    var TYRES = {SOFT: [0.9, 0.16, 0.18], MEDIUM: [0.97, 0.8, 0.12], HARD: [0.95, 0.95, 0.95], INTERMEDIATE: [0.2, 0.68, 0.33], WET: [0.16, 0.42, 0.85]};

    var T = 0, end = 1, playing = false, last = 0, run = null, queued = false, seen = true, mini = false;
    // the scene's own clock (cam.t, seconds) for what moves by itself (water, the sphere, flames): it runs on in
    // real seconds while playing, whatever the speed, stands still while paused, and a jump sets it to the race
    // time, so a still taken at a time is always the same
    var scene = 0;

    // where a run's car is at clock time t, with how hard it speeds up or brakes (m.a)
    function move(r, t) {
      var m = tkMove(world, r, t);
      m.a = (tkMove(world, r, t + 0.12).v - tkMove(world, r, Math.max(0, t - 0.12)).v) / 0.24;
      return m;
    }
    // the other cars: the traffic view's on a dry race, a wet race's own line crossings (D.ghosts) on a wet one
    var GHOSTS = D.traffic ? D.traffic.ghosts : D.ghosts || [];
    function ghost(number) {
      var found = null;
      GHOSTS.forEach(function (g) { if (g.n === number) found = g; });
      return found;
    }
    function grid(g) {               // metres behind the front on lap 1: the order after that lap
      var r = 0;
      if (!g || !g.cross[1]) return 0;
      GHOSTS.forEach(function (o) { if (o.cross[1] && o.cross[1] < g.cross[1]) r++; });
      return 8 * r;
    }
    // metres behind the line in the queue of a stoppage on lap n: the order in which the cars began that lap
    function queue(g, n) {
      var r = 0, t = g && g.cross[n - 1];
      if (!t) return 0;
      GHOSTS.forEach(function (o) { if (o.cross[n - 1] && o.cross[n - 1] < t) r++; });
      return 8 * r;
    }
    function held(g, m) { return m.queue ? m.queue * queue(g, m.queueLap) : 0; }
    function behind(g, lap, f) { return lap === 1 ? grid(g) * (1 - tkEase(f / 0.9)) : 0; }
    // The other cars keep their real gaps to the real car, so they are drawn at the real
    // time at which the real car was where the simulated one is now: clock[i] is that time when
    // the real car starts its lap i. Their laps are runs like yours, with real clock times.
    function others() {
      var me = ghost(run.drv.n), rows = run.real.rows, n0 = rows[0].lap, out = {runs: [], clock: []};
      if (!me) return out;
      var zero = n0 === 1 ? (me.cross[1] ? me.cross[1] - rows[0].time : null) : me.cross[n0 - 1];
      function cross(g, k) {           // a last lap can have the drive back to the pits in its time
        var c = g.cross, t = c[k] - c[k - 1], before = c[k - 1] - c[k - 2];
        return k === c.length - 1 && k > n0 + 1 && t > 3 * before ? c[k - 1] + before : c[k] || null;
      }
      out.clock = [zero].concat(rows.map(function (r) { return cross(me, r.lap); }));
      // the boxes before that of the two strategies, and well after it: they need the lane there to pull away
      var all = world.lane ? world.lane.boxes : [null], boxes = all.filter(function (b) { return b < all[0] - 20 || b > all[0] + 40; });
      if (!boxes.length) boxes = all;
      var first = GHOSTS.map(function (g) { return g.cross[n0] || 1e12; });
      GHOSTS.forEach(function (g, at) {
        if (g === me) return;
        // left and right of the line in turn, in the order after the first lap, as cars in a queue do
        var r = null, place = first.filter(function (t) { return t < first[at]; }).length, line = (place % 2 ? 1 : -1) * (0.4 + (at * 7 % 10) * 0.12);
        for (var k = n0; k < g.cross.length; k++) {
          var s = k === 1 ? zero : g.cross[k - 1], e = cross(g, k);
          if (!s || !e || e - s < 0.6 * TK.seconds) { r = null; continue; }      // after a red flag some are too short to drive
          if (!r) { r = {g: g, rows: [], starts: [], total: 0, box: own(g, boxes) || boxes[(at >> 1) % boxes.length], line: line}; out.runs.push(r); }
          var row = {lap: k, time: e - s, start: k === 1 ? Math.max(0, D.start) : 0,
            inLoss: g.ins.indexOf(k) >= 0 ? D.pit.inLap : 0, outLoss: g.ins.indexOf(k - 1) >= 0 ? D.pit.outLap : 0};
          if (D.hold) {               // a stoppage, and a stop in it or just out of it, is not driven through the lane
            row.hold = tkHoldOf(row.time);
            if (row.hold || (r.rows.length && r.rows[r.rows.length - 1].hold)) row.inLoss = row.outLoss = 0;
          }
          row.base = row.time - row.start - row.inLoss - row.outLoss;
          r.rows.push(row); r.starts.push(s); r.total = e; r.ended = k >= D.raceLaps - 3;
        }
      });
      return out;
    }
    // The pit complex's bays in the teams' colours: the chosen driver's team at the real box, the
    // others in the race's order on from it. A car of the field stops at its own team's box when that
    // is one of those it may use.
    function bays() {
      var teams = livery.teams, me = livery.dress({}, run.drv.n).team, at = 0;
      teams.forEach(function (t, i) { if (t.name === me) at = i; });
      return plan ? plan.bays.map(function (bay, j) { return teams.length ? teams[((at + j - plan.main) % teams.length + teams.length) % teams.length] : null; }) : [];
    }
    function own(g, boxes) {
      var team = livery.dress({}, g.n).team, found = null;
      run.bays.forEach(function (t, j) { if (t && t.name === team && boxes.some(function (b) { return Math.abs(b - plan.bays[j].s) < 0.5; })) found = plan.bays[j].s; });
      return found;
    }
    var NEUTRAL = {paint: [0.82, 0.83, 0.85], second: [0.12, 0.13, 0.15], accent: [0.7, 0.1, 0.1]};
    var STANDS = [[0.86, 0.87, 0.88], [0.42, 0.43, 0.45], [0.09, 0.09, 0.1]];
    function teamParts() {
      return plan ? plan.team.map(function (o) {
        var t = run.bays[o.bay], c = t ? t.car : NEUTRAL, p = {};
        for (var k in o) p[k] = o[k];
        p.paint = c.paint; p.second = c.second; p.accent = c.accent; p.car = t ? t.car : null;
        // a stand on the pit wall is the circuit's: white, grey or dark, with the team's stripe
        if (o.mesh === "pitstand") { p.paint = STANDS[o.bay % 3]; p.second = c.paint; p.accent = c.paint; }
        return p;
      }) : [];
    }
    function teamOf(c) { var found = null; livery.teams.forEach(function (t) { if (t.name === c.team) found = t.car; }); return found || c; }
    // the crews at work: one at each box, for the car there that is nearest to its stop
    function crews(cars) {
      var out = [], by = {};
      if (!plan || !world.lane) return out;
      cars.forEach(function (c) {
        if (!(c.arrive > 0) || c.clock < c.arrive - 7 || c.clock > c.leave + 4.5) return;
        var k = Math.round(c.boxS), score = c.clock < c.arrive ? c.arrive - c.clock : c.clock > c.leave ? c.clock - c.leave : -1;
        if (!by[k] || score < by[k].score) by[k] = {c: c, score: score};
      });
      for (var k in by) tkCrew(world.lane, plan, by[k].c, teamOf(by[k].c), out);
      return out;
    }
    function field(real) {
      var out = [], f = run.others, i = real.i, a = f.clock[i], b = f.clock[i + 1];
      if (!$("tk-field").checked || !a || !b) return out;
      // at an even pace over the lap, and gently into the next one's
      var pace = (b - a) / real.row.time, now = a + pace * Math.min(real.e, real.row.time), left = real.row.time - real.e;
      function near(k, x, sign) {
        var row = run.real.rows[k], c = f.clock[k], d = f.clock[k + 1], u = x / TK_EASE;
        if (row && c && d && u >= 0 && u < 1) now += sign * ((d - c) / row.time - pace) / 2 * x * (1 - u) * (1 - u);
      }
      near(i - 1, real.e, 1); near(i + 1, left, -1);
      if (left < 0) now -= left;
      var lane = world.lane, other = lane && lane.side[Math.round(lane.box)] > 0 ? 1 : -1, busy = lane ? Math.max(tkPitting(world, run.mine, T), tkPitting(world, run.real, T)) : 0;
      f.runs.forEach(function (r) {
        if (now < r.starts[0] || now >= r.total + (r.ended ? 60 : 0)) return;
        var m = move(r, now), k = tkLapAt(r, now);
        // the two strategies' cars turn off to the lane's side and come back from it: leave that to them
        var way = r.line > 0 ? 1 : -1, own = lane ? tkPitting(world, r, now) : 0;
        way += (-other - way) * busy; way += (other - way) * own;
        out.push({m: m, later: function (dt) { return tkMove(world, r, now + dt * pace); }, side: Math.abs(r.line) * way, line: Math.abs(r.line), free: tkEase(Math.abs(way) * 1.5), box: r.box, back: behind(r.g, r.rows[k].lap, (now - r.starts[k]) / r.rows[k].time) + held(r.g, m), label: r.g.code, n: r.g.n, tyre: [0.4, 0.4, 0.42], clock: now,
          lapNow: r.rows[k].lap - 1 + Math.max(0, Math.min(1, (now - r.starts[k]) / r.rows[k].time))});
      });
      return out;
    }
    // every car's place: the two strategies' and the field's, none through another
    function places(a, b) {
      var me = ghost(run.drv.n), mA = move(run.mine, T), mR = move(run.real, T);
      var A = {m: mA, side: 1.7, fixed: true, back: behind(me, a.row.lap, a.f) + held(me, mA), lapNow: a.row.lap - 1 + (a.done ? 1 : a.f)},
        R = {m: mR, side: -1.7, fixed: true, back: behind(me, b.row.lap, b.f) + held(me, mR), lapNow: b.row.lap - 1 + (b.done ? 1 : b.f)};
      tkFollow(world, A.m, R.m);
      var cars = field(b), lane = world.lane;
      cars.forEach(function (c) { tkDodge(world, [A.m, R.m], c.m, c.box, T, c.later); });
      cars = cars.concat([R, A]);
      var spread = cars.map(function (c, i) {
        var m = c.m, s = m.lane ? tkRouteTrack(lane, m.s) : m.s - c.back, part = 1, path = 0, bend = m.lane ? tkAside(lane, m.s) : 1;
        if (m.lane && m.s > 0 && m.s < lane.length) {
            var p = tkAt(lane, m.s), j = Math.min(p.i + 1, lane.n - 1), u = (m.s - lane.s[p.i]) / Math.max(lane.s[j] - lane.s[p.i], 1e-6), was = lane.trackS[p.i], next = lane.trackS[j];
            s = Math.abs(next - was) < 100 ? was + (next - was) * u : was;     // not across the line, where it starts again
            path = lane.side[p.i] + (lane.side[j] - lane.side[p.i]) * u;
            part = 1 - tkEase((Math.abs(path) - 4) / (TK_CLEAR - 4));
          }
        return {s: s, d: c.side, part: part * (c.free === undefined ? 1 : c.free), path: path, bend: bend, fixed: c.fixed, car: c, rank: c.fixed ? c.side : c.side < 0 ? -10 - c.line : 10 + c.line};
      }).sort(function (p, q) { return p.rank - q.rank; });
      tkSpread(world, spread);
      spread.forEach(function (o) { o.car.side = o.d; });
      return cars.map(function (c) {
        var p = tkPose(world, c.m, c.side, c.back, c.box || (lane && lane.box));
        if (c.n !== undefined) livery.dress(p, c.n);
        p.clock = c.clock === undefined ? T : c.clock; p.boxS = c.box || (lane && lane.box); p.pitSide = lane ? lane.boxSide : 1;
        p.tyre = c.tyre; p.label = c.label; p.ride = "car" + c.n; p.lapNow = c.lapNow;
        return p;
      });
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
        ctx.beginPath(); ctx.arc(X(c.x), Z(c.z), size * (c.main || c.led ? 0.95 : 0.55), 0, 7);
        ctx.fillStyle = rgb(c.dot); ctx.fill();
        ctx.strokeStyle = c.main || c.led ? "#fff" : "#222"; ctx.lineWidth = size * 0.2; ctx.stroke();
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
        "Lap " + row.lap + " of " + run.drv.laps + (p.lane ? ", in the pit lane" : ""),
        row.compound + ", " + plural(row.age, "lap") + " old", "This lap: " + row.time.toFixed(2) + " s"];
      if (row.worn !== undefined) rows.push("Tyre wear costs " + row.worn.toFixed(2) + " s");      // a wet race has no wear
      while (node.childNodes.length > rows.length) node.removeChild(node.lastChild);
      while (node.childNodes.length < rows.length) node.appendChild(el(node.childNodes.length ? "div" : "b", node.childNodes.length === 1 ? "kmh" : null));
      rows.forEach(function (t, i) { if (node.childNodes[i].textContent !== t) node.childNodes[i].textContent = t; });
      node.childNodes[3].style.color = rgb((TYRES[row.compound] || GREY).map(function (v) { return 0.35 + 0.65 * v; }));
    }
    // Follow: the other drivers, those that went furthest and fastest first; the two strategies' driver is not one of them
    function riders() {
      var group = $("tk-riders"), menu = $("tk-follow"), was = menu.value; clear(group);
      var drove = run.others.runs.map(function (r) { return r.g; }).filter(function (g, i, all) { return all.indexOf(g) === i; });
      drove.sort(function (g, h) { return h.cross.length - g.cross.length || g.cross[g.cross.length - 1] - h.cross[h.cross.length - 1]; }).forEach(function (g) {
        var o = el("option", null, g.code); o.value = "car" + g.n; group.appendChild(o);
      });
      group.hidden = !drove.length;      // (a race with no traffic data: no empty "Another car" heading)
      menu.value = was;
      if (menu.value !== was || !menu.value) menu.value = "mine";
    }
    function ride(who) { $("tk-follow").value = who; $("tk-follow").dispatchEvent(new window.Event("change", {bubbles: true})); }
    // the two buttons under the picture: who is nearest on the road to the car followed
    function nearby(cars, me) {
      var asked = $("tk-follow").value, name = /^car/.test(asked) && me.ride !== asked ? $("tk-follow").selectedOptions[0].textContent : "";
      var says = name ? name + " is not on the track now, so this is your car. Nearest on the road" : "Nearest on the road";
      if ($("tk-says").textContent !== says) $("tk-says").textContent = says;
      var row = $("tk-near"), on = $("tk-field").checked && cars.length > 2, two = on ? tkNeighbours(cars, me, line.length) : {};
      row.hidden = !on;
      ["ahead", "behind"].forEach(function (side) {
        var b = $("tk-" + side), q = two[side], step = q && q.gap < 100 ? 5 : 10;
        var text = q ? q.car.label + ", " + Math.max(step, Math.round(q.gap / step) * step) + " m " + side : "Nobody " + side;
        b.disabled = !q; b.ride = q ? q.car.ride : null;
        if (b.textContent !== text) b.textContent = text;
      });
    }
    function draw() {
      queued = false;
      if (!run || box.clientWidth === 0) return;
      var size = fit(), s = size.r, a = tkWhere(run.mine, T), b = tkWhere(run.real, T), view = $("tk-view").value, follow = $("tk-follow").value;
      var cars = places(a, b), A = cars[cars.length - 1], R = cars[cars.length - 2];
      livery.dress(A, run.drv.n, "mine"); livery.dress(R, run.drv.n, "real"); A.main = R.main = true; A.ride = "mine"; R.ride = "real"; A.label = "Yours"; R.label = "Real";
      // the car the camera follows; another driver's that is out of the race, or not shown, gives way to yours
      var lead = A;
      cars.forEach(function (c) { if (follow === c.ride) lead = c; });
      nearby(cars, lead); lead.led = true;
      A.tyre = TYRES[a.row.compound] || GREY; R.tyre = TYRES[b.row.compound] || GREY;
      card($("tk-mine"), "Your strategy", a, A); card($("tk-real"), "Real strategy", b, R);
      var gap = tkGap(run.mine, run.real, T), text = Math.abs(gap) < 0.05 ? "Level" : "Yours " + Math.abs(gap).toFixed(1) + " s " + (gap > 0 ? "behind" : "ahead");
      $("tk-gap").textContent = text;
      ctx.clearRect(0, 0, size.w, size.h);
      if (view === "map" || !paint) {
        ctx.fillStyle = "#161b22"; ctx.fillRect(0, 0, size.w, size.h);
        if (mini) drawMap(130 * s, 15 * s, size.w - 260 * s, size.h - 30 * s, 5 * s, cars, false);
        else drawMap(30 * s, 140 * s, size.w - 80 * s, size.h - 165 * s, 6 * s, cars, true);
        if (waiting && view !== "map" && !mini) { ctx.font = 13 * s + "px system-ui, sans-serif"; ctx.textAlign = "center"; ctx.fillStyle = "#b9bdc4"; ctx.fillText("Loading the 3D view", size.w / 2, size.h - 14 * s); }
      } else {
        var lamps = {signal_red: 0.1, exit_red: 0.1}, props = run.pit.concat(crews(cars));
        for (var k = 1; k < 6; k++) lamps["start_" + k] = T > 0 ? 0.03 : 1;       // five red lights until the race is on
        var half = Math.floor(size.w / 2), panes = follow === "both" ? [[A, 0, half], [R, half, size.w - half]] : [[lead, 0, size.w]];
        panes.forEach(function (q) {
          var cam = tkCamera(q[0], view, q[2] > 1.3 * size.h, cams, paint.eye), r = [q[1], 0, q[2], size.h]; cam.still = view === "tv"; cam.lamps = lamps; cam.props = props; cam.t = scene;
          // a wet race: how hard it rains and how wet the road looks where the car followed is in its race
          if (D.wet) { cam.rain = tkWetAt(D.wet.rain, q[0].lapNow); cam.wet = tkWetAt(D.wet.wet, q[0].lapNow); }
          var m = paint(r, cam, cars, q[0], playing, window.performance.now());
          tags(m, r, cars.filter(function (c) { return c !== q[0] || (view !== "chase" && view !== "onboard"); }), cam, s);
        });
        if (follow === "both") { ctx.fillStyle = "#10141a"; ctx.fillRect(half - s, 0, 2 * s, size.h); }
        // the small map, on the side away from the other car
        if (!mini) {
          var mw = Math.min(190 * s, size.w * 0.34), mx = lead !== R && follow !== "both" || size.w < 600 * s ? size.w - mw - 14 * s : 14 * s;
          ctx.fillStyle = "rgba(10,10,11,0.72)"; ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(mx, size.h - 144 * s, mw, 130 * s, 10 * s); else ctx.rect(mx, size.h - 144 * s, mw, 130 * s);
            ctx.fill();
          drawMap(mx + 12 * s, size.h - 132 * s, mw - 24 * s, 106 * s, 3.6 * s, cars, false);
        }
      }
      if (paint && !drawn) { drawn = true; box.setAttribute("data-ready", "1"); }
      bar.value = String(T);
      bar.setAttribute("aria-valuetext", "Lap " + a.row.lap + ", " + text);
      stripNow();
    }
    function ask() { if (!queued) { queued = true; window.requestAnimationFrame(draw); } }
    var ticking = 0;                           // the picture that is asked for: never two at once
    function tick(now) {
      ticking = 0;
      if (!playing) return;
      var dt = Math.max(0, Math.min(0.1, (now - last) / 1000));
      T = Math.min(end, T + dt * Number($("tk-speed").value)); scene += dt; last = now;
      draw();
      if (T >= end) setPlaying(false); else if (playing && !ticking) ticking = window.requestAnimationFrame(tick);
    }
    function setPlaying(on) {
      if (on === playing) return;
      playing = on; play.textContent = on ? "Pause" : "Play";
      dock();
      if (on) { if (T >= end) scene = T = 0; last = window.performance.now(); if (!ticking) ticking = window.requestAnimationFrame(tick); }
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
        b.addEventListener("click", function () { scene = T = Math.max(0, Math.min(end, t)); ask(); setPlaying(true); });
        row.appendChild(b);
      }
      function stops(r, name) {          // a few seconds before the car turns into the pit lane
        r.rows.forEach(function (x, i) {
          var t = tkTurnIn(world, r, i);
          if (x.inLoss) add(name + " stop, lap " + x.lap, (t === null ? r.starts[i] + x.time - x.inLoss - x.base * (TK.pit ? 1 - TK.pit.entry : 0) : t) - 4);
        });
      }
      add("Start", 0); stops(run.mine, "Your"); stops(run.real, "Real");
      run.mine.rows.forEach(function (x, i) { if (x.hold > 0) add("Red flag, lap " + x.lap, run.mine.starts[i] + x.time - x.hold - 25); });
      add("Finish", Math.min(run.mine.total, run.real.total) - 10);
    }
    play.addEventListener("click", function () { setPlaying(!playing); });
    $("tk-back").addEventListener("click", function () { setPlaying(false); });
    bar.addEventListener("input", function () { scene = T = Number(bar.value); ask(); });
    ["tk-view", "tk-follow", "tk-field"].forEach(function (id) { $(id).addEventListener("change", ask); });
    ["tk-ahead", "tk-behind"].forEach(function (id) { $(id).addEventListener("click", function () { if (this.ride) ride(this.ride); }); });
    // riding with another driver needs the other cars, and without them the camera goes back to yours
    $("tk-field").addEventListener("change", function () { if (!this.checked && /^car/.test($("tk-follow").value)) $("tk-follow").value = "mine"; });
    $("tk-follow").addEventListener("change", function () { if (/^car/.test(this.value)) $("tk-field").checked = true; });
    window.addEventListener("resize", ask);
    tk = {
      show: function (r) {
        var old = run, w = old ? tkWhere(old.mine, T) : null;
        run = {drv: r.drv, mine: tkRun(r.mine), real: tkRun(r.real)};
        run.bays = bays(); run.others = others(); run.pit = teamParts(); riders();
        end = Math.max(run.mine.total, run.real.total) + 2; bar.max = String(end);
        if (!old || old.drv !== r.drv) { scene = T = 0; setPlaying(false); }
        else if (w.i < run.mine.rows.length) scene = T = Math.min(end, tkWhen(run.mine, w.i, w.f));     // your car stays where it was
        $("tk").hidden = false; jumps(); ask();
      },
      hide: function () { setPlaying(false); },
      lap: function () { if (!run) return null; var w = tkWhere(run.mine, T); return w.row.lap - 1 + (w.done ? 1 : w.f); },      // laps done, with the part of this one
      goTo: function (lap) {
        var i = Math.max(0, Math.min(run.mine.rows.length - 1, Math.floor(lap - run.mine.rows[0].lap + 1)));
        scene = T = Math.min(end, tkWhen(run.mine, i, Math.max(0, Math.min(1, lap - run.mine.rows[i].lap + 1)))); ask();
      },
      at: function (t) { setPlaying(false); scene = T = Math.max(0, Math.min(end, t)); draw(); }
    };
  }
  function tkChanged() { if (tk && lastRun) { tk.show(lastRun); drawStrip(); } }
  function tkHide() { if (tk) tk.hide(); }
"""

TRACK_JS = (_TRACK_JS.replace("/*GL*/\n", GL_JS.lstrip("\n"))
            .replace("/*LIVERY*/\n", LIVERY_JS.lstrip("\n")))
