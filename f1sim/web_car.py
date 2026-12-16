"""The car and the shaders of the page's 3D track view (f1sim.web_track).

A generic open-wheel car, made here from curves: no team's car, colours or
logos. Everything is built in the browser when the page opens:

- bodies are cross-sections joined along the car, with smooth normals;
- soft shading where parts are close together is worked out once, by looking
  for nearby parts in a 4 cm grid (tkBake), as is the soft shadow below;
- the paint reflects a simple sky and ground, so it reads as lacquer.
"""

from __future__ import annotations

CAR_JS = r"""
  // ---- shapes: each corner is place, normal, colour, paint (a kind of surface) and how open
  // it is to the sky. Kinds: 0 plain, 1 car paint, 2 tyre colour, 3 carbon, 4 rubber, 5 metal,
  // 6 a light, 7 gloss in its own colour, 8 road, 9 grass, 10 sky
  var TK_SIZE = 11;
  function tkMesh() {
    var v = [];
    function put(p, n, col, paint) { v.push(p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2], paint || col.kind || 0, 1); }
    function tri(a, b, c, col, paint) {
      var ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], wx = c[0] - a[0], wy = c[1] - a[1], wz = c[2] - a[2];
      var n = tkUnit([uy * wz - uz * wy, uz * wx - ux * wz, ux * wy - uy * wx]);
      put(a, n, col, paint); put(b, n, col, paint); put(c, n, col, paint);
    }
    function quad(a, b, c, d, col, paint) { tri(a, b, c, col, paint); tri(a, c, d, col, paint); }
    // rings of points joined into a smooth skin; look(ring, point) gives [colour, kind] or is one
    function skin(rings, look, caps) {
      var R = rings.length, P = rings[0].length, N = [], mid = [], i, j, k;
      for (i = 0; i < R; i++) {
        var c = [0, 0, 0]; N.push([]);
        for (j = 0; j < P; j++) { for (k = 0; k < 3; k++) c[k] += rings[i][j][k] / P; N[i].push([0, 0, 0]); }
        mid.push(c);
      }
      var out = 0;
      for (i = 0; i < R - 1; i++) for (j = 0; j < P; j++) {
        var j1 = (j + 1) % P, a = rings[i][j], b = rings[i][j1], d = rings[i + 1][j], e = rings[i + 1][j1];
        var u = [e[0] - a[0], e[1] - a[1], e[2] - a[2]], w = [d[0] - b[0], d[1] - b[1], d[2] - b[2]];
        var n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
        for (k = 0; k < 3; k++) {
          N[i][j][k] += n[k]; N[i][j1][k] += n[k]; N[i + 1][j][k] += n[k]; N[i + 1][j1][k] += n[k];
          out += n[k] * (a[k] + e[k] - mid[i][k] - mid[i + 1][k]);
        }
      }
      var s = out < 0 ? -1 : 1;
      for (i = 0; i < R; i++) for (j = 0; j < P; j++) N[i][j] = tkUnit([N[i][j][0] * s, N[i][j][1] * s, N[i][j][2] * s]);
      function at(i, j) { return typeof look === "function" ? look(i, j) : look; }
      for (i = 0; i < R - 1; i++) for (j = 0; j < P; j++) {
        var q = (j + 1) % P, l = at(i, j);
        [[i, j], [i, q], [i + 1, q], [i, j], [i + 1, q], [i + 1, j]].forEach(function (c) { put(rings[c[0]][c[1]], N[c[0]][c[1]], l[0], l[1]); });
      }
      (caps || []).forEach(function (cap, end) {
        if (!cap) return;
        var r = end ? R - 1 : 0, o = mid[r], away = mid[end ? R - 2 : 1], n = tkUnit([o[0] - away[0], o[1] - away[1], o[2] - away[2]]);
        for (var j = 0; j < P; j++) { put(o, n, cap[0], cap[1]); put(rings[r][j], n, cap[0], cap[1]); put(rings[r][(j + 1) % P], n, cap[0], cap[1]); }
      });
    }
    return {v: v, tri: tri, quad: quad, skin: skin};
  }
  // rows of numbers, with smooth steps in between
  function tkBetween(rows, steps) {
    var out = [], n = rows.length;
    for (var i = 0; i < n - 1; i++) for (var s = 0; s < steps; s++) out.push(rows[i].map(function (x, c) {
      return tkCurve(rows.map(function (r) { return r[c]; }), i, s / steps, false);
    }));
    out.push(rows[n - 1]);
    return out;
  }
  function tkTube(m, path, rx, ry, look, steps, sides) {        // round bars: rx across, ry up
    var pts = tkBetween(path, steps || 1), rings = pts.map(function (p, i) {
      var a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)], f = tkUnit([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
      var r = tkUnit(Math.abs(f[1]) > 0.95 ? [1, 0, 0] : [f[2], 0, -f[0]]), u = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]], ring = [];
      for (var k = 0; k < (sides || 6); k++) {
        var t = k / (sides || 6) * 6.28319, x = Math.cos(t) * rx, y = Math.sin(t) * ry;
        ring.push([p[0] + r[0] * x + u[0] * y, p[1] + r[1] * x + u[1] * y, p[2] + r[2] * x + u[2] * y]);
      }
      return ring;
    });
    m.skin(rings, look, [look, look]);
  }
  // fine: true for the cars near the camera, false for the ones far away
  function tkCarMesh(fine) {
    var m = tkMesh(), P = fine ? 28 : 12, K = fine ? 5 : 2;
    var W = [1, 1, 1], paint = [W, 1], carbon = [[0.018, 0.019, 0.021], 3], hole = [[0.006, 0.006, 0.007], 0], steel = [[0.5, 0.5, 0.52], 5], bar = [[0.03, 0.03, 0.034], 3];
    // a body: rows of [z, middle x, half width, bottom, top, squareness, pinch at the top, pinch at the bottom]
    function body(rows, look, caps, flip) {
      m.skin(tkBetween(rows, K).map(function (r) {
        var ring = [], h = (r[4] - r[3]) / 2, y = (r[4] + r[3]) / 2, e = 2 / r[5];
        for (var k = 0; k < P; k++) {
          var t = (k + 0.5) / P * 6.28319, c = Math.cos(t), s = Math.sin(t), up = (s < 0 ? -1 : 1) * Math.pow(Math.abs(s), e);
          var x = (c < 0 ? -1 : 1) * Math.pow(Math.abs(c), e) * r[2] * (1 - (up > 0 ? r[6] : r[7]) * Math.abs(up));
          ring.push([(r[1] + x) * (flip || 1), y + h * up, r[0]]);
        }
        return ring;
      }), look, caps);
    }
    body([[2.76, 0, 0.07, 0.19, 0.235, 2.6, 0, 0], [2.7, 0, 0.115, 0.175, 0.262, 2.8, 0.05, 0], [2.4, 0, 0.135, 0.18, 0.335, 3, 0.1, 0.12], [1.9, 0, 0.155, 0.2, 0.44, 3.4, 0.14, 0.25],
      [1.4, 0, 0.19, 0.19, 0.54, 3.8, 0.16, 0.35], [0.95, 0, 0.24, 0.15, 0.615, 4.2, 0.18, 0.35], [0.6, 0, 0.295, 0.11, 0.65, 4.4, 0.22, 0.25], [0.1, 0, 0.34, 0.1, 0.655, 4.4, 0.24, 0.1],
      [-0.35, 0, 0.34, 0.1, 0.66, 4, 0.28, 0.1], [-0.9, 0, 0.26, 0.11, 0.56, 3, 0.3, 0.1]], paint, [paint, null]);
    body([[-0.33, 0, 0.105, 0.7, 0.945, 2.6, 0.15, 0.1], [-0.37, 0, 0.125, 0.66, 0.97, 2.6, 0.18, 0], [-0.6, 0, 0.17, 0.5, 0.975, 2.4, 0.3, 0], [-0.95, 0, 0.215, 0.3, 0.925, 2.2, 0.45, 0],
      [-1.35, 0, 0.2, 0.2, 0.79, 2.2, 0.5, 0], [-1.75, 0, 0.14, 0.2, 0.61, 2.2, 0.45, 0], [-2.12, 0, 0.075, 0.24, 0.45, 2.2, 0.3, 0]], paint, [hole, hole]);      // engine cover and air intake
    function plate(x0, x1, pts, look) {          // a flat sheet standing along the car: pts are [z, y]
      m.skin([x0, x1].map(function (x) { return pts.map(function (p) { return [x, p[1], p[0]]; }); }), look, [look, look]);
    }
    plate(-0.006, 0.006, [[-0.75, 0.93], [-1.0, 0.95], [-1.5, 0.93], [-1.98, 0.85], [-2.02, 0.7], [-1.85, 0.56], [-1.4, 0.74]], paint);                         // fin
    // the floor: [z, half width], a thin sheet with a lip, and the ramp at the back
    var plan = tkBetween([[0.98, 0.3], [0.8, 0.52], [0.5, 0.68], [0, 0.745], [-0.6, 0.76], [-1.15, 0.74], [-1.36, 0.6], [-1.75, 0.5], [-2.0, 0.49]], K);
    m.skin(plan.map(function (p) { return [[-p[1], 0.085, p[0]], [-p[1] + 0.04, 0.05, p[0]], [p[1] - 0.04, 0.05, p[0]], [p[1], 0.085, p[0]], [p[1] - 0.03, 0.095, p[0]], [0.25, 0.14, p[0]], [-0.25, 0.14, p[0]], [-p[1] + 0.03, 0.095, p[0]]]; }), carbon, [carbon, carbon]);
    m.skin([[-1.6, 0.06, 0.12], [-1.95, 0.13, 0.2], [-2.3, 0.27, 0.3]].map(function (r) { return [[-0.47, r[1], r[0]], [0.47, r[1], r[0]], [0.47, r[2], r[0]], [-0.47, r[2], r[0]]]; }), carbon, [null, carbon]);
    [-0.46, -0.23, 0, 0.23, 0.46].forEach(function (x) { plate(x - 0.006, x + 0.006, [[-1.65, 0.05], [-2.3, 0.1], [-2.32, 0.29], [-1.9, 0.15]], carbon); });
    // a wing: stations of [x, front z, front y, chord, tilt, thickness]
    function wing(rows, look) {
      var n = fine ? 7 : 3;
      m.skin(tkBetween(rows, fine ? 4 : 1).map(function (r) {
        var ring = [], c = Math.cos(r[4]), s = Math.sin(r[4]);
        for (var k = 0; k < 2 * n; k++) {
          var u = k <= n ? k / n : 2 - k / n, t = r[5] * 2.6 * (Math.sqrt(u) * 0.6 - 0.2 * u - 0.4 * u * u) * (k <= n ? 1 : -0.35) - Math.sin(u * 3.1416) * r[3] * 0.07;
          ring.push([r[0], r[2] + u * r[3] * s + t * c, r[1] - u * r[3] * c + t * s]);
        }
        return ring;
      }), look, [look, look]);
    }
    wing([[-0.93, 2.6, 0.085, 0.2, 0.06, 0.022], [-0.6, 2.72, 0.08, 0.22, 0.08, 0.024], [-0.25, 2.82, 0.1, 0.2, 0.06, 0.024], [0, 2.84, 0.115, 0.19, 0.04, 0.024], [0.25, 2.82, 0.1, 0.2, 0.06, 0.024], [0.6, 2.72, 0.08, 0.22, 0.08, 0.024], [0.93, 2.6, 0.085, 0.2, 0.06, 0.022]], carbon);
    [-1, 1].forEach(function (s) {
      function X(rows) { return rows.map(function (r) { return [r[0] * s].concat(r.slice(1)); }); }
      [[0, 0.16, carbon], [1, 0.14, paint], [2, 0.12, paint]].forEach(function (e) {        // the flaps of the front wing
        var k = e[0];
        wing(X([[0.075, 2.66 - 0.1 * k, 0.155 + 0.05 * k, e[1] * 0.8, 0.2 + 0.1 * k, 0.016], [0.4, 2.58 - 0.115 * k, 0.125 + 0.052 * k, e[1], 0.3 + 0.13 * k, 0.016], [0.92, 2.44 - 0.1 * k, 0.115 + 0.045 * k, e[1] * 0.85, 0.24 + 0.1 * k, 0.014]]), e[2]);
      });
      plate(s * 0.925, s * 0.94, [[2.66, 0.055], [2.64, 0.12], [2.5, 0.235], [2.3, 0.3], [2.12, 0.31], [2.1, 0.2], [2.16, 0.055]], paint);
      body([[0.5, 0.53, 0.185, 0.46, 0.59, 4.2, 0.02, 0.12], [0.47, 0.53, 0.21, 0.435, 0.612, 4.6, 0.02, 0.2], [0.3, 0.525, 0.232, 0.37, 0.625, 4.6, 0.04, 0.35], [0, 0.515, 0.245, 0.25, 0.622, 4.2, 0.05, 0.5],
        [-0.4, 0.48, 0.245, 0.14, 0.585, 3.8, 0.08, 0.4], [-0.8, 0.41, 0.225, 0.11, 0.505, 3.4, 0.12, 0.25], [-1.2, 0.31, 0.185, 0.11, 0.4, 3, 0.18, 0.1], [-1.65, 0.2, 0.12, 0.12, 0.31, 2.6, 0.2, 0], [-2.0, 0.12, 0.06, 0.14, 0.25, 2.2, 0, 0]], paint, [hole, hole], s);      // sidepod
      [0.4, 0.5, 0.6].forEach(function (x, k) { plate(s * x, s * (x + 0.01), [[1.02 - k * 0.1, 0.05], [0.98 - k * 0.1, 0.24], [0.62 - k * 0.08, 0.2], [0.5 - k * 0.08, 0.05]], carbon); });   // floor fences
      // rear wing: sides, then the bars and cooling scoops by the wheels
      plate(s * 0.475, s * 0.488, [[-2.08, 0.42], [-2.1, 0.8], [-2.16, 0.885], [-2.26, 0.925], [-2.56, 0.93], [-2.6, 0.88], [-2.58, 0.62], [-2.48, 0.44], [-2.3, 0.34]], paint);
      tkTube(m, X([[0.07, 0.42, -2.0], [0.08, 0.7, -2.08], [0.09, 0.875, -2.2], [0.09, 0.875, -2.3]]), 0.008, 0.035, bar, K);
      tkTube(m, X([[0, 0.905, 0.4], [0.11, 0.915, 0.35], [0.215, 0.915, 0.17], [0.262, 0.9, -0.06], [0.245, 0.83, -0.28], [0.19, 0.74, -0.42]]), 0.024, 0.02, bar, K, fine ? 10 : 5);     // halo
      tkTube(m, X([[0.29, 0.62, 0.52], [0.45, 0.71, 0.5]]), 0.016, 0.006, bar);
      body([[0.55, 0.52, 0.06, 0.685, 0.755, 3, 0, 0], [0.53, 0.52, 0.085, 0.67, 0.775, 3, 0, 0], [0.46, 0.52, 0.09, 0.668, 0.777, 3, 0, 0]], paint, [paint, [[0.35, 0.4, 0.45], 5]], s);     // mirror
      [[[0.15, 0.49, 1.98], [0.72, 0.5, 1.78]], [[0.19, 0.52, 1.42], [0.72, 0.5, 1.74]], [[0.13, 0.215, 1.98], [0.72, 0.2, 1.8]], [[0.17, 0.2, 1.38], [0.72, 0.2, 1.72]], [[0.16, 0.5, 1.7], [0.69, 0.24, 1.76]], [[0.14, 0.4, 2.02], [0.7, 0.39, 1.94]],
        [[0.17, 0.46, -1.3], [0.68, 0.5, -1.7]], [[0.1, 0.43, -1.98], [0.68, 0.5, -1.8]], [[0.15, 0.2, -1.3], [0.68, 0.2, -1.7]], [[0.1, 0.2, -2.0], [0.68, 0.2, -1.8]], [[0.13, 0.3, -1.75], [0.7, 0.36, -1.75]]].forEach(function (b) { tkTube(m, X(b), 0.026, 0.009, bar); });
      [[1.75, 0.61], [-1.75, 0.53]].forEach(function (w) {
        var ring = [0, 0.04].map(function (x) { var o = []; for (var k = 0; k < 14; k++) { var t = k / 14 * 6.28319; o.push([s * (w[1] + x), 0.36 + 0.235 * Math.sin(t), w[0] + 0.235 * Math.cos(t)]); } return o; });
        m.skin(ring, carbon, [carbon, carbon]);
      });
    });
    tkTube(m, [[0, 0.63, 0.62], [0, 0.76, 0.52], [0, 0.905, 0.4]], 0.016, 0.03, bar, K, 8);
    wing([[-0.475, -2.16, 0.82, 0.26, 0.1, 0.03], [-0.25, -2.13, 0.8, 0.29, 0.14, 0.034], [0.25, -2.13, 0.8, 0.29, 0.14, 0.034], [0.475, -2.16, 0.82, 0.26, 0.1, 0.03]], carbon);      // rear wing
    wing([[-0.475, -2.4, 0.845, 0.17, 0.5, 0.018], [0.475, -2.4, 0.845, 0.17, 0.5, 0.018]], paint);
    wing([[-0.475, -2.16, 0.4, 0.17, 0.3, 0.02], [0, -2.13, 0.42, 0.18, 0.34, 0.02], [0.475, -2.16, 0.4, 0.17, 0.3, 0.02]], carbon);
    body([[-2.1, 0, 0.05, 0.25, 0.36, 4, 0, 0], [-2.38, 0, 0.032, 0.275, 0.355, 5, 0, 0]], carbon, [null, [[0.85, 0.05, 0.04], 6]]);
    // the opening, its padding, the steering wheel and the driver
    body([[0.5, 0, 0.1, 0.6, 0.664, 2.2, 0, 0], [0.38, 0, 0.185, 0.6, 0.67, 2.2, 0, 0], [0.1, 0, 0.225, 0.6, 0.674, 2.2, 0, 0], [-0.22, 0, 0.21, 0.6, 0.676, 2.2, 0, 0], [-0.34, 0, 0.16, 0.6, 0.67, 2.2, 0, 0]], hole, [hole, hole]);
    [-1, 1].forEach(function (s) { tkTube(m, [[s * 0.165, 0.69, 0.26], [s * 0.21, 0.7, 0.05], [s * 0.2, 0.72, -0.18], [s * 0.1, 0.73, -0.31]], 0.045, 0.045, [[0.05, 0.05, 0.055], 0], K, fine ? 8 : 5); });
    tkTube(m, [[-0.13, 0.675, 0.3], [0, 0.69, 0.32], [0.13, 0.675, 0.3]], 0.012, 0.035, bar, 2);
    body([[0.14, 0, 0.03, 0.72, 0.8, 2, 0, 0], [0.125, 0, 0.075, 0.685, 0.84, 2, 0, 0], [0.07, 0, 0.11, 0.65, 0.875, 2, 0, 0], [-0.01, 0, 0.126, 0.63, 0.892, 2, 0, 0], [-0.09, 0, 0.115, 0.64, 0.88, 2, 0, 0], [-0.15, 0, 0.075, 0.68, 0.835, 2, 0, 0], [-0.17, 0, 0.02, 0.73, 0.79, 2, 0, 0]],
      function (i, j) { var up = Math.sin((j + 0.5) / P * 6.28319); return i < 3.2 * K && up > -0.15 && up < 0.62 ? [[0.02, 0.022, 0.03], 7] : up > 0.8 ? paint : [[0.8, 0.8, 0.78], 7]; }, [[[0.02, 0.022, 0.03], 7], [W, 7]]);
    body([[-0.36, 0, 0.018, 0.965, 1.02, 3, 0, 0], [-0.5, 0, 0.018, 0.965, 1.015, 3, 0, 0]], carbon, [carbon, carbon]);
    return m.v;
  }
  function tkWheelMesh(fine) {       // radius 1, x from -0.5 to 0.5; scaled for front and rear
    var m = tkMesh(), n = fine ? 48 : 16, rubber = [[0.013, 0.013, 0.014], 4], band = [[1, 1, 1], 2], rim = [[0.16, 0.16, 0.17], 5], cover = [[0.035, 0.036, 0.04], 3], nut = [[0.55, 0.55, 0.57], 5];
    // [x, radius] from the middle of one side, over the tread, to the middle of the other
    var half = [[0.3, 0.001], [0.3, 0.1, nut], [0.36, 0.12, nut], [0.34, 0.16, cover], [0.4, 0.4, cover], [0.42, 0.6, cover], [0.455, 0.635, rim], [0.47, 0.665, rim], [0.49, 0.7, rubber], [0.505, 0.755, rubber], [0.508, 0.765, rubber], [0.508, 0.815, band], [0.505, 0.825, rubber], [0.49, 0.9, rubber], [0.45, 0.962, rubber], [0.38, 0.99, rubber], [0.25, 1, rubber], [0, 1.003, rubber]];
    var rows = half.map(function (p) { return [p[0], p[1], p[2]]; });
    for (var i = half.length - 1; i > 0; i--) rows.push([-half[i - 1][0], half[i - 1][1], half[i][2]]);
    m.skin(rows.map(function (p) {
      var ring = [];
      for (var k = 0; k < n; k++) { var t = k / n * 6.28319; ring.push([p[0], p[1] * Math.cos(t), p[1] * Math.sin(t)]); }
      return ring;
    }), function (i, j) {
      var l = rows[i + 1][2], part = j / n;
      if (l === band) return part % 0.5 < 0.34 ? band : rubber;             // two broken bands of the tyre's colour
      if (l === cover && i % 34 > 3 && Math.floor(part * 10 + 0.001) % 2) return [[0.09, 0.092, 0.1], 3];
      return l;
    });
    return m.v;
  }
  // How open each corner is to the sky: short rays through a 4 cm grid of the car's parts.
  // Returns the soft shadow on the ground as its own small mesh.
  function tkBake(car, wheels) {
    var C = 0.04, nx = 60, ny = 30, nz = 150, grid = new Uint8Array(nx * ny * nz), rays = [], i, k;
    function cell(x, y, z) {
      var a = Math.floor(x / C) + nx / 2, b = Math.floor(y / C), c = Math.floor(z / C) + nz / 2;
      return a < 0 || b < 0 || c < 0 || a >= nx || b >= ny || c >= nz ? -1 : (c * ny + b) * nx + a;
    }
    for (i = 0; i < car.length; i += 3 * TK_SIZE) {
      var a = car.slice(i, i + 3), b = car.slice(i + TK_SIZE, i + TK_SIZE + 3), c = car.slice(i + 2 * TK_SIZE, i + 2 * TK_SIZE + 3);
      var long = Math.max(tkFar(tkFar(a[0] - b[0], a[1] - b[1]), a[2] - b[2]), tkFar(tkFar(a[0] - c[0], a[1] - c[1]), a[2] - c[2])), n = Math.min(60, Math.ceil(long / 0.03));
      for (var u = 0; u <= n; u++) for (var w = 0; w <= n - u; w++) {
        var p = [0, 1, 2].map(function (d) { return a[d] + (b[d] - a[d]) * u / n + (c[d] - a[d]) * w / n; }), q = cell(p[0], p[1], p[2]);
        if (q >= 0) grid[q] = 1;
      }
    }
    wheels.forEach(function (w) {
      for (var x = -0.5; x <= 0.5; x += 0.1) for (var y = -0.35; y <= 0.35; y += 0.035) for (var z = -0.35; z <= 0.35; z += 0.035)
        if (y * y + z * z < 0.122) { var q = cell(w[0] + x * w[2], 0.36 + y, w[1] + z); if (q >= 0) grid[q] = 2; }
    });
    for (k = 0; k < 32; k++) { var up = 1 - 2 * (k + 0.5) / 32, r = Math.sqrt(1 - up * up), t = k * 2.39996; rays.push([r * Math.cos(t), up, r * Math.sin(t)]); }
    function open(x, y, z, N) {
      var sum = 0, got = 0;
      rays.forEach(function (d) {
        var dot = d[0] * N[0] + d[1] * N[1] + d[2] * N[2];
        if (dot < 0.1) return;
        sum += dot;
        for (var s = 2; s < 20; s++) {
          var l = s * 0.045, py = y + d[1] * l + N[1] * 0.03, q = cell(x + d[0] * l + N[0] * 0.03, py, z + d[2] * l + N[2] * 0.03);
          if (py < 0 && y > 0.01) { got += dot * 0.45 * Math.min(1, l / 0.6); return; }        // the ground: light bounces off it
          if (q >= 0 && grid[q]) { got += dot * Math.min(0.75, l * l * 1.2); return; }
        }
        got += dot;
      });
      return sum ? got / sum : 1;
    }
    var seen = {};
    for (i = 0; i < car.length; i += TK_SIZE) {
      var key = [0, 1, 2, 3, 4, 5].map(function (d) { return Math.round(car[i + d] * 50); }).join();
      if (seen[key] === undefined) seen[key] = open(car[i], car[i + 1], car[i + 2], [car[i + 3], car[i + 4], car[i + 5]]);
      car[i + 10] = seen[key];
    }
    var g = [], gx = 24, gz = 52, dark = [];
    for (k = 0; k <= gz; k++) for (i = 0; i <= gx; i++) dark.push(1 - open((i / gx - 0.5) * 2.9, 0, (k / gz - 0.5) * 6.4, [0, 1, 0]));
    for (k = 0; k < gz; k++) for (i = 0; i < gx; i++) [[0, 0], [1, 0], [1, 1], [0, 0], [1, 1], [0, 1]].forEach(function (o) {
      var edge = i + o[0] === 0 || i + o[0] === gx || k + o[1] === 0 || k + o[1] === gz;
      g.push(((i + o[0]) / gx - 0.5) * 2.9, 0.02, ((k + o[1]) / gz - 0.5) * 6.4, 0, 1, 0, 0, 0, 0, 11, edge ? 0 : dark[(k + o[1]) * (gx + 1) + i + o[0]]);
    });
    return g;
  }

  var TK_VERTEX = "attribute vec3 p; attribute vec3 n; attribute vec4 c; attribute float o; uniform mat4 view, model; uniform float only;" +
    "varying vec3 W, N, Q, C; varying float K, O; void main() { vec4 w = model * vec4(p, 1.0); W = w.xyz; N = (model * vec4(n, 0.0)).xyz; Q = p; C = c.rgb; K = only > 0.5 ? only : c.a; O = o; gl_Position = view * w; }";
  // Plain surfaces (the land, barriers) are lit simply. The car's are lit in linear light: the
  // sun, a sky and ground that also show in the lacquer, then a soft film curve.
  var TK_FRAGMENT = "precision highp float; varying vec3 W, N, Q, C; varying float K, O; uniform vec3 eye, car, tyre, sky; uniform float fog, alpha;" +
    "const vec3 S = vec3(0.458, 0.814, 0.356);" +
    "float hash(vec2 p) { p = fract(p * vec2(0.1031, 0.1173)); p += dot(p, p.yx + 33.33); return fract((p.x + p.y) * p.x); }" +
    "float noise(vec2 p) { vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f); return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y); }" +
    "vec3 heaven(vec3 d) { float h = max(d.y, 0.0); vec3 c = mix(sky, vec3(0.23, 0.43, 0.72), pow(h, 0.55)); return c + vec3(1.0, 0.9, 0.7) * (0.25 * pow(max(dot(d, S), 0.0), 12.0)); }" +
    "vec3 around(vec3 d, float blur) { vec3 g = vec3(0.05, 0.052, 0.055), s = heaven(d); s *= s; float band = smoothstep(0.02, 0.1, d.y) * (1.0 - smoothstep(0.12, 0.3, d.y)) * (1.0 - blur);" +
    "return mix(mix(g, vec3(0.1, 0.14, 0.08), smoothstep(-0.25, 0.0, d.y)), s * (1.0 - 0.45 * band), smoothstep(-0.02 - blur, 0.03 + blur, d.y)); }" +
    "void main() { vec3 E = normalize(eye - W), n = normalize(N), col = C; float far = distance(W, eye), kind = floor(K + 0.5);" +
    "if (kind == 11.0) { gl_FragColor = vec4(0.0, 0.0, 0.0, alpha * min(0.85, O * 1.1)); return; }" +
    "if (kind == 12.0) { gl_FragColor = vec4(0.0, 0.0, 0.01, alpha); return; }" +
    "if (kind == 10.0) { vec3 d = -E; vec2 q = d.xz / (d.y + 0.12) * 1.6; float f = noise(q) * 0.5 + noise(q * 2.1 + 7.0) * 0.28 + noise(q * 4.3) * 0.14 + noise(q * 9.0) * 0.08;" +
    "float cloud = smoothstep(0.48, 0.8, f) * smoothstep(0.03, 0.25, d.y) * 0.75; gl_FragColor = vec4(mix(heaven(d), vec3(0.95, 0.96, 0.98), cloud), 1.0); return; }" +
    "if (kind < 0.5 && C.r + C.g + C.b > 0.2 || kind > 7.5) { if (dot(n, E) < 0.0) n = -n; float close = 1.0 - smoothstep(20.0, 160.0, far);" +
    "if (kind == 8.0) col *= 0.94 + 0.12 * noise(W.xz * 0.35) + close * 0.13 * (noise(W.xz * 14.0) + noise(W.xz * 33.0) - 1.0);" +
    "if (kind == 9.0) col *= 0.86 + 0.28 * noise(W.xz * 0.12) + close * (0.22 * noise(W.xz * 9.0) - 0.11);" +
    "col *= 0.5 + 0.18 * n.y + 0.5 * max(dot(n, S), 0.0); }" +
    "else { float gloss = 0.0, rough = 0.6, tight = 20.0, power = 0.15; vec3 b = C; float w = max(0.004, far * 0.0012);" +
    "if (kind == 1.0) { b = car; float d = Q.z + 1.25 * Q.y, nose = Q.z - 1.55 - 0.5 * abs(Q.x);" +            // the colours: dark tail and sides, two thin lines
    "float tail = 1.0 - smoothstep(-0.62 - w, -0.62 + w, d), line = smoothstep(-0.57 - w, -0.57 + w, d) * (1.0 - smoothstep(-0.5 - w, -0.5 + w, d));" +
    "float tip = smoothstep(0.0 - w, w, nose) * (1.0 - smoothstep(0.05 - w, 0.05 + w, nose)) * step(Q.z, 2.1); float low = 1.0 - smoothstep(0.2 - w, 0.2 + w, Q.y - 0.05 * Q.z);" +
    "float back = step(Q.z, -2.05); b = mix(b, vec3(0.03, 0.031, 0.035), max(tail * (1.0 - back), low * step(Q.z, 1.2))); b = mix(b, vec3(0.9), max(line, tip) * (1.0 - low)); float gap = min(abs(Q.z - 0.72 + 0.2 * Q.y), min(abs(Q.z + 1.38), abs(Q.z - 2.12))); b *= mix(1.0, 0.35 + 0.65 * smoothstep(0.003, 0.0075, gap), 1.0 - smoothstep(5.0, 12.0, far)); gloss = 1.0; rough = 0.0; tight = 420.0; power = 2.6; }" +
    "else if (kind == 2.0) { b = tyre; power = 0.05; }" +
    "else if (kind == 3.0) { float weave = step(0.5, fract((Q.x + Q.y + Q.z) * 45.0)) * (1.0 - smoothstep(3.0, 9.0, far)); b *= 0.85 + 0.4 * weave; gloss = 0.35; rough = 0.2; tight = 60.0; power = 0.22; }" +
    "else if (kind == 4.0) { b *= 1.0 + 0.5 * noise(Q.yz * 40.0) * (1.0 - smoothstep(4.0, 14.0, far)); gloss = 0.05; rough = 0.4; tight = 9.0; power = 0.035; }" +
    "else if (kind == 5.0) { gloss = 0.5; rough = 0.2; tight = 60.0; power = 0.9; }" +
    "else if (kind == 6.0) { gl_FragColor = vec4(C * 1.1, 1.0); return; }" +
    "else if (kind == 7.0) { gloss = 1.0; rough = 0.02; tight = 300.0; power = 2.0; }" +
    "if (kind < 3.0) b = pow(b, vec3(2.2));" +
    "if (dot(n, E) < 0.0) n = normalize(n - 1.02 * dot(n, E) * E);" +
    "float NS = max(dot(n, S), 0.0), shade = smoothstep(0.25, 0.75, O), open = O * O * 0.6 + O * 0.4; vec3 H = normalize(E + S), R = reflect(-E, n);" +
    "vec3 light = mix(vec3(0.16, 0.16, 0.15), vec3(0.5, 0.62, 0.8), n.y * 0.5 + 0.5) * open * 0.85 + vec3(2.6, 2.4, 2.1) * NS * shade;" +
    "float F = 0.045 + 0.955 * pow(1.0 - max(dot(n, E), 0.0), 5.0); if (kind == 5.0) F = 0.55;" +
    "vec3 c = b * light + around(R, rough) * F * gloss * mix(0.25, 1.0, open) * 1.5 + vec3(1.0, 0.95, 0.85) * power * pow(max(dot(n, H), 0.0), tight) * shade * step(0.0, dot(n, S));" +
    "if (kind == 1.0) c += b * 0.5 * pow(max(dot(n, H), 0.0), 18.0) * shade;" +
    "c *= 0.95; c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14); col = pow(clamp(c, 0.0, 1.0), vec3(0.4545)); }" +
    "gl_FragColor = vec4(mix(col, sky, 1.0 - exp(-far * fog)), alpha); }";
"""
