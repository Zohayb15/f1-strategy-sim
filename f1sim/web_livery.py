"""Team colours, race numbers and logos for the page's track view (f1sim.web_track).

The cars get their number, three-letter code and team from the race data (OpenF1).
The paints below are this project's own reading of each team's look of a season.

Logos are trademarks of their owners and are never part of this repository. If a
git-ignored folder ``logos/`` in the repo root has files for a team (``<key>.webp``,
``.png`` or ``.svg``, keys as in ``TEAMS``; ``<key>_word`` for a wide lettering), the
page builder embeds them in the page it writes. Without them the team's name is
written in plain letters, and everything else is the same.

Logo files are only ever shown as pictures (an <img> made from a data: address):
a browser runs no script and follows no link inside such a file, and the page's
Content-Security-Policy allows nothing from elsewhere.
"""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path

LOGO_FOLDER = Path(__file__).resolve().parent.parent / "logos"
LOGO_TYPES = {".webp": "image/webp", ".png": "image/png", ".svg": "image/svg+xml"}
MAX_LOGO = 120_000          # bytes; a larger file is left out (the page holds them all)

# key: (words that name the team, how its name is written on the car without a logo,
#       {first season: (main, second, accent, numbers, logo)}); the last season that has
# begun is used. Numbers and logo None: white or black, whichever is clearer (a logo in
# several colours then keeps its own). Order matters: "Racing Bulls" before "Red Bull".
TEAMS = {
    "racing_bulls": (("racing bulls", "visa cash app"), "RACING BULLS", {
        2023: ("e4e6ea", "1f3f9e", "c8202f", "1f3f9e", "1f3f9e")}),
    "rb": (("rb",), "RB", {
        2023: ("1c3fa0", "e2e5ea", "c8202f", None, None)}),
    "red_bull": (("red bull",), "RED BULL", {
        2023: ("1a2a55", "0c1226", "c4152f", None, "d9143c"),
        2026: ("18357a", "0d1a40", "c4152f", None, "e01b40")}),
    "ferrari": (("ferrari",), "FERRARI", {
        2023: ("b80d16", "121214", "e8c21a", None, None),
        2025: ("b00c17", "131316", "e6e4e0", None, None)}),
    "mercedes": (("mercedes",), "MERCEDES", {
        2023: ("141517", "1f2225", "12a594", None, None),
        2024: ("a3a9ad", "121315", "10a895", None, None)}),
    "mclaren": (("mclaren",), "MCLAREN", {
        2023: ("ee7a08", "1b1d20", "3fa0cf", "141517", "141517"),
        2024: ("ee7a08", "17191b", "33373b", "141517", "141517")}),
    "aston_martin": (("aston martin",), "ASTON MARTIN", {
        2023: ("0b4a3c", "06281f", "b9cf1c", None, None)}),
    "alpine": (("alpine",), "ALPINE", {
        2023: ("0f5fb4", "101318", "e57fb0", None, None)}),
    "williams": (("williams",), "WILLIAMS", {
        2023: ("0d2c66", "1566b8", "d8dde4", None, None),
        2025: ("123f9a", "0a1d48", "49a8e0", None, None)}),
    "haas": (("haas",), "HAAS", {
        2023: ("dcdcda", "151517", "c9142b", "151517", "d0112b")}),
    "alphatauri": (("alphatauri", "alpha tauri"), "ALPHATAURI", {
        2023: ("1b2f4d", "e0e3e7", "c02a35", None, None)}),
    "alfa_romeo": (("alfa romeo",), "ALFA ROMEO", {
        2023: ("7d0d1b", "141416", "e2dfda", None, None)}),
    "audi": (("audi",), "AUDI", {
        2023: ("8f8d8a", "141416", "d31a2a", "141416", "141416")}),
    "cadillac": (("cadillac",), "CADILLAC", {
        2023: ("17181a", "d4d5d6", "8c8f93", None, None)}),
    "sauber": (("sauber",), "KICK SAUBER", {
        2023: ("141618", "2fa82c", "2fa82c", "3fc43a", None),
        2025: ("2fa82c", "131517", "101214", "101214", "101214")}),
}


def team_key(name: str | None) -> str:
    """The key in ``TEAMS`` of a team as OpenF1 names it, or ""."""
    text = " ".join(str(name or "").lower().replace("-", " ").split())
    for key, (words, _, _) in TEAMS.items():
        if any(text == w or (len(w) > 2 and w in text) for w in words):
            return key
    return ""


def load_logos(keys, folder: Path = LOGO_FOLDER) -> dict[str, str]:
    """{name: data address} of the logo files in ``folder`` for these team keys: ``key``
    for the mark and ``key_word`` for the wide lettering. A missing folder or file, one
    that is too large and one that is not the picture its name says are left out."""
    out = {}
    for key in sorted(set(keys) - {""}):
        for name in (key, key + "_word"):
            for suffix, mime in LOGO_TYPES.items():
                path = Path(folder) / (name + suffix)
                try:
                    if not path.is_file() or path.stat().st_size > MAX_LOGO:
                        continue
                    raw = path.read_bytes()
                except OSError:
                    continue
                if _is_picture(raw, suffix):
                    out[name] = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
                    break
    return out


def _is_picture(raw: bytes, suffix: str) -> bool:
    if suffix == ".png":
        return raw.startswith(b"\x89PNG\r\n\x1a\n")
    if suffix == ".webp":
        return raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    text = raw.decode("utf-8", errors="replace").lower()
    # shown as a picture none of these would run or load; a logo has no use for them
    return "<svg" in text and not re.search(
        r"<script|<foreignobject|<!entity|\son\w+\s*=|javascript:|@import|"
        r"href\s*=\s*[\"']\s*(?!#|data:image/)|url\(\s*[\"']?\s*(?!#|data:image/)", text)


def livery_data(race, logos: Path | None = None) -> dict:
    """What the page embeds for the cars' looks: the season, each driver's number, code,
    name, team and the team's colour as OpenF1 has them ("" where it has nothing), and
    the logos of these teams from the folder ``logos`` (None: no logos)."""
    drivers, seen = [], set()
    for d in race.drivers:
        n = d.get("driver_number")
        if n is None or n in seen:
            continue
        seen.add(n)
        colour = str(d.get("team_colour") or "").strip().lstrip("#").lower()
        drivers.append({
            "n": n, "code": str(d.get("name_acronym") or "").strip(),
            "name": str(d.get("full_name") or "").strip(),
            "team": str(d.get("team_name") or "").strip(),
            "colour": colour if re.fullmatch(r"[0-9a-f]{6}", colour) else ""})
    year = race.session.get("year")
    keys = {team_key(d["team"]) for d in drivers}
    return {"year": year if isinstance(year, int) else None, "drivers": drivers,
            "logos": load_logos(keys, logos) if logos is not None else {}}


_LIVERY_JS = r"""
  // ---- team colours, numbers and logos (f1sim.web_livery)
  //
  // How the renderer uses this. tkStart makes one wardrobe, and field() and draw() dress each car:
  //
  //   var livery = tkLivery(D.livery, {mine: ORANGE, real: BLUE}, ask);
  //   livery.dress(car, number, "mine" | "real" | nothing);       // sets:
  //     car.n, car.number, car.code, car.team    what the data says
  //     car.paint, car.second, car.accent        the red, green and blue of the paint mask, sRGB 0..1
  //     car.dot                                  the car's colour on the map
  //     car.key      its name in the atlas: "mine", "real" or the number as text
  //     car.livery   text that changes when its prints do (another driver, or the logos have
  //                  loaded): draw the prints again when it is new
  //     car.look, car.marks                      for tkDecal
  //
  // The prints for the materials "decal:<place>" come in two ways, with the same look.
  //
  // 1. tkDecal(ctx, place, car, w, h) draws one place of one car in a box w wide and h high, with the
  //    shape the place has on the car, for a renderer that keeps its own picture of them.
  // 2. livery.decals(number of the main cars) gives a picture of all cars and garages, made once:
  //      var atlas = livery.decals(run.drv.n);
  //      if (atlas !== now) {
  //        gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false); gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  //        gl.texImage2D(gl.TEXTURE_2D, 0, gl.SRGB8_ALPHA8, atlas.size, atlas.size, 0, gl.RGBA, gl.UNSIGNED_BYTE, atlas.pixels());
  //        gl.generateMipmap(gl.TEXTURE_2D); now = atlas;
  //      }
  //      var r = atlas.at[car.key][place];      // [u0, v0, u1, v1], v = 0 at the top; undefined: no print
  //    Its colours run on under the clear parts, so the smaller mipmaps get no dark edge: upload
  //    pixels(), not the canvas (a canvas forgets the colour of clear dots). Mipmaps mix
  //    neighbours, so stop at level 4 (TEXTURE_MAX_LOD).
  //
  // The colours are sRGB, like the paints: make them linear before lighting them.
  //
  // Garages: livery.teams is a list of {name, key, look, numbers, car}. team.car has the same fields
  // as a dressed car. "logo_garage" goes on the team's main paint, "number_garage" is a plate with
  // both numbers that brings its own: atlas.at[team.key][place], or tkDecal(ctx, place, team.car, w, h).
  //
  // TK_PRINTS must agree with the models: the size of each place in metres (for the atlas), and the
  // paint below it, which decides if its print is light or dark. A place that also lies on
  // another paint has that one too: the print gets an outline if it would be lost there.
  var TK_PRINTS = {
    number_nose: [0.25, 0.23, "main"], number_cover: [0.42, 0.22, "main"], logo_nose: [0.19, 0.2, "main"],
    logo_cover: [0.72, 0.17, "main"], logo_rearwing: [0.76, 0.13, "second"], code_halo: [0.32, 0.06, "carbon"],
    logo_garage: [2.4, 0.8, "main"], number_garage: [0.6, 0.6, "main"]
  };
  var TK_TEAMS = /*TEAMS*/;
  var TK_INK = [0.965, 0.965, 0.955], TK_DARK = [0.055, 0.058, 0.066];

  function tkHex(h) { return /^[0-9a-f]{6}$/i.test(h || "") ? [0, 2, 4].map(function (i) { return parseInt(h.substr(i, 2), 16) / 255; }) : null; }
  function tkCss(c) { return "rgb(" + c.map(function (v) { return Math.round(v * 255); }).join(",") + ")"; }
  function tkLight(c) {            // how light a colour is, 0 to 1 (WCAG)
    var l = c.map(function (v) { return v <= 0.04045 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); });
    return 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2];
  }
  function tkContrast(a, b) { var x = tkLight(a), y = tkLight(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); }
  function tkInk(under) { return tkContrast(TK_INK, under) * 1.5 > tkContrast(TK_DARK, under) ? TK_INK : TK_DARK; }

  // The look of a team: name and colour as in the data, year for teams that changed theirs.
  function tkTeam(name, colour, year) {
    var text = String(name || "").toLowerCase().replace(/-/g, " ").replace(/\s+/g, " ").trim(), raw = tkHex(colour), key = "", t = null;
    for (var k in TK_TEAMS) {
      if (TK_TEAMS[k][0].some(function (w) { return text === w || (w.length > 2 && text.indexOf(w) >= 0); })) { key = k; t = TK_TEAMS[k]; break; }
    }
    if (t) {
      var years = Object.keys(t[2]).map(Number).sort(), y = years[0];
      years.forEach(function (v) { if (v <= (year || 9999)) y = v; });
      var l = t[2][y].map(tkHex);
      if (key === "alpine" && raw && raw[0] > raw[2]) l = [tkHex("e27aac"), tkHex("0f5fb4"), tkHex("101318"), null, null];   // the pink races
      return {key: key, name: String(name), label: t[1], main: l[0], second: l[1], accent: l[2], ink: l[3], logo: l[4], dot: raw || l[0]};
    }
    // a team this page does not know: the data's colour, toned down to something a car is painted in
    var c = raw || [0.46, 0.48, 0.51], top = Math.max(c[0], c[1], c[2]), low = Math.min(c[0], c[1], c[2]), grey = (c[0] + c[1] + c[2]) / 3;
    var calm = top - low > 0.75 ? 0.14 : 0.04, down = top > 0.86 ? 0.86 / top : 1;
    var main = c.map(function (v) { return Math.max(0.04, (v + (grey - v) * calm) * down); }), dark = tkLight(main) < 0.03;
    return {key: "", name: String(name || ""), label: String(name || "").toUpperCase().replace(/\s*(F1|FORMULA (ONE|1))( TEAM)?$/, ""),
      main: main, second: dark ? [0.78, 0.79, 0.8] : [0.08, 0.084, 0.092], accent: dark ? [0.5, 0.52, 0.55] : [0.86, 0.87, 0.88], ink: null, logo: null, dot: c};
  }
  // The same team on one of the two main cars: the page's orange or blue, black and white.
  function tkOwn(look, paint) {
    return {key: look.key, name: look.name, label: look.label, main: paint, second: [0.07, 0.073, 0.082], accent: [0.92, 0.92, 0.9], ink: TK_INK, logo: TK_INK, dot: paint, own: true};
  }

  // ---- lettering: the middle line of each sign's strokes on a grid 4 high; corners are round, "!" makes
  // one sharp and "z" closes a stroke. The same signs on every computer, and as crisp as the atlas.
  var TK_SIGNS = {
    "0": "0,0 2,0 2,4 0,4 z", "1": "0,0 1.05,0! 1.05,5", "2": "0,0 2,0 2,2 0,2 0,4! 2.1,4", "3": "0,0 2,0 2,4 0,4|0.5,2 2,2",
    "4": "0.75,-1 0,2.75! 2.9,2.75|1.8,1.15 1.8,5", "5": "2,0 0,0! 0,1.8! 2,1.8 2,4 0,4", "6": "2,0 0,0 0,4 2,4 2,1.8 0,1.8", "7": "-0.2,0 2.1,0! 0.5,5.4",
    "8": "0.12,0 1.98,0 1.98,1.9 0.12,1.9 z|0,1.9 2.1,1.9 2.1,4 0,4 z", "9": "0,4 2,4 2,0 0,0 0,2.2 2,2.2",
    A: "0,5 0,0 2,0 2,5|0,2.5 2,2.5", B: "0,0! 1.85,0 1.85,1.95 0,1.95! z|0,1.95! 2,1.95 2,4 0,4! z", C: "2,0 0,0 0,4 2,4", D: "0,0! 2,0 2,4 0,4! z", E: "2,0 0,0! 0,4! 2,4|0,2 1.7,2",
    F: "2,0 0,0! 0,5|0,2.1 1.7,2.1", G: "2,0 0,0 0,4 2,4 2,2! 1,2", H: "0,-1 0,5|2,-1 2,5|0,2 2,2", I: "0,-1 0,5", J: "1.8,-1 1.8,4 0,4 0,2.7",
    K: "0,-1 0,5|2.1,-1 0.4,2! 2.2,5", L: "0,-1 0,4! 1.9,4", M: "0,-1 0,5|2.8,-1 2.8,5|0.1,-0.9 1.4,2.9! 2.7,-0.9", N: "0,-1 0,5|2,-1 2,5|0.15,-0.9 1.85,4.9", O: "0,0 2,0 2,4 0,4 z",
    P: "0,5 0,0! 2,0 2,2.3 0,2.3", Q: "0,0 2,0 2,4 0,4 z|1.2,2.7 2.4,5", R: "0,5 0,0! 2,0 2,2.3 0,2.3|0.9,2.3 2.1,5", S: "2,0 0,0 0,2 2,2 2,4 0,4", T: "-0.2,0 2.2,0|1,0 1,5",
    U: "0,-1 0,4 2,4 2,-1", V: "-0.1,-1 1.1,4.9! 2.3,-1", W: "-0.1,-1 0.8,4.9! 1.7,0! 2.6,4.9! 3.5,-1", X: "0,-1 2.1,5|2.1,-1 0,5", Y: "-0.1,-1 1.1,2.2! 2.3,-1|1.1,2 1.1,5",
    Z: "0,0 2,0! 0,4! 2.1,4", "-": "0,2 1.2,2", "/": "1.4,-1 0,5"
  };
  // text in the middle of a box, as large as fits, leaning forward
  function tkWrite(g, text, x, y, w, h, ink, heavy) {
    var T = heavy || 1.15, gap = 0.58, wider = 1.12, lean = 0.2, signs = [], at = 0, plain = String(text).toUpperCase();
    if (plain.normalize) plain = plain.normalize("NFD").replace(/[\u0300-\u036f]/g, "");
    plain.split("").forEach(function (ch) {
      if (ch === " ") { at += 1.5; return; }
      if (!Object.prototype.hasOwnProperty.call(TK_SIGNS, ch)) return;
      var wide = 0, strokes = TK_SIGNS[ch].split("|").map(function (s) {
        return s.split(" ").filter(function (p) { return p !== "z"; }).map(function (p) { var q = p.replace("!", "").split(","); wide = Math.max(wide, +q[0]); return [+q[0] * wider, +q[1], p.indexOf("!") > 0]; });
      });
      signs.push({x: at, s: strokes, z: TK_SIGNS[ch].split("|").map(function (s) { return / z$/.test(s); })}); at += wide * wider + T + gap;
    });
    if (!signs.length) return;
    var W = at - gap, H = 4 + T, k = Math.min(w / (W + lean * H), h / H);
    g.save(); g.translate(x + w / 2, y + h / 2); g.transform(k, 0, -lean * k, k, 0, 0); g.translate(T / 2 - W / 2, -2);
    g.beginPath(); g.rect(-W, -T / 2, 3 * W, H); g.clip();       // straight feet
    g.strokeStyle = tkCss(ink); g.lineWidth = T; g.lineJoin = "miter"; g.miterLimit = 3;
    signs.forEach(function (c) {
      c.s.forEach(function (p, n) {
        var shut = c.z[n], m = p.length;
        g.beginPath();
        if (shut) g.moveTo(c.x + (p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2); else g.moveTo(c.x + p[0][0], p[0][1]);
        for (var i = 1; i < m + (shut ? 1 : 0); i++) {
          var a = p[i % m], b = p[(i + 1) % m];
          if (a[2] || (!shut && i === m - 1)) g.lineTo(c.x + a[0], a[1]); else g.arcTo(c.x + a[0], a[1], c.x + b[0], b[1], 0.85);
        }
        if (shut) g.closePath();
        g.stroke();
      });
    });
    g.restore();
  }

  // ---- logos: data addresses become pictures; done(pictures) is called once, also when some fail
  function tkLogos(list, done) {
    var names = Object.keys(list || {}), left = names.length, out = {};
    if (!left) return;
    names.forEach(function (name) {
      var im = new window.Image();
      function end(ok) { if (ok && im.naturalWidth) out[name] = tkMark(im); if (--left === 0) done(out); }
      im.onload = function () { end(true); }; im.onerror = function () { end(false); };
      im.setAttribute("src", list[name]);       // a data: address, never one elsewhere
    });
  }
  function tkCanvas(w, h) { var c = document.createElement("canvas"); c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h)); return c; }
  function tkMark(im) {            // a logo with its shape, its middle colour, and whether it has just one (or is black on white)
    var c = tkCanvas(64, 64), g = c.getContext("2d"), mean = [0, 0, 0], n = 0, off = 0, black = 0, white = 0, i, k;
    g.drawImage(im, 0, 0, 64, 64);
    var d = g.getImageData(0, 0, 64, 64).data;
    for (i = 0; i < d.length; i += 4) if (d[i + 3] > 200) { n++; for (k = 0; k < 3; k++) mean[k] += d[i + k] / 255; if (d[i + 1] < 40) black++; if (d[i + 1] > 225) white++; }
    mean = mean.map(function (v) { return v / Math.max(n, 1); });
    for (i = 0; i < d.length; i += 4) if (d[i + 3] > 200) for (k = 0; k < 3; k++) off = Math.max(off, Math.abs(d[i + k] / 255 - mean[k]));
    return {im: im, shape: im.naturalWidth / im.naturalHeight, mean: mean, one: off < 0.2, both: Math.min(black, white) > 0.2 * n};
  }

  // ---- prints: one place of one car (car.look, car.marks, car.n, car.code) in a box
  function tkDecal(ctx, place, car, w, h) {
    var print = TK_PRINTS[place.replace(/_[lr]$/, "")], look = car.look, logo = /^logo/.test(place);
    var text = logo ? look && look.label : place === "code_halo" ? car.code : car.n;
    if (!print || !look || text === undefined || text === null || text === "") return;
    // drawn on a sheet of its own, as fine as the dots it will cover
    var m = ctx.getTransform ? ctx.getTransform() : {a: 1, d: 1}, k = Math.min(4, Math.max(Math.abs(m.a), Math.abs(m.d), 0.1));
    var sheet = tkCanvas(w * k, h * k), g = sheet.getContext("2d"), W = sheet.width, H = sheet.height;
    var under = look[print[2]] || TK_DARK, rim = Math.max(1.5, Math.min(W, H) * 0.028), pad = Math.ceil(rim + 1);
    var iw = W - 2 * pad, ih = H - 2 * pad, ink = fits(logo ? look.logo : look.ink);
    function fits(c) { return c && tkContrast(c, under) > 1.9 ? c : null; }
    if (iw < 2 || ih < 2) return;
    if (place === "number_garage") {          // a plate of the main paint, one number above the other
      g.fillStyle = tkCss(under); g.fillRect(0, 0, W, H);
      g.fillStyle = tkCss(look.accent); g.fillRect(0, 0, W, H * 0.05); g.fillRect(0, H * 0.95, W, H);
      var rows = car.numbers || [text], tall = Math.min(H * 0.62, H * 0.82 / rows.length);
      ink = ink || tkInk(under);
      rows.forEach(function (n, i) { tkWrite(g, String(n), W * 0.08, (H - tall * rows.length) / 2 + (i + 0.06) * tall, W * 0.84, tall * 0.88, ink, 1.2); });
      ctx.drawImage(sheet, 0, 0, w, h);
      return;
    }
    if (logo) ink = tkLogo(g, look, car.marks || {}, under, ink, pad, iw, ih);
    else tkWrite(g, String(text), pad, pad, iw, ih, ink = ink || tkInk(under), place === "code_halo" ? 1.1 : 1.2);
    ctx.imageSmoothingQuality = "high";
    if (tkContrast(ink, under) < 2.4 || (print[3] && tkContrast(ink, look[print[3]]) < 1.7)) {       // a thin outline where print and paint are close
      var back = tkCanvas(W, H), b = back.getContext("2d");
      for (var a = 0; a < 16; a++) b.drawImage(sheet, Math.cos(a / 16 * 6.28319) * rim, Math.sin(a / 16 * 6.28319) * rim);
      b.globalCompositeOperation = "source-in"; b.fillStyle = tkCss(tkLight(ink) > 0.22 ? TK_DARK : TK_INK); b.fillRect(0, 0, W, H);
      ctx.drawImage(back, 0, 0, w, h);
    }
    ctx.drawImage(sheet, 0, 0, w, h);
  }
  // A team's logo, or its name where there is none, inside a margin; gives the colour it has.
  function tkLogo(g, look, marks, under, ink, pad, w, h) {
    var mark = null, most = 0, W = w + 2 * pad, H = h + 2 * pad;
    [marks[look.key], marks[look.key + "_word"]].forEach(function (m) {     // what fills this place better
      var fill = m ? Math.min(w, h * m.shape) * Math.min(h, w / m.shape) : 0;
      if (fill > most) { most = fill; mark = m; }
    });
    if (mark) {
      var mw = Math.min(w, h * mark.shape), mh = mw / mark.shape;
      g.imageSmoothingQuality = "high";
      g.drawImage(mark.im, (W - mw) / 2, (H - mh) / 2, mw, mh);
      // several colours stay as they are where they can be seen; black and white together can be anywhere
      if (mark.both) return tkInk(under);
      if (!mark.one && (look.own || !look.logo) && tkContrast(mark.mean, under) >= 1.7) return mark.mean;
      ink = ink || tkInk(under);
      g.globalCompositeOperation = "source-in"; g.fillStyle = tkCss(ink); g.fillRect(0, 0, W, H);
      return ink;
    }
    ink = ink || tkInk(under);
    var words = look.label.split(" "), lines = w / h < 2.6 && words.length > 1 ? words : [look.label], gaps = 0.14 * (lines.length - 1), lh = h / (lines.length + gaps);
    if (lines.length > 1) lh = Math.min(lh, w / Math.max.apply(null, lines.map(function (t) { return t.length; })) * 1.75);      // one height for all lines
    var top = (H - lh * (lines.length + gaps)) / 2;
    lines.forEach(function (t, i) { tkWrite(g, t, pad, top + i * lh * 1.14, w, lh, ink, 1); });
    return ink;
  }

  // ---- the atlas: the prints of every car and garage on one picture
  // cars: from dress(); teams: from tkLivery
  function tkDecals(cars, teams) {
    var SIZE = 2048, PAD = 8, jobs = [], at = {}, made = {};
    // places with the same print share one piece: the left and right side, and the logos of team mates
    function want(owner, car, place, as, id, dense) {
      var p = TK_PRINTS[place], job = made[id];
      if (!job) jobs.push(job = made[id] = {w: p[0] * dense, h: p[1] * dense, place: place, car: car, to: []});
      as.forEach(function (name) { job.to.push([owner, name]); });
    }
    cars.forEach(function (c) {
      var dense = c.look.own ? 1300 : 720, team = (c.look.own ? c.key : "") + "|" + c.look.name;
      at[c.key] = {};
      want(c.key, c, "number_nose", ["number_nose"], c.key + " nose", dense);
      want(c.key, c, "number_cover", ["number_cover_l", "number_cover_r"], c.key + " cover", dense);
      if (c.code) want(c.key, c, "code_halo", ["code_halo"], c.key + " halo", dense);
      if (!c.look.label) return;
      want(c.key, c, "logo_nose", ["logo_nose"], team + " nose", dense);
      want(c.key, c, "logo_cover", ["logo_cover_l", "logo_cover_r"], team + " cover", dense);
      want(c.key, c, "logo_rearwing", ["logo_rearwing"], team + " wing", dense);
    });
    teams.forEach(function (t) {
      at[t.key] = {};
      ["logo_garage", "number_garage"].forEach(function (place) { want(t.key, t.car, place, [place], t.key + place, place === "logo_garage" ? 150 : 220); });
    });
    // rows of pieces, tallest first; a little smaller if they do not fit
    jobs.sort(function (a, b) { return b.h - a.h || b.w - a.w; });
    function pack(scale) {
      var x = PAD, y = PAD, row = 0;
      for (var i = 0; i < jobs.length; i++) {
        var j = jobs[i], w = Math.ceil(j.w * scale), h = Math.ceil(j.h * scale);
        if (x + w + PAD > SIZE) { x = PAD; y += row + 2 * PAD; row = 0; }
        if (y + h + PAD > SIZE) return false;
        j.x = x; j.y = y; j.pw = w; j.ph = h; x += w + 2 * PAD; row = Math.max(row, h);
      }
      return true;
    }
    var scale = 1.5;
    while (!pack(scale)) scale *= 0.96;
    var canvas = tkCanvas(SIZE, SIZE), g = canvas.getContext("2d", {willReadFrequently: true}), bytes = null;
    jobs.forEach(function (j) {
      g.save(); g.translate(j.x, j.y); tkDecal(g, j.place, j.car, j.pw, j.ph); g.restore();
      var r = [j.x / SIZE, j.y / SIZE, (j.x + j.pw) / SIZE, (j.y + j.ph) / SIZE];
      j.to.forEach(function (o) { at[o[0]][o[1]] = r; });
    });
    return {canvas: canvas, size: SIZE, at: at, pixels: function () { return bytes || (bytes = tkBleed(canvas)); }};
  }
  // The picture's dots, top row first, with the colours carried on into the clear parts: smaller and
  // smaller copies are laid under it, so a clear dot has the colour of the print nearest to it.
  function tkBleed(canvas) {
    var n = canvas.width, copies = [], c = canvas, g, i, k;
    for (var s = n / 2; s >= 16; s /= 2) {
      var d = tkCanvas(s, s); g = d.getContext("2d"); g.drawImage(c, 0, 0, s, s);
      for (i = 0; i < 4; i++) g.drawImage(d, 0, 0);       // and make them solid
      copies.push(d); c = d;
    }
    var under = tkCanvas(n, n); g = under.getContext("2d", {willReadFrequently: true});
    for (i = copies.length - 1; i >= 0; i--) g.drawImage(copies[i], 0, 0, n, n);
    g.drawImage(canvas, 0, 0);
    var rgb = g.getImageData(0, 0, n, n).data, a = canvas.getContext("2d").getImageData(0, 0, n, n).data, out = new Uint8Array(rgb.length);
    for (i = 0; i < out.length; i += 4) {
      for (k = 0; k < 3; k++) out[i + k] = rgb[i + k];
      out[i + 3] = a[i + 3];
    }
    return out;
  }

  // ---- who wears what
  // data: the page's D.livery; own: the paints of the two main cars; changed: called when the logos are in
  function tkLivery(data, own, changed) {
    data = data || {};
    var people = {}, teams = [], looks = {}, marks = {}, loads = 0, atlas = null, made = null;
    (data.drivers || []).forEach(function (d) {
      var id = "team:" + (d.team || "?"), look = looks[id] || (looks[id] = tkTeam(d.team, d.colour, data.year)), t;
      people[d.n] = {d: d, look: look};
      if (!d.team) return;
      teams.forEach(function (o) { if (o.key === id) t = o; });
      if (!t) teams.push(t = {key: id, name: d.team, look: look, numbers: [], car: wear({key: id, team: d.team, code: ""}, look)});
      t.numbers.push(d.n); t.car.numbers = t.numbers.slice(0, 3); t.car.n = t.car.number = t.numbers.join(" / ");
    });
    tkLogos(data.logos, function (got) {
      marks = got; loads++; atlas = null;
      teams.forEach(function (t) { wear(t.car, t.look); });
      if (changed) changed();
    });
    function wear(car, look) {
      car.look = look; car.marks = marks; car.livery = car.key + "." + loads;
      car.paint = look.main; car.second = look.second; car.accent = look.accent; car.dot = look.dot;
      return car;
    }
    function dress(car, n, role) {
      var p = people[n] || {d: {code: "", team: ""}, look: looks[""] || (looks[""] = tkTeam("", "")) }, id = role + " " + n;
      var look = role ? looks[id] || (looks[id] = tkOwn(p.look, own[role])) : p.look;
      car.n = car.number = n; car.code = p.d.code; car.team = p.d.team; car.key = role || String(n);
      return wear(car, look);
    }
    return {
      teams: teams, dress: dress,
      decals: function (n) {              // n: the driver of the two main cars
        if (atlas && made === n) return atlas;
        var cars = Object.keys(own).map(function (role) { return dress({}, n, role); });
        Object.keys(people).forEach(function (k) { if (String(n) !== k) cars.push(dress({}, k)); });
        made = n;
        return (atlas = tkDecals(cars, teams));
      }
    };
  }
"""

LIVERY_JS = _LIVERY_JS.replace("/*TEAMS*/", json.dumps(
    {key: [words, label, looks] for key, (words, label, looks) in TEAMS.items()},
    separators=(",", ":")))
