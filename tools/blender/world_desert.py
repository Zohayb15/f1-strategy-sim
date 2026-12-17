"""Palms, desert scrub and rocks, and their cut-out picture (world_palm): fronds, trunks, scrub,
balcony railings and the palms seen from far away.

A frond is two strips of leaflets hanging from its midrib in a V, bent along the midrib's arch;
the picture holds one half of a frond, the midrib along its top edge and the leaflets going down
and towards the tip. Normals point out of the crown, so light runs softly over it.
"""

import math

import numpy as np

from world_atlas import R
from world_kit import METRES, Kit, Region, pack, unit
from world_paint import RNG, Sheet, bleed, blur, fbm, smooth

PALM_W, PALM_H = 1024, 1024
#  pixels, metres
PALM = {
    "frond_a": (1008, 176, 5.0, 0.95),       # a tall palm's: long, soft leaflets that hang
    "frond_b": (1008, 144, 4.2, 0.7),        # a date palm's: stiff, grey-green, held up
    "trunk_a": (64, 256, 0.9, 2.4),          # smooth, ringed (round the trunk, up it)
    "trunk_b": (128, 256, 1.8, 2.0),         # the stubs of cut leaves, criss-cross
    "scrub": (256, 192, 1.6, 1.2),
    "rail_iron": (256, 128, 2.0, 1.0),
    "rail_stone": (256, 128, 2.0, 1.0),
    "far_a": (160, 192, 8.6, 10.3),
    "far_b": (128, 320, 9.4, 18.6),
    "far_c": (176, 144, 7.2, 4.4),
}


def _regions():
    spots = pack({k: v[:2] for k, v in PALM.items()}, PALM_W, PALM_H)
    return {k: Region(((x + 1) / PALM_W, (y + 1) / PALM_H, (x + PALM[k][0] - 1) / PALM_W, (y + PALM[k][1] - 1) / PALM_H),
                      PALM[k][2:]) for k, (x, y) in spots.items()}, spots


P, _AT = _regions()


# ---- the pictures

def _frond(v, rng, stiff):
    """Half a frond: leaflets from the midrib (top edge) down and towards the tip (right)."""
    w, h = v.w, v.h
    n = 120 if not stiff else 105
    green = np.array([0.3, 0.42, 0.16]) if not stiff else np.array([0.42, 0.48, 0.36])
    for i in range(n):
        s = 0.04 + 0.95 * (i + rng.uniform(0, 0.8)) / n
        reach = math.sin(math.pi * min(1.0, 0.12 + s * 0.95)) ** (0.55 if not stiff else 0.4)
        reach *= rng.uniform(0.85, 1.05) * (1 if s < 0.9 else 1 - (s - 0.9) * 4)
        if reach < 0.08:
            continue
        lean = (0.75 if not stiff else 0.45) + rng.normal(0, 0.06)   # towards the tip
        x0, y0 = s * w, 2.0
        long = reach * (h - 4) / math.cos(lean * 0.6)
        bend = rng.uniform(0.05, 0.2) if not stiff else 0.02
        pts_l, pts_r = [], []
        wide = (4.6 if not stiff else 3.4) * rng.uniform(0.8, 1.2) * (0.6 + 0.4 * reach)
        k = 7
        for j in range(k + 1):
            t = j / k
            a = lean * (0.6 + bend * t * 3)
            x = x0 + math.sin(a) * long * t * 0.75
            y = y0 + math.cos(a) * long * t
            half = wide / 2 * (1 - t ** 1.6) * (0.4 + 0.6 * smooth(0, 0.15, t)) + 0.3
            pts_l.append((x - half * math.cos(a), y + half * math.sin(a)))
            pts_r.append((x + half * math.cos(a), y - half * math.sin(a)))
        tone = green * rng.uniform(0.8, 1.18) * (1.08 - 0.25 * s)
        if rng.random() < (0.06 if not stiff else 0.03):                  # a dry one
            tone = np.array([0.55, 0.45, 0.28]) * rng.uniform(0.8, 1.1)
        v.poly(pts_l + pts_r[::-1], tone, alpha=1.0)
        v.line(x0, y0, pts_l[-1][0] * 0.5 + pts_r[-1][0] * 0.5, pts_l[-1][1], 0.9, tone * 1.25, opacity=0.6)   # the leaflet's middle
        if not stiff and rng.random() < 0.25:                             # a torn tip
            v.line(pts_l[-2][0], pts_l[-2][1], pts_l[-1][0] + rng.uniform(-6, 6), pts_l[-1][1] + 4, 1.0, tone * 0.85, alpha=1.0)
    v.line(0, 1.5, w, 1.5, 4.0 if not stiff else 4.5, (0.52, 0.5, 0.32) if not stiff else (0.55, 0.53, 0.42), alpha=1.0)


def _trunk_a(v, rng):
    """Smooth grey trunk with close rings; repeats up and round."""
    v.rgb[:] = (0.56, 0.52, 0.46)
    v.a[:] = 1.0
    v.rgb *= (1 + 0.06 * fbm(v.h, v.w, 4, 2, 4, rng))[..., None]
    rings = 22
    y = (np.arange(v.h) + 0.5) / v.h * rings
    wob = 0.15 * fbm(v.h, v.w, 1, 4, 2, rng)
    f = (y[:, None] + wob) % 1
    k = 1 - 0.35 * smooth(0.82, 0.92, f) * smooth(1.0, 0.92, f) + 0.08 * smooth(0.6, 0.85, f) * smooth(0.95, 0.85, f)
    v.rgb *= k[..., None]
    cracks = fbm(v.h, v.w, 16, 8, 3, rng)
    v.rgb *= (1 - 0.12 * smooth(0.35, 0.7, cracks))[..., None]


def _trunk_b(v, rng):
    """Cut leaf bases (boots) in a criss-cross pattern, fibre between them."""
    v.rgb[:] = (0.24, 0.19, 0.14)
    v.a[:] = 1.0
    v.rgb *= (1 + 0.25 * fbm(v.h, v.w, 8, 8, 3, rng))[..., None]
    rows, per = 8, 4
    for r in range(rows + 1):
        for c in range(per + 1):
            cx = (c + (0.5 if r % 2 else 0)) / per * v.w
            cy = r / rows * v.h
            ww, hh = v.w / per * 0.48, v.h / rows * 0.78
            tone = np.array([0.55, 0.45, 0.33]) * rng.uniform(0.75, 1.15)
            for ox in (-v.w, 0, v.w):
                for oy in (-v.h, 0, v.h):
                    x, y = cx + ox, cy + oy
                    if -ww < x < v.w + ww and -hh < y < v.h + hh:
                        pts = [(x - ww, y + hh * 0.1), (x, y - hh * 0.55), (x + ww, y + hh * 0.1), (x + ww * 0.6, y + hh * 0.5), (x - ww * 0.6, y + hh * 0.5)]
                        v.poly(pts, tone)
                        v.line(x - ww * 0.6, y + hh * 0.5, x + ww * 0.6, y + hh * 0.5, 2.0, tone * 0.55)
                        v.line(x - ww * 0.9, y + hh * 0.05, x, y - hh * 0.5, 1.5, tone * 1.15, opacity=0.6)


def _scrub(v, rng):
    """A dry desert bush: grey twigs from one foot, small grey-green leaves."""
    leaves = []

    def twig(x, y, a, long, width, depth):
        x1, y1 = x + math.sin(a) * long, y - math.cos(a) * long
        v.line(x, y, x1, y1, width, np.array([0.42, 0.37, 0.3]) * rng.uniform(0.8, 1.1), alpha=1.0)
        if depth == 0 or long < 6:
            leaves.append((x1, y1))
            return
        for _ in range(rng.integers(2, 4)):
            twig(x1, y1, a + rng.normal(0, 0.55), long * rng.uniform(0.55, 0.8), max(0.8, width * 0.7), depth - 1)
            leaves.append((x1 + rng.normal(0, 4), y1 + rng.normal(0, 4)))

    for i in range(7):
        twig(v.w / 2 + rng.normal(0, 8), v.h - 2, (i - 3) * 0.36 + rng.normal(0, 0.1), v.h * rng.uniform(0.3, 0.42), 3.0, 4)
    for x, y in leaves:
        for _ in range(4):
            tone = np.array([0.5, 0.52, 0.38]) * rng.uniform(0.75, 1.15)
            if rng.random() < 0.3:
                tone = np.array([0.6, 0.52, 0.36]) * rng.uniform(0.8, 1.1)
            v.disc(x + rng.normal(0, 5), y + rng.normal(0, 5), rng.uniform(1.4, 2.6), tone, alpha=1.0)


def _rail_iron(v, rng):
    """A wrought-iron balcony railing, 1 m high: rails, bars and a row of scrolls."""
    iron = (0.07, 0.07, 0.075)
    sx, sy = v.w / 2.0, v.h / 1.0
    v.rect(0, 0, v.w, 0.05 * sy, iron, alpha=1.0)
    v.rect(0, 0.92 * sy, v.w, 0.97 * sy, iron, alpha=1.0)
    v.rect(0, 0.2 * sy, v.w, 0.23 * sy, iron, alpha=1.0)
    n = 16
    for i in range(n):
        x = (i + 0.5) / n * v.w
        v.line(x, 0.04 * sy, x, 0.94 * sy, 3.0, iron, alpha=1.0)
        v.disc(x + v.w / n / 2, 0.12 * sy, 0.055 * sx, iron, hole=0.035 * sx, alpha=1.0)


def _rail_stone(v, rng):
    """A stone balustrade, 1 m high: rail, plinth and turned balusters."""
    stone = np.array([0.88, 0.86, 0.82])
    sx, sy = v.w / 2.0, v.h / 1.0
    v.rect(0, 0, v.w, 0.13 * sy, stone, alpha=1.0)
    v.rect(0, 0.13 * sy, v.w, 0.16 * sy, stone * 0.7, alpha=1.0)
    v.rect(0, 0.88 * sy, v.w, v.h, stone * 0.95, alpha=1.0)
    n = 8
    for i in range(n):
        x = (i + 0.5) / n * v.w
        prof = [(0.0, 0.06), (0.08, 0.045), (0.25, 0.07), (0.45, 0.09), (0.62, 0.06), (0.7, 0.035), (0.76, 0.06), (0.8, 0.06)]
        left = [(x - r * sx, (0.16 + t * 0.9) * sy) for t, r in prof]
        right = [(x + r * sx, (0.16 + t * 0.9) * sy) for t, r in prof][::-1]
        v.poly(left + right, stone * rng.uniform(0.93, 1.02), alpha=1.0)
        v.line(x - 0.03 * sx, 0.3 * sy, x - 0.03 * sx, 0.8 * sy, 2.0, stone * 1.08, opacity=0.5)


def _far_picture(v, rng, kind, sheet):
    import world_shot
    kit = PALMS["palm_" + kind][0](0)
    for c in kit.chunks:                                 # the shade kept beside the tints
        c[4][:, :3] *= (0.45 + 0.55 * c[4][:, 3:]) if c[0] == "frond" else 1.0
    pic = world_shot.image(sheet, "palm sheet")
    world_shot.show(kit, {"frond": pic, "trunk": pic}, ao=False)
    w, h = PALM["far_" + kind][2:]
    a = world_shot.take(-w / 2, w / 2, 0, h, (v.w, v.h), sun=(0.5, 0.85, 0.3), power=1.3, sky=0.9)
    a[..., 3] = smooth(0.15, 0.6, a[..., 3])
    v.rgb[:], v.a[:] = a[..., :3], a[..., 3]


def paint_palm(seed=17):
    s = Sheet(PALM_W, PALM_H, (0.3, 0.35, 0.2), alpha=0.0)
    for k, name in enumerate(sorted(PALM, key=lambda n: (n.startswith("far"), n))):
        (x, y), (w, h) = _AT[name], PALM[name][:2]
        v, rng = s.view(x, y, w, h), RNG(seed * 100 + k)
        if name.startswith("far"):
            _far_picture(v, rng, name[4:], np.dstack([bleed(s.rgb, s.a), s.a]))
        elif name.startswith("frond"):
            _frond(v, rng, name == "frond_b")
        else:
            globals()["_" + name](v, rng)
    return np.dstack([np.clip(bleed(s.rgb, s.a), 0, 1), s.a])


# ---- palms

# trunk height, radius at foot and top, lean, fronds, frond length, rise, droop, leaflets under the frond (- over), frond, tint, trunk
KINDS = {
    "a": (6.2, 0.36, 0.3, 0.25, 30, 4.0, 0.95, 0.9, -0.42, "frond_b", (0.86, 0.92, 0.8), "trunk_b"),    # date palm
    "b": (14.5, 0.2, 0.15, 1.1, 17, 4.6, 0.55, 2.0, 0.6, "frond_a", (0.95, 1.0, 0.88), "trunk_a"),    # tall palm
    "c": (1.4, 0.3, 0.27, 0.1, 18, 3.1, 0.85, 1.1, -0.35, "frond_b", (0.82, 0.95, 0.75), "trunk_b"),    # young palm
}


def _trunk(k, kind, lod, path, r0, r1, reg):
    """The trunk in pieces as long as its picture, so the rings keep their size."""
    long = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    step = P[reg].h
    sides = (9, 5, 4)[lod]
    edges = list(np.arange(0, long[-1], step)) + [long[-1]]
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 0.05:
            continue
        t = np.linspace(a, b, 3 if lod == 0 else 2)
        pts = np.stack([np.interp(t, long, path[:, i]) for i in range(3)], 1)
        rad = r0 + (r1 - r0) * t / long[-1]
        k.tube("trunk", pts, rad, sides, P[reg], (1, 1, 1), caps=False, st=(0, 0, 1, (b - a) / step))


def _half(k, rachis, side, hang, reach, reg, tint, heart, light):
    """One strip of leaflets along a midrib; ``hang`` is the leaflets' angle under the frond's plane."""
    n = len(rachis)
    along = np.gradient(rachis, axis=0)
    along = unit(along)
    up = unit(np.cross(along, side))
    up = np.where(up[:, 1:2] < 0, -up, up)
    pts, nrm, uv, col = [], [], [], []
    for i in range(n):
        s = i / (n - 1)
        d = unit(side * math.cos(hang) - up[i] * math.sin(hang))
        edge = rachis[i] + d * reach * (0.75 + 0.25 * math.sin(math.pi * min(1, s * 1.1)))
        for p, t in ((rachis[i], 0.0), (edge, 1.0)):
            pts.append(p)
            nrm.append(unit(unit(p - heart) * 0.7 + np.array([0, 0.55, 0])))
            uv.append((s, t))
            col.append((*tint, light(s, t)))
    I = []
    for i in range(n - 1):
        a = 2 * i
        I += [(a, a + 2, a + 3), (a, a + 3, a + 1)]
    k.add("frond", pts, nrm, P[reg].uv(np.array(uv)), I, np.array(col))


def frond(k, base, azimuth, rise, length, droop, hang, reg, tint, heart, segs, light=0.8):
    """A frond from its base: up at ``rise`` radians, falling ``droop`` radians by its tip."""
    h = np.array([math.cos(azimuth), 0, math.sin(azimuth)])
    pts, p = [np.asarray(base, float)], np.asarray(base, float)
    for i in range(segs):
        s = (i + 0.5) / segs
        a = rise - droop * s ** 1.4
        p = p + (h * math.cos(a) + np.array([0, 1, 0]) * math.sin(a)) * length / segs
        pts.append(p)
    rachis = np.array(pts)
    side = np.array([-h[2], 0, h[0]])
    lit = lambda s, t: np.clip(light * (0.6 + 0.4 * s) * (1 - 0.25 * t * (hang > 0)), 0.15, 1)
    for sgn in (1, -1):
        _half(k, rachis, side * sgn, hang, PALM[reg][3] * length / PALM[reg][2] * 1.05, reg, tint, heart, lit)


def palm(kind):
    tall, r0, r1, lean, count, long, rise, droop, hang, reg, tint, bark = KINDS[kind]

    def build(lod):
        k = Kit(70 + ord(kind))
        rng = k.rng
        if lod == 2:
            return _far(k, "far_" + kind)
        turn = rng.uniform(0, 2 * math.pi)
        t = np.linspace(0, 1, 7)
        off = lean * t ** 1.8                                           # leaning, more at the top
        path = np.stack([off * math.cos(turn), -0.6 + (tall + 0.6) * t, off * math.sin(turn)], 1)
        _trunk(k, kind, lod, path, r0, r1, bark)
        top = path[-1]
        heart = top + [0, 0.6, 0]
        if kind == "b":                                                 # a smooth green crownshaft
            k.lathe("prop", [(r1 * 1.05, 0), (r1 * 1.25, 0.5), (r1 * 1.15, 1.2), (r1 * 0.7, 1.55)], (8, 5, 4)[lod], R["plain"],
                    (0.46, 0.52, 0.34), M=np.array([[1, 0, 0, top[0]], [0, 1, 0, top[1]], [0, 0, 1, top[2]], [0, 0, 0, 1.0]]))
            base = top + [0, 1.35, 0]
        else:                                                           # the boots of the newest fronds
            k.lathe("trunk", [(r1, 0), (r1 * 1.35, 0.35), (r1 * 1.1, 0.75), (r1 * 0.4, 1.0)], (8, 5, 4)[lod], P[bark],
                    (1, 1, 1), M=np.array([[1, 0, 0, top[0]], [0, 1, 0, top[1]], [0, 0, 1, top[2]], [0, 0, 0, 1.0]]))
            base = top + [0, 0.7, 0]
        heart = base
        n = count if lod == 0 else max(8, count // 2)
        segs = 6 if lod == 0 else 3
        for i in range(n):
            a = i * 2.39996 + rng.normal(0, 0.15)
            tier = i / n                                                # the first are the youngest: upright
            r = rise + 0.5 * (1 - tier) * (1 if kind != "b" else 0.6) - 0.7 * tier + rng.normal(0, 0.08)
            L = long * rng.uniform(0.85, 1.08) * (0.8 + 0.2 * tier)
            light = 0.55 + 0.45 * (1 - tier) if lod == 0 else 0.8
            c = np.asarray(tint) * rng.uniform(0.92, 1.06)
            frond(k, base + rng.normal(0, 0.06, 3), a, r, L, droop * rng.uniform(0.85, 1.15), hang, reg, c, heart, segs, light)
        if lod == 0 and kind != "c":                                    # old fronds, dry, hanging down
            for i in range(7 if kind == "a" else 4):
                a = i * 0.9 + rng.uniform(0, 0.4)
                frond(k, base - [0, 0.3, 0], a, -0.9 + rng.normal(0, 0.15), long * 0.85, 0.5, hang * 0.5, reg,
                      np.array([0.78, 0.62, 0.42]) * rng.uniform(0.85, 1.05), heart, 3, 0.45)
        if lod == 0 and kind == "a":                                    # bunches of dates under the crown
            for i in range(4):
                a = i * 1.57 + rng.uniform(0, 0.5)
                d = np.array([math.cos(a), 0, math.sin(a)])
                p = base - [0, 0.2, 0] + d * 0.45
                k.tube("prop", [p, p + d * 0.35 - [0, 0.55, 0]], [0.13, 0.05], 5, R["plain"], (0.78, 0.5, 0.18))
        return k
    return build


def _far(k, name):
    """Three crossed cards with the palm's own picture."""
    wide, tall = PALM[name][2:]
    middle = np.array([0, tall * 0.7, 0])
    for a in (10, 70, 130):
        t = math.radians(a)
        right = np.array([math.cos(t), 0, -math.sin(t)])
        Q = np.array([right * x * wide / 2 + [0, y * tall, 0] for x, y in ((-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1))])
        N = np.array([unit((p - middle) / [wide / 2, tall / 2, wide / 2] + [0, 0.6, 0]) for p in Q])
        st = np.array([(0, 1), (0.5, 1), (1, 1), (0, 0), (0.5, 0), (1, 0)], float)
        k.add("frond", Q, N, P[name].uv(st), [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)])
    return k


# ---- the desert's small things

def scrub(lod):
    k = Kit(80)
    w, h = PALM["scrub"][2:]
    ways = (0, 60, 120, 30, 150) if lod == 0 else (20, 110)
    for i, a in enumerate(ways):
        t = math.radians(a)
        right = np.array([math.cos(t), 0, -math.sin(t)])
        lean = 0 if i < 3 else 0.35
        up = unit(np.array([0, 1.0, 0]) + np.cross(right, [0, 1, 0]) * lean)
        s = 1.0 if i < 3 else 0.75
        Q = np.array([right * -w / 2 * s - up * 0.08, right * w / 2 * s - up * 0.08, right * w / 2 * s + up * h * s, right * -w / 2 * s + up * h * s])
        N = np.array([unit(q - [0, -0.4, 0]) for q in Q])
        st = np.array([(0, 1), (1, 1), (1, 0), (0, 0)], float)
        c = np.array([[1, 1, 1, 0.55], [1, 1, 1, 0.55], [1, 1, 1, 1], [1, 1, 1, 1]])
        k.add("frond", Q, N, P["scrub"].uv(st), [(0, 1, 2), (0, 2, 3)], c)
    return k


def _ball(level):
    """An icosphere: points and triangles."""
    g = (1 + 5 ** 0.5) / 2
    V = [(-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0), (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
         (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
         (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(level):
        mid, F2 = {}, []

        def m(a, b):
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(V)
                V.append(unit(V[a] + V[b]))
            return mid[key]
        for a, b, c in F:
            x, y, z = m(a, b), m(b, c), m(c, a)
            F2 += [(a, x, z), (b, y, x), (c, z, y), (x, y, z)]
        F = F2
    return np.array(V), np.array(F)


def rock(lod):
    """A low boulder of weathered sandstone, sunk into the sand."""
    k = Kit(90)
    rng = np.random.default_rng(5)
    V, F = _ball((2, 1, 0)[lod])
    bumps = [(unit(rng.normal(0, 1, 3)), rng.uniform(-0.12, 0.12)) for _ in range(9)]
    r = 1 + sum(a * np.clip(V @ d, 0, 1) ** 3 for d, a in bumps)
    flat = np.array([1.0, 0.18, 0.95])
    for d in (np.array([0.6, 0.7, 0.2]), np.array([-0.5, 0.6, -0.4])):  # broken flat faces
        cut = V @ unit(d)
        r = np.minimum(r, 0.86 / np.maximum(cut, 1e-3) * (cut > 0) + 9 * (cut <= 0))
    Pp = V * r[:, None] * [1.3, 0.75, 1.0]
    Pp[:, 1] = np.maximum(Pp[:, 1], -0.35) + 0.25
    N = np.zeros_like(Pp)
    for a, b, c in F:
        n = np.cross(Pp[b] - Pp[a], Pp[c] - Pp[a])
        N[[a, b, c]] += n
    N = unit(N)
    uv = np.stack([Pp[:, 0] + Pp[:, 2] * 0.7, -Pp[:, 1] * 1.2], 1)
    ao = np.clip(0.55 + 0.6 * (Pp[:, 1] + 0.1), 0.35, 1)
    col = np.column_stack([np.tile([0.95, 0.82, 0.66], (len(Pp), 1)), ao])
    k.add("concrete", Pp, N, uv, F, col)
    return k


PALMS = {"palm_" + k: (palm(k), 3, None, None) for k in KINDS}
DESERT = {**PALMS, "scrub": (scrub, 2, None, None), "rock": (rock, 3, None, dict(reach=0.6))}
