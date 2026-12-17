"""The Strip's resort hotels: a tall slab on a casino podium, a theatre-like front, a porte-cochere.

The slab's walls are material ``wash`` (a facade: pale walls, rows of windows) that the page lights
at night in the placed building's ``second`` colour; the LED bands, edges and wordless sign panels
are ``band`` (a light) in its ``accent`` colour. Front (the Strip) to +x, length along z, 72 m.
The anchor ``top`` is the slab's highest roof.

Levels: 0 everything (about 1,000 triangles), 1 the shapes and the bands, 2 the podium and the
slab's outline (under 60).
"""

import math

import numpy as np

from world_atlas import R
from world_city import DEEP, WHITE, face, ring, roof, top_cap, wall
from world_desert import P as PALM
from world_kit import Kit, unit

POD = 14.0                     # the podium's roof: the slab's walls and its floors start here
STYLE = "wash"
CREAM, STONE, DARKS = (0.96, 0.93, 0.87), (0.9, 0.86, 0.79), (0.2, 0.2, 0.22)


def _ccw(pts):
    """Corners in the order the walls want them (as ``ring``: clockwise in x, z)."""
    P = np.asarray(pts, float)
    area = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    return [tuple(p) for p in (P if area < 0 else P[::-1])]


def _out(p0, p1):
    d = unit(np.array([p1[0] - p0[0], 0.0, p1[1] - p0[1]]))
    return np.array([-d[2], 0.0, d[0]])


def _strip(k, p0, p1, ya, yb, off=0.06, tint=WHITE, mat="band"):
    """A flat strip on a wall, ``off`` in front of it."""
    n = _out(p0, p1) * off
    a, b = np.array([p0[0], 0, p0[1]]) + n, np.array([p1[0], 0, p1[1]]) + n
    k.quad(mat, a + [0, ya, 0], b + [0, ya, 0], b + [0, yb, 0], a + [0, yb, 0], R["plain"], tint)


def slab(k, pts, y1, lod, edges=(), crown=3.0):
    """The tower: wash walls from the podium's roof up, a screen round the roof, LED edges."""
    pts = _ccw(pts)
    n = len(pts)
    for i in range(n):
        wall(k, "wash", pts[i], pts[(i + 1) % n], POD - 0.4, y1, 0.0, POD, STYLE, seg=1e9 if lod == 2 else 24.0)
    if lod == 2:
        top_cap(k, pts, y1)
        return
    for i in range(n):                                                  # the screen round the roof, a band at its top
        p0, p1 = pts[i], pts[(i + 1) % n]
        a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
        k.quad("prop", a + [0, y1, 0], b + [0, y1, 0], b + [0, y1 + crown, 0], a + [0, y1 + crown, 0], R["plain"], CREAM)
        _strip(k, p0, p1, y1 + crown - 0.9, y1 + crown - 0.35)
        if lod == 0:
            _strip(k, p0, p1, POD + 0.4, POD + 0.9, tint=(0.55, 0.55, 0.55))
    top_cap(k, pts, y1, (0.45, 0.45, 0.47))
    for x, z in edges:                                                  # LED lines up the slab's corners
        k.box("band", (x - 0.28, POD, z - 0.28), (x + 0.28, y1 + crown, z + 0.28), R["plain"], WHITE, skip="yY")


def _arc(k, middle, out, r0, r1, a0, a1, n, tint=WHITE):
    """A curved ribbon on a wall facing ``out``: radii r0 to r1, angles a0 to a1 (0 is up)."""
    out = unit(np.asarray(out, float))
    up = np.array([0, 1.0, 0])
    right = np.cross(up, out)
    t = np.linspace(a0, a1, n + 1)
    P = []
    for a in t:
        d = right * math.sin(a) + up * math.cos(a)
        P += [middle + d * r0, middle + d * r1]
    I = []
    for i in range(n):
        q = 2 * i
        I += [(q, q + 2, q + 3), (q, q + 3, q + 1)]
    P = np.array(P)
    tri = P[I[0][1]] - P[I[0][0]], P[I[0][2]] - P[I[0][0]]
    if np.dot(np.cross(*tri), out) < 0:
        I = [t_[::-1] for t_ in I]
    k.add("band", P, np.tile(out, (len(P), 1)), np.full((len(P), 2), 0.5), I, tint)


def sign(k, middle, out, w, h, lod, kind=0):
    """A wordless sign: a dark panel with LED arcs and stripes on it."""
    out = unit(np.asarray(out, float))
    up = np.array([0, 1.0, 0])
    right = np.cross(up, out)
    m = np.asarray(middle, float)
    k.panel("prop", m, w, h, out, R["plain"], DARKS)
    if lod == 2:
        return
    f = m + out * 0.05
    edge = 0.25
    for s in (-1, 1):                                                   # its lit frame
        k.panel("band", f + up * s * (h / 2 - edge / 2), w, edge, out, R["plain"])
        k.panel("band", f + right * s * (w / 2 - edge / 2), edge, h - 2 * edge, out, R["plain"])
    if kind == 0:                                                       # nested arcs, like a rising sun
        for i, r in enumerate((0.42, 0.3, 0.18)):
            _arc(k, f - up * h * 0.3, out, r * h * 1.15, r * h * 1.15 + h * 0.06, -1.25, 1.25, 10 if lod == 0 else 5, (1, 1, 1) if i != 1 else (0.6, 0.6, 0.6))
    else:                                                               # stripes of different lengths
        for i in range(4):
            y = (i - 1.5) * h * 0.2
            L = w * (0.75 - 0.12 * ((i * 7) % 3))
            k.panel("band", f + up * y + right * (w * 0.08 * (i % 2)), L, h * 0.07, out, R["plain"], (1, 1, 1) if i % 2 else (0.6, 0.6, 0.6))


def podium(k, x0, x1, z0, z1, lod, tint=STONE):
    C = ring(x0, x1, z0, z1)
    for i in range(4):
        p0, p1 = C[i], C[(i + 1) % 4]
        a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
        k.quad("prop", a + [0, DEEP, 0], b + [0, DEEP, 0], b + [0, POD, 0], a + [0, POD, 0], R["plain"], tint)
        if lod < 2:                                                     # a lit band round its top
            _strip(k, p0, p1, POD - 1.4, POD - 0.8)
    roof(k, C, POD, tint=(0.5, 0.5, 0.5))


def theatre(k, z0, z1, bulge, h, lod, rng, back=-8.0):
    """The low front on the street: curved in plan, glass doors under a lit marquee, an LED panel, a lit fascia."""
    n = (8, 4, 1)[lod]
    zm, half = (z0 + z1) / 2, (z1 - z0) / 2
    zs = np.linspace(z1, z0, n + 1)
    xs = -0.2 - bulge * ((zs - zm) / half) ** 2
    pts = list(zip(xs, zs))
    for i in range(n):                                                  # the front, piece by piece
        p0, p1 = pts[i], pts[i + 1]
        a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
        L = np.linalg.norm(b - a)
        doors = lod < 2 and 0 < i < n - 1
        lo = 4.6 if doors else DEEP
        k.quad("prop", a + [0, lo, 0], b + [0, lo, 0], b + [0, h, 0], a + [0, h, 0], R["plain"], CREAM)
        if doors:
            nrm = _out(p0, p1)
            k.quad("prop", a + [0, DEEP, 0], b + [0, DEEP, 0], b + [0, 0.3, 0], a + [0, 0.3, 0], R["plain"], CREAM)
            c = np.array([1.0, 0.82, 0.6]) * rng.uniform(0.7, 1.0)
            k.quad("neon", a - nrm * 1.2 + [0, 0.3, 0], b - nrm * 1.2 + [0, 0.3, 0], b - nrm * 1.2 + [0, 4.6, 0], a - nrm * 1.2 + [0, 4.6, 0],
                   PALM[f"shop_{rng.integers(1, 4)}"], c)
            k.quad("glass", a - nrm * 0.25 + [0, 0.3, 0], b - nrm * 0.25 + [0, 0.3, 0], b - nrm * 0.25 + [0, 4.6, 0], a - nrm * 0.25 + [0, 4.6, 0], R["plain"])
            for s, e in ((a, b), (b, a)):                               # the doorway's sides
                face(k, "prop", [s + [0, 0.3, 0], s - nrm * 1.25 + [0, 0.3, 0], s - nrm * 1.25 + [0, 4.6, 0], s + [0, 4.6, 0]],
                     unit(e - s), R["plain"], CREAM)
        if lod < 2:
            nrm = _out(p0, p1)
            o = nrm * 1.4                                               # the marquee: a lit edge, a lit underside
            face(k, "prop", [a + [0, 5.4, 0], b + [0, 5.4, 0], b + o + [0, 5.4, 0], a + o + [0, 5.4, 0]], (0, 1, 0), R["plain"], (0.4, 0.4, 0.42))
            face(k, "band", [a + [0, 4.7, 0], b + [0, 4.7, 0], b + o + [0, 4.7, 0], a + o + [0, 4.7, 0]], (0, -1, 0), R["plain"], (0.45, 0.45, 0.45))
            k.quad("band", a + o + [0, 4.7, 0], b + o + [0, 4.7, 0], b + o + [0, 5.4, 0], a + o + [0, 5.4, 0], R["plain"])
            _strip(k, p0, p1, h - 1.0, h - 0.45)
            if 1 < i < n - 2 or (lod == 1 and 0 < i < n - 1):           # a wordless LED panel over the doors
                _strip(k, p0, p1, 6.2, h - 1.6, 0.05, (0.5, 0.5, 0.5))
    for z, s in ((z1, 1), (z0, -1)):                                    # its two sides back to the podium
        x = -0.2 - bulge
        face(k, "prop", [(x, DEEP, z), (back, DEEP, z), (back, h, z), (x, h, z)], (0, 0, s), R["plain"], CREAM)
    top_cap(k, _ccw(pts + [(back, z0), (back, z1)]), h, (0.45, 0.45, 0.46))
    if lod == 0:                                                        # pilasters between the pieces
        for p in pts[1:-1]:
            k.box("prop", (p[0] - 0.2, DEEP, p[1] - 0.35), (p[0] + 0.25, h, p[1] + 0.35), R["plain"], STONE, skip="yx")


def porte(k, z0, z1, lod, rng, back=-8.0):
    """The porte-cochere: a deep canopy on columns over the drive, lit edge, lit lobby behind."""
    y0, y1, x1 = 6.6, 7.6, 1.6
    if lod == 2:
        return
    k.box("prop", (back, y0, z0), (x1, y1, z1), R["plain"], (0.9, 0.88, 0.84), skip="x")
    for p0, p1 in (((x1, z1), (x1, z0)), ((back, z0), (x1, z0)), ((x1, z1), (back, z1))):
        _strip(k, p0, p1, y0 + 0.2, y1 - 0.2, 0.03)
    if lod == 0:
        for z in np.linspace(z0 + 2, z1 - 2, 4):                        # lights in the ceiling
            k.panel("band", (-3.0, y0 - 0.02, z), 6.0, 0.5, (0, -1, 0), R["plain"], (0.7, 0.7, 0.7), up=(1, 0, 0))
        for z in (z0 + 1.2, z1 - 1.2):
            for x in (0.4, -5.0):
                k.tube("prop", [(x, DEEP, z), (x, y0, z)], 0.35, 10, R["plain"], CREAM, caps=False)
    else:
        for z in (z0 + 1.2, z1 - 1.2):
            k.box("prop", (0.1, DEEP, z - 0.3), (0.7, y0, z + 0.3), R["plain"], CREAM, skip="yY")
    k.quad("neon", (back + 0.04, 0.0, z1 - 2), (back + 0.04, 0.0, z0 + 2), (back + 0.04, 5.2, z0 + 2), (back + 0.04, 5.2, z1 - 2), PALM["shop_2"],
           (1.0, 0.85, 0.65))
    k.quad("glass", (back + 0.1, 0.0, z1 - 2), (back + 0.1, 0.0, z0 + 2), (back + 0.1, 5.2, z0 + 2), (back + 0.1, 5.2, z1 - 2), R["plain"])


def pylon(k, z, h, lod):
    """A tall sign by the street with no name on it: a stone column, LED panels."""
    if lod == 2:
        return
    x0, x1 = -3.4, -0.3
    k.box("prop", (x0, DEEP, z - 1.3), (x1, h, z + 1.3), R["plain"], STONE, skip="y")
    k.box("prop", (x0 - 0.2, h, z - 1.5), (x1 + 0.2, h + 0.6, z + 1.5), R["plain"], (0.85, 0.83, 0.8))
    sign(k, (x1 + 0.02, h * 0.62, z), (1, 0, 0), 2.4, h * 0.5, lod, kind=1)
    if lod == 0:
        for s in (-1, 1):
            k.box("band", (x0 + 0.2, 1.0, z + s * 1.3 - 0.06), (x1 - 0.2, h - 0.4, z + s * 1.3 + 0.06), R["plain"], (0.8, 0.8, 0.8), skip="yY")


# ---- the three

def _curve():
    """resort_a's slab: a curve, concave to the street, in pieces of whole windows (6 m in front, 8 m behind)."""
    t, c, T = 0.1, 6.0, 20.0
    side = [(-22.0, 3.0)]
    for j in range(1, 5):
        x, z = side[-1]
        side.append((x + c * math.sin(j * t), z + c * math.cos(j * t)))
    front = [(x, -z) for x, z in side[::-1]] + side                 # from -z to +z
    back = []
    for i, (x, z) in enumerate(front):
        if 0 < i < len(front) - 1:
            d0 = unit(np.array([x - front[i - 1][0], z - front[i - 1][1]]))
            d1 = unit(np.array([front[i + 1][0] - x, front[i + 1][1] - z]))
            d = unit(d0 + d1)
            miter = T / math.cos(t / 2)
        else:
            j = i + 1 if i == 0 else i - 1
            d = unit(np.array([front[j][0] - x, front[j][1] - z]) * (1 if i == 0 else -1))
            miter = T
        n = np.array([-d[1], d[0]])                                    # to -x (behind)
        p = np.array([x, z]) + n * miter
        if not 0 < i < len(front) - 1:
            p = p + d * (-1.0 if i == 0 else 1.0)                       # the end pieces behind: whole windows too
        back.append(tuple(p))
    return front, back


def resort_a(lod):
    k = Kit(201)
    rng = np.random.default_rng(201)
    H = 128.0
    podium(k, -52.0, -8.0, -36.0, 36.0, lod)
    front, back = _curve()
    if lod == 2:
        front, back = [front[i] for i in (0, 3, 6, 9)], [back[i] for i in (0, 3, 6, 9)]
    slab(k, front + back[::-1], H, lod, edges=[front[0], front[-1], back[0], back[-1]] if lod < 2 else ())
    theatre(k, -30.0, 8.0, 4.0, 10.0, lod, rng)
    porte(k, 12.0, 34.0, lod, rng)
    pylon(k, -33.0, 26.0, lod)
    if lod < 2:                                                         # a sign on the crown, over the middle
        sign(k, (-21.0, H + 9.0, 0.0), (1, 0, 0), 18.0, 12.0, lod)
        k.box("prop", (-23.0, H, -9.0), (-21.2, H + 15.0, 9.0), R["plain"], (0.4, 0.4, 0.42), skip="y")
    k.anchors["top"] = np.array([0.0, H, 0.0])
    return k


def _wye(cx, cz, w, side, angles):
    """A Y in plan: three wings w wide, each side ``side`` long from the inner corner."""
    Lw = side + (w / 2) / math.tan(math.radians(60))
    r_in = (w / 2) / math.sin(math.radians(60))
    pts = []
    for a in angles:
        r = math.radians(a)
        d, n = np.array([math.cos(r), math.sin(r)]), np.array([-math.sin(r), math.cos(r)])
        c = np.array([cx, cz])
        pts += [tuple(c + d * Lw - n * w / 2), tuple(c + d * Lw + n * w / 2)]
        b = math.radians(a + 60)
        pts.append(tuple(c + np.array([math.cos(b), math.sin(b)]) * r_in))
    return pts


def resort_b(lod):
    k = Kit(202)
    rng = np.random.default_rng(202)
    H = 140.0
    podium(k, -58.0, -8.0, -36.0, 36.0, lod)
    Y = _wye(-30.0, 0.0, 18.0, 20.0, (60, 180, 300))
    slab(k, Y, H, lod, edges=[Y[0], Y[1], Y[6], Y[7]] if lod < 2 else ())
    if lod < 2:                                                         # a crown over the core, a sign on it
        core = ring(-37.0, -23.0, -7.0, 7.0)
        for i in range(4):
            p0, p1 = core[i], core[(i + 1) % 4]
            a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
            k.quad("prop", a + [0, H, 0], b + [0, H, 0], b + [0, H + 12, 0], a + [0, H + 12, 0], R["plain"], CREAM)
            _strip(k, p0, p1, H + 11.0, H + 11.6)
        top_cap(k, core, H + 12)
        sign(k, (-22.9, H + 6.5, 0.0), (1, 0, 0), 11.0, 8.0, lod, kind=1)
    theatre(k, -6.0, 30.0, 0.0, 11.0, lod, rng)
    porte(k, -34.0, -10.0, lod, rng)
    pylon(k, 33.0, 30.0, lod)
    k.anchors["top"] = np.array([0.0, H, 0.0])
    return k


def resort_c(lod):
    k = Kit(203)
    rng = np.random.default_rng(203)
    H = 104.0
    podium(k, -46.0, -8.0, -36.0, 36.0, lod)
    x0, x1 = -38.0, -18.0
    slab(k, ring(x0, x1, -20.0, 20.0), H, lod, edges=[(x1, -20.0), (x1, 20.0)] if lod < 2 else ())
    steps = [(20.0, 28.0, 92.0), (28.0, 34.0, 80.0)] if lod < 2 else [(20.0, 34.0, 86.0)]
    for za, zb, h in steps:
        for s in (1, -1):
            z0, z1 = (za, zb) if s > 0 else (-zb, -za)
            C = ring(x0 + 1.0, x1 - 1.0, z0, z1)
            for i in range(4):
                if i == (1 if s > 0 else 3):
                    continue                                            # its side against the higher block
                wall(k, "wash", C[i], C[(i + 1) % 4], POD - 0.4, h, 0.0, POD, STYLE, seg=1e9 if lod == 2 else 24.0)
                if lod < 2:
                    _strip(k, C[i], C[(i + 1) % 4], h - 0.8, h - 0.3)
            top_cap(k, C, h)
    if lod < 2:
        sign(k, (x1 + 0.4, H + 7.0, 0.0), (1, 0, 0), 22.0, 10.0, lod)
        k.box("prop", (x1 - 1.5, H, -11.5), (x1 + 0.3, H + 12.5, 11.5), R["plain"], (0.4, 0.4, 0.42), skip="y")
    theatre(k, -12.0, 24.0, 6.0, 9.5, lod, rng)
    porte(k, -34.0, -16.0, lod, rng)
    pylon(k, 30.0, 24.0, lod)
    k.anchors["top"] = np.array([0.0, H, 0.0])
    return k


SHADE = dict(reach=1.8, rays=32, floor=0.25, repeat=None)
RESORTS = {"resort_a": (resort_a, 3, 72.0, SHADE), "resort_b": (resort_b, 3, 72.0, SHADE), "resort_c": (resort_c, 3, 72.0, SHADE)}
