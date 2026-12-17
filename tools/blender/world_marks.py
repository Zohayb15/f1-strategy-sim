"""The landmarks: one of each, placed by hand (FORMAT.md, "The landmarks").

Las Vegas's sphere, lattice tower and big wheel; Suzuka's fair wheel; Singapore's three towers under
their terrace; Monaco's tunnel, yachts, jetty and casino; Baku's old wall, Maiden Tower and flame
towers; Yas Marina's hotel under its grid shell. Real sizes; front +x unless the table says.
Their own pictures (iron trusses, the diamond grid, limestone blocks) are painted here too.
"""

import math

import numpy as np

from world_atlas import R
from world_city import DEEP, CORNICE, face, ledges, mansard, rail, ring, wall
from world_desert import P as PALM
from world_kit import METRES, WHITE, Kit, unit
from world_paint import RNG, Sheet, fbm

BRONZE = (0.36, 0.29, 0.22)
HONEY = (1.0, 0.98, 0.95)                  # limestone: the picture is cream, the placed tint adds the rest
COPPER = (0.44, 0.63, 0.53)


# ---- pieces

def grid(k, mat, P, UV, tint=WHITE, centre=None, N=None):
    """A surface from a grid of points P[rows, cols]; normals from the grid (or given), away from ``centre``."""
    P = np.asarray(P, float)
    rows, cols = P.shape[:2]
    if N is None:
        du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0)
        N = np.cross(du, dv)
        ref = P - (centre if centre is not None else P.reshape(-1, 3).mean(0))
        weak = np.linalg.norm(N, axis=-1) < 1e-9
        N[weak] = ref[weak]
        N = unit(N)
        if np.sum(N * ref) < 0:
            N = -N
            flip = True
        else:
            flip = False
    else:
        N = unit(np.asarray(N, float))
        du, dv = np.gradient(P, axis=1), np.gradient(P, axis=0)
        flip = np.sum(np.cross(du, dv) * N) < 0
    i = (np.arange(rows - 1)[:, None] * cols + np.arange(cols - 1)[None, :]).reshape(-1)
    I = np.concatenate([np.stack([i, i + 1, i + cols + 1], 1), np.stack([i, i + cols + 1, i + cols], 1)])
    Q = P.reshape(-1, 3)
    area = np.linalg.norm(np.cross(Q[I[:, 1]] - Q[I[:, 0]], Q[I[:, 2]] - Q[I[:, 0]]), axis=1)
    I = I[area > 1e-8]
    k.add(mat, Q, N.reshape(-1, 3), np.asarray(UV, float).reshape(-1, 2), I[:, ::-1] if flip else I, tint)


def stone(k, p0, p1, y0, y1, tint=HONEY, mat="limestone", out=None):
    """A flat wall in metres (p0 on the left seen from outside, or facing ``out``), x, z."""
    if out is not None and np.dot(_out(p0, p1), np.asarray(out, float)) < 0:
        p0, p1 = p1, p0
    a, b = np.array([p0[0], 0, p0[1]], float), np.array([p1[0], 0, p1[1]], float)
    k.quad(mat, a + [0, y0, 0], b + [0, y0, 0], b + [0, y1, 0], a + [0, y1, 0], METRES, tint,
           st=(0, -y1, np.linalg.norm(b - a), -y0))


def drum(k, centre, r, y0, y1, n, tint=HONEY, mat="limestone", arc=(0, 2 * math.pi)):
    """A round wall, its outside out, uv in metres."""
    a = np.linspace(arc[0], arc[1], n + 1)
    cx, cz = centre
    P = np.array([[(cx + r * math.cos(t), y, cz + r * math.sin(t)) for t in a] for y in (y0, y1)])
    UV = np.array([[(r * t, -y) for t in a] for y in (y0, y1)])
    N = np.array([[(math.cos(t), 0, math.sin(t)) for t in a] for _ in (y0, y1)])
    grid(k, mat, P, UV, tint, N=N)


def column(k, mat, centres, halves, tint=WHITE, sides=(0, 1, 2, 3)):
    """A square column of four faces along a path of centres, ``halves`` its half widths; uv in metres."""
    faces = [((1, 0, 0), (0, 0, -1)), ((-1, 0, 0), (0, 0, 1)), ((0, 0, 1), (1, 0, 0)), ((0, 0, -1), (-1, 0, 0))]
    C, H = np.asarray(centres, float), np.asarray(halves, float)
    v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    for f in sides:
        o, r = (np.array(x, float) for x in faces[f])
        for i in range(len(C) - 1):
            a, b = C[i], C[i + 1]
            ha, hb = H[i], H[i + 1]
            k.quad(mat, a + o * ha - r * ha, a + o * ha + r * ha, b + o * hb + r * hb, b + o * hb - r * hb, METRES, tint,
                   st=(0, -v[i + 1], ha + hb, -v[i]))


def extrude(k, plan, y0, y1, mat, reg, tint=WHITE, top=True, top_tint=None):
    """Walls round a plan (x, z), any order, and a flat top."""
    P = np.asarray(plan, float)
    area = np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])
    if area > 0:
        P = P[::-1]
    for i in range(len(P)):
        p0, p1 = P[i], P[(i + 1) % len(P)]
        a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
        k.quad(mat, a + [0, y0, 0], b + [0, y0, 0], b + [0, y1, 0], a + [0, y1, 0], reg, tint)
    if top:
        k.plate(mat, [(x, y1, z) for x, z in P], (0, 1, 0), reg, top_tint or tint)


def _out(p0, p1):
    d = unit(np.array([p1[0] - p0[0], 0.0, p1[1] - p0[1]]))
    return np.array([-d[2], 0.0, d[0]])


# ---- Las Vegas

def sphere(lod):
    """A sphere of light 157 m across, cut by the ground 112 m up from it, on a dark plinth."""
    k = Kit(301)
    R0, cy = 78.5, 33.5
    nu, nv = ((48, 22), (24, 11), (12, 5))[lod]
    end = math.acos(-cy / R0)
    th = np.linspace(0, end, nv + 1)[:, None]
    ph = np.linspace(0, 2 * math.pi, nu + 1)[None, :]
    d = np.stack([np.sin(th) * np.cos(ph), np.cos(th) + 0 * ph, np.sin(th) * np.sin(ph)], -1)
    P = d * R0 + [0, cy, 0]
    UV = np.stack([ph / (2 * math.pi) + 0 * th, th / end + 0 * ph], -1)
    grid(k, "sphere_skin", P, UV, N=d)
    if lod < 2:
        r = R0 * math.sin(end)
        k.lathe("prop", [(r + 2.5, DEEP), (r + 2.5, 4.0), (r + 1.8, 4.6), (r - 0.5, 4.6)], (48, 24)[lod], R["plain"], (0.16, 0.16, 0.18))
        k.lathe("band", [(r + 2.56, 3.2), (r + 2.56, 3.8)], (48, 24)[lod], R["plain"], (0.7, 0.7, 0.7))
    return k


def lattice_tower(lod):
    """A half-size Paris tower: four curved legs to the first and second platforms, one shaft, a lantern."""
    k = Kit(302)
    n1, n2 = (10, 5, 2)[lod], (8, 4, 2)[lod]
    ys = np.linspace(0, 57.5, n1 + 1)
    for sx, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        f = 6.8 + 20.7 * (1 - ys / 57.5) ** 1.6
        C = np.stack([sx * f, ys, sz * f], 1)
        column(k, "lattice", C, 3.6 - 1.4 * ys / 57.5)
    ys = np.linspace(57.5, 140.0, n2 + 1)
    C = np.stack([0 * ys, ys, 0 * ys], 1)
    column(k, "lattice", C, 2.0 + 7.6 * ((140 - ys) / 82.5) ** 1.6)
    for y, h, t in ((28.5, 17.2, 2.0), (57.5, 10.4, 1.6), (138.0, 3.0, 4.0)):
        k.box("prop", (-h, y, -h), (h, y + t, h), R["metal"], BRONZE)
    if lod < 2:
        for s in range(4):                                              # the arches between the legs
            turn = s * 90
            m = Kit()
            t = np.linspace(-1, 1, 13 if lod == 0 else 7)
            z, y = 19.5 * t, 6.0 + 17.0 * np.sqrt(np.maximum(0, 1 - t * t))
            for i in range(len(t) - 1):
                a, b = np.array([21.0, y[i], z[i]]), np.array([21.0, y[i + 1], z[i + 1]])
                m.quad("lattice", a, b, b + [0, 1.8, 0], a + [0, 1.8, 0], METRES, WHITE, st=(z[i], 0, z[i + 1], 1.8))
            k.join(m, turn=turn)
        k.tube("prop", [(0, 142, 0), (0, 150, 0), (0, 165, 0)], [1.2, 0.5, 0.12], 6, R["metal"], BRONZE)
        k.box("prop", (-2.2, 142, -2.2), (2.2, 145, 2.2), R["metal"], BRONZE, skip="y")
    return k


def wheel(k, lod, Rw, hub, width, cabins, cab, legs, rim="band", seed=1, segs=(48, 24, 12)):
    """An observation wheel in the y-z plane: two rim chords and a lattice between, spokes, a hub, cabins, A-frames."""
    rng = np.random.default_rng(seed)
    n = segs[lod]
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    circle = lambda r, x: np.stack([np.full(n, x), hub + r * np.sin(a), r * np.cos(a)], 1)
    chord = max(0.25, Rw * 0.006)
    for x in (-width / 2, width / 2):
        k.tube("prop", circle(Rw, x), chord, (4, 3, 3)[lod], R["metal"], (0.85, 0.86, 0.88), caps=False, closed=True)
    if lod < 2:
        inner = circle(Rw - width * 0.6, 0)
        k.tube("prop", inner, chord * 0.8, 3, R["metal"], (0.85, 0.86, 0.88), caps=False, closed=True)
        A, B = circle(Rw, -width / 2), circle(Rw, width / 2)
        for i in range(n):                                              # the lattice between the chords
            j = (i + 1) % n
            for p, q in (((A, inner), (B, inner)) if lod == 0 else ()):
                k.quad("lattice", p[i], p[j], q[j], q[i], METRES, WHITE, st=(0, 0, np.linalg.norm(p[j] - p[i]), width))
            if rim:
                o = np.array([0, math.sin(a[i]), math.cos(a[i])]) * 0.3
                o2 = np.array([0, math.sin(a[j]), math.cos(a[j])]) * 0.3
                k.quad(rim, B[i] + o, B[j] + o2, A[j] + o2, A[i] + o, R["plain"], WHITE)
    spokes = (n // 2, n // 3, 0)[lod]
    for i in range(spokes):
        t = a[i * n // max(spokes, 1)]
        e = np.array([0, hub + Rw * math.sin(t), Rw * math.cos(t)])
        for x in (-width / 2, width / 2):
            k.rod("prop", (x * 1.6, hub, 0), e + [x, 0, 0], max(0.04, Rw * 0.0012), 3, R["metal"], (0.8, 0.8, 0.82))
    k.tube("prop", [(-width * 1.2, hub, 0), (width * 1.2, hub, 0)], Rw * 0.05, (12, 8, 4)[lod], R["metal"], (0.75, 0.76, 0.78))
    for x, z in legs:                                                   # the legs
        k.tube("prop", [(x, DEEP, z), (np.sign(x) * width * 1.2, hub, 0)], Rw * 0.022, (8, 6, 4)[lod], R["metal"], (0.82, 0.83, 0.85), caps=False)
    if lod == 2:
        return
    for i in range(cabins):
        t = 2 * math.pi * i / cabins
        cab(k, np.array([0, hub + (Rw + 0.4) * math.sin(t), (Rw + 0.4) * math.cos(t)]), t, lod, rng, i)


def _capsule(k, p, t, lod, rng, i):
    """A glass capsule outside the rim, its axis across the wheel."""
    out = np.array([0, math.sin(t), math.cos(t)])
    c = p + out * 2.6
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = (0, 0, 1), (1, 0, 0), (0, 1, 0), c
    prof = [(0.0, -4.0), (1.6, -3.3), (2.2, 0.0), (1.6, 3.3), (0.0, 4.0)]
    if lod == 0:
        k.lathe("glass", prof, 8, R["plain"], M=M)
    else:
        k.box("glass", c - [4.0, 2.0, 2.0], c + [4.0, 2.0, 2.0], R["plain"], skip="yY")
    k.rod("prop", p, c, 0.25, 4, R["metal"], (0.8, 0.8, 0.82))


def bigwheel(lod):
    """A 165 m observation wheel: 150 m across on A-frames, glass capsules, a terminal at its foot."""
    k = Kit(303)
    wheel(k, lod, 75.0, 88.0, 6.0, 28, _capsule, [(14, -34), (14, 34), (-14, -34), (-14, 34)], seed=303)
    n = (96, 48, 16)[lod]                                               # a ring of lamps on each face of the rim, seen from the side
    a = np.linspace(0, 2 * math.pi, n + 1)
    for x in (3.5, -3.5):
        for i in range(n):
            t0, t1 = (a[i], a[i + 1]) if x > 0 else (a[i + 1], a[i])   # wound to face out on both sides
            P = [np.array([x, 88.0 + r * math.sin(t), r * math.cos(t)]) for r, t in ((73.8, t0), (73.8, t1), (76.4, t1), (76.4, t0))]
            k.quad("band", *P, R["plain"], (0.7, 0.86, 1.0), normal=(np.sign(x), 0, 0))
    k.box("prop", (-14, DEEP, -36), (14, 9.0, 36), R["plain"], (0.9, 0.9, 0.9), skip="y")
    if lod < 2:
        k.quad("glass", (14.05, 1.0, 34), (14.05, 1.0, -34), (14.05, 7.5, -34), (14.05, 7.5, 34), R["plain"])
        k.box("prop", (-16, 9.0, -38), (16, 9.6, 38), R["plain"], (0.95, 0.95, 0.95))
    k.anchors["hub"] = np.array([0.0, 88.0, 0.0])
    return k


CAB = [(0.9, 0.15, 0.12), (0.98, 0.7, 0.1), (0.15, 0.55, 0.2), (0.12, 0.35, 0.85), (0.9, 0.35, 0.6), (0.95, 0.95, 0.95)]


def _gondola(k, p, t, lod, rng, i):
    """A coloured gondola hanging from the rim."""
    c = np.asarray(CAB[i % len(CAB)])
    q = p - [0, 0.6, 0]
    k.rod("prop", p, q, 0.08, 3, R["metal"], (0.7, 0.7, 0.7))
    k.box("prop", q + [-1.1, -2.6, -1.1], q + [1.1, -0.3, 1.1], R["plain"], c, skip="")
    if lod == 0:
        k.box("glass", q + [-1.12, -1.9, -0.9], q + [1.12, -0.8, 0.9], R["plain"], skip="yY")


def ferris(lod):
    """An amusement park's wheel, 50 m, coloured gondolas, a little fair at its foot."""
    k = Kit(304)
    wheel(k, lod, 22.0, 26.5, 2.2, 24, _gondola, [(4.5, -12), (4.5, 12), (-4.5, -12), (-4.5, 12)], seed=304, segs=(36, 18, 10))
    k.anchors["hub"] = np.array([0.0, 26.5, 0.0])
    if lod == 2:
        return k
    rng = np.random.default_rng(304)
    # a carousel: a striped cone roof on a drum, lit round the eaves
    cx, cz = 14.0, -14.0
    M = np.eye(4); M[:3, 3] = (cx, 0, cz)
    k.lathe("prop", [(5.0, 0.0), (5.0, 0.6), (4.6, 0.6)], 16, R["plain"], (0.85, 0.8, 0.7), M=M)
    for s in range(8 if lod == 0 else 4):
        arc = (s * 360 / (8 if lod == 0 else 4), (s + 1) * 360 / (8 if lod == 0 else 4))
        k.lathe("prop", [(5.6, 4.0), (0.0, 7.5)], 3, R["plain"], CAB[s % 4], M=M, arc=arc)
    k.tube("prop", [(cx, 0, cz), (cx, 4.0, cz)], 0.6, 8, R["plain"], (0.9, 0.85, 0.7))
    k.lathe("neon", [(5.62, 3.6), (5.62, 4.0)], 16, PALM["white"], (1.0, 0.85, 0.5), M=M)
    for i in range(4):                                                  # stalls with striped awnings
        z = -18 + 9 * i
        x = -13.0
        k.box("prop", (x - 2, 0, z - 2), (x + 2, 2.8, z + 2), R["plain"], (0.92, 0.9, 0.86), skip="y")
        tone = CAB[(i + 2) % len(CAB)]
        k.quad("prop", (x + 2, 2.8, z + 2.1), (x + 2, 2.8, z - 2.1), (x + 3.2, 2.2, z - 2.1), (x + 3.2, 2.2, z + 2.1), R["plain"], tone, both=True)
        k.quad("neon", (x + 2.02, 2.0, z + 1.6), (x + 2.02, 2.0, z - 1.6), (x + 2.02, 2.6, z - 1.6), (x + 2.02, 2.6, z + 1.6), PALM["white"],
               (1.0, 0.9, 0.7))
    return k


# ---- Singapore

def three_towers(lod):
    """Three hotel towers, each two slabs, and the long terrace across their tops, its end out over nothing."""
    k = Kit(305)
    top = 194.0
    for zc in (-90.0, 0.0, 90.0):
        for x0, x1 in ((-24.0, 0.0), (-60.0, -36.0)):
            C = ring(x0, x1, zc - 19.5, zc + 19.5)
            for i in range(4):
                wall(k, "facade_hotel", C[i], C[(i + 1) % 4], DEEP, top, 0.0, 0.0, "glass", seg=1e9 if lod == 2 else 24.0)
        if lod < 2:                                                     # the slabs meet over the atrium
            C = ring(-36.0, -24.0, zc - 19.5, zc + 19.5)
            for i in (1, 3):
                wall(k, "facade_hotel", C[i], C[(i + 1) % 4], 150.0, top, 0.0, 0.0, "glass")
            k.box("glass", (-36.0, DEEP, zc - 6), (-24.0, 150.0, zc + 6), R["plain"], skip="yY")
    deck = [(-6.0, -125.0), (-6.0, 188.0), (-14.0, 206.0), (-29.0, 215.0), (-44.0, 206.0), (-52.0, 188.0), (-52.0, -125.0)]
    extrude(k, deck, top, top + 7.0, "prop", R["plain"], (0.88, 0.88, 0.88), top_tint=(0.5, 0.58, 0.44))
    k.plate("terrace_under", [(x, top - 0.01, z) for x, z in deck], (0, -1, 0), R["plain"], (0.4, 0.39, 0.37))
    if lod < 2:
        k.quad("glass", (-6.0, top + 7.01, 150), (-6.0, top + 7.01, -110), (-18.0, top + 7.01, -110), (-18.0, top + 7.01, 150), R["plain"], normal=(0, 1, 0))
    P = np.asarray(deck, float)                                         # a dark band of windows round its side, a lit edge over it
    if np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]) > 0:
        P = P[::-1]
    for i in range(len(P)):
        p0, p1 = P[i], P[(i + 1) % len(P)]
        n = _out(p0, p1) * 0.05
        a, b = np.array([p0[0], 0, p0[1]]) + n, np.array([p1[0], 0, p1[1]]) + n
        if lod < 2:
            k.quad("glass", a + [0, top + 1.0, 0], b + [0, top + 1.0, 0], b + [0, top + 3.6, 0], a + [0, top + 3.6, 0], R["plain"])
        k.quad("terrace_edge", a + [0, top + 4.3, 0], b + [0, top + 4.3, 0], b + [0, top + 6.9, 0], a + [0, top + 6.9, 0], R["plain"], WHITE)
    return k


# ---- Monaco

def tunnel(lod):
    """10 m of the harbour tunnel: a pale wall on the land side with a dark dado, square columns open to
    the sea, cross beams, rows of lamps in the roof; a hotel's lower floors and a terrace on top."""
    k = Kit(306)
    c, pale, dado, soffit = (0.8, 0.78, 0.74), (0.9, 0.88, 0.83), (0.42, 0.42, 0.43), (0.62, 0.61, 0.58)
    if lod == 2:
        k.box("concrete", (-7.8, DEEP, -5), (-6.8, 6.0, 5), METRES, pale, skip="zZy")
        k.box("concrete", (-7.8, 6.0, -5), (7.8, 7.2, 5), METRES, soffit, skip="zZ")
        k.box("concrete", (6.8, 5.0, -5), (7.8, 6.0, 5), METRES, c, skip="zZY")
        k.box("concrete", (6.9, DEEP, -0.45), (7.7, 5.0, 0.45), METRES, c, skip="yYx")
        wall(k, "facade_old", (-1.0, 5.0), (-1.0, -5.0), 7.2, 17.1, 0.0, 7.2, "old", seg=1e9)
        return k
    # the land side: a wall, pale above a dark dado, a kerb
    k.quad("concrete", (-6.8, 1.3, 5), (-6.8, 1.3, -5), (-6.8, 6.0, -5), (-6.8, 6.0, 5), METRES, pale, st=(0, -6.0, 10, -1.3))
    k.quad("concrete", (-6.8, DEEP, 5), (-6.8, DEEP, -5), (-6.8, 1.3, -5), (-6.8, 1.3, 5), METRES, dado, st=(0, -1.3, 10, -DEEP))
    k.box("prop", (-6.8, 1.25, -5), (-6.7, 1.4, 5), R["metal"], (0.75, 0.75, 0.76), skip="zZx")
    k.box("concrete", (-6.8, DEEP, -5), (-6.35, 0.18, 5), METRES, (0.75, 0.74, 0.72), skip="zZyx")
    k.box("concrete", (-7.8, 6.0, -5), (7.8, 7.2, 5), METRES, soffit, skip="zZ")                 # the roof
    k.box("concrete", (6.8, 5.0, -5), (7.8, 6.0, 5), METRES, c, skip="zZY")                      # the beam over the columns
    for z in (-2.5, 2.5):                                               # columns, a cross beam over each
        k.box("concrete", (6.9, DEEP, z - 0.45), (7.7, 5.0, z + 0.45), METRES, c, skip="yY", bevel=0.05 if lod == 0 else 0)
        k.box("concrete", (-6.8, 5.35, z - 0.3), (6.8, 6.0, z + 0.3), METRES, soffit, skip="xXY")
    k.box("concrete", (6.8, DEEP, -5), (7.6, 1.0, 5), METRES, (0.7, 0.68, 0.65), skip="zZy")          # a low wall to the sea
    for x in (-3.2, 0.0, 3.2) if lod == 0 else (-3.2, 3.2):            # rows of lamps in the roof
        for z in (-3.75, -1.25, 1.25, 3.75):
            k.box("prop", (x - 0.22, 5.85, z - 0.55), (x + 0.22, 6.0, z + 0.55), R["metal"], (0.3, 0.3, 0.3), skip="Y")
            k.quad("lamp", (x - 0.16, 5.84, z + 0.48), (x - 0.16, 5.84, z - 0.48), (x + 0.16, 5.84, z - 0.48), (x + 0.16, 5.84, z + 0.48), R["plain"],
                   normal=(0, -1, 0), tint=(1.0, 0.86, 0.62) if x else WHITE)
    # on the roof: a hotel's lower floors, set back, and a terrace with a railing to the sea
    wall(k, "facade_old", (-1.0, 5.0), (-1.0, -5.0), 7.2, 17.1, 0.0, 7.2, "old")
    k.box("prop", (-1.0, 16.9, -5), (-0.55, 17.5, 5), R["plain"], (0.93, 0.92, 0.88), skip="zZx")
    k.box("prop", (-7.8, 17.1, -5), (-1.0, 17.3, 5), R["plain"], (0.5, 0.5, 0.5), skip="zZy")
    k.box("prop", (-1.0, 9.9, -5), (0.4, 10.1, 5), R["plain"], (0.93, 0.92, 0.88), skip="zZ")
    k.box("prop", (7.2, 7.2, -5), (7.8, 7.9, 5), R["plain"], (0.88, 0.86, 0.82), skip="zZy")       # the terrace's edge
    rail(k, (7.5, 5.0), (7.5, -5.0), 7.9, 1.0, PALM["rail_iron"])
    return k


def tunnel_end(lod):
    """The portal at a tunnel's end: piers and a deep lintel round the opening, face to +z."""
    k = Kit(307)
    c = (0.8, 0.78, 0.74)
    k.box("concrete", (-10.5, DEEP, -1.5), (-6.8, 7.2, 0), METRES, c, skip="yz")
    k.box("concrete", (6.8, DEEP, -1.5), (10.5, 7.2, 0), METRES, c, skip="yz")
    k.box("concrete", (-10.5, 5.6, -1.5), (10.5, 9.0, 0), METRES, c, skip="z")
    if lod < 2:
        k.box("prop", (-10.8, 9.0, -1.7), (10.8, 9.5, 0.3), R["plain"], (0.92, 0.9, 0.86))
    return k


def hull(k, L, B, D, fb, tint, lod, sheer=0.6, stripe=None):
    """A planing yacht's hull, bow to +z, waterline at y = 0, deck edge ``fb`` up."""
    ns = (16, 9, 5)[lod]
    sec = [(0.0, -1.0), (0.45, -0.8), (0.85, -0.35), (1.0, 0.1), (1.02, 0.6), (1.0, 1.0)]
    rows = []
    for j in range(ns + 1):
        s = j / ns
        bf = 1.0 if s < 0.5 else math.sqrt(max(0.0, 1 - ((s - 0.5) / 0.5) ** 2))
        bf = max(bf, 0.02) * (0.92 if s < 0.05 else 1.0)
        deck = fb + sheer * s * s
        row = []
        for side in (-1, 1):
            pts = sec if side > 0 else sec[::-1]
            for b, h in pts:
                hn = (h + 1) / 2
                y = h * D * (1 - 0.4 * s) if h < 0 else h * deck
                z = -L / 2 + L * s * (1 - 0.14 * (1 - min(1.0, hn * 1.3)))
                row.append((side * b * B / 2 * bf, y, z))
        rows.append(row)
    P = np.array(rows)
    uv = np.zeros(P.shape[:2] + (2,)) + 0.5
    grid(k, "prop", P, R["plain"].uv(uv), tint, centre=np.array([0.0, 0.0, 0.0]))
    k.plate("prop", P[0], (0, 0, -1), R["plain"], tint)
    deck = [P[j][0] for j in range(ns + 1)][::-1] + [P[j][-1] for j in range(ns + 1)]
    k.plate("prop", deck, (0, 1, 0), R["plain"], (0.88, 0.8, 0.68))
    return P


def _cabin(k, z0, z1, w, y0, h, rake, lod, tint=WHITE, aft=2.5):
    """A deckhouse whose sides lean in and whose front rakes back, a dark band of windows round it,
    its roof running on aft over an open deck."""
    def plan(w_, zb, zf, r):
        return np.array([(w_, zb), (w_, zf - r), (w_ * 0.45, zf), (-w_ * 0.45, zf), (-w_, zf - r), (-w_, zb)], float)
    lo = plan(w, z0, z1, rake)
    hi = plan(w - 0.3, z0, z1 - rake * 0.8, rake * 0.7)
    y1 = y0 + h
    for i in range(len(lo)):
        j = (i + 1) % len(lo)
        out = np.array([lo[i][1] - lo[j][1], 0, lo[j][0] - lo[i][0]])  # (dz, -dx) turned: checked below
        if np.dot(out, [lo[i][0] + lo[j][0], 0, lo[i][1] + lo[j][1] - (z0 + z1)]) < 0:
            out = -out
        q = lambda f: [np.array([lo[i][0] + (hi[i][0] - lo[i][0]) * f, y0 + h * f, lo[i][1] + (hi[i][1] - lo[i][1]) * f]),
                       np.array([lo[j][0] + (hi[j][0] - lo[j][0]) * f, y0 + h * f, lo[j][1] + (hi[j][1] - lo[j][1]) * f])]
        a0, b0 = q(0.0)
        a1, b1 = q(1.0)
        face(k, "prop", [a0, b0, b1, a1], out, R["plain"], tint)
        if i == len(lo) - 1:                                            # no windows on its back
            continue
        g0, h0 = q(0.32)
        g1, h1 = q(0.86)
        o = unit(out) * 0.03
        face(k, "glass", [g0 + o, h0 + o, h1 + o, g1 + o], out, R["plain"])
    roof = [(x, y1, z) for x, z in hi]
    roof[0] = (hi[0][0] + 0.2, y1, z0 - aft)
    roof[-1] = (hi[-1][0] - 0.2, y1, z0 - aft)
    k.plate("prop", roof, (0, 1, 0), R["plain"], (0.93, 0.93, 0.93))
    k.plate("prop", [(x, y1 - 0.15, z) for x, y_, z in roof], (0, -1, 0), R["plain"], (0.8, 0.8, 0.8))
    k.plate("prop", [(x, y0 + 0.01, z) for x, z in [(w, z0), (w, z0 - aft), (-w, z0 - aft), (-w, z0)]], (0, 1, 0), R["plain"], (0.88, 0.8, 0.68))
    if lod == 0:
        for s_ in (-1, 1):                                              # posts under the roof's aft corners
            k.rod("prop", (s_ * (w - 0.5), y0, z0 - aft + 0.4), (s_ * (w - 0.5), y1 - 0.1, z0 - aft + 0.4), 0.06, 4, R["metal"], (0.85, 0.85, 0.86))


def yacht(L, B, D, fb, decks, hull_tint, seed, sport=False, ports=False):
    """A motor yacht: white hull, deckhouses that step back (or, ``sport``, one long low one under a
    raked windscreen and an open hardtop), hull windows along its sides (``ports``)."""
    def build(lod):
        k = Kit(seed)
        hull(k, L, B, D, fb, hull_tint, lod, sheer=L * (0.035 if sport else 0.025))
        y = fb + 0.1
        if decks and lod < 2:                                           # a swim platform at the stern
            k.box("prop", (-B / 2 * 0.85, 0.25, -L / 2 - 1.6), (B / 2 * 0.85, 0.55, -L / 2 + 0.05), R["plain"], (0.84, 0.76, 0.64))
        if ports and lod < 2:                                           # a dark band of hull windows each side, midships
            for sd in (-1, 1):
                x = sd * (B / 2 * 1.01 + 0.04)
                z0, z1 = -L * 0.4, -L * 0.04
                q = [(x, fb * 0.5, z0), (x, fb * 0.5, z1), (x, fb * 0.72, z1), (x, fb * 0.72, z0)]
                if sd > 0:
                    q = [q[1], q[0], q[3], q[2]]
                face(k, "glass", [np.array(v) for v in q], (sd, 0, 0), R["plain"])
        if sport:                                                       # one long low deckhouse, a steep rake, an open hardtop
            if decks:
                _cabin(k, -L * 0.3, L * 0.26, B / 2 * 0.84, y, 2.1, L * 0.2, lod, aft=L * 0.04)
            if decks > 1 and lod < 2:
                yt, w, zc = y + 2.1, B / 2 * 0.6, -L * 0.1
                for sd in (-1, 1):
                    k.box("prop", (sd * w - 0.12, yt, zc - 0.2), (sd * w + 0.12, yt + 2.0, zc + 0.2), R["plain"], WHITE)
                k.box("prop", (-w - 0.3, yt + 2.0, zc - 3.2), (w + 0.3, yt + 2.2, zc + 1.4), R["plain"], WHITE)
                k.quad("glass", (w, yt, zc + 1.6), (-w, yt, zc + 1.6), (-w, yt + 1.0, zc + 1.2), (w, yt + 1.0, zc + 1.2), R["plain"], both=True)
        else:
            for i in range(decks):
                z0 = -L * (0.36 - 0.06 * i)
                z1 = L * (0.22 - 0.09 * i)
                w = B / 2 * (0.86 - 0.12 * i)
                _cabin(k, z0, z1, w, y + i * 2.7, 2.7, L * (0.1 + 0.04 * i), lod, aft=L * (0.06 + 0.03 * i))
        if decks and not sport and lod < 2:                             # a radar arch and a mast on the top deck
            yt = y + decks * 2.7
            w = B / 2 * (0.86 - 0.12 * (decks - 1)) * 0.7
            zc = -L * 0.05
            for sd in (-1, 1):
                k.box("prop", (sd * w - 0.15, yt, zc - 0.8), (sd * w + 0.15, yt + 2.0, zc + 0.3), R["plain"], WHITE)
            k.box("prop", (-w - 0.15, yt + 2.0, zc - 0.9), (w + 0.15, yt + 2.3, zc + 0.4), R["plain"], WHITE)
            k.rod("prop", (0, yt + 2.3, zc), (0, yt + 4.5, zc - 0.3), 0.1, 4, R["metal"], (0.9, 0.9, 0.9))
        if decks and lod == 0:                                          # a rail round the foredeck
            k.tube("prop", [(B / 2 * 0.92, fb + 1.0 + 0.3, L * 0.1), (B / 4, fb + 1.0 + 0.5, L * 0.42), (0, fb + 1.0 + 0.6, L * 0.48),
                            (-B / 4, fb + 1.0 + 0.5, L * 0.42), (-B / 2 * 0.92, fb + 1.0 + 0.3, L * 0.1)], 0.04, 3, R["metal"], (0.85, 0.85, 0.86), caps=False)
        if not decks:                                                   # an open boat: a console, a screen, an outboard
            k.box("prop", (-0.5, fb, -0.6), (0.5, fb + 1.0, 0.4), R["plain"], WHITE, skip="y")
            k.quad("glass", (0.5, fb + 1.0, 0.45), (-0.5, fb + 1.0, 0.45), (-0.5, fb + 1.5, 0.2), (0.5, fb + 1.5, 0.2), R["plain"], both=True)
            k.box("prop", (-0.35, -0.6, -L / 2 - 0.6), (0.35, fb + 0.6, -L / 2), R["plain"], (0.15, 0.15, 0.16))
        return k
    return build


def jetty(lod):
    """A 20 m floating pontoon, timber deck, cleats; boats tie up along its sides."""
    k = Kit(310)
    k.box("concrete", (-1.5, -0.6, -10), (1.5, 0.45, 10), METRES, (0.72, 0.72, 0.7), skip="zZy")
    k.quad("prop", (1.45, 0.47, 9.98), (1.45, 0.47, -9.98), (-1.45, 0.47, -9.98), (-1.45, 0.47, 9.98), R["slats"], (0.66, 0.55, 0.42),
           normal=(0, 1, 0))
    if lod < 2:
        for z in (-7, 0, 7):
            for x in (-1.3, 1.3):
                k.box("prop", (x - 0.1, 0.47, z - 0.25), (x + 0.1, 0.62, z + 0.25), R["metal"], (0.3, 0.3, 0.32), skip="y")
        if lod == 0:
            k.tube("prop", [(0, 0.47, 0), (0, 1.1, 0)], 0.12, 8, R["metal"], (0.85, 0.85, 0.85))
            k.box("neon", (-0.12, 1.1, -0.12), (0.12, 1.35, 0.12), PALM["white"], (1.0, 0.9, 0.7), skip="y")
    return k


def casino(lod):
    """A Belle Epoque casino on its square: stone front, twin corner towers with copper domes, copper roof."""
    k = Kit(311)
    rng = np.random.default_rng(311)
    cream = (0.97, 0.93, 0.84)
    x0, x1, z0, z1 = -32.0, 0.0, -30.0, 30.0
    C = ring(x0, x1, z0, z1)
    for i in range(4):
        wall(k, "facade_stone", C[i], C[(i + 1) % 4], DEEP, 17.5, 0.0, 3.5, "stone", tint=cream)
    if lod < 2:
        ledges(k, C, CORNICE, tint=(0.97, 0.95, 0.9))
    mansard(k, x0, x1, z0, z1, 17.5, 4.5, 2.6, COPPER, lod, rng, [z for z in np.arange(-22.5, 23, 6.4) if abs(z) > 6] if lod < 2 else [])
    for zc in (-25.5, 25.5):                                            # the twin towers on the front corners
        T = ring(-9.0, 0.6, zc - 4.8, zc + 4.8)
        for i in range(4):
            wall(k, "facade_stone", T[i], T[(i + 1) % 4], DEEP, 27.0, 0.0, 3.5, "stone", tint=cream)
        if lod < 2:
            ledges(k, T, CORNICE, tint=(0.97, 0.95, 0.9))
        M = np.eye(4); M[:3, 3] = (-4.2, 27.0, zc)
        k.lathe("prop", [(5.2, 0.0), (5.2, 1.0), (4.9, 2.4), (3.8, 4.5), (2.0, 6.2), (0.6, 6.8)], (16, 10, 6)[lod], R["slats"], COPPER, M=M)
        if lod < 2:
            k.tube("prop", [(-4.2, 33.6, zc), (-4.2, 36.5, zc)], [0.55, 0.05], 6, R["metal"], COPPER)
    # the middle: a pavilion with three tall arches and a clock under a pediment
    k.box("prop", (0.0, DEEP, -8.0), (1.6, 19.5, 8.0), R["plain"], cream, skip="y")
    if lod < 2:
        for z in (-4.6, 0.0, 4.6):
            r = 1.7
            k.quad("glass", (1.62, 0.3, z + r), (1.62, 0.3, z - r), (1.62, 7.5, z - r), (1.62, 7.5, z + r), R["plain"])
            t = np.linspace(0, math.pi, 9 if lod == 0 else 5)
            pts = [(1.62, 7.5 + r * math.sin(a), z + r * math.cos(a)) for a in t]
            k.add("glass", pts + [(1.62, 7.5, z)], [(1, 0, 0)] * (len(pts) + 1), np.full((len(pts) + 1, 2), 0.5),
                  [(len(pts), i + 1, i) for i in range(len(pts) - 1)])
            k.quad("neon", (1.6, 0.3, z + r * 0.9), (1.6, 0.3, z - r * 0.9), (1.6, 7.0, z - r * 0.9), (1.6, 7.0, z + r * 0.9), PALM["shop_1"], (1.0, 0.85, 0.6))
        k.panel("prop", (1.63, 15.0, 0.0), 2.4, 2.4, (1, 0, 0), R["plain"], (0.9, 0.85, 0.55))      # the clock
        k.add("prop", [(1.6, 19.5, 8.6), (1.6, 19.5, -8.6), (1.6, 23.0, 0.0)], [(1, 0, 0)] * 3, R["plain"].uv(np.full((3, 2), 0.5)), [(0, 1, 2)], cream)
        k.add("prop", [(-1.0, 19.5, 8.6), (1.6, 19.5, 8.6), (1.6, 23.0, 0.0), (-1.0, 23.0, 0.0)], [(0, 0.92, 0.39)] * 4, R["plain"].uv(np.full((4, 2), 0.5)),
              [(0, 1, 2), (0, 2, 3)], COPPER)
        k.add("prop", [(1.6, 19.5, -8.6), (-1.0, 19.5, -8.6), (-1.0, 23.0, 0.0), (1.6, 23.0, 0.0)], [(0, 0.92, -0.39)] * 4, R["plain"].uv(np.full((4, 2), 0.5)),
              [(0, 1, 2), (0, 2, 3)], COPPER)
        for z in np.linspace(-27, 27, 10):                              # lamps along the front
            if abs(z) < 9:
                continue
            k.rod("prop", (1.2, 0, z), (1.2, 3.6, z), 0.07, 5, R["metal"], (0.12, 0.12, 0.12))
            k.box("neon", (1.0, 3.6, z - 0.2), (1.4, 4.1, z + 0.2), PALM["white"], (1.0, 0.86, 0.6))
    return k


# ---- Baku

def oldwall(lod):
    """8 m of the old town's wall: limestone, a sloping foot, merlons along the walk on top."""
    k = Kit(312)
    stone(k, (0.0, 4.0), (0.0, -4.0), DEEP, 9.0)
    stone(k, (-3.0, -4.0), (-3.0, 4.0), DEEP, 9.6, (0.85, 0.75, 0.6))
    k.plate("limestone", [(0, 9.0, 4), (0, 9.0, -4), (-3, 9.0, -4), (-3, 9.0, 4)], (0, 1, 0), METRES, (0.86, 0.84, 0.8))
    if lod < 2:
        k.quad("limestone", (0.55, DEEP, 4), (0.55, DEEP, -4), (0.0, 2.2, -4), (0.0, 2.2, 4), METRES, (0.94, 0.92, 0.88), st=(0, -2.2, 8, 2))
        for z in (-3.0, -1.0, 1.0, 3.0):
            m = 0.6 if lod == 0 else 0.6
            k.box("limestone", (-0.7, 9.0, z - m), (0.0, 10.2, z + m), METRES, HONEY, skip="y")
            if lod == 0:
                k.quad("prop", (0.01, 9.35, z + 0.08), (0.01, 9.35, z - 0.08), (0.01, 9.95, z - 0.08), (0.01, 9.95, z + 0.08), R["plain"], (0.15, 0.13, 0.11))
    else:
        k.quad("limestone", (0.0, 9.0, 4), (0.0, 9.0, -4), (0.0, 10.2, -4), (0.0, 10.2, 4), METRES, HONEY, st=(0, -10.2, 8, -9))
    return k


def oldwall_tower(lod):
    """A round tower in the wall's line, 10 m across, its top crenellated."""
    k = Kit(313)
    n = (20, 12, 8)[lod]
    drum(k, (-1.5, 0.0), 5.0, DEEP, 12.5, n)
    k.plate("limestone", [(-1.5 + 5 * math.cos(a), 12.5, 5 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)], (0, 1, 0),
            METRES, (0.86, 0.84, 0.8))
    if lod < 2:
        M = np.eye(4); M[:3, 3] = (-1.5, 0, 0)
        k.lathe("limestone", [(5.6, DEEP), (5.6, 1.5), (5.0, 3.0)], n, METRES, (0.94, 0.92, 0.88), M=M, st=(0, 0, 30, 5))
        for i in range(10 if lod == 0 else 6):
            a = 2 * math.pi * i / (10 if lod == 0 else 6)
            m = Kit()
            m.box("limestone", (4.3, 12.5, -0.7), (5.0, 13.7, 0.7), METRES, HONEY, skip="y")
            k.join(m, move=(-1.5, 0, 0), turn=-math.degrees(a) + 90)
    return k


def maiden_tower(lod):
    """The Maiden Tower: a round keep 29 m high with a long buttress to +x, ribbed in its upper part."""
    k = Kit(314)
    n = (28, 16, 10)[lod]
    r = 8.25
    drum(k, (0.0, 0.0), r, DEEP, 29.0, n, (0.9, 0.87, 0.82), arc=(0.42, 2 * math.pi - 0.42))
    stone(k, (r * math.cos(0.42), -r * math.sin(0.42)), (r + 4.0, -2.8), DEEP, 28.0, (0.92, 0.9, 0.85), out=(0.3, 0, -1))
    stone(k, (r + 4.0, -2.8), (r + 4.0, 2.8), DEEP, 28.0, (0.94, 0.92, 0.88), out=(1, 0, 0))
    stone(k, (r + 4.0, 2.8), (r * math.cos(0.42), r * math.sin(0.42)), DEEP, 28.0, (0.92, 0.9, 0.85), out=(0.3, 0, 1))
    k.plate("limestone", [(r * math.cos(a), 29.0, r * math.sin(a)) for a in np.linspace(0.42, 2 * math.pi - 0.42, n)],
            (0, 1, 0), METRES, (0.82, 0.8, 0.76))
    k.plate("limestone", [(r * math.cos(0.42), 28.0, -r * math.sin(0.42)), (r + 4.0, 28.0, -2.8), (r + 4.0, 28.0, 2.8), (r * math.cos(0.42), 28.0, r * math.sin(0.42))],
            (0, 1, 0), METRES, (0.82, 0.8, 0.76))
    if lod < 2:
        M = np.eye(4)
        for y in (17.0, 23.0):                                          # the bands round its upper part
            k.lathe("limestone", [(r + 0.25, y), (r + 0.25, y + 0.5)], n, METRES, (0.95, 0.93, 0.89), M=M, st=(0, 0, 50, 0.5))
        for y in (6.0, 12.0, 18.0, 24.0):                               # small windows
            for a in (1.6, 3.1, 4.7):
                p = np.array([r * math.cos(a) * 1.002, y, r * math.sin(a) * 1.002])
                k.panel("prop", p, 0.5, 1.2, (math.cos(a), 0, math.sin(a)), R["plain"], (0.12, 0.1, 0.08))
    return k


def flame_tower(lod):
    """A flame of glass: a rounded triangle in plan that swells, then narrows to a sloping point, 182 m."""
    k = Kit(315)
    nu, nv = ((36, 30), (18, 14), (9, 6))[lod]
    t = np.linspace(0, 2 * math.pi, nu + 1)
    rad = 1 + 0.16 * np.cos(3 * t)                                     # three soft corners
    peak, low = 182.0, 138.0
    tops = low + (peak - low) * (0.5 + 0.5 * np.cos(t)) ** 1.3          # highest towards +x
    rows, uv = [], []
    for j in range(nv + 1):
        f = j / nv
        row, row_uv = [], []
        for i in range(nu + 1):
            y = tops[i] * f
            h = y / peak
            r = 21.0 * (1 + 0.14 * math.sin(math.pi * min(1.0, h * 1.6))) * (1 - f ** 2.6) ** 0.6 + 0.3
            lean = 9.0 * h * h
            row.append((r * rad[i] * math.cos(t[i]) + lean, y, r * rad[i] * math.sin(t[i])))
        rows.append(row)
    P = np.array(rows)
    around = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[0], axis=0), axis=1))])
    UV = np.stack([np.broadcast_to(around, P.shape[:2]), -P[..., 1]], -1)
    grid(k, "flame_skin", P, UV, centre=np.array([4.0, 80.0, 0.0]))
    if lod < 2:
        M = np.eye(4)
        k.lathe("concrete", [(27.0, DEEP), (27.0, 1.2), (22.5, 1.2)], (24, 12)[lod], METRES, (0.75, 0.73, 0.7), M=M, st=(0, 0, 160, 3))
    return k


# ---- Yas Marina

def marina_hotel(lod):
    """Two hotel blocks either side of the road, a two-floor bridge across it, one grid shell over all.

    The road runs through along z at x = 0; nothing comes lower than 9 m within 12 m of it."""
    k = Kit(316)
    glass = (0.95, 0.97, 1.0)
    for x0, x1, hl, H, s in ((-36.0, -13.5, 60.0, 36.0, 1), (13.5, 34.0, 55.0, 32.0, -1)):
        C = ring(x0, x1, -hl, hl)
        for i in range(4):
            wall(k, "facade_glass", C[i], C[(i + 1) % 4], DEEP, H, 0.0, 0.0, "glass", seg=1e9 if lod == 2 else 24.0, tint=glass)
        k.plate("prop", [(x, H, z) for x, z in C[::-1]], (0, 1, 0), R["plain"], (0.5, 0.5, 0.52))
        if lod < 2:                                                     # a canopy and a lit lobby on the road side
            xf = x1 if s > 0 else x0
            k.box("prop", (min(xf, xf + 1.2 * s), 5.6, -hl + 4), (max(xf, xf + 1.2 * s), 6.2, hl - 4), R["plain"], (0.92, 0.92, 0.93))
            xq = xf + 0.1 * s
            for zc in np.arange(-hl + 8, hl - 7, 10.0):                # lit lobby windows, 6 m each
                z0, z1 = (zc + 3, zc - 3) if s > 0 else (zc - 3, zc + 3)
                k.quad("neon", (xq, 0.2, z0), (xq, 0.2, z1), (xq, 5.0, z1), (xq, 5.0, z0), PALM["shop_2"], (1.0, 0.92, 0.8))
    # the bridge: two floors from 9 to 16 m, z = 18 to 32
    B = ring(-13.6, 13.6, 18.0, 32.0)
    for i in (1, 3):
        wall(k, "facade_glass", B[i], B[(i + 1) % 4], 9.0, 16.0, 0.0, 9.0, "glass", tint=glass)
    k.plate("prop", [(x, 16.0, z) for x, z in B[::-1]], (0, 1, 0), R["plain"], (0.5, 0.5, 0.52))
    k.plate("prop", [(x, 9.0, z) for x, z in B], (0, -1, 0), R["plain"], (0.78, 0.78, 0.8))
    if lod < 2:
        for z in (17.6, 32.4):                                          # white edge beams
            k.box("prop", (-13.6, 8.6, z - 0.4), (13.6, 9.4, z + 0.4), R["plain"], (0.94, 0.94, 0.95))
    # the shell: arches across x, 92 m wide and 60 m high in the middle; at its ends it comes down
    # either side of the road (x = +-14), an arch 16 m high over it
    nz, na = ((48, 24), (24, 12), (10, 6))[lod]
    zs = np.linspace(-1, 1, nz + 1)
    a = np.linspace(0, math.pi, na + 1)
    rows = []
    for z in zs:
        e = (1 - abs(z) ** 3.0) ** 0.5
        span = 14.0 + 32.0 * e
        top = 16.0 + 44.0 * e
        rows.append([(span * math.cos(t), top * math.sin(t) ** 0.5, z * 100.0) for t in a])
    P = np.array(rows)
    arc = np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1)
    UV = np.stack([P[..., 2], arc], -1)
    grid(k, "gridshell", P, UV, centre=np.array([0.0, 0.0, 0.0]))
    k.anchors["bridge"] = np.array([0.0, 9.0, 25.0])
    return k


def garden(lod):
    """A formal garden 40 m by 30 m: lawn beds in clipped hedges, gravel paths, flowers, a round
    pavilion in the middle; anchors palm_1 to palm_4 for low palms at its corners."""
    k = Kit(317)
    k.plate("gravel", [(15, 0.02, 20), (15, 0.02, -20), (-15, 0.02, -20), (-15, 0.02, 20)], (0, 1, 0), METRES, (1.0, 0.97, 0.9))
    hedge = (0.55, 0.75, 0.5)
    beds = [(sx * 2.0, sx * 13.5, sz * 8.0, sz * 18.5) for sx in (-1, 1) for sz in (-1, 1)] + [(sx * 8.0, sx * 13.5, -5.0, 5.0) for sx in (-1, 1)]
    for bed in beds:
        x0, x1 = sorted(bed[:2])
        z0, z1 = sorted(bed[2:])
        k.box("grass", (x0, 0.0, z0), (x1, 0.12, z1), METRES, (1.05, 1.1, 1.0), skip="y")
        if lod == 2:
            continue
        for q in ((x0, z0, x1, z0 + 0.6), (x0, z1 - 0.6, x1, z1), (x0, z0 + 0.6, x0 + 0.6, z1 - 0.6), (x1 - 0.6, z0 + 0.6, x1, z1 - 0.6)):
            k.box("grass", (q[0], 0.12, q[1]), (q[2], 0.95, q[3]), METRES, hedge, skip="y")
        for i, c in enumerate(((0.9, 0.45, 0.55),) if lod == 0 else ()):   # rings of flowers, flat
            e = 1.4 + 1.1 * i
            xa, xb, za, zb = x0 + e, x1 - e, z0 + e, z1 - e
            if xb - xa < 1.6 or zb - za < 1.6:
                break
            for q in ((xa, za, xb, za + 0.7), (xa, zb - 0.7, xb, zb), (xa, za + 0.7, xa + 0.7, zb - 0.7), (xb - 0.7, za + 0.7, xb, zb - 0.7)):
                k.quad("prop", (q[2], 0.2, q[3]), (q[2], 0.2, q[1]), (q[0], 0.2, q[1]), (q[0], 0.2, q[3]), R["plain"], c, normal=(0, 1, 0))
    # the round middle: a gravel circle, a ring of hedge, a pavilion of eight columns under a dome
    if lod < 2:
        k.lathe("grass", [(6.0, 0.0), (6.0, 0.9), (5.3, 0.9), (5.3, 0.12)], (24, 12)[lod], METRES, hedge)
        k.lathe("gravel", [(5.3, 0.13), (0.0, 0.13)], (24, 12)[lod], METRES, (1.02, 1.0, 0.94))
    stone = (0.95, 0.93, 0.88)
    k.lathe("prop", [(3.4, 0.0), (3.4, 0.45), (0.0, 0.45)], (16, 10, 6)[lod], R["plain"], stone)
    if lod < 2:
        for i in range(8):
            t = i * math.pi / 4
            k.rod("prop", (2.9 * math.cos(t), 0.45, 2.9 * math.sin(t)), (2.9 * math.cos(t), 2.9, 2.9 * math.sin(t)), 0.16, 6, R["plain"], stone)
    k.lathe("prop", [(3.3, 2.9), (3.3, 3.2), (2.6, 3.4), (1.6, 3.8), (0.2, 3.95)], (16, 10, 6)[lod], R["slats"], COPPER)
    for i, (x, z) in enumerate(((-14.3, -19.3), (14.3, 19.3), (14.3, -19.3), (-14.3, 19.3))):
        k.anchors[f"palm_{i + 1}"] = np.array([x, 0.0, z])                # low palms (palm_a) stand here
    return k


def pool(lod):
    """The harbour's open-air pool, 60 m by 30 m: blue water in a white deck, low stands along -x,
    small white buildings at both ends."""
    k = Kit(318)
    white = (0.95, 0.95, 0.94)
    x0, x1, z0, z1 = -5.0, 13.0, -25.0, 25.0                            # the water
    d = 0.3
    for lo, hi in (((-15, 0, -30), (x0, d, 30)), ((x1, 0, -30), (15, d, 30)), ((x0, 0, -30), (x1, d, z0)), ((x0, 0, z1), (x1, d, 30))):
        k.box("concrete", lo, hi, METRES, (1.12, 1.12, 1.1), skip="y")
    blue = (0.22, 0.62, 0.82)
    k.quad("prop", (x1, 0.02, z1), (x1, 0.02, z0), (x0, 0.02, z0), (x0, 0.02, z1), R["plain"], blue, normal=(0, 1, 0))
    if lod < 2:                                                         # the basin's inner walls, the lane lines
        for a, b in (((x0, z0), (x0, z1)), ((x1, z1), (x1, z0)), ((x1, z0), (x0, z0)), ((x0, z1), (x1, z1))):
            A, B = np.array([a[0], 0, a[1]], float), np.array([b[0], 0, b[1]], float)
            k.quad("prop", B + [0, 0.02, 0], A + [0, 0.02, 0], A + [0, d, 0], B + [0, d, 0], R["plain"], (0.7, 0.88, 0.95))
        if lod == 0:
            for i in range(1, 8):
                x = x0 + i * (x1 - x0) / 8
                k.quad("prop", (x + 0.12, 0.03, z1 - 2), (x + 0.12, 0.03, z0 + 2), (x - 0.12, 0.03, z0 + 2), (x - 0.12, 0.03, z1 - 2),
                       R["plain"], (0.1, 0.3, 0.55), normal=(0, 1, 0))
            for z in (z0 + 0.4, z1 - 0.4):                              # rope lines of floats at the ends
                k.box("prop", (x0, 0.02, z - 0.08), (x1, 0.12, z + 0.08), R["plain"], (0.9, 0.3, 0.2), skip="y")
    # low stands along -x: four steps, a thin roof on posts
    for i in range(4):
        k.box("prop", (-15.0, d, -18.0), (-7.0 - 1.6 * i, d + 0.5 * (i + 1), 18.0), R["plain"], white, skip="y")
    if lod < 2:
        for z in np.linspace(-18, 18, 5):
            k.rod("prop", (-14.6, d + 2.0, z), (-14.6, 4.4, z), 0.1, 4, R["metal"], white)
        k.box("prop", (-15.2, 4.4, -18.5), (-8.5, 4.6, 18.5), R["plain"], white)
    # small white buildings across both ends: glass below, a flat roof
    for za, zb in ((-30.0, -26.5), (26.5, 30.0)):
        k.box("prop", (-15.0, 0.0, za), (15.0, 4.6, zb), R["plain"], white, skip="y")
        if lod < 2:
            zf = zb if za < 0 else za
            sgn = 1 if za < 0 else -1
            for xa in np.arange(-13.0, 13.0, 4.0):
                p = [(xa + 3.0, 0.6, zf + 0.02 * sgn), (xa, 0.6, zf + 0.02 * sgn), (xa, 3.4, zf + 0.02 * sgn), (xa + 3.0, 3.4, zf + 0.02 * sgn)]
                if sgn > 0:
                    p = [p[1], p[0], p[3], p[2]]
                k.quad("glass", *p, R["plain"])
            k.box("prop", (-15.2, 4.6, za - 0.2), (15.2, 4.9, zb + 0.2), R["plain"], (0.88, 0.88, 0.86))
    return k


# ---- pictures

def paint_lattice():
    """Iron: one square truss panel that repeats, chords on its edges, a big X and a fine lattice."""
    n = 256
    s = Sheet(n, n, BRONZE, alpha=0.0)
    rng = RNG(21)
    w = lambda m: m * n / 3.5
    for x in (0, n):
        s.rect(x - w(0.16), 0, x + w(0.16), n, BRONZE, alpha=1.0)
        s.rect(0, x - w(0.12), n, x + w(0.12), BRONZE, alpha=1.0)
    s.line(0, 0, n, n, w(0.13), BRONZE, alpha=1.0)
    s.line(n, 0, 0, n, w(0.13), BRONZE, alpha=1.0)
    for i in range(-8, 9):                                              # the fine lattice
        c = i * n / 8
        s.line(c, 0, c + n, n, w(0.035), BRONZE, alpha=1.0)
        s.line(c, n, c + n, 0, w(0.035), BRONZE, alpha=1.0)
    shade = 1 + 0.08 * fbm(n, n, 4, 4, 3, rng)
    s.rgb *= shade[..., None]
    return np.dstack([np.clip(s.rgb, 0, 1), s.a])


def paint_grid():
    """The grid shell: one diamond of white steel round a pale glass panel (a little seen through)."""
    n = 256
    steel = (0.93, 0.94, 0.95)
    s = Sheet(n, n, (0.72, 0.8, 0.86), alpha=0.28)
    for a, b, c, d in ((0, n / 2, n / 2, 0), (n / 2, 0, n, n / 2), (n, n / 2, n / 2, n), (n / 2, n, 0, n / 2)):
        s.line(a, b, c, d, 14, steel, alpha=1.0)
    s.disc(n / 2, 0, 10, steel, alpha=1.0); s.disc(0, n / 2, 10, steel, alpha=1.0)
    s.disc(n, n / 2, 10, steel, alpha=1.0); s.disc(n / 2, n, 10, steel, alpha=1.0)
    return np.dstack([np.clip(s.rgb, 0, 1), s.a])


def paint_ashlar():
    """Limestone blocks in courses, 4 m square, a pale warm cream (a near-white tint keeps it pale)."""
    n = 256
    px = n / 4.0
    s = Sheet(n, n, (0.95, 0.93, 0.88))
    rng = RNG(23)
    course = 0.5
    for r in range(8):
        y0 = r * course * px
        x = rng.uniform(0, 0.8)
        edges = [x]
        while x < 4.0 + 1.5:
            x += rng.uniform(0.6, 1.3)
            edges.append(x)
        for a, b in zip(edges[:-1], edges[1:]):
            tone = rng.uniform(0.93, 1.05)
            for off in (0, -4.0):
                s.rect((a + off) * px, y0, (b + off) * px, y0 + course * px, (0.95 * tone, 0.93 * tone, 0.88 * tone))
                s.rect((a + off) * px, y0, (a + off) * px + 1.5, y0 + course * px, (0.77, 0.74, 0.68))
        s.rect(0, y0, n, y0 + 1.5, (0.77, 0.74, 0.68))
    s.rgb *= (1 + 0.06 * fbm(n, n, 8, 8, 4, rng) + 0.03 * fbm(n, n, 64, 64, 2, rng))[..., None]
    s.grime(0.06, rng, 16, color=(0.74, 0.71, 0.64))
    return np.clip(s.rgb, 0, 1)


SHADE = dict(reach=2.0, rays=24, floor=0.3, repeat=None)
MODULE = dict(reach=2.0, rays=24, floor=0.3)
MARKS = {
    "sphere": (sphere, 3, None, None),
    "lattice_tower": (lattice_tower, 3, None, None),
    "bigwheel": (bigwheel, 3, None, None),
    "ferris": (ferris, 3, None, None),
    "three_towers": (three_towers, 3, None, SHADE),
    "tunnel": (tunnel, 3, 10.0, MODULE),
    "tunnel_end": (tunnel_end, 3, None, SHADE),
    "yacht_a": (yacht(45.0, 8.6, 3.0, 3.2, 3, (0.97, 0.97, 0.96), 307, ports=True), 3, None, SHADE),
    "yacht_b": (yacht(25.0, 6.0, 2.0, 2.2, 2, (0.97, 0.97, 0.97), 308, sport=True), 3, None, SHADE),
    "boat": (yacht(9.0, 3.0, 0.8, 1.0, 0, (0.96, 0.96, 0.96), 309), 3, None, SHADE),
    "jetty": (jetty, 3, 20.0, MODULE),
    "casino": (casino, 3, None, SHADE),
    "oldwall": (oldwall, 3, 8.0, MODULE),
    "oldwall_tower": (oldwall_tower, 3, 8.0, SHADE),
    "maiden_tower": (maiden_tower, 3, None, SHADE),
    "flame_tower": (flame_tower, 3, None, None),
    "marina_hotel": (marina_hotel, 3, None, None),
    "garden": (garden, 3, None, None),
    "pool": (pool, 3, None, SHADE),
}
