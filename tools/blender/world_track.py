"""What stands round the circuit: stands, fences, barriers, gantry, bridge, boards and screens.

A module's length runs along z and its front looks to +x. The gantry and the bridge are the
exception: the road runs through them along +z and they span across x.
"""

import math

import numpy as np

from world_atlas import R, T
from world_cut import C
from world_kit import METRES, WHITE, Kit, matrix
from world_people import marshal as marshal_figure

DEEP = -1.2
DARK, GREY, PALE, STEEL = (0.1, 0.1, 0.11), (0.42, 0.43, 0.45), (0.82, 0.83, 0.84), (0.8, 0.81, 0.83)
BLACK = (0.06, 0.06, 0.065)


def truss(k, a, b, deep, wide, bays, tube=0.05, sides=4, tint=STEEL, up=(0, 1, 0), reg="plain"):
    """A lattice beam from a to b: four long tubes and zigzags on its sides."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    s = np.cross(up, d)
    s = s / np.linalg.norm(s)
    u = np.cross(d, s)
    corners = [s * wide / 2 * i + u * deep / 2 * j for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    for c in corners:
        k.rod("prop", a + c, b + c, tube, sides, R[reg], tint)
    for f in range(4):
        p, q = corners[f], corners[(f + 1) % 4]
        for i in range(bays):
            e0, e1 = a + (b - a) * i / bays, a + (b - a) * (i + 1) / bays
            k.rod("prop", e0 + (p if i % 2 else q), e1 + (q if i % 2 else p), tube * 0.6, 3, R[reg], tint)


# ---- grandstands

def _crowd(k, x, y, z0, z1, n, rng, row, lod):
    """People on one row from z0 to z1, in n pieces a little before and behind each other."""
    long = (z1 - z0) / n
    for i in range(n):
        reg = C[f"crowd_{(row * 3 + i) % 4 + 1}"]
        s = rng.random() * max(0.0, 1 - long / 10)
        e = s + min(1.0, long / 10)
        st = (s, 0, e, 1) if rng.random() < 0.5 else (e, 0, s, 1)
        z, dx = z0 + (i + 0.5) * long, rng.uniform(-0.12, 0.12) if lod == 0 else 0
        turn = rng.uniform(-0.05, 0.05) if lod == 0 else 0
        tone = rng.uniform(0.86, 1.04)
        k.panel("crowd", (x + dx, y + 0.69, z), long, 1.36, (1, 0.06, turn), reg, (tone, tone, tone), st)


def _steps(k, lod, rows, rise, going, first, seats, h=10.0, aisle=0.65):
    """The sloping part: concrete steps, rows of seats, stairs in the middle, and the crowd."""
    rng = np.random.default_rng(rows)
    x, y = -0.9, first
    if lod == 2:
        k.quad("prop", (x, y + 0.4, h), (x, y + 0.4, -h), (x - rows * going, y + rows * rise + 0.4, -h), (x - rows * going, y + rows * rise + 0.4, h), R["plain"], (0.3, 0.3, 0.32))
        for i in range(0, rows, 2):
            for z in (-5, 5):
                _crowd(k, x - (i + 0.4) * going, y + i * rise + 0.1, z - 5, z + 5, 1, rng, i, lod)
        return
    for i in range(rows):
        if lod == 0:
            k.quad("concrete", (x, y, h), (x, y, -h), (x - going, y, -h), (x - going, y, h), METRES, (0.86, 0.86, 0.86), st=(0, 0, 20, going))
        k.quad("concrete", (x - going, y, h), (x - going, y, -h), (x - going, y + rise, -h), (x - going, y + rise, h), METRES, (0.72, 0.72, 0.73), st=(0, 0, 20, rise))
        for s in (-1, 1):
            a, b = sorted((s * aisle, s * h))
            if lod == 0:                                 # the seats' backs show where nobody sits
                k.panel("prop", (x - going * 0.72, y + 0.5, (a + b) / 2), b - a, 0.66, (1, 0.25, 0), R["seats"], seats, st=(0, 0, (b - a) / 10, 1))
            _crowd(k, x - going * 0.42, y, a, b, 4 if lod == 0 else 1, rng, i, lod)
        if lod == 0:                                     # half steps on the stairs, with a pale edge
            k.box("concrete", (x - going, y, -aisle), (x - going / 2, y + rise / 2, aisle), METRES, (0.95, 0.95, 0.95), skip="xyzZ")
            k.panel("prop", (x - going / 2 + 0.004, y + rise / 2 - 0.03, 0), 2 * aisle, 0.06, (1, 0, 0), R["plain"], (0.95, 0.78, 0.15))
        x, y = x - going, y + rise
    if lod == 0:                                         # rails beside the stairs
        for s in (-1, 1):
            a, b = np.array([-0.9, first + 0.95, s * aisle]), np.array([x, y + 0.95, s * aisle])
            k.rod("prop", a, b, 0.025, 4, R["metal"], STEEL)
            for i in range(0, rows, 3):
                p = a + (b - a) * i / rows
                k.rod("prop", p - [0, 0.95, 0], p, 0.02, 3, R["metal"], STEEL)


def stand_a(lod):
    """The big one: eighteen rows behind a wall with boards, under a roof on trusses."""
    k, h = Kit(21), 10.0
    rows, rise, going, first = 18, 0.46, 0.8, 2.4
    back, top = -0.9 - rows * going, first + rows * rise
    _steps(k, lod, rows, rise, going, first, (0.1, 0.22, 0.45))
    k.quad("prop", (0, DEEP - 1, h), (0, DEEP - 1, -h), (0, first, -h), (0, first, h), R["panel"], PALE, cut=(5, 2) if lod == 0 else (1, 1))
    k.quad("concrete", (0, first, h), (0, first, -h), (-0.9, first, -h), (-0.9, first, h), METRES, st=(0, 0, 20, 0.9))
    for i, name in enumerate(("ad_2", "ad_5", "ad_2", "ad_5")):
        k.panel("prop", (0.02, first - 0.62, 7.5 - 5 * i), 4.6, 1.006, (1, 0, 0), R[name])
    k.panel("glass", (-0.02, first + 0.5, 0), 20, 0.9, (1, 0, 0), R["plain"], both=True)
    k.box("prop", (-0.06, first + 0.95, -h), (0.0, first + 1.0, h), R["plain"], STEEL, skip="zZ")
    # the wall behind, and the ends
    k.quad("prop", (back, DEEP - 1, -h), (back, DEEP - 1, h), (back, top + 4.6, h), (back, top + 4.6, -h), R["panel"], PALE, cut=(4, 5) if lod == 0 else (1, 1))
    k.quad("prop", (back, top, h), (back, top, -h), (back, top + 4.6, -h), (back, top + 4.6, h), R["glazing"], (0.8, 0.8, 0.82), st=(0, 0, 1, 1))
    for s in (-1, 1):
        ring = [(0, DEEP - 1, s * h), (back, DEEP - 1, s * h), (back, top + 1.0, s * h), (-0.9, first + 1.0, s * h), (0, first, s * h)]
        k.plate("prop", ring, (0, 0, s), R["panel"], (0.7, 0.71, 0.73))
        k.plate("prop", [(a, b, c - s * 0.12) for a, b, c in ring], (0, 0, -s), R["panel"], (0.7, 0.71, 0.73))
    # the roof: a thin white wing that rises towards the track
    under, edge = top + 4.4, top + 5.8
    wing = [(1.6, edge + 0.1), (1.6, edge + 0.42), (back - 1.2, under + 0.45), (back - 1.2, under)]
    k.sweep("prop", wing, -h, h, R["panel"], np.array([(0.93, 0.93, 0.93), (0.72, 0.73, 0.75), PALE, (0.95, 0.95, 0.94)]), closed=True, sharp=20,
            along_cut=4 if lod == 0 else 1)
    k.panel("prop", (1.62, edge + 0.26, 0), 20, 0.3, (1, 0, 0), R["plain"], (0.1, 0.22, 0.45))
    if lod == 2:
        return k
    for z in (-7.5, -2.5, 2.5, 7.5):
        k.bar("prop", (back + 0.5, top, z), (back + 0.5, under + 0.1, z), 0.3, 0.45, R["plain"], PALE, caps=False)
        tip = np.array([0.6, edge + 0.02, z])
        foot = np.array([back + 0.5, under - 0.02, z])
        low = np.array([back + 0.5, under - 1.9, z])
        if lod == 0:                                     # a truss that thins towards the tip
            k.rod("prop", low, tip, 0.07, 5, R["plain"], PALE)
            k.rod("prop", foot, tip, 0.06, 4, R["plain"], PALE)
            for i in range(7):
                a, b = low + (tip - low) * i / 7.6, foot + (tip - foot) * (i + 0.5) / 7.6
                k.rod("prop", a, b, 0.04, 3, R["plain"], PALE)
                k.rod("prop", b, low + (tip - low) * (i + 1) / 7.6, 0.04, 3, R["plain"], PALE)
        else:
            k.bar("prop", low, tip, 0.12, 0.2, R["plain"], PALE, caps=False)
    if lod == 0:
        k.box("lamp", (-3.2, edge - 0.25, -8), (-3.1, edge - 0.2, 8), R["plain"], skip="Y")
        for z in (-6, 0, 6):
            k.box("prop", (-1.3, edge - 0.75, z - 0.35), (-0.9, edge - 0.25, z + 0.35), R["plain"], BLACK)
    return k


def stand_b(lod):
    """A smaller open stand on scaffolding, with flags along the back."""
    k, h = Kit(22), 10.0
    rows, rise, going, first = 12, 0.42, 0.78, 1.3
    back, top = -0.9 - rows * going, first + rows * rise
    _steps(k, lod, rows, rise, going, first, (0.75, 0.12, 0.1))
    k.quad("prop", (0, DEEP - 0.6, h), (0, DEEP - 0.6, -h), (0, first, -h), (0, first, h), R["panel"], (0.9, 0.9, 0.9), cut=(5, 1) if lod == 0 else (1, 1))
    for i, name in enumerate(("ad_6", "ad_1", "ad_6", "ad_1")):
        k.panel("prop", (0.015, first - 0.5, 7.5 - 5 * i), 4.4, 0.9625, (1, 0, 0), R[name])
    k.quad("concrete", (0, first, h), (0, first, -h), (-0.9, first, -h), (-0.9, first, h), METRES, st=(0, 0, 20, 0.9))
    for y in (first + 0.5, first + 1.0):
        k.box("prop", (-0.05, y - 0.025, -h), (0.0, y + 0.025, h), R["metal"], STEEL, skip="zZ")
    # cloth along the back, rails above it
    k.quad("prop", (back, 0.6, -h), (back, 0.6, h), (back, top + 1.1, h), (back, top + 1.1, -h), R["cloth"], (0.1, 0.22, 0.45), cut=(4, 2) if lod == 0 else (1, 1))
    k.quad("prop", (back + 0.02, top, h), (back + 0.02, top, -h), (back + 0.02, top + 1.1, -h), (back + 0.02, top + 1.1, h), R["cloth"], (0.1, 0.22, 0.45))
    if lod == 2:
        return k
    for s in (-1, 1):                                    # the ends show the scaffolding
        z = s * (h - 0.05)
        k.rod("prop", (-0.9, first - 0.15, z), (back, top - 0.15, z), 0.05, 4, R["metal"], STEEL)
        k.rod("prop", (-0.9, first + 1.0, z), (back, top + 1.0, z), 0.03, 4, R["metal"], STEEL)
        n = 5
        for i in range(n + 1):
            x = -0.9 + (back + 0.9) * i / n
            y = first + (top - first) * i / n
            k.rod("prop", (x, DEEP - 0.6, z), (x, y + 1.0, z), 0.045, 4, R["metal"], STEEL)
            if i < n and lod == 0:
                x2, y2 = -0.9 + (back + 0.9) * (i + 1) / n, first + (top - first) * (i + 1) / n
                k.rod("prop", (x, 0, z), (x2, y2 - 0.2, z), 0.035, 3, R["metal"], STEEL)
                k.rod("prop", (x, y * 0.5, z), (x2, y * 0.5, z), 0.035, 3, R["metal"], STEEL)
    for i in range(5 if lod == 0 else 0):                # flags
        z = -8 + i * 4
        k.rod("prop", (back - 0.05, top, z), (back - 0.05, top + 4.2, z), 0.03, 4, R["plain"], PALE)
        tint = [(0.8, 0.1, 0.1), (0.95, 0.95, 0.94), (0.1, 0.3, 0.6)][i % 3]
        t = np.linspace(0, 1, 5)
        for a, b in zip(t[:-1], t[1:]):
            p = lambda u, y: (back - 0.05 + 0.12 * math.sin(6 * u + i), top + y - 0.15 * u, z + 1.5 * u)
            k.quad("prop", p(a, 3.1), p(b, 3.1), p(b, 4.1), p(a, 4.1), R["cloth"], tint, both=True)
    return k


# ---- walls and fences

def fence(lod):
    """A concrete wall with a catch fence: posts that lean over the track, cables and mesh."""
    k = Kit(23)
    shape = [(0.0, DEEP), (0.0, 0.12), (-0.07, 0.3), (-0.09, 1.0), (-0.12, 1.03), (-0.34, 1.03), (-0.36, 1.0), (-0.36, DEEP)]
    if lod < 2:
        k.sweep("concrete", shape, -2, 2, METRES, np.array([GREY, WHITE, WHITE, WHITE, WHITE, WHITE, GREY]) * 0.98, sharp=50, metres=True)
    else:
        k.sweep("concrete", [(0.0, DEEP), (-0.06, 1.03), (-0.36, 1.03), (-0.36, DEEP)], -2, 2, METRES, WHITE, sharp=50, metres=True)
    post = [(-0.24, 0.95), (-0.24, 3.0), (-0.2, 3.22), (-0.08, 3.4), (0.3, 3.78)]
    mesh = [(-0.2, 1.06), (-0.2, 3.02), (-0.16, 3.25), (-0.05, 3.42), (0.32, 3.8)]
    if lod == 0:
        for z in (-1.0, 1.0):
            k.tube("prop", [(x, y, z) for x, y in post], 0.045, 6, R["metal"], STEEL, flat=False)
            k.box("prop", (-0.32, 1.03, z - 0.1), (-0.14, 1.06, z + 0.1), R["metal"], STEEL, skip="y")
            k.rod("prop", (-0.3, 1.04, z), (-0.26, 2.0, z), 0.02, 4, R["metal"], STEEL)
        far = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(mesh), axis=0).T))])
        for d in np.linspace(0.12, far[-1] - 0.03, 11):  # cables, closer together low down
            d = far[-1] * (d / far[-1]) ** 1.12
            x, y = np.interp(d, far, [p[0] for p in mesh]), np.interp(d, far, [p[1] for p in mesh])
            k.tube("prop", [(x + 0.012, y, -2), (x + 0.012, y, 2)], 0.0085, 3, R["metal"], (0.7, 0.71, 0.73), caps=False)
        k.box("prop", (-0.367, 0.2, 1.985), (0.004, 1.034, 2.0), R["plain"], (0.35, 0.35, 0.35), skip="yZ")        # the joint
        k.sweep("fence", mesh, -2, 2, METRES, sharp=60, metres=True)
    else:
        for z in (-1.0, 1.0):
            k.tube("prop", [(x, y, z) for x, y in (post[0], post[2], post[4])], 0.045, 3, R["metal"], STEEL, caps=False)
        k.sweep("fence", [mesh[0], mesh[2], mesh[4]], -2, 2, METRES, sharp=60, metres=True)
    return k


def armco(lod):
    """Three steel rails on posts."""
    k = Kit(24)
    if lod == 1:
        for y in (0.12, 0.45, 0.78):
            k.sweep("prop", [(-0.08, y), (0.0, y + 0.08), (-0.06, y + 0.155), (0.0, y + 0.23), (-0.08, y + 0.31)], -2, 2, R["galv"], WHITE, sharp=80)
        k.quad("prop", (-0.1, 0.1, -2), (-0.1, 0.1, 2), (-0.1, 1.1, 2), (-0.1, 1.1, -2), R["galv"], (0.8, 0.8, 0.8))
        for z in (-1.0, 1.0):
            k.box("prop", (-0.24, DEEP, z - 0.05), (-0.1, 1.12, z + 0.05), R["galv"], WHITE, skip="yX")
        return k
    shape = [(0.0, 0.0), (0.0, 0.03), (0.075, 0.075), (0.075, 0.12), (0.0, 0.155), (0.075, 0.19), (0.075, 0.235), (0.0, 0.28), (0.0, 0.31)]
    for y in (0.12, 0.45, 0.78):
        k.sweep("prop", [(a - 0.075, b + y) for a, b in shape], -2, 2, R["galv"], WHITE, sharp=75)
        k.sweep("prop", [(a - 0.08, b + y) for a, b in shape][::-1], -2, 2, R["galv"], (0.8, 0.8, 0.8), sharp=75)
        k.box("prop", (-0.078, y + 0.02, 1.7), (0.012, y + 0.29, 2.0), R["galv"], (0.9, 0.9, 0.9), skip="xyY")                  # where two rails overlap
        for z in (-1.0, 1.0):
            k.tube("prop", [(-0.076, y + 0.155, z), (-0.062, y + 0.155, z)], 0.022, 6, R["galv"], (0.8, 0.8, 0.8))
    for z in (-1.0, 1.0):
        k.box("prop", (-0.24, DEEP, z - 0.05), (-0.23, 1.14, z + 0.05), R["galv"], WHITE, skip="y")
        k.box("prop", (-0.23, DEEP, z - 0.005), (-0.1, 1.14, z + 0.005), R["galv"], WHITE, skip="yx")
        k.box("prop", (-0.1, DEEP, z - 0.05), (-0.09, 1.14, z + 0.05), R["galv"], WHITE, skip="y")
    return k


def tyrewall(lod):
    """Stacked tyres tied together behind a painted belt."""
    k = Kit(25)
    k.box("prop", (-0.03, 0.02, -2), (0, 1.06, 2), R["belt"], WHITE, skip="zZ", whole=True)
    r, rows = 0.333, 3 if lod < 2 else 1
    for j in range(rows):
        for i in range(6):
            x, z = -0.04 - r - j * 0.62, -2 + (i + 0.5) * 4 / 6
            if lod == 2:
                continue
            n = 12 if lod == 0 else 6
            y = 1.12 + 0.02 * ((i * 7 + j * 3) % 3)
            side = [(r, 0.0), (r, y - 0.06), (r - 0.05, y)] if lod == 0 else [(r, 0.0), (r - 0.02, y)]
            M = matrix((x, 0, z), turn=i * 37)
            if lod == 0:                                 # the gaps between the tyres of a stack
                side = [(r - 0.03, 0.0)]
                for t in range(5):
                    y0 = t * y / 5
                    side += [(r, y0 + 0.05), (r, y0 + y / 5 - 0.05), (r - 0.04, y0 + y / 5)]
                if j < rows - 1:
                    side = side[-2:]
            k.lathe("prop", side, n, R["tread"], (1.1, 1.1, 1.1), M, sharp=70)
            k.lathe("prop", [(r - 0.04 if lod == 0 else r - 0.02, y), (0.2, y - 0.01)], n, R["plain"], (0.13, 0.13, 0.135), M)
            k.lathe("prop", [(0.2, y - 0.01), (0.19, y - 0.2), (0.0, y - 0.2)], n, R["plain"], (0.03, 0.03, 0.03), M, sharp=60)
    if lod == 2:
        k.box("prop", (-2.0, 0, -2), (-0.03, 1.1, 2), R["tread"], WHITE, skip="zZyX")
    k.quad("prop", (-0.04 - rows * 0.63 - 0.05, 0.1, -2), (-0.04 - rows * 0.63 - 0.05, 0.1, 2), (-0.04 - rows * 0.63 - 0.05, 0.95, 2), (-0.04 - rows * 0.63 - 0.05, 0.95, -2), R["plain"], BLACK)
    return k


# ---- over the road

def gantry(lod):
    """The start lights: lattice posts, a lattice beam with the name on it, five pairs of lamps."""
    k = Kit(26)
    fine = lod == 0
    white = (0.93, 0.93, 0.93)
    for s in (-1, 1):
        k.box("concrete", (s * 10 - 0.9, DEEP, -0.9), (s * 10 + 0.9, 0.35, 0.9), METRES, WHITE, skip="y")
        if fine:
            truss(k, (s * 10, 0.3, 0), (s * 10, 7.9, 0), 0.9, 0.9, 7, 0.06, 5, white, up=(0, 0, 1))
        else:
            k.box("prop", (s * 10 - 0.42, 0.3, -0.42), (s * 10 + 0.42, 7.9, 0.42), R["plain"], (0.6, 0.6, 0.61), skip="yY")
    if fine:
        truss(k, (-10.4, 7.3, 0), (10.4, 7.3, 0), 1.2, 0.9, 16, 0.06, 5, white)
    else:
        k.box("prop", (-10.4, 6.7, -0.42), (10.4, 7.9, 0.42), R["plain"], (0.6, 0.6, 0.61))
    for f in (-1, 1):
        k.box("prop", (-6.4, 6.72, f * 0.56 - 0.03), (6.4, 7.92, f * 0.56 + 0.03), R["plain"], DARK)
        k.panel("prop", (0, 7.32, f * 0.595), 12.8, 1.2, (0, 0, f), R["gantry_name"])
    # the lamps: five black boxes, two red above each other, two dark ones over them
    k.box("prop", (-2.0, 6.5, -0.72), (2.0, 6.62, -0.5), R["plain"], STEEL)
    n = 14 if fine else 8
    for i in range(5):
        x = 1.5 - i * 0.75
        k.box("prop", (x - 0.27, 5.0, -0.8), (x + 0.27, 6.55, -0.52), R["plain"], BLACK, 0.02 if fine else 0)
        for y, name in ((5.25, f"start_{i + 1}"), (5.61, f"start_{i + 1}"), (5.97, None), (6.33, None)):
            ring = [(x + 0.145 * math.cos(a), y + 0.145 * math.sin(a), -0.806) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)]
            k.plate(name or "prop", ring, (0, 0, -1), R["plain"], WHITE if name else (0.16, 0.16, 0.17))
            if fine:
                k.lathe("prop", [(0.165, 0.0), (0.165, 0.16)], 10, R["plain"], BLACK, matrix((x, y, -0.8)) @ matrix(roll=-90), arc=(-100, 100))
                k.lathe("prop", [(0.163, 0.16), (0.163, 0.0)], 10, R["plain"], BLACK, matrix((x, y, -0.8)) @ matrix(roll=-90), arc=(-100, 100))
    return k


def bridge(lod):
    """A footbridge carrying a board: towers with stairs, a railed deck behind the panels."""
    k = Kit(27)
    fine = lod == 0
    for s in (-1, 1):
        for x in (11.2, 13.2):
            for z in (-1.0, 1.0):
                k.box("prop", (s * x - 0.14, DEEP, z - 0.14), (s * x + 0.14, 9.0, z + 0.14), R["plain"], PALE, skip="y")
        k.box("concrete", (s * 12.2 - 1.6, DEEP, -1.5), (s * 12.2 + 1.6, 0.3, 1.5), METRES, skip="y")
        for y in (2.6, 4.6):
            k.box("prop", (s * 12.2 - 1.1, y, -1.1), (s * 12.2 + 1.1, y + 0.1, 1.1), R["metal"], GREY)
        if fine:
            for i in range(3):                           # flights of stairs
                y, d = 0.3 + i * 2.1, 1 if i % 2 else -1
                k.bar("prop", (s * 12.2 + d * 0.9, y, -0.5 + i % 2), (s * 12.2 - d * 0.9, y + 2.1, -0.5 + i % 2), 0.8, 0.08, R["metal"], GREY)
                k.rod("prop", (s * 12.2 + d * 0.9, y + 1, -0.9 + i % 2), (s * 12.2 - d * 0.9, y + 3.1, -0.9 + i % 2), 0.025, 4, R["metal"], STEEL)
            for z in (-1, 1):
                k.rod("prop", (s * 11.2, 0.3, z), (s * 13.2, 4.6, z), 0.04, 4, R["plain"], PALE)
    k.box("prop", (-13.4, 6.3, -1.15), (13.4, 6.65, 1.15), R["plain"], (0.7, 0.71, 0.73), cut=4 if fine else None)
    for f in (-1, 1):
        k.box("prop", (-11.0, 6.2, f * 1.2 - 0.05), (11.0, 8.85, f * 1.2 + 0.05), R["plain"], DARK, 0.02 if fine else 0)
        k.panel("prop", (0, 7.52, f * 1.256), 20.6, 2.55, (0, 0, f), R["ad_bridge"])
        k.box("prop", (-13.4, 7.7, f * 1.1 - 0.03), (13.4, 7.76, f * 1.1 + 0.03), R["plain"], STEEL)
    return k


# ---- small things

def marshal(lod):
    """A marshal post: a hut on a low deck, two marshals, a light panel and flags."""
    k = Kit(28)
    fine = lod == 0
    orange = (0.95, 0.42, 0.05)
    k.box("concrete", (-2.2, DEEP, -1.6), (0.9, 0.35, 1.6), METRES, skip="y")
    k.box("prop", (-2.1, 0.35, -1.5), (-0.9, 2.5, 0.6), R["panel"], (0.93, 0.93, 0.92), 0.02 if fine else 0, skip="y")
    k.box("prop", (-2.25, 2.5, -1.65), (0.2, 2.6, 0.8), R["plain"], orange, 0.02 if fine else 0)
    for z in (-1.5, 0.65):
        k.rod("prop", (0.1, 0.35, z), (0.1, 2.5, z), 0.035, 5 if fine else 3, R["metal"], STEEL)
    k.panel("prop", (-0.893, 1.5, 0.1), 0.7, 0.7, (1, 0, 0), R["post_number"])
    k.panel("glass", (-0.893, 1.75, -0.9), 0.9, 0.6, (1, 0, 0), R["plain"])
    for y in (0.75, 1.15, 1.45):                         # the rail they stand behind
        k.box("prop", (0.82, y - 0.02, -1.55), (0.86, y + 0.02, 1.55), R["metal"], STEEL)
    for z in (-1.5, 0, 1.5):
        k.box("prop", (0.81, 0.35, z - 0.025), (0.87, 1.47, z + 0.025), R["metal"], STEEL, skip="y")
    k.box("prop", (0.7, 1.7, 1.0), (0.8, 2.5, 1.5), R["plain"], BLACK, 0.015 if fine else 0)            # the light panel
    k.rod("prop", (0.75, 0.35, 1.25), (0.75, 1.7, 1.25), 0.03, 4, R["metal"], STEEL)
    k.panel("flag", (0.803, 2.1, 1.25), 0.44, 0.74, (1, 0, 0), R["flagged"])
    marshal_figure(k, lod, (0.3, 0.35, -0.75), 6, 0, "rail")
    marshal_figure(k, lod, (0.35, 0.35, 0.35), -14, 1, "fold")
    if fine:
        for z, tint in ((-1.35, (0.95, 0.8, 0.08)), (-1.22, (0.1, 0.55, 0.2)), (-1.09, (0.1, 0.25, 0.7))):      # furled flags
            k.rod("prop", (0.68, 0.4, z), (0.5, 1.5, z), 0.012, 4, R["plain"], (0.7, 0.6, 0.45))
            k.tube("prop", [(0.6, 0.9, z), (0.5, 1.48, z)], [0.05, 0.03], 5, R["cloth"], tint)
        for z in (0.85, 1.02):                           # extinguishers
            k.lathe("prop", [(0.075, 0.35), (0.075, 0.8), (0.03, 0.87), (0.0, 0.9)], 8, R["plain"], (0.75, 0.06, 0.05), matrix((-0.5, 0, z)))
    return k


def board(words):
    def build(lod):
        k = Kit(29)
        n = 7 if lod == 0 else 4
        for z in (-0.32, 0.32):
            k.tube("prop", [(-0.05, DEEP, z), (-0.05, 1.9, z)], 0.028, n, R["metal"], STEEL, caps=False)
        k.box("prop", (-0.02, 0.75, -0.5), (0.0, 2.0, 0.5), R["plain"], (0.75, 0.76, 0.78))
        k.panel("prop", (0.003, 1.375, 0), 1.0, 1.25, (1, 0, 0), R["sign_" + words])
        return k
    return build


def lightpole(lod):
    """A floodlight mast with two rows of lamps."""
    k = Kit(30)
    k.tube("prop", [(0, DEEP, 0), (0, 18.4, 0)], [0.24, 0.1], 9 if lod == 0 else 5, R["metal"], STEEL, caps=False)
    for j, y in enumerate((17.0, 18.1)):
        k.box("prop", (-0.08, y - 0.06, -2.2), (0.08, y + 0.06, 2.2), R["metal"], GREY)
        for i in range(5):
            z = -1.8 + i * 0.9
            k.box("prop", (0.1, y - 0.28, z - 0.32), (0.34, y + 0.24, z + 0.32), R["plain"], DARK, 0.02 if lod == 0 else 0)
            k.panel("lamp", (0.345, y - 0.02, z), 0.56, 0.44, (1, 0, 0), R["plain"])
    return k


def screen(lod):
    """A big screen on a steel frame, with ballast at its foot."""
    k = Kit(31)
    for z in (-3.6, 3.6):
        k.box("prop", (-1.5, DEEP, z - 0.5), (0.6, 0.6, z + 0.5), R["plain"], (0.5, 0.5, 0.51), skip="y")
        k.box("prop", (-0.85, 0.5, z - 0.14), (-0.6, 8.6, z + 0.14), R["metal"], STEEL, skip="y")
        k.bar("prop", (-1.4, 0.5, z), (-0.8, 6.0, z), 0.12, 0.12, R["metal"], STEEL)
    k.box("prop", (-0.6, 3.1, -4.75), (0, 8.7, 4.75), R["vent"], (0.35, 0.35, 0.37), 0.04 if lod == 0 else 0, tints={"X": BLACK})
    k.panel("screen", (0.012, 5.9, 0), 9.2, 5.18, (1, 0, 0), R["big_screen"])
    return k


def hoarding(name):
    def build(lod):
        k = Kit(32)
        k.box("prop", (-0.05, 0.06, -2), (0, 1.0, 2), R["plain"], PALE, skip="zZ")
        k.panel("prop", (0.004, 0.53, 0), 4.0, 0.92, (1, 0, 0), R[name])
        for z in (-1.4, 0, 1.4):
            k.bar("prop", (-0.05, 0.85, z), (-0.6, 0.0 if lod == 0 else 0.05, z), 0.05, 0.05, R["metal"], STEEL)
            if lod == 0:
                k.box("prop", (-0.75, DEEP / 2, z - 0.12), (-0.5, 0.12, z + 0.12), R["plain"], GREY, skip="y")
        return k
    return build


CIRCUIT = {                       # name: (build, lods, length, shade)
    "stand_a": (stand_a, 3, 20.0, dict(reach=3.5)), "stand_b": (stand_b, 3, 20.0, dict(reach=3.0)),
    "fence": (fence, 3, 4.0, {}), "armco": (armco, 2, 4.0, dict(reach=0.8)), "tyrewall": (tyrewall, 3, 4.0, dict(reach=1.0)),
    "gantry": (gantry, 2, None, {}), "bridge": (bridge, 2, None, {}), "marshal": (marshal, 3, None, dict(reach=1.5)),
    "board_50": (board("50"), 2, None, {}), "board_100": (board("100"), 2, None, {}),
    "board_150": (board("150"), 2, None, {}), "lightpole": (lightpole, 2, None, {}),
    "screen": (screen, 2, None, {}), "hoarding": (hoarding("ad_1"), 2, 4.0, {}),
    "hoarding_b": (hoarding("ad_2"), 2, 4.0, {}), "hoarding_c": (hoarding("ad_4"), 2, 4.0, {}), "hoarding_d": (hoarding("ad_5"), 2, 4.0, {}),
}
