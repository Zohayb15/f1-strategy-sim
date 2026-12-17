"""The city: town houses, flats, glass towers, warehouses and villas, street lights and flood masts.

A building's front (the street side) is at x = 0 and looks to +x; its length runs along z, round
z = 0; its walls go 2 m into the ground. Its upper walls are material ``facade_<style>``: a tiling
picture of windows (world_facade) with uv in metres, set so that the picture's floors meet the
building's. The ground floor has shops: a stone base, piers, glass, a lit inside (``neon``) and a
sign; over it cornices, balconies, air conditioners and the roof's plant, where a chase camera sees them.

Levels: 0 everything (about 1,000 to 2,500 triangles), 1 the shape with flat shop fronts
(a few hundred), 2 a box with its picture (under 60).
"""

import math

import numpy as np

from world_atlas import R
from world_desert import P as PALM
from world_facade import FACADES, floor_row, spec
from world_kit import METRES, Kit, Region, unit

DEEP = -2.0
STEEL, DARK, GALV = (0.42, 0.43, 0.45), (0.1, 0.1, 0.11), (0.62, 0.63, 0.64)
WHITE = (1.0, 1.0, 1.0)


# ---- walls with the facade picture

def _band(style):
    """The tallest strip of the picture with no window in it, (top, bottom) in metres down the tile."""
    cw, ch, rows = spec(style)
    cy = len(rows)
    best = (0.0, 0.0)
    for j in range(cy):
        a = (j + 1) * ch - rows[j][2] + 0.12                            # under window j
        nxt = rows[(j + 1) % cy]
        b = (j + 2) * ch - nxt[2] - nxt[1] - 0.32                       # over window j + 1
        if b - a > best[1] - best[0]:
            best = (a, b)
    return best


def wall(k, mat, p0, p1, y0, y1, u0, g, style, seg=24.0, tint=WHITE):
    """A wall from p0 to p1 (x, z; p0 on the left seen from outside), y0 to y1, its windows on
    floors that start at height g. Tall walls go in pieces so the numbers in uv stay small."""
    H = FACADES[style]["tile"][1]
    a, b = np.array([p0[0], 0, p0[1]], float), np.array([p1[0], 0, p1[1]], float)
    long = np.linalg.norm(b - a)
    cuts = [y0] + [y for y in np.arange(g + seg, y1 - 1, seg)] + [y1]
    for ya, yb in zip(cuts[:-1], cuts[1:]):
        m = math.ceil((yb - g) / H)
        v = lambda y: (g - y) + m * H                                    # 0 mod H on every floor line
        k.quad(mat, a + [0, ya, 0], b + [0, ya, 0], b + [0, yb, 0], a + [0, yb, 0], METRES,
               tint, st=(u0, v(yb), u0 + long, v(ya)))
    return long


def plain(k, mat, p0, p1, y0, y1, style, tint=WHITE, u0=0.0):
    """A wall with no window: the picture's window-free strip (stretched if the wall is taller)."""
    top, bot = _band(style)
    h = y1 - y0
    a, b = np.array([p0[0], 0, p0[1]], float), np.array([p1[0], 0, p1[1]], float)
    k.quad(mat, a + [0, y0, 0], b + [0, y0, 0], b + [0, y1, 0], a + [0, y1, 0], METRES, tint,
           st=(u0, max(top, bot - h), u0 + np.linalg.norm(b - a), bot))


def face(k, mat, pts, out, reg, tint=WHITE):
    """A flat quad facing (roughly) ``out``, whatever order its corners come in."""
    a, b, c, d = (np.asarray(q, float) for q in pts)
    if np.dot(np.cross(b - a, d - a), out) < 0:
        a, b, c, d = b, a, d, c
    k.quad(mat, a, b, c, d, reg, tint)


def tri(k, mat, pts, out, reg, tint=WHITE):
    P = np.asarray(pts, float)
    n = unit(np.cross(P[1] - P[0], P[2] - P[0]))
    if np.dot(n, out) < 0:
        P, n = P[[1, 0, 2]], -n
    k.add(mat, P, np.tile(n, (3, 1)), reg.uv(np.array([(0, 1), (1, 1), (0.5, 0)])), [(0, 1, 2)], tint)


def ring(x0, x1, z0, z1):
    """The four corners of a block, counter-clockwise from above, front first."""
    return [(x1, z1), (x1, z0), (x0, z0), (x0, z1)]


def walls(k, corners, y0, y1, mat, style=None, g=0.0, tint=WHITE, skip=()):
    """Walls round a block; with a style, facade walls, else ``mat`` with uv in metres."""
    for i in range(4):                       # each side's uv starts at 0: its length is whole cells
        p0, p1 = corners[i], corners[(i + 1) % 4]
        if i in skip:
            continue
        if style:
            wall(k, mat, p0, p1, y0, y1, 0.0, g, style, tint=tint)
        else:
            a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
            n = math.dist(p0, p1)
            k.quad(mat, a + [0, y0, 0], b + [0, y0, 0], b + [0, y1, 0], a + [0, y1, 0], METRES if mat == "concrete" else R["plain"], tint,
                   st=(0, -y1, n, -y0) if mat == "concrete" else (0, 0, 1, 1))


def roof(k, corners, y, mat="prop", reg=None, tint=(0.42, 0.42, 0.42)):
    P = [(x, y, z) for x, z in corners]
    k.quad(mat, P[3], P[0], P[1], P[2], reg or R["plain"], tint, normal=(0, 1, 0))


def parapet(k, corners, y, h, style, mat, lod, tint=WHITE, cap=(0.85, 0.84, 0.82)):
    """A low wall round the roof's edge, with a coping."""
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        plain(k, mat, p0, p1, y, y + h, style, tint)
        if lod == 0:                                                     # its inside, and the coping
            d = np.array(p1, float) - p0
            n = np.array([d[1], -d[0]]) / np.linalg.norm(d) * 0.25      # inwards
            q0, q1 = np.array(p0) - n, np.array(p1) - n
            plain(k, mat, tuple(q1), tuple(q0), y, y + h, style, tint)
            lo = np.minimum(np.minimum(p0, p1), np.minimum(q0, q1)) - 0.05
            hi = np.maximum(np.maximum(p0, p1), np.maximum(q0, q1)) + 0.05
            k.box("prop", (lo[0], y + h, lo[1]), (hi[0], y + h + 0.08, hi[1]), R["plain"], cap, skip="y")


# ---- ledges

def ledge(k, profile, z0, z1, x=0.0, turn=0.0, reg=None, tint=(0.95, 0.94, 0.91), mat="prop"):
    """A moulding: a profile [(out, up)] swept from z0 to z1 along a wall whose face is at x."""
    m = Kit()
    m.sweep(mat, [(x + a, b) for a, b in profile], z0, z1, reg or R["plain"], tint)
    if turn:
        k.join(m, turn=turn)
    else:
        k.join(m)


def ledges(k, corners, profile, tint=(0.95, 0.94, 0.91), reg=None, sides=(0, 1, 2, 3)):
    """The same moulding along the block's sides: front, right, back, left."""
    (x1, z1), (_, z0), (x0, _) = corners[0], corners[1], corners[2]
    out = max(a for a, _ in profile)
    for i in sides:
        if i == 0:
            ledge(k, profile, z0 - out, z1 + out, x1, 0, reg, tint)
        elif i == 2:
            ledge(k, profile, z0 - out, z1 + out, -x0, 180, reg, tint)
        elif i == 1:
            ledge(k, profile, x0 - out, x1 + out, -z0, 90, reg, tint)
        else:
            ledge(k, profile, -x1 - out, -x0 + out, z1, -90, reg, tint)


CORNICE = [(0, -0.75), (0.1, -0.68), (0.1, -0.5), (0.2, -0.42), (0.42, -0.22), (0.5, -0.12), (0.5, 0.0), (-0.3, 0.0)]
CORNICE_LOW = [(0, -0.6), (0.45, -0.3), (0.45, 0.0), (-0.3, 0.0)]
STRING = [(0, -0.12), (0.12, -0.06), (0.12, 0.08), (0, 0.12)]


# ---- the street

def arch(k, x, a, b, g, lod, mat, reg, base, glow=(1.0, 0.8, 0.52)):
    """A round arch over a bay from z = b to a, its crown under the ground floor's top: the stone
    round it, and a lit fanlight (``neon``) in it over the shop's glass (which ends 3.45 m up)."""
    r, zc = (a - b) / 2, (a + b) / 2
    s = g - 0.3 - r
    t = np.linspace(0, math.pi, 9 if lod == 0 else 5)
    zs, ys = zc + r * np.cos(t), s + r * np.sin(t)
    out = (1, 0, 0)
    for i in range(len(t) - 1):
        z0_, z1_, y0_, y1_ = zs[i], zs[i + 1], ys[i], ys[i + 1]
        face(k, mat, [(x, y0_, z0_), (x, y1_, z1_), (x, g, z1_), (x, g, z0_)], out, reg, base)
        if max(y0_, y1_) > 3.47:
            face(k, "neon", [(x - 0.01, 3.45, z0_), (x - 0.01, 3.45, z1_), (x - 0.01, max(y1_, 3.45), z1_), (x - 0.01, max(y0_, 3.45), z0_)],
                 out, PALM["white"], glow)
    for z_ in (b, a):                                                   # the spandrels down to the springing
        face(k, mat, [(x, s, z_), (x, s, z_ + (0.12 if z_ == b else -0.12)), (x, g, z_ + (0.12 if z_ == b else -0.12)), (x, g, z_)], out, reg, base)
    if lod == 0:                                                        # the arch's moulded edge
        for i in range(len(t) - 1):
            p0 = np.array([x + 0.06, ys[i], zs[i]])
            p1 = np.array([x + 0.06, ys[i + 1], zs[i + 1]])
            q0 = np.array([x + 0.06, s + (r + 0.22) * math.sin(t[i]), zc + (r + 0.22) * math.cos(t[i])])
            q1 = np.array([x + 0.06, s + (r + 0.22) * math.sin(t[i + 1]), zc + (r + 0.22) * math.cos(t[i + 1])])
            face(k, "prop", [p0, p1, q1, q0], out, R["plain"], (0.95, 0.94, 0.9))
        for z_, sg in ((b, 1), (a, -1)):                                # the springing's capitals
            k.box("prop", (x - 0.02, s - 0.14, z_ - 0.32 * sg - 0.0), (x + 0.12, s, z_ + 0.06 * sg), R["plain"], (0.94, 0.93, 0.89), skip="x")


def shops(k, z0, z1, g, lod, rng, base=(0.62, 0.6, 0.56), stone=True, awnings=0.0, inset=0.0, x=0.0, arches=False):
    """Shop fronts along the ground floor, from z0 to z1: piers, glass, a lit inside, signs;
    with ``arches``, an arcade of round arches with lit fanlights instead of signs."""
    long = z1 - z0
    n = max(1, round(long / 4.6))
    bay = long / n
    pw = 0.55
    mat, reg = ("concrete", METRES) if stone else ("prop", R["plain"])
    lit = [(1.0, 0.86, 0.66), (0.95, 0.95, 0.9), (1.0, 0.78, 0.55), (0.85, 0.9, 1.0)]
    signs = [(0.55, 0.08, 0.08), (0.08, 0.12, 0.3), (0.1, 0.25, 0.15), (0.08, 0.08, 0.08), (0.85, 0.83, 0.78)]
    glow = [(1, 0.95, 0.85), (0.4, 0.75, 1.0), (1.0, 0.35, 0.3), (1.0, 0.75, 0.3), (0.5, 1.0, 0.6)]
    deep = -1.2 + inset
    door = rng.integers(n)
    if lod == 2:
        return
    if lod == 1:
        k.quad(mat, (x, DEEP, z1), (x, DEEP, z0), (x, g, z0), (x, g, z1), reg, base, st=(0, -g, long, -DEEP) if stone else (0, 0, 1, 1))
        for i in range(n):
            a, b = z1 - i * bay - pw / 2 - (pw / 2 if i == 0 else 0), z1 - (i + 1) * bay + pw / 2 + (pw / 2 if i == n - 1 else 0)
            c = np.asarray(lit[rng.integers(len(lit))]) * (0.25 if i == door else rng.uniform(0.6, 1.0))
            k.quad("neon", (x + 0.02, 0.45, a), (x + 0.02, 0.45, b), (x + 0.02, 3.4, b), (x + 0.02, 3.4, a), PALM[f"shop_{rng.integers(1, 4)}"], c)
            k.quad("glass", (x + 0.04, 0.45, a), (x + 0.04, 0.45, b), (x + 0.04, 3.4, b), (x + 0.04, 3.4, a), R["plain"])
            if arches:
                arch(k, x + 0.08, a, b, g, lod, mat, reg, base)
            elif i != door:
                m = (a + b) / 2
                w = min(2.4, (a - b) * 0.6)
                k.quad("neon", (x + 0.05, 3.75, m + w / 2), (x + 0.05, 3.75, m - w / 2), (x + 0.05, 4.05, m - w / 2), (x + 0.05, 4.05, m + w / 2), PALM["white"],
                       glow[rng.integers(len(glow))])
        return
    # the base under the windows, the band over them, and the back of the shops
    k.box(mat, (deep, DEEP, z0), (x + 0.03, 0.45, z1), reg, base, skip="yzZ")
    k.box(mat, (deep, 3.45, z0), (x + 0.06, g, z1), reg, base, skip="YzZ")
    for i in range(n + 1):                                              # piers
        zc = z1 - i * bay
        a, b = max(z0, zc - pw / 2 - (0 if 0 < i < n else pw / 2)), min(z1, zc + pw / 2 + (0 if 0 < i < n else pw / 2))
        a, b = (z0, z0 + pw) if i == n else (z1 - pw, z1) if i == 0 else (a, b)
        k.box(mat, (deep, 0.45, a), (x + 0.06, 3.45, b), reg, base, skip="yY")
    for i in range(n):
        a, b = z1 - i * bay - pw / 2 - (pw / 2 if i == 0 else 0), z1 - (i + 1) * bay + pw / 2 + (pw / 2 if i == n - 1 else 0)
        c = np.asarray(lit[rng.integers(len(lit))]) * (0.25 if i == door else rng.uniform(0.6, 1.0))
        k.quad("neon", (deep + 0.01, 0.45, a), (deep + 0.01, 0.45, b), (deep + 0.01, 3.45, b), (deep + 0.01, 3.45, a), PALM[f"shop_{rng.integers(1, 4)}"], c)
        k.quad("glass", (x - 0.3, 0.45, a), (x - 0.3, 0.45, b), (x - 0.3, 3.45, b), (x - 0.3, 3.45, a), R["plain"])
        m = (a + b) / 2
        k.box("prop", (x - 0.36, 0.45, m - 0.03), (x - 0.3, 3.45, m + 0.03), R["metal"], DARK, skip="xyY")      # the glass's middle bar
        k.box("prop", (x - 0.36, 2.75, b), (x - 0.3, 2.8, a), R["metal"], DARK, skip="xzZ")
        if arches:
            arch(k, x + 0.08, a, b, g, lod, mat, reg, base)
        if i == door:                                                    # the way in to the flats: a dark door
            k.quad("prop", (x - 0.29, 0.45, m + 0.7), (x - 0.29, 0.45, m - 0.7), (x - 0.29, 2.75, m - 0.7), (x - 0.29, 2.75, m + 0.7), R["slats"], (0.22, 0.18, 0.15))
            continue
        if arches:
            continue
        w = min(3.0, (a - b) * 0.75)                                    # a sign over the shop, lit at night
        sc = signs[rng.integers(len(signs))]
        k.box("prop", (x + 0.06, 3.62, m - w / 2), (x + 0.16, 4.22, m + w / 2), R["plain"], sc, skip="x")
        k.quad("neon", (x + 0.165, 3.78, m + w * 0.33), (x + 0.165, 3.78, m - w * 0.33), (x + 0.165, 4.06, m - w * 0.33), (x + 0.165, 4.06, m + w * 0.33),
               PALM["white"], glow[rng.integers(len(glow))])
        if rng.random() < awnings:                                       # a canvas awning
            tone = [(0.55, 0.12, 0.1), (0.18, 0.3, 0.2), (0.85, 0.8, 0.66), (0.15, 0.2, 0.35)][rng.integers(4)]
            e, f = a - 0.1, b + 0.1
            k.quad("prop", (x + 1.7, 2.75, e), (x + 1.7, 2.75, f), (x + 0.1, 3.42, f), (x + 0.1, 3.42, e), R["plain"], tone, both=True)
            k.quad("prop", (x + 1.7, 2.5, e), (x + 1.7, 2.5, f), (x + 1.7, 2.75, f), (x + 1.7, 2.75, e), R["plain"], np.asarray(tone) * 0.9, both=True)


def balcony(k, z, w, y, out, lod, style="iron", deep=0.16, tint=(0.93, 0.92, 0.9), x=0.0, turn=0.0):
    """A balcony on the front at height y (its floor), centred on z, w wide, ``out`` deep."""
    m = Kit()
    m.box("prop", (x - 0.05, y - deep, z - w / 2), (x + out, y + 0.02, z + w / 2), R["plain"], tint, skip="x")
    if lod == 0:
        for s in (-1, 1):                                                # brackets under it
            m.box("prop", (x, y - deep - 0.3, z + s * (w / 2 - 0.2) - 0.06), (x + out * 0.7, y - deep, z + s * (w / 2 - 0.2) + 0.06), R["plain"], tint, skip="xY")
    reg = PALM["rail_" + style]
    h = 1.0
    sides = [((x + out - 0.03, z + w / 2 - 0.03), (x + out - 0.03, z - w / 2 + 0.03))]
    if lod == 0:
        sides += [((x + out - 0.03, z - w / 2 + 0.03), (x, z - w / 2 + 0.03)), ((x, z + w / 2 - 0.03), (x + out - 0.03, z + w / 2 - 0.03))]
    for p0, p1 in sides:
        rail(m, p0, p1, y + 0.02, h, reg)
    k.join(m, turn=turn)


def rail(k, p0, p1, y, h, reg):
    """A railing (cut-out picture 2 m long) from p0 to p1 (x, z), in pieces of at most 2 m."""
    a, b = np.array([p0[0], 0, p0[1]], float), np.array([p1[0], 0, p1[1]], float)
    long = np.linalg.norm(b - a)
    n = max(1, math.ceil(long / 2.0 - 0.05))
    for i in range(n):
        q0, q1 = a + (b - a) * i / n, a + (b - a) * (i + 1) / n
        s = np.linalg.norm(q1 - q0) / 2.0
        k.quad("railing", q0 + [0, y, 0], q1 + [0, y, 0], q1 + [0, y + h, 0], q0 + [0, y + h, 0], reg, st=(0, 0, s, 1))


def aircon(k, x, y, z, turn=0.0):
    """A split air conditioner's outdoor box on the wall, its grille out."""
    m = Kit()
    m.box("prop", (0, -0.29, -0.42), (0.3, 0.29, 0.42), R["plain"], (0.86, 0.86, 0.84), skip="x")
    m.quad("prop", (0.302, -0.25, 0.4), (0.302, -0.25, -0.12), (0.302, 0.25, -0.12), (0.302, 0.25, 0.4), R["vent"], (0.6, 0.6, 0.6))
    m.box("prop", (0.0, -0.33, -0.36), (0.28, -0.29, -0.3), R["metal"], STEEL, skip="xy")
    m.box("prop", (0.0, -0.33, 0.3), (0.28, -0.29, 0.36), R["metal"], STEEL, skip="xy")
    k.join(m, move=(x, y, z), turn=turn)


def plant(k, x0, x1, z0, z1, y, rng, lod, tanks=True):
    """On a flat roof: a lift room, condensers, water tanks, a dish and a mast."""
    if x1 - x0 < 4 or z1 - z0 < 4:
        return
    w, d = min(4.0, (z1 - z0) * 0.3), min(3.5, (x1 - x0) * 0.4)
    cx, cz = rng.uniform(x0 + d / 2 + 1, x1 - d / 2 - 1), rng.uniform(z0 + w / 2 + 1, z1 - w / 2 - 1)
    k.box("prop", (cx - d / 2, y - 0.1, cz - w / 2), (cx + d / 2, y + 2.8, cz + w / 2), R["plain"], (0.82, 0.8, 0.76), skip="y")
    if lod == 0:
        k.box("prop", (cx - d / 2 - 0.1, y + 2.8, cz - w / 2 - 0.1), (cx + d / 2 + 0.1, y + 2.95, cz + w / 2 + 0.1), R["plain"], (0.7, 0.7, 0.68), skip="y")
    for i in range(rng.integers(2, 5) if lod == 0 else 2):
        px, pz = rng.uniform(x0 + 1.2, x1 - 1.2), rng.uniform(z0 + 1.2, z1 - 1.2)
        if abs(px - cx) < d / 2 + 1.2 and abs(pz - cz) < w / 2 + 1.2:
            continue
        k.box("prop", (px - 0.5, y - 0.1, pz - 0.6), (px + 0.5, y + 1.1, pz + 0.6), R["vent"], (0.8, 0.8, 0.78), skip="y")
        if lod == 0:
            k.panel("prop", (px, y + 1.111, pz), 0.75, 0.75, (0, 1, 0), R["chequer"], (0.4, 0.4, 0.4))
    if tanks and lod == 0:
        for i in range(rng.integers(1, 4)):
            px, pz = rng.uniform(x0 + 1, x1 - 1), rng.uniform(z0 + 1, z1 - 1)
            if abs(px - cx) < d / 2 + 1 and abs(pz - cz) < w / 2 + 1:
                continue
            k.lathe("prop", [(0.0, 0), (0.62, 0), (0.62, 1.4), (0.5, 1.55), (0.0, 1.6)], 10, R["plain"], (0.88, 0.88, 0.86),
                    M=np.array([[1, 0, 0, px], [0, 1, 0, y], [0, 0, 1, pz], [0, 0, 0, 1.0]]))
        k.rod("prop", (cx, y + 2.9, cz), (cx, y + 6.5, cz), 0.035, 4, R["metal"], STEEL)
        dish = np.array([[0, 0.35, 0.94, cx + d / 2 - 0.6], [0, 0.94, -0.35, y + 3.4], [-1, 0, 0, cz - w / 2 + 0.6], [0, 0, 0, 1.0]])
        k.lathe("prop", [(0.0, 0.0), (0.3, 0.04), (0.45, 0.12)], 10, R["plain"], (0.85, 0.85, 0.85), M=dish)
        k.lathe("prop", [(0.45, 0.115), (0.3, 0.035), (0.0, -0.005)], 10, R["plain"], (0.7, 0.7, 0.7), M=dish)


# ---- roofs

def hip(k, x0, x1, z0, z1, y, pitch, over, tint, lod):
    """A hipped roof of clay tiles over a block, eaves ``over`` out."""
    x0, x1, z0, z1 = x0 - over, x1 + over, z0 - over, z1 + over
    run = (x1 - x0) / 2
    rise = run * math.tan(math.radians(pitch))
    top = y + rise
    xm = (x0 + x1) / 2
    r0, r1 = z0 + run, z1 - run
    reg = R["slats"]
    bands = 3 if lod == 0 else 1
    for f in range(bands):                                              # front and back slopes in bands, so the tiles keep their size
        a, b = f / bands, (f + 1) / bands
        for side in (1, -1):
            xe = x1 if side > 0 else x0
            pa = lambda t, zz: (xe + (xm - xe) * t, y + rise * t, zz)
            za0, za1 = z0 + run * a, z1 - run * a
            zb0, zb1 = z0 + run * b, z1 - run * b
            if side > 0:
                k.quad("prop", pa(a, za1), pa(a, za0), pa(b, zb0), pa(b, zb1), reg, tint)
            else:
                k.quad("prop", pa(a, za0), pa(a, za1), pa(b, zb1), pa(b, zb0), reg, tint)
    for zs, rr in ((z0, r0), (z1, r1)):                                 # the two hips at the ends
        tri(k, "prop", [(x1, y, zs), (x0, y, zs), (xm, top, rr)], (0, 1, 0), R["slats"], tint)
    if lod == 0:                                                         # ridge tiles and the soffit under the eaves
        k.rod("prop", (xm, top + 0.05, r0), (xm, top + 0.05, r1), 0.12, 5, R["plain"], np.asarray(tint) * 0.85)
    return top


def mansard(k, x0, x1, z0, z1, y, tall, inset, tint, lod, rng, dormers=None):
    """A mansard roof: a steep slate slope with dormer windows, and a flat top."""
    reg = R["slats"]
    a = [(x1, z1), (x1, z0), (x0, z0), (x0, z1)]
    b = [(x1 - inset, z1 - inset), (x1 - inset, z0 + inset), (x0 + inset, z0 + inset), (x0 + inset, z1 - inset)]
    for i in range(4):
        p, q = a[i], a[(i + 1) % 4]
        r, s = b[(i + 1) % 4], b[i]
        long = math.dist(p, q)
        k.quad("prop", (p[0], y, p[1]), (q[0], y, q[1]), (r[0], y + tall, r[1]), (s[0], y + tall, s[1]), reg, tint)
    roof(k, b, y + tall, tint=(0.4, 0.41, 0.42))
    if lod == 0:
        k.box("prop", (x0 + inset - 0.1, y + tall, z0 + inset - 0.1), (x1 - inset + 0.1, y + tall + 0.15, z1 - inset + 0.1), R["metal"], (0.55, 0.56, 0.57), skip="y")
    for z in dormers or []:                                             # dormers on the front slope
        lean = inset / tall
        xf = x1 - inset * 0.25
        h = 1.9
        k.box("prop", (xf - 1.6, y + 0.3, z - 0.8), (xf, y + 0.3 + h, z + 0.8), R["plain"], (0.92, 0.91, 0.88), skip="y")
        k.quad("glass", (xf + 0.01, y + 0.6, z + 0.45), (xf + 0.01, y + 0.6, z - 0.45), (xf + 0.01, y + 1.9, z - 0.45), (xf + 0.01, y + 1.9, z + 0.45), R["plain"])
        if lod == 0:                                                     # its little gabled roof
            e, r = y + 0.3 + h, y + h + 0.95
            for s in (-1, 1):
                face(k, "prop", [(xf + 0.2, e, z + s * 0.95), (xf - 1.7, e, z + s * 0.95), (xf - 1.7, r, z), (xf + 0.2, r, z)], (0, 1, s), reg, tint)
            tri(k, "prop", [(xf + 0.01, e, z + 0.8), (xf + 0.01, e, z - 0.8), (xf + 0.01, r, z)], (1, 0, 0), R["plain"], (0.92, 0.91, 0.88))


# ---- buildings

def house(p):
    """A town house, a block of flats or a podium, from a plan."""
    style = p["style"]
    cw, ch, rows = spec(style)
    L, D, g, n = p["L"], p["D"], p["g"], p["floors"]
    top = g + n * ch
    face = "facade_" + style
    vt = p.get("glass_tint", WHITE)

    def build(lod):
        k = Kit(p["seed"])
        rng = np.random.default_rng(p["seed"])
        x0, x1, z0, z1 = -D, 0.0, -L / 2, L / 2
        C = ring(x0, x1, z0, z1)
        base = p.get("base", (0.75, 0.72, 0.66))
        stone = p.get("stone", True)
        bmat = "concrete" if stone else "prop"
        # the ground floor: shops at the front, a plain base round the rest
        if g > 0:
            shop = p.get("shops", True) and lod < 2
            skip = (0,) if shop else ()
            if lod == 0:                                                 # split at the ground, so the baked shade under it stays there
                walls(k, C, DEEP, 0.0, bmat, tint=base, skip=skip)
                walls(k, C, 0.0, g, bmat, tint=base, skip=skip)
            else:
                walls(k, C, DEEP, g, bmat, tint=base, skip=skip)
            if shop:
                shops(k, z0, z1, g, lod, rng, base, stone, p.get("awnings", 0.0), arches=p.get("arches", False))
            walls(k, C, g, top, face, style, g, vt)
        else:
            walls(k, C, DEEP, top, face, style, 0.0, vt)
        # mouldings
        if lod < 2 and g > 0:
            ledges(k, C, [(0, -0.05), (0.14, 0.0), (0.14, 0.22), (0.0, 0.3)] if lod == 0 else [(0, 0), (0.14, 0), (0.14, 0.25), (0, 0.25)],
                   sides=(0, 1, 2, 3) if lod == 0 else (0,))
        # balconies, air conditioners
        if lod < 2:
            bal = p.get("balconies", {})
            for f in range(n):
                y = g + f * ch
                j = floor_row(style, f)
                ww, wh, sill = rows[j]
                kind = bal.get(f) or bal.get("all")
                if kind == "band":                                       # one along the whole front
                    out = p.get("band_out", 1.4)
                    if lod == 0:
                        k.box("prop", (-0.05, y - 0.22, z0 + 0.4), (out, y + 0.02, z1 - 0.4), R["plain"], (0.92, 0.92, 0.91), skip="x")
                        k.quad("glass", (out - 0.02, y + 0.02, z1 - 0.45), (out - 0.02, y + 0.02, z0 + 0.45), (out - 0.02, y + 1.05, z0 + 0.45), (out - 0.02, y + 1.05, z1 - 0.45), R["plain"], both=True)
                        k.box("prop", (out - 0.06, y + 1.02, z0 + 0.42), (out + 0.01, y + 1.08, z1 - 0.42), R["metal"], STEEL, skip="")
                    else:
                        k.box("prop", (-0.05, y - 0.22, z0 + 0.4), (out, y + 0.02, z1 - 0.4), R["plain"], (0.92, 0.92, 0.91), skip="xy")
                        k.quad("glass", (out - 0.02, y + 0.02, z1 - 0.45), (out - 0.02, y + 0.02, z0 + 0.45), (out - 0.02, y + 1.05, z0 + 0.45), (out - 0.02, y + 1.05, z1 - 0.45), R["plain"])
                    continue
                if kind == "stone" and lod == 0:                         # a stone balcony along the front, balusters
                    k.box("prop", (-0.05, y - 0.28, z0 + 0.6), (0.9, y + 0.02, z1 - 0.6), R["plain"], (0.9, 0.88, 0.84), skip="x")
                    rail(k, (0.86, z1 - 0.62), (0.86, z0 + 0.62), y + 0.02, 1.0, PALM["rail_stone"])
                    rail(k, (0.86, z0 + 0.62), (0.0, z0 + 0.62), y + 0.02, 1.0, PALM["rail_stone"])
                    rail(k, (0.0, z1 - 0.62), (0.86, z1 - 0.62), y + 0.02, 1.0, PALM["rail_stone"])
                    continue
                for i in range(round(L / cw)):
                    z = z1 - (i + 0.5) * cw
                    if kind in ("iron", "stone"):
                        balcony(k, z, ww + 0.5, y, 0.55 if kind == "iron" else 0.8, lod, kind)
                    if lod == 0 and rng.random() < p.get("ac", 0):
                        if sill > 0.7:                                   # under the sill
                            aircon(k, 0.0, y + sill - 0.45, z + rng.uniform(-0.15, 0.15))
                        elif cw - ww > 2.2:                               # beside the window, by the balcony
                            aircon(k, 0.0, y + 0.95, z + (ww / 2 + 0.75) * (1 if rng.random() < 0.5 else -1))
            if lod == 0 and p.get("ac", 0):                              # on the sides too
                for i in range(round(D / cw)):
                    for f in range(n):
                        ww, wh, sill = rows[floor_row(style, f)]
                        if sill > 0.7 and rng.random() < p["ac"] * 0.4:
                            side = rng.random() < 0.5
                            aircon(k, -(i + 0.5) * cw, g + f * ch + sill - 0.45, z1 if side else z0, -90 if side else 90)
        # real sills and hoods on the lowest floors, where a car's camera sees them
        if lod == 0 and style in ("old", "stone"):
            bal = p.get("balconies", {})
            m = 0.12 if style == "old" else 0.2
            for f in range(min(3, n)):
                y = g + f * ch
                j = floor_row(style, f)
                ww, wh, sill = rows[j]
                head = y + sill + wh
                for i in range(round(L / cw)):
                    z = z1 - (i + 0.5) * cw
                    if not (bal.get(f) or bal.get("all")):
                        k.box("prop", (0.0, y + sill - 0.07, z - ww / 2 - m - 0.06), (0.13, y + sill + 0.01, z + ww / 2 + m + 0.06), R["plain"],
                              (0.94, 0.93, 0.9), skip="x")
                    if style == "stone" or j == len(rows) - 1:
                        a, b = (head + m + 0.02, head + m + 0.13) if style == "old" else (head + m + 0.07, head + m + 0.2)
                        k.box("prop", (0.0, a, z - ww / 2 - m - 0.12), (0.17, b, z + ww / 2 + m + 0.12), R["plain"], (0.95, 0.94, 0.91), skip="x")
        # the top
        t = p.get("top", "parapet")
        if t == "cornice" and lod < 2:
            ledges(k, C, CORNICE if lod == 0 else CORNICE_LOW, sides=(0, 1, 2, 3))
        if t == "hip":
            if lod < 2:
                if lod == 0:
                    ledges(k, C, CORNICE_LOW)
            hip(k, x0, x1, z0, z1, top, p.get("pitch", 22), 0.55 if lod < 2 else 0.3, p.get("roof", (0.78, 0.46, 0.33)), lod)
            if lod == 0:
                for i in range(3):                                       # chimneys
                    cx, cz = rng.uniform(x0 + 2, x1 - 2), rng.uniform(z0 + 2, z1 - 2)
                    k.box("prop", (cx - 0.35, top, cz - 0.5), (cx + 0.35, top + 3.6, cz + 0.5), R["plain"], (0.86, 0.82, 0.76), skip="y")
                    k.box("prop", (cx - 0.45, top + 3.6, cz - 0.6), (cx + 0.45, top + 3.75, cz + 0.6), R["plain"], (0.7, 0.68, 0.64), skip="")
        elif t == "mansard":
            if lod < 2:
                ledges(k, C, CORNICE if lod == 0 else CORNICE_LOW)
            dz = [z1 - (i + 0.5) * cw for i in range(round(L / cw))] if lod < 2 else []
            mansard(k, x0, x1, z0, z1, top, 3.2, 1.3, p.get("roof", (0.38, 0.4, 0.44)), lod, rng, dz)
            if lod == 0:
                plant(k, x0 + 1.3, x1 - 1.3, z0 + 1.3, z1 - 1.3, top + 3.2, rng, lod, tanks=False)
        else:
            if t == "cornice" and lod == 2:
                pass
            ph = p.get("parapet", 1.1 if t == "parapet" else 0.0)
            if ph and lod < 2:
                parapet(k, C, top, ph, style, face, lod, vt)
            elif ph:
                walls(k, C, top, top + ph, face, style, g, vt)
            roof(k, C, top + (0.02 if lod else 0.0))
            if lod < 2 and p.get("plant", True):
                plant(k, x0 + 1, x1 - 1, z0 + 1, z1 - 1, top, rng, lod)
        if p.get("extra"):
            p["extra"](k, lod, rng, top)
        return k
    return build


# ---- towers

def prism(k, corners, y0, y1, style, g, tint, lod, face=None):
    """Glass walls round a polygon (corners counter-clockwise from above)."""
    face = face or "facade_" + style
    for i in range(len(corners)):
        p0, p1 = corners[i], corners[(i + 1) % len(corners)]
        wall(k, face, p0, p1, y0, y1, 0.0, g, style, seg=1e9 if lod == 2 else 24.0, tint=tint)


def chamfer(x0, x1, z0, z1, c):
    """A rectangle with its corners cut, counter-clockwise from above, from the front right."""
    return [(x1, z1 - c), (x1, z0 + c), (x1 - c, z0), (x0 + c, z0), (x0, z0 + c), (x0, z1 - c), (x0 + c, z1), (x1 - c, z1)]


def top_cap(k, corners, y, tint=(0.45, 0.45, 0.46)):
    k.plate("prop", [(x, y, z) for x, z in corners], (0, 1, 0), R["plain"], tint)


def tower(p):
    """A glass tower on a podium of shops."""
    pod = house(p["podium"])

    def build(lod):
        k = pod(lod)
        if lod < 2:                                                      # a canopy over the way in
            L = p["podium"]["L"]
            k.box("prop", (-0.3, 4.4, -L * 0.22), (1.7, 4.75, L * 0.22), R["metal"], (0.62, 0.63, 0.65))
            k.box("neon", (1.65, 4.45, -L * 0.22 + 0.1), (1.72, 4.7, L * 0.22 - 0.1), PALM["white"], (1.0, 0.95, 0.85), skip="xyYzZ")
            if lod == 0:
                for z in (-L * 0.2, L * 0.2):
                    k.rod("prop", (1.45, 4.4, z), (1.45, 0.0, z), 0.09, 8, R["metal"], (0.55, 0.56, 0.58))
        rng = np.random.default_rng(p["seed"])
        y0 = p["podium"]["g"] + p["podium"]["floors"] * spec(p["podium"]["style"])[1]
        tint = p.get("tint", WHITE)
        style = p.get("style", "glass")
        for x0, x1, z0, z1, c, h in p["tiers"]:
            corners = chamfer(x0, x1, z0, z1, c) if c else ring(x0, x1, z0, z1)
            prism(k, corners, y0 - 0.5, h, style, y0, tint, lod)
            if lod < 2 and p.get("fins") and lod == 0:                   # shades over every other floor
                ch = spec(style)[1]
                for f in range(2, int((h - y0) / ch), 2):
                    y = y0 + f * ch
                    for i in range(len(corners)):
                        a, b = np.array(corners[i]), np.array(corners[(i + 1) % len(corners)])
                        d = b - a
                        out = np.array([d[1], -d[0]]) / np.linalg.norm(d)
                        q = [a, b, b + out * 0.7, a + out * 0.7]
                        k.plate("prop", [(x, y, z) for x, z in q], (0, 1, 0), R["metal"], (0.75, 0.76, 0.78))
                        k.plate("prop", [(x, y - 0.12, z) for x, z in q], (0, -1, 0), R["metal"], (0.6, 0.6, 0.62))
            top_cap(k, corners, h)
            y0 = h
        crown = p.get("crown")
        if crown and lod < 2:
            crown(k, lod, rng, y0)
        return k
    return build


def _crown_screen(k, lod, rng, y):
    """glass_a: the glass carries on 6 m over the roof, round the plant."""
    corners = ring(-27.0, -5.5, -13.0, 13.0)
    prism(k, corners, y, y + 6.0, "glass", y, WHITE, lod)
    if lod == 0:
        inner = [(x - 0.3 if x > -16 else x + 0.3, z - 0.3 if z > 0 else z + 0.3) for x, z in corners]
        prism(k, inner[::-1], y, y + 6.0, "glass", y, (0.6, 0.6, 0.6), lod)
        plant(k, -25, -8, -11, 11, y, rng, lod, tanks=False)
        k.rod("prop", (-16.5, y, 0), (-16.5, y + 14, 0), 0.25, 6, R["metal"], STEEL)


def _crown_band(k, lod, rng, y):
    """glass_b: a lit band round the top, and a sign frame with no name on it."""
    corners = ring(-18.0, -6.0, -10.0, 10.0)
    for i in range(4):
        p0, p1 = corners[i], corners[(i + 1) % 4]
        a, b = np.array([p0[0], 0, p0[1]]), np.array([p1[0], 0, p1[1]])
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[2], 0, d[0]]) * 0.05
        k.quad("neon", a + n + [0, y - 1.2, 0], b + n + [0, y - 1.2, 0], b + n + [0, y - 0.6, 0], a + n + [0, y - 0.6, 0], PALM["white"], (1.0, 0.82, 0.5))
    if lod == 0:
        plant(k, -17, -7, -9, 9, y, rng, lod, tanks=False)


def _crown_spire(k, lod, rng, y):
    """glass_c: a stepped crown and a spire."""
    c = chamfer(-26.0, -8.0, -9.0, 9.0, 4.0)
    prism(k, c, y, y + 7.6, "glass", y, (0.8, 0.95, 0.95), lod)
    top_cap(k, c, y + 7.6)
    k.tube("prop", [(-17, y + 7.6, 0), (-17, y + 34, 0)], [0.9, 0.12], 8 if lod == 0 else 5, R["metal"], (0.85, 0.86, 0.88))
    if lod == 0:
        k.box("lamp", (-17.15, y + 34, -0.15), (-16.85, y + 34.4, 0.15), R["plain"], (1, 0.2, 0.15))


# ---- low buildings

def _warehouse(lod):
    k = Kit(101)
    rng = np.random.default_rng(101)
    L, D, H = 24.0, 16.0, 8.0
    C = ring(-D, 0.0, -L / 2, L / 2)
    walls(k, C, DEEP, H, "facade_shed", "shed", 0.0)
    roof(k, C, H, tint=(0.5, 0.5, 0.5))
    if lod < 2:
        parapet(k, C, H, 0.8, "shed", "facade_shed", lod, cap=(0.6, 0.61, 0.62))
        for z in (-6.0, 6.0):                                           # two roller doors and their canopies
            k.box("prop", (-0.2, DEEP, z - 2.35), (0.15, 5.0, z + 2.35), R["metal"], (0.5, 0.52, 0.54), skip="y")
            for b in range(4):
                ya, yb = b * 4.7 / 4, (b + 1) * 4.7 / 4
                k.quad("prop", (0.16, ya, z + 2.05), (0.16, ya, z - 2.05), (0.16, yb, z - 2.05), (0.16, yb, z + 2.05), R["slats"], (0.72, 0.73, 0.74))
            if lod == 0:
                k.box("prop", (0.0, 5.3, z - 2.8), (1.8, 5.45, z + 2.8), R["metal"], (0.7, 0.71, 0.72))
                for s in (-1, 1):
                    k.rod("prop", (1.7, 5.3, z + s * 2.6), (0.0, 6.6, z + s * 2.6), 0.04, 4, R["metal"], STEEL)
        k.box("prop", (0.0, 5.9, -1.8), (0.12, 6.9, 1.8), R["plain"], (0.12, 0.2, 0.42))
        k.quad("neon", (0.125, 6.15, 1.4), (0.125, 6.15, -1.4), (0.125, 6.65, -1.4), (0.125, 6.65, 1.4), PALM["white"], (0.95, 0.95, 1.0))
        k.box("prop", (0.0, DEEP, -2.2), (0.1, 2.3, -1.2), R["metal"], (0.4, 0.42, 0.44), skip="y")        # a door
        if lod == 0:
            for i in range(3):                                           # roof lights and vents
                k.box("glass", (-D + 3, H, -8 + 8 * i - 0.8), (-3, H + 0.3, -8 + 8 * i + 0.8), R["plain"], skip="y")
            for i in range(4):
                x, z = rng.uniform(-D + 2, -2), rng.uniform(-L / 2 + 2, L / 2 - 2)
                k.tube("prop", [(x, H - 0.1, z), (x, H + 1.0, z)], 0.25, 8, R["metal"], GALV)
                k.lathe("prop", [(0.0, H + 1.0), (0.45, H + 1.05), (0.0, H + 1.35)], 8, R["metal"], GALV)
            k.box("prop", (-D + 1.0, DEEP, -L / 2 - 0.4), (-D + 1.6, H + 0.3, -L / 2), R["metal"], GALV, skip="y")    # down pipes
    return k


def _villa(lod):
    """A Gulf villa: a boundary wall on the street, the house behind it, flat roofs with parapets."""
    k = Kit(102)
    rng = np.random.default_rng(102)
    L = 21.6
    C = ring(-16.2, -6.6, -7.2, 7.2)                                    # the house, set back
    walls(k, C, DEEP, 6.0, "facade_flat", "flat", 0.0)
    roof(k, C, 6.0, tint=(0.6, 0.58, 0.55))
    wing = ring(-13.8, -6.6, 7.2, 9.6)                                  # a one-floor wing
    walls(k, wing, DEEP, 3.0, "facade_flat", "flat", 0.0, skip=(1,))
    roof(k, wing, 3.0, tint=(0.6, 0.58, 0.55))
    if lod < 2:
        parapet(k, C, 6.0, 1.2, "flat", "facade_flat", lod)
        parapet(k, wing, 3.0, 0.9, "flat", "facade_flat", lod)
        if lod == 0:
            ledges(k, C, [(0, -0.3), (0.25, -0.3), (0.25, 0.0), (0, 0.0)], tint=(0.96, 0.95, 0.92))
            k.box("prop", (-6.6, 2.9, -3.0), (-4.6, 3.15, 3.0), R["plain"], (0.95, 0.94, 0.9))                 # a porch roof on columns
            for z in (-2.7, 2.7):
                k.tube("prop", [(-4.85, 0, z), (-4.85, 2.9, z)], 0.17, 8, R["plain"], (0.95, 0.94, 0.9), caps=False)
            plant(k, -15.2, -7.6, -6.2, 6.2, 6.0, rng, lod)
            for z in (-4.0, 4.0):
                aircon(k, -6.6, 4.2, z)
    # the boundary wall on the street, a gate in it
    h = 2.6
    front = [((0.0, L / 2), (0.0, 2.0)), ((0.0, -2.0), (0.0, -L / 2))]
    for p0, p1 in front:
        if lod < 2:
            plain(k, "facade_flat", p0, p1, DEEP, h, "flat")
            k.box("prop", (-0.3, h, min(p0[1], p1[1])), (0.05, h + 0.1, max(p0[1], p1[1])), R["plain"], (0.92, 0.9, 0.86), skip="y")
            plain(k, "facade_flat", (-0.25, p1[1]), (-0.25, p0[1]), DEEP, h, "flat")
        else:
            plain(k, "facade_flat", p0, p1, DEEP, h, "flat")
    for s in (-1, 1):                                                   # side walls back to the house
        z = s * L / 2
        plain(k, "facade_flat", (-17.4, z) if s > 0 else (0.0, z), (0.0, z) if s > 0 else (-17.4, z), DEEP, h, "flat")
    k.box("prop", (-0.1, DEEP, -2.0), (0.0, 2.3, 2.0), R["slats"], (0.3, 0.27, 0.22), skip="yxzZ" if lod == 2 else "y")      # the gate
    if lod == 0:
        for z in (-2.3, 2.3):
            k.box("prop", (-0.4, DEEP, z - 0.3), (0.1, h + 0.5, z + 0.3), R["plain"], (0.93, 0.9, 0.85), skip="y")
            k.box("lamp", (-0.1, h + 0.5, z - 0.15), (0.0, h + 0.8, z + 0.15), R["plain"], (1, 0.9, 0.7))
    return k


# ---- lights

def streetlamp(lod):
    """A street light, 9 m, its arm and head over +x."""
    k = Kit(110)
    sides = (8, 5, 4)[lod]
    if lod < 2:
        k.tube("prop", [(0, DEEP, 0), (0, 0.9, 0), (0, 8.6, 0)], [0.11, 0.1, 0.06], sides, R["metal"], (0.36, 0.37, 0.38), caps=False)
        t = np.linspace(0, 1, 6 if lod == 0 else 3)
        arm = np.stack([1.9 * t, 8.6 + 0.45 * np.sin(t * math.pi * 0.6), 0 * t], 1)
        k.tube("prop", arm, 0.045, 5 if lod == 0 else 4, R["metal"], (0.36, 0.37, 0.38), caps=False)
        if lod == 0:
            k.tube("prop", [(0, DEEP, 0), (0, 0.6, 0)], 0.17, 8, R["metal"], (0.3, 0.31, 0.32), caps=True)
    else:
        k.box("prop", (-0.07, DEEP, -0.07), (0.07, 8.6, 0.07), R["metal"], (0.36, 0.37, 0.38), skip="y")
        k.box("prop", (0.0, 8.85, -0.04), (1.9, 8.95, 0.04), R["metal"], (0.36, 0.37, 0.38), skip="")
    end = np.array([1.9, 8.6 + 0.45 * math.sin(math.pi * 0.6), 0])
    k.box("prop", end + [-0.15, -0.08, -0.16], end + [0.55, 0.06, 0.16], R["metal"], (0.32, 0.33, 0.34), bevel=0.03 if lod == 0 else 0)
    k.panel("lamp", end + [0.2, -0.085, 0], 0.6, 0.26, (0, -1, 0), R["plain"], up=(1, 0, 0))
    k.anchors["lamp"] = end + [0.2, -0.1, 0]
    return k


def floodmast(lod):
    """A tall mast of the night races: a bank of floodlights on a boom that leans over the road."""
    k = Kit(111)
    H = 26.0
    sides = (8, 6, 4)[lod]
    if lod < 2:
        k.tube("prop", [(0, DEEP, 0), (0, H, 0)], [0.48, 0.24], sides, R["metal"], GALV, caps=False)
        k.box("concrete", (-0.9, DEEP, -0.9), (0.9, 0.25, 0.9), METRES, (0.8, 0.8, 0.8), skip="y")
    else:
        k.box("prop", (-0.3, DEEP, -0.3), (0.3, H, 0.3), R["metal"], GALV, skip="y")
    boom = [(0, H - 0.5, 0), (2.0, H + 2.2, 0), (4.6, H + 3.6, 0)]
    k.tube("prop", boom, 0.2 if lod < 2 else 0.15, (6, 4, 3)[lod], R["metal"], GALV, caps=lod < 2)
    aim = unit(np.array([0.62, -0.78, 0.0]))                           # where the lamps look: out and down to the road
    up = unit(np.cross(aim, [0, 0, 1.0]))
    if up[1] < 0:
        up = -up
    across = np.array([0, 0, 1.0])
    mid = np.array(boom[-1]) + aim * 0.4
    rows, cols = (3, 5) if lod < 2 else (1, 1)
    if lod < 2:
        m = Kit()
        m.box("prop", (-0.12, -1.25, -2.55), (0.0, 1.25, 2.55), R["metal"], (0.55, 0.56, 0.57), skip="")
        for r in range(rows):
            for c in range(cols):
                y, z = (r - 1) * 0.82, (c - 2) * 1.0
                m.box("prop", (0.0, y - 0.36, z - 0.42), (0.38, y + 0.36, z + 0.42), R["metal"], (0.25, 0.26, 0.27), bevel=0.04 if lod == 0 else 0, skip="x")
                m.panel("lamp", (0.385, y, z), 0.74, 0.62, (1, 0, 0), R["plain"])
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = aim, up, across, mid
        k.join(m, M=M)
        if lod == 0:                                                     # a ladder's cage up the mast, a platform under the lamps
            k.rod("prop", (-0.5, 1.5, 0.0), (-0.27, H - 1, 0.0), 0.03, 4, R["metal"], GALV)
            for y in np.arange(3.0, H - 2, 2.5):
                r = 0.48 + (0.24 - 0.48) * y / H
                k.tube("prop", [(-r - 0.25 + 0.4 * math.cos(a), y, 0.4 * math.sin(a)) for a in np.linspace(-1.4, 1.4, 5)], 0.02, 3, R["metal"], GALV, caps=False)
            k.box("prop", (0.0, H - 0.6, -1.0), (2.2, H - 0.5, 1.0), R["chequer"], (0.7, 0.7, 0.7))
    else:
        k.panel("lamp", mid, 5.0, 2.4, aim, R["plain"], up=up)
        k.panel("prop", mid - aim * 0.05, 5.0, 2.4, -aim, R["metal"], (0.4, 0.4, 0.4), up=up)
    k.anchors["lamp"] = mid + aim * 0.4
    k.anchors["aim"] = aim
    return k


# ---- the table

PLANS = {
    "old_a": dict(seed=1, style="old", L=18.0, D=12.0, g=4.6, floors=5, top="hip", awnings=0.6, ac=0.35,
                  balconies={1: "iron", 3: "iron"}, base=(0.86, 0.8, 0.7)),
    "old_b": dict(seed=2, style="stone", L=25.6, D=12.8, g=4.8, floors=6, top="cornice", parapet=1.0, ac=0.3, awnings=0.0, arches=True,
                  balconies={1: "stone", 3: "iron", 5: "iron"}, base=(0.85, 0.8, 0.72)),
    "old_c": dict(seed=3, style="old", L=24.0, D=12.0, g=4.4, floors=4, top="mansard", awnings=0.4, ac=0.25,
                  balconies={1: "iron", 3: "iron"}, base=(0.9, 0.88, 0.84), stone=True),
    "flat_a": dict(seed=4, style="flat", L=21.6, D=14.4, g=4.5, floors=8, top="parapet", ac=0.3,
                   balconies={"all": "band"}, base=(0.72, 0.72, 0.72)),
    "flat_b": dict(seed=5, style="fins", L=27.0, D=18.0, g=5.0, floors=13, top="parapet", parapet=1.0, ac=0.0,
                   base=(0.55, 0.55, 0.56), glass_tint=(1.0, 0.97, 0.93)),
    "flat_c": dict(seed=6, style="flat", L=21.6, D=14.4, g=4.5, floors=5, top="parapet", ac=0.5,
                   balconies={0: "iron", 2: "iron", 4: "iron"}, base=(0.8, 0.76, 0.68), stone=False),
    "glass_a": dict(seed=7, tiers=[(-27.5, -5.0, -13.5, 13.5, 0.0, 150.0)], crown=_crown_screen,
                    podium=dict(seed=17, style="glass", L=36.0, D=30.0, g=5.5, floors=3, top="parapet", parapet=1.2, base=(0.5, 0.5, 0.52), plant=False)),
    "glass_b": dict(seed=8, tiers=[(-26.0, -4.0, -18.0, 18.0, 0.0, 68.0), (-22.0, -6.0, -14.0, 14.0, 0.0, 92.0), (-18.0, -6.0, -10.0, 10.0, 0.0, 112.0)],
                    crown=_crown_band, tint=(1.0, 0.95, 0.86), style="fins",
                    podium=dict(seed=18, style="glass", L=39.0, D=31.5, g=6.0, floors=3, top="parapet", parapet=1.2, base=(0.62, 0.58, 0.5), plant=False,
                                glass_tint=(1.0, 0.9, 0.76))),
    "glass_c": dict(seed=9, tiers=[(-30.0, -4.0, -13.0, 13.0, 6.0, 172.0)], crown=_crown_spire, fins=True, tint=(0.8, 0.95, 0.95),
                    podium=dict(seed=19, style="stone", L=35.2, D=32.0, g=5.0, floors=2, top="parapet", parapet=1.0, base=(0.7, 0.68, 0.64), plant=False)),
}


def _build(name):
    p = PLANS[name]
    return tower(p) if "tiers" in p else house(p)


SHADE = dict(reach=1.8, rays=32, floor=0.25, repeat=None)
CITY = {name: (_build(name), 3, p.get("L", p.get("podium", {}).get("L")), SHADE) for name, p in PLANS.items()}
CITY.update({"low_a": (_warehouse, 3, 24.0, SHADE), "low_b": (_villa, 3, 21.6, SHADE),
             "streetlamp": (streetlamp, 3, None, None), "floodmast": (floodmast, 3, None, None)})
