"""Trees and bushes: a trunk with limbs, clumps of leaf cards at their ends, and crossed cards far away.

The leaves on the cards are modelled too (``sprig``) and photographed for the cut-out sheet, and so
is each whole tree for its furthest level. Normals point out of each clump, so light runs softly
over the crown and the cards don't sparkle.
"""

import math

import numpy as np

from world_atlas import R
from world_cut import C, CUT
from world_kit import WHITE, Kit, matrix, unit

# height, crown from, crown width, leaves, tint, bark, its tint
KINDS = {
    "a": (13.5, 3.0, 12.0, "leaf_1", (0.94, 1.0, 0.86), "bark", (0.5, 0.45, 0.39)),             # oak
    "b": (17.0, 4.0, 10.0, "leaf_2", (0.98, 1.0, 0.9), "bark", (0.68, 0.67, 0.64)),             # beech, lime
    "c": (13.0, 3.2, 5.6, "leaf_3", (1.05, 1.03, 0.85), "birch", WHITE),                         # birch
    "d": (11.0, 2.4, 8.0, "leaf_4", (1.06, 1.0, 0.8), "bark", (0.55, 0.5, 0.44)),               # maple
    "e": (19.0, 1.2, 7.4, "needle_1", (0.95, 1.0, 1.0), "bark", (0.44, 0.38, 0.33)),            # spruce
    "f": (16.5, 8.6, 8.0, "needle_2", (1.02, 1.02, 0.95), "bark", (0.6, 0.5, 0.43)),            # Scots pine
}


# ---- the pictures on the cards

def _leaf(k, at, way, face, size, wide, tint):
    """One leaf: folded along its middle."""
    way = unit(way)
    side = unit(np.cross(face, way))
    up = np.cross(way, side)
    a, b = at, at + way * size
    m, q = at + way * size * 0.42, at + way * size * 0.75
    l, r = m + side * wide / 2 + up * wide * 0.13, m - side * wide / 2 + up * wide * 0.13
    l2, r2 = q + side * wide * 0.32 + up * wide * 0.06, q - side * wide * 0.32 + up * wide * 0.06
    P = np.array([a, l, l2, b, r2, r, m, q])
    I = [(0, 6, 1), (1, 6, 7), (1, 7, 2), (2, 7, 3), (0, 5, 6), (5, 7, 6), (5, 4, 7), (4, 3, 7)]
    n = np.tile(up, (8, 1)) + np.array([0, 1, 1, 0, -1, -1, 0, 0])[:, None] * side * -0.35
    if up[0] < 0:
        n, I = -n, [t[::-1] for t in I]
    c = np.tile(np.asarray(tint, float), (8, 1))
    c[[0, 6, 7, 3]] *= 1.12
    k.add("prop", P, n, np.full((8, 2), 0.5), I, np.clip(c, 0, 1))


def sprig(kind, rng):
    """A branch end 1.5 m across, growing up from the bottom middle of the picture, seen from +x."""
    k = Kit(9)
    style = {"leaf_1": ((0.2, 0.3, 0.09), (0.36, 0.46, 0.15), 0.115, 0.07, 1.0), "leaf_2": ((0.22, 0.34, 0.1), (0.4, 0.52, 0.18), 0.1, 0.066, 1.1),
             "leaf_3": ((0.26, 0.36, 0.11), (0.46, 0.54, 0.2), 0.07, 0.048, 1.15), "leaf_4": ((0.26, 0.35, 0.09), (0.47, 0.52, 0.16), 0.12, 0.1, 0.9)}
    if kind.startswith("leaf"):
        dark, light, size, wide, dense = style[kind]
        stems = []
        for i in range(5):                                # from the foot, fanning out
            lean = (i - 2) * 0.42 + rng.normal(0, 0.08)
            long = 1.36 - 0.16 * abs(i - 2) + rng.normal(0, 0.05)
            t = np.linspace(0, 1, 7)
            stems.append(np.stack([0.1 * np.sin(t * 3 + i), 0.02 + long * t * math.cos(lean * 0.75) - 0.1 * t * t * abs(lean),
                                   long * t * np.sin(lean * (0.55 + 0.45 * t))], 1))
        twigs = []
        for s in stems:
            for j in range(1, 7):
                d = unit(s[j] - s[j - 1])
                for side in (-1, 1):
                    way = unit(d + np.array([rng.normal(0, 0.3), 0, side * rng.uniform(0.5, 1.1)]))
                    twigs.append((s[j] - (s[j] - s[j - 1]) * rng.random(), way, rng.uniform(0.2, 0.36) * (1.1 - 0.06 * j)))
            k.tube("prop", s, 0.007, 3, R["plain"], (0.26, 0.22, 0.14), caps=False)
            twigs.append((s[-2], unit(s[-1] - s[-2]), 0.3))
        for at, way, long in twigs:
            n = max(2, round(long / 0.05 * dense * 0.1 / size))
            for j in range(n):
                p = at + way * long * (j + 0.7) / n + np.array([rng.uniform(-0.06, 0.06), 0, 0])
                side = np.array([0, -way[2], way[1]]) * (1 if j % 2 else -1)
                w = unit(way * 0.7 + side * rng.uniform(0.5, 1.0) + np.array([rng.normal(0, 0.35), -0.25, 0]))
                face = unit(np.array([0.9, 0.55, 0]) + rng.normal(0, 0.42, 3))
                c = np.array(dark) + (np.array(light) - dark) * np.clip(rng.normal(0.5, 0.28), 0, 1)
                s = size * rng.uniform(0.75, 1.2)
                _leaf(k, p, w, face, s, s * wide / size, c)
        return k
    # needles: a flat spray of twigs (spruce), or tufts (pine)
    def needles(a, b, n, long, spread, tone):
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = unit(b - a)
        for j in range(n):
            p = a + (b - a) * (j + rng.random()) / n
            side = unit(rng.normal(0, 1, 3))
            w = unit(d * rng.uniform(0.5, 1.0) + side * spread)
            q = p + w * long * rng.uniform(0.7, 1.15)
            across = unit(np.cross(w, [1.0, 0, 0])) * 0.0055
            c = np.array(tone) * rng.uniform(0.75, 1.35)
            k.add("prop", [p - across, p + across, q], np.tile(unit(np.array([0.8, 0.6, 0]) + side * 0.5), (3, 1)), np.full((3, 2), 0.5),
                  [(0, 1, 2)], np.clip(c, 0, 1))
            k.add("prop", [p - across, p + across, q], np.tile(unit(np.array([0.8, 0.6, 0]) + side * 0.5), (3, 1)), np.full((3, 2), 0.5),
                  [(0, 2, 1)], np.clip(c, 0, 1))
    if kind == "needle_1":
        t = np.linspace(0, 1, 9)
        stem = np.stack([0.04 * np.sin(4 * t), 0.01 + 1.42 * t, 0.05 * np.sin(5 * t)], 1)
        k.tube("prop", stem, 0.01, 3, R["plain"], (0.3, 0.22, 0.15), caps=False)
        needles(stem[0], stem[-1], 260, 0.055, 0.9, (0.17, 0.27, 0.13))
        for i in range(26):
            u = 0.06 + 0.9 * i / 26
            p = np.array([0.04 * math.sin(4 * u), 0.01 + 1.42 * u, 0.05 * math.sin(5 * u)])
            for s in (-1, 1):
                long = (0.66 * (1 - u) ** 0.7 + 0.1) * rng.uniform(0.8, 1.1)
                e = p + np.array([rng.normal(0, 0.06), long * 0.62, s * long * 0.82])
                k.tube("prop", [p, e], 0.005, 3, R["plain"], (0.28, 0.2, 0.13), caps=False)
                needles(p, e, int(190 * long) + 12, 0.05, 0.85, (0.18, 0.28, 0.13))
                for v in (0.35, 0.62):
                    for q in (-1, 1):
                        o = p + (e - p) * v
                        r = unit(e - p)
                        g = o + (r * 0.8 + np.array([0, -r[2], r[1]]) * q * 0.6) * long * 0.34
                        needles(o, g, int(70 * long) + 5, 0.045, 0.8, (0.2, 0.31, 0.14))
        return k
    for i in range(34):                                   # tufts of long needles at the ends of twigs
        a, r = i * 2.4, 0.6 * math.sqrt((i + 0.5) / 34)
        tip = np.array([rng.uniform(-0.1, 0.1), 0.78 + r * math.cos(a) * 0.98, r * math.sin(a) * 1.02])
        base = np.array([0, 0.25 * max(tip[1], 0.1), tip[2] * 0.25])
        k.tube("prop", [base, tip], 0.006, 3, R["plain"], (0.36, 0.25, 0.17), caps=False)
        out = unit(tip - base)
        for j in range(150):
            d = unit(out * 0.75 + rng.normal(0, 0.75, 3))
            q = tip + d * rng.uniform(0.09, 0.17)
            across = unit(np.cross(d, [1.0, 0, 0])) * 0.0045
            c = np.array([0.2, 0.3, 0.16]) * rng.uniform(0.7, 1.4)
            for I in ([(0, 1, 2)], [(0, 2, 1)]):
                k.add("prop", [tip - across, tip + across, q], np.tile(unit(d + [0.8, 0.5, 0]), (3, 1)), np.full((3, 2), 0.5), I, np.clip(c, 0, 1))
    return k


# ---- the trees

def _card(k, p, size, face, up, name, tint, normal, ao, long=1.0):
    """One card with a sprig on it; p is the sprig's middle."""
    face = unit(face)
    up = np.asarray(up, float) - face * np.dot(up, face)
    up = unit(up if np.linalg.norm(up) > 1e-3 else np.cross(face, [0.3, 0.2, 0.9]))
    right = np.cross(up, face)
    r, t = right * size / 2, up * size * long / 2
    P = np.array([p - r - t, p + r - t, p + r + t, p - r + t])
    flip = k.rng.random() < 0.5
    st = np.array([(0, 1), (1, 1), (1, 0), (0, 0)], float)
    if flip:
        st[:, 0] = 1 - st[:, 0]
    N = unit(np.asarray(normal(P) if callable(normal) else np.tile(normal, (4, 1))))
    c = np.empty((4, 4))
    c[:, :3] = np.clip(tint, 0, 1)
    c[:, 3] = np.clip(ao(P) if callable(ao) else ao, 0, 1)
    k.add("leaf", P, N, C[name].uv(st), [(0, 1, 2), (0, 2, 3)], c)


def _clump(k, middle, radii, count, size, name, tint, heart, dark=0.5):
    """A cloud of cards round a point; heart is the middle of the whole crown."""
    rng = k.rng
    middle, radii = np.asarray(middle, float), np.asarray(radii, float)
    own = 1 + rng.normal(0, 0.07)
    warm = rng.normal(0, 0.04)
    for i in range(count):
        y = 1 - 2 * (i + 0.5) / count
        y = y * 0.85 + 0.15
        a = i * 2.39996 + rng.normal(0, 0.3)
        r = math.sqrt(max(0.0, 1 - y * y))
        d = np.array([r * math.cos(a), y, r * math.sin(a)])
        p = middle + d * radii * rng.uniform(0.55, 1.0)
        out = unit(p - heart)
        face = unit(d * 0.75 + out * 0.25 + rng.normal(0, 0.5, 3))
        up = d * 0.5 + np.array([0, 0.65, 0]) + rng.normal(0, 0.35, 3)

        def normal(P):
            return unit(unit((P - middle) / radii) * 0.65 + unit(P - heart) * 0.35 + [0, 0.25, 0])
        light = dark + (1 - dark) * np.clip(0.5 + 0.5 * y * 0.8 + 0.25 * (np.linalg.norm((p - middle) / radii) - 0.6), 0, 1)
        t = np.asarray(tint) * own * rng.uniform(0.9, 1.1) * [1 + warm, 1, 1 - warm]
        _card(k, p, size * rng.uniform(0.85, 1.15), face, up, name, t, normal, light)


def _limb(k, a, b, r0, r1, bark, tint, sides, sag=0.0, steps=3):
    t = np.linspace(0, 1, steps + 1)[:, None]
    path = np.asarray(a) + (np.asarray(b) - a) * t
    path[:, 1] += (sag * 4 * t * (1 - t))[:, 0]
    side = unit(np.cross(np.asarray(b) - a, (0.3, 1, 0.2)))
    path += side * (np.sin(t * 5) * np.linalg.norm(np.asarray(b) - a) * 0.035)
    long = np.linalg.norm(np.asarray(b) - a)
    k.tube("prop", path, r0 + (r1 - r0) * t[:, 0], sides, R[bark], tint, caps=False, st=(0, 0, 1, min(1.0, long / 4)))


def _spruce(k, lod, tall, low, wide, leaves, tint, bark, wood, thick):
    """Whorls of branches that hang and turn up at the tips, each a row of fronds along it.

    The fronds lie almost flat, so the tiers catch the sun on top and stay dark below, and the
    gaps between tiers show from the side."""
    rng = k.rng
    _limb(k, (0, -0.4, 0), (0, tall * 0.985, 0), thick, 0.02, bark, wood, (7, 5)[lod], steps=4)
    levels = (26, 13)[lod]
    for i in range(levels):
        u = (i + rng.uniform(0.2, 0.8)) / levels
        y = low + (tall - low - 0.7) * u ** 0.93
        reach = (wide / 2 - 0.2) * (1 - u) ** 0.85 * rng.uniform(0.8, 1.12) + 0.35
        n = max(3, round((7 if lod == 0 else 4) * (1 - 0.4 * u)))
        turn = rng.random() * 6.28
        for j in range(n):
            if rng.random() < 0.08 and u < 0.8:          # a branch gone: a gap in the tier
                continue
            a = turn + (j + rng.uniform(-0.25, 0.25)) / n * 2 * math.pi
            d = np.array([math.cos(a), 0, math.sin(a)])
            r = reach * rng.uniform(0.8, 1.1)
            root = np.array([0, y, 0])
            def at(t, r=r, d=d):                         # out, down, and up again at the tip
                return root + d * r * t + np.array([0, -0.32 * r * t + 0.2 * r * t * t, 0])
            if lod == 0 and u < 0.7:
                k.tube("prop", [at(t) for t in (0, 0.5, 1.0)], [thick * 0.22 * (1 - u), 0.02, 0.008], 4, R[bark], wood, caps=False)
            m = max(1, round(r / (0.95 if lod == 0 else 1.3)))
            side = np.cross(d, [0, 1.0, 0])
            for c in range(m):
                t = (c + 0.6) / m
                p = at(t)
                way = unit(at(min(1.0, t + 0.1)) - at(max(0.0, t - 0.1)))
                size = (0.9 + 0.75 * r / max(m, 1)) * (1.0 if lod == 0 else 1.3)
                lit = (0.42 + 0.5 * (0.25 + 0.75 * t) * (0.55 + 0.45 * u)) * rng.uniform(0.9, 1.1)
                hue = np.asarray(tint) * rng.uniform(0.88, 1.1)

                def normal(P, d=d):
                    out = P * [1, 0, 1]
                    return unit(unit(out + d * 0.3) + [0, 0.7, 0])
                ao = lambda P, lit=lit: lit * (0.75 + 0.25 * np.clip(np.linalg.norm(P * [1, 0, 1], axis=1) / max(reach, 0.5), 0, 1))
                for roll in (-0.55, 0.55):
                    face = unit(np.array([0, 1.0, 0]) * math.cos(roll) + side * math.sin(roll) + rng.normal(0, 0.12, 3))
                    _card(k, p, size, face, way, leaves, hue, normal, ao)
    core = (11, 6)[lod]                                  # dark fronds round the trunk fill the gaps between tiers
    for i in range(core):
        u = (i + 0.5) / core
        y = low + (tall - low - 1.5) * u
        reach = (wide / 2) * (1 - u) ** 0.85 * 0.75 + 0.3
        for a in (0.0, 1.05, 2.1):
            a += rng.uniform(0, 1.0)
            _card(k, np.array([0, y, 0]), reach * 1.9, (math.cos(a), 0, math.sin(a)), (0, 1, 0), leaves, np.asarray(tint) * 0.8,
                  lambda P: unit(P * [1, 0, 1] + [0, 0.5, 0] + 1e-3), 0.34, long=(tall - low) / core / (reach * 1.9) * 1.6)
    for i in range(3 if lod == 0 else 2):                # the leader and the last little whorl
        a = i * 2.1
        _card(k, np.array([0, tall - 0.55 - 0.3 * i, 0]), 1.1 - 0.2 * i, (math.cos(a), 0, math.sin(a)), (0, 1, 0), leaves, tint,
              np.array([0, 1.0, 0]), 0.95)
    return k


def _broadleaf(k, kind, lod, tall, low, wide, leaves, tint, bark, wood, thick):
    """A trunk that splits into a few big limbs; each limb carries a lobe of leaf clumps.

    The lobes make the outline lumpy, with sky between them, and each lobe gets its own light."""
    rng = k.rng
    lean = rng.normal(0, 0.02, 2) * tall
    fork = low + (tall - low) * {"a": 0.18, "b": 0.3, "c": 0.45, "d": 0.2, "f": 0.6}[kind]
    top = np.array([lean[0], tall * (0.72 if kind not in "cf" else 0.9), lean[1]])
    _limb(k, (0, -0.4, 0), top, thick, thick * 0.2, bark, wood, (7, 5)[lod], steps=4)
    # lobes: count, size of a clump, flatness, cards in a clump
    lobes, big, flat, cards = {"a": (7, 2.3, 0.72, 22), "b": (8, 2.15, 0.85, 20), "c": (6, 1.3, 1.1, 20),
                               "d": (6, 1.75, 0.82, 22), "f": (6, 1.8, 0.45, 26)}[kind]
    cards = cards if lod == 0 else 7
    size = {"a": 1.7, "b": 1.55, "c": 1.3, "d": 1.5, "f": 1.45}[kind] * (1.0 if lod == 0 else 1.8)
    heart = np.array([0, low + (tall - low) * 0.5, 0])
    turn = rng.random() * 6.28
    for i in range(lobes):
        e = (i + 0.5) / lobes                            # low lobes reach out, high ones up
        last = i == lobes - 1
        a = turn + i * 2.39996 + rng.normal(0, 0.3)
        y = low + (tall - low) * (0.3 + 0.5 * e + rng.normal(0, 0.05))
        if kind == "f":
            y = low + (tall - low) * (0.45 + 0.35 * e)
        swell = math.sin(math.pi * (0.28 + 0.6 * e)) if kind != "c" else math.sin(math.pi * (0.3 + 0.55 * e)) * 0.9
        r = (wide / 2 - big * 0.8) * swell * rng.uniform(0.7, 1.0)
        if last:
            r, y = r * 0.25, low + (tall - low) * 0.86
        centre = np.array([r * math.cos(a), y, r * math.sin(a)]) + top * [y / tall, 0, y / tall]
        foot_y = min(fork + (y - fork) * 0.15 * rng.random(), y - 0.6)
        foot = np.array([top[0] * foot_y / tall, foot_y, top[2] * foot_y / tall])
        _limb(k, foot, centre, thick * (0.55 - 0.25 * e), thick * 0.12, bark, wood, 5 if lod == 0 else 3, sag=-0.15, steps=3 if lod == 0 else 2)
        own = rng.uniform(-0.09, 0.07)                   # one lobe a little lighter or darker than the next
        n = 1 if last else rng.integers(2, 5)
        for c in range(n):
            q = centre + (np.array([rng.normal(0, 0.55), rng.uniform(-0.1, 0.6), rng.normal(0, 0.55)]) * big if c else 0)
            q = np.asarray(q, float)
            if c and lod == 0:
                _limb(k, centre, q, thick * 0.12, 0.012, bark, wood, 3, steps=1)
            b = big * rng.uniform(0.7, 1.05) * (1.15 if c == 0 else 0.9)
            deep = np.clip(np.linalg.norm((q - heart) / [wide / 2, (tall - low) / 2, wide / 2]), 0, 1)
            up = np.clip((q[1] - low) / (tall - low), 0, 1)
            if lod and c > 1:
                continue
            _clump(k, q, (b, b * flat, b), cards if c == 0 or lod == 0 else 5, size, leaves,
                   np.asarray(tint) * (0.92 + 0.12 * up), heart, dark=np.clip(0.3 + 0.22 * deep + 0.12 * up + own, 0.2, 0.75))
    for i in range(16 if lod == 0 else 5):                # a few cards inside close the view through the crown
        p = heart + rng.normal(0, 1, 3) * [wide * 0.13, (tall - low) * 0.15, wide * 0.13]
        _card(k, p, size * 1.1, rng.normal(0, 1, 3), rng.normal(0, 1, 3), leaves, np.asarray(tint) * 0.8, unit(p - heart + [0, 0.5, 0]), 0.38)
    return k


def tree(kind):
    def build(lod):
        tall, low, wide, leaves, tint, bark, wood = KINDS[kind]
        k = Kit(40 + ord(kind))
        if lod == 2:
            return _far(k, "far_" + kind, *FAR[kind])
        thick = tall * (0.026 if kind in "ab" else 0.02)
        if kind == "e":
            return _spruce(k, lod, tall, low, wide, leaves, tint, bark, wood, thick)
        return _broadleaf(k, kind, lod, tall, low, wide, leaves, tint, bark, wood, thick)
    return build


def _far(k, name, wide, tall):
    """Three crossed cards with the tree's own picture. Their normals are a crown's, the same on
    every card, so the cross doesn't show as light and dark planes."""
    middle = np.array([0, tall * 0.58, 0])
    for a in (10, 70, 130):
        t = math.radians(a)
        right = np.array([math.cos(t), 0, -math.sin(t)])
        P = np.array([right * x * wide / 2 + [0, y * tall, 0] for x, y in ((-1, 0), (0, 0), (1, 0), (-1, 1), (0, 1), (1, 1))])
        N = np.array([unit((p - middle) / [wide / 2, tall / 2, wide / 2] + [0, 0.6, 0]) for p in P])
        st = np.array([(0, 1), (0.5, 1), (1, 1), (0, 0), (0.5, 0), (1, 0)], float)
        k.add("tree_far", P, N, C[name].uv(st), [(0, 1, 4), (0, 4, 3), (1, 2, 5), (1, 5, 4)])
    return k


FAR = {k[4:]: v[2:] for k, v in CUT.items() if k.startswith("far_")}       # metres the far pictures cover


def bush(lod):
    k = Kit(60)
    if lod == 1:
        return _far(k, "far_bush", *FAR["bush"])
    for i, (x, z, r, name) in enumerate(((0.1, -0.7, 0.85, "leaf_1"), (-0.1, 0.6, 1.0, "leaf_2"), (0.45, 0.1, 0.7, "leaf_1"))):
        _clump(k, (x, r * 0.75, z), (r, r * 0.85, r), 22, 1.0, name, np.array([0.86, 0.9, 0.78]) * (1 - 0.05 * i), np.array([0, 0.2, 0]), dark=0.45)
    return k


def raintree(lod):
    """Singapore's rain tree: a short trunk that splits low into long limbs reaching out and up,
    under a broad, flat umbrella of fine leaves about 16 m wide and 12 m high."""
    k = Kit(77)
    rng = k.rng
    wood, tint = (0.42, 0.38, 0.33), np.array([0.8, 0.95, 0.7])
    if lod == 2:                                         # far away: a soft dark lens on a trunk
        ring = [np.array([8.0 * math.cos(a), 9.6, 8.0 * math.sin(a)]) for a in np.arange(8) * math.pi / 4]
        P = np.array(ring + [(0, 12.0, 0), (0, 7.2, 0)])
        N = np.array([unit(p - [0, 9.6, 0]) * [1, 0, 1] + [0, 0.6, 0] for p in ring] + [(0, 1, 0), (0, -1, 0)])
        I = [(8, (i + 1) % 8, i) for i in range(8)] + [(9, i, (i + 1) % 8) for i in range(8)]
        k.add("prop", P, unit(N), R["plain"].uv(np.full((10, 2), 0.5)), I, np.array([0.16, 0.24, 0.1]))
        k.box("prop", (-0.35, -0.4, -0.35), (0.35, 7.6, 0.35), R["bark"], wood, skip="yY")
        return k
    thick, fork = 0.5, np.array([0.15, 2.6, 0.1])
    _limb(k, (0, -0.4, 0), fork, thick, thick * 0.8, "bark", wood, (8, 5)[lod], steps=2)
    heart = np.array([0, 9.6, 0])
    limbs, cards, size = (7, 9, 2.05) if lod == 0 else (5, 5, 3.0)
    turn = rng.random() * 6.28
    for i in range(limbs):
        a = turn + i * 2 * math.pi / limbs + rng.normal(0, 0.2)
        d = np.array([math.cos(a), 0, math.sin(a)])
        reach = rng.uniform(3.8, 5.2)
        mid = fork + d * reach * 0.55 + [0, 3.0, 0]
        end = fork + d * reach + [0, 5.4 + rng.uniform(-0.4, 0.5), 0]
        _limb(k, fork, mid, thick * 0.55, thick * 0.3, "bark", wood, 6 if lod == 0 else 4, sag=0.3, steps=2)
        _limb(k, mid, end, thick * 0.3, thick * 0.1, "bark", wood, 5 if lod == 0 else 3, sag=0.2, steps=2 if lod == 0 else 1)
        lobes = ((end + [0, 0.9, 0], 2.6, 0.42), (mid + d * 0.6 + [0, 2.6, 0], 2.2, 0.48), (end + d * 1.6 + [0, 0.1, 0], 2.0, 0.36))
        for c, (q, b, dark) in enumerate(lobes):
            if lod and c == 2:
                continue
            _clump(k, q, (b, b * 0.42, b), cards, size, "leaf_2", tint * rng.uniform(0.92, 1.06), heart, dark=dark)
    for i in range(3 if lod == 0 else 2):                # the crown's flat top
        q = np.array([rng.normal(0, 1.6), 11.0, rng.normal(0, 1.6)])
        _clump(k, q, (2.8, 0.9, 2.8), cards, size, "leaf_2", tint * 1.04, heart, dark=0.55)
    return k


TREES = {"tree_" + k: (tree(k), 3, None, None) for k in KINDS}
TREES["bush"] = (bush, 2, None, None)
TREES["raintree"] = (raintree, 3, None, None)
