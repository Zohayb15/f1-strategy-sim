"""The props' shared picture (world_prop), its normal and roughness maps, and the team paint masks.

Every region has a size in pixels and in metres; ``R[name]`` is the region for world_kit and
``paint_props`` / ``paint_team`` draw them. All names on the boards are invented.
"""

import numpy as np

from world_kit import Region, pack
from world_paint import RNG, Sheet, blur, cells, fbm, halve, mix, normals, smooth, spectrum

PROP_SIDE, TEAM_SIDE = 2048, 1024

PROP = {
    "plain": (256, 256, 2.0, 2.0), "metal": (256, 256, 1.0, 1.0), "galv": (128, 128, 1.0, 1.0), "panel": (512, 256, 3.0, 1.5),
    "slats": (256, 192, 1.6, 1.2), "chequer": (192, 192, 0.8, 0.8), "vent": (192, 128, 1.2, 0.8),
    "floor": (512, 512, 6.0, 6.0), "tools": (768, 384, 3.0, 1.5), "drawers": (384, 256, 1.5, 1.0),
    "glazing": (1024, 272, 12.0, 3.2), "seats": (512, 64, 10.0, 1.25), "belt": (512, 128, 4.0, 1.0),
    "tread": (256, 64, 1.1, 0.3), "sidewall": (256, 256, 0.72, 0.72),
    "screen_times": (256, 144, 0.6, 0.34), "screen_map": (256, 144, 0.6, 0.34),
    "screen_trace": (256, 144, 0.6, 0.34), "screen_car": (256, 144, 0.6, 0.34),
    "big_screen": (512, 288, 9.0, 5.0), "tower_board": (128, 512, 1.6, 6.4),
    "ad_1": (512, 112, 4.0, 0.875), "ad_2": (512, 112, 4.0, 0.875), "ad_3": (512, 112, 4.0, 0.875),
    "ad_4": (512, 112, 4.0, 0.875), "ad_5": (512, 112, 4.0, 0.875), "ad_6": (512, 112, 4.0, 0.875),
    "ad_bridge": (1024, 128, 20.0, 2.5), "gantry_name": (1024, 96, 12.0, 1.125),
    "sign_50": (128, 160, 0.8, 1.0), "sign_100": (128, 160, 0.8, 1.0), "sign_150": (128, 160, 0.8, 1.0),
    "bark": (128, 256, 1.2, 4.0), "birch": (128, 256, 0.8, 4.0), "cloth": (256, 384, 0.5, 0.75), "visor": (96, 48, 0.3, 0.12),
    "drain": (512, 16, 12.0, 0.26), "shelf": (160, 352, 0.95, 2.1), "hazard": (256, 16, 4.0, 0.08),
    "exit_sign": (128, 128, 1.2, 1.2), "pit_lane": (256, 104, 1.1, 0.44), "race_control": (768, 40, 9.0, 0.42),
    "sign_80": (160, 160, 0.8, 0.8), "post_number": (96, 96, 0.5, 0.5), "flagged": (96, 96, 0.5, 0.5),
}
TEAM = {
    "main": (48, 48, 1, 1), "second": (48, 48, 1, 1), "accent": (48, 48, 1, 1), "bare": (48, 48, 1, 1),
    "fascia": (1000, 88, 12.0, 1.05), "stand_band": (512, 64, 6.5, 0.8),
    "blanket": (256, 48, 2.2, 0.33), "wall_band": (512, 96, 8.2, 1.5), "cabinet": (160, 320, 0.95, 2.1),
    "suit_front": (208, 288, 0.46, 0.64), "suit_back": (208, 288, 0.46, 0.64), "arm_front": (80, 272, 0.14, 0.56),
    "arm_back": (80, 272, 0.14, 0.56), "leg_front": (104, 352, 0.2, 0.88), "leg_back": (104, 352, 0.2, 0.88),
    "helmet": (256, 128, 0.85, 0.4),
    "column": (96, 400, 0.84, 3.5), "stand_side": (192, 320, 1.65, 2.8), "box_band": (512, 32, 12.0, 0.6),
}


def regions(table, side):
    spots = pack({k: v[:2] for k, v in table.items()}, side, side)
    inset = 1.0
    return {k: Region(((x + inset) / side, (y + inset) / side, (x + table[k][0] - inset) / side,
                       (y + table[k][1] - inset) / side), table[k][2:]) for k, (x, y) in spots.items()}, spots


_P, _PAT = regions(PROP, PROP_SIDE)
_T, _TAT = regions(TEAM, TEAM_SIDE)
R, T = _P, _T


# ---- surfaces

def plain(v, rng):
    v.rgb[:] = 0.97
    v.rgb += 0.012 * fbm(v.h, v.w, 4, 4, 5, rng, 0.65)[..., None]
    v.grime(0.06, rng, 6)
    v.rough[:] = 0.55 + 0.05 * fbm(v.h, v.w, 8, 8, 3, rng)


def metal(v, rng):
    d1, d2, who = cells(v.h, v.w, 26, 26, rng)
    tone = rng.random(26 * 26)[who]
    v.rgb[:] = (0.74 + 0.07 * (tone - 0.5) + 0.02 * fbm(v.h, v.w, 4, 4, 4, rng))[..., None] * [0.99, 1.0, 1.01]
    v.rough[:] = 0.42 + 0.12 * (tone - 0.5)
    v.metal[:] = 1


def galv(v, rng):
    """Galvanised steel out in the weather: dull, with a faint crystal pattern and grey streaks."""
    d1, d2, who = cells(v.h, v.w, 9, 9, rng)
    tone = rng.random(81)[who]
    v.rgb[:] = (0.64 + 0.05 * (tone - 0.5) + 0.025 * fbm(v.h, v.w, 3, 6, 4, rng))[..., None] * [0.98, 1.0, 1.02]
    v.rough[:] = 0.55 + 0.1 * (tone - 0.5)
    v.metal[:] = 0.3


def panel(v, rng):
    v.rgb[:] = 0.95
    v.rough[:] = 0.4
    for j in range(2):
        for i in range(2):
            x, y = i * v.w / 2, j * v.h / 2
            v.rect(x, y, x + v.w / 2, y + v.h / 2, (0.95 + rng.uniform(-0.02, 0.015),) * 3)
            v.rect(x + 1.5, y + 1.5, x + v.w / 2 - 1.5, y + v.h / 2 - 1.5, None, 1, lift=2.0, bevel=2)
    for i in range(3):
        v.line(i * v.w / 2, 0, i * v.w / 2, v.h, 2.0, (0.5, 0.5, 0.5))
        v.line(0, i * v.h / 2, v.w, i * v.h / 2, 2.0, (0.5, 0.5, 0.5))
    v.grime(0.07, rng, 6, streaks=0.05)


def slats(v, rng):
    n = 12
    y = (np.arange(v.h) + 0.5) / v.h * n % 1
    v.rgb[:] = (0.9 - 0.45 * smooth(0.82, 0.98, y))[:, None, None]
    v.z[:] = (3.0 * np.sqrt(np.clip(1 - (2 * y - 0.9) ** 2, 0, 1)))[:, None]
    v.rough[:] = 0.45
    v.grime(0.08, rng, 8)


def chequer(v, rng):
    metal(v, rng)
    n = 10
    for j in range(n):
        for i in range(n):
            x, y = (i + 0.5) * v.w / n, (j + 0.5) * v.h / n
            a = 0.8 if (i + j) % 2 else -0.8
            dx, dy = 6 * np.cos(a), 6 * np.sin(a)
            v.line(x - dx, y - dy, x + dx, y + dy, 3.5, (0.7, 0.7, 0.7), lift=1.6, rough=0.4)
    v.rgb *= 0.72
    v.metal[:] = 0.25


def vent(v, rng):
    v.rgb[:] = 0.5
    n = 12
    y = (np.arange(v.h) + 0.5) / v.h * n % 1
    v.rgb[:] = (0.75 - 0.62 * smooth(0.5, 0.75, y))[:, None, None]
    v.z[:] = (3 * (1 - y))[:, None]


def floor(v, rng):
    v.rgb[:] = 0.93
    v.rgb += 0.015 * fbm(v.h, v.w, 5, 5, 5, rng)[..., None]
    for _ in range(26):                                   # tyre scuffs
        x, y, a = rng.random() * v.w, rng.random() * v.h, rng.normal(0, 0.15)
        n = rng.uniform(30, 160)
        v.line(x, y, x + n * np.sin(a), y + n * np.cos(a), rng.uniform(2, 9), (0.55, 0.55, 0.55), soft=5,
               opacity=rng.uniform(0.05, 0.2))
    v.rough[:] = 0.22 + 0.05 * fbm(v.h, v.w, 12, 12, 3, rng)


def tools(v, rng):
    k = v.w / 3.0                                        # pixels a metre
    v.rgb[:] = (0.16, 0.165, 0.175)
    v.rough[:] = 0.6
    steel, black = (0.8, 0.81, 0.83), (0.05, 0.05, 0.055)
    for i in range(3):
        v.rect(i * v.w / 3 + 3, 3, (i + 1) * v.w / 3 - 3, v.h - 3, (0.2, 0.205, 0.215), 4, lift=1.5)
    for y in (0.16, 0.62):                               # spanners, long to short
        for i in range(13):
            x = (0.08 + i * 0.066) * k
            n = (0.36 - 0.016 * i) * k
            y0 = y * k
            v.line(x, y0, x, y0 + n, 0.016 * k, steel, lift=2, rough=0.25, metal=1)
            v.disc(x, y0, 0.021 * k, steel, hole=0.009 * k, lift=2, rough=0.25, metal=1)
            v.disc(x, y0 + n, 0.019 * k, steel, lift=2, rough=0.25, metal=1)
    for i in range(9):                                   # drivers
        x = (1.1 + i * 0.1) * k
        v.line(x, 0.3 * k, x, 0.5 * k, 0.01 * k, steel, lift=1.5, metal=1, rough=0.25)
        v.line(x, 0.14 * k, x, 0.28 * k, 0.036 * k, [(0.75, 0.12, 0.1), (0.1, 0.1, 0.1), (0.85, 0.65, 0.1)][i % 3], lift=3)
    for j in range(4):                                   # sockets
        for i in range(14):
            r = (0.016 + 0.0012 * i) * k
            v.disc((1.1 + i * 0.062) * k, (0.66 + j * 0.085) * k, r, steel, hole=r * 0.55, lift=2, metal=1, rough=0.25)
    for i in range(4):                                   # wheel guns and torque wrenches
        x, y = (2.16 + i * 0.21) * k, 0.2 * k
        v.rect(x - 0.06 * k, y - 0.05 * k, x + 0.06 * k, y + 0.1 * k, black, 0.02 * k, lift=4)
        v.rect(x - 0.022 * k, y + 0.08 * k, x + 0.022 * k, y + 0.26 * k, (0.75, 0.75, 0.76), 0.01 * k, lift=3)
        v.disc(x, y + 0.02 * k, 0.028 * k, (0.75, 0.1, 0.08), lift=2)
    for i in range(5):
        y = (0.68 + i * 0.1) * k
        v.line(2.1 * k, y, 2.85 * k, y, 0.018 * k, steel, lift=2, metal=1, rough=0.3)
        v.line(2.1 * k, y, 2.28 * k, y, 0.032 * k, black, lift=3)
    v.rect(0, v.h - 0.16 * k, v.w, v.h, (0.11, 0.11, 0.12), 2, lift=3)


def drawers(v, rng):
    v.rgb[:] = (0.06, 0.06, 0.065)
    v.rough[:] = 0.4
    rows = (0.1, 0.1, 0.14, 0.2, 0.24)
    total = sum(rows)
    for c in range(2):
        y = 6.0
        for r in rows:
            h = r / total * (v.h - 18)
            x0, x1 = c * v.w / 2 + 6, (c + 1) * v.w / 2 - 6
            v.rect(x0, y + 2, x1, y + h - 2, (0.24, 0.245, 0.255), 4, lift=3, bevel=2)
            v.rect(x0 + 8, y + 5, x1 - 8, y + 13, (0.72, 0.72, 0.73), 3, lift=3, bevel=2, metal=1, rough=0.3)
            y += h


def glazing(v, rng):
    k = v.w / 12.0
    yy = np.linspace(0, 1, v.h)[:, None, None]
    v.rgb[:] = np.array([0.42, 0.41, 0.385]) * (1 - yy) + np.array([0.15, 0.16, 0.165]) * yy
    for i in range(8):                                   # walls and pictures of the rooms behind
        c = [(0.5, 0.47, 0.42), (0.3, 0.33, 0.36), (0.42, 0.4, 0.36)][rng.integers(3)]
        v.rect(i * v.w / 8, 40, (i + 1) * v.w / 8, v.h, c, opacity=0.55)
        v.rect((i + 0.3) * v.w / 8, 70, (i + 0.7) * v.w / 8, 118, (0.62, 0.68, 0.72), opacity=0.5, soft=2)
    v.rough[:] = 0.06
    for i in range(24):                                  # ceiling lights and people inside
        x = (i + 0.5) / 24 * v.w
        v.rect(x - 12, 22, x + 12, 25, (0.95, 0.88, 0.72), 1, opacity=0.8, soft=2)
    for _ in range(34):
        x, t = rng.random() * v.w, rng.uniform(0.9, 1.1)
        y = v.h * 0.56
        c = np.array([0.22, 0.2, 0.19]) * rng.uniform(0.6, 1.7)
        v.rect(x - 8 * t, y + 8, x + 8 * t, v.h, c, 7, opacity=0.8, soft=2)
        v.disc(x, y, 5.5 * t, c * 1.2, opacity=0.8, soft=2)
    for i in range(9):
        x = i * v.w / 8
        v.rect(x - 4, 0, x + 4, v.h, (0.3, 0.31, 0.32), lift=3, rough=0.4)
    v.rect(0, 0, v.w, 8, (0.3, 0.31, 0.32), lift=3, rough=0.4)
    v.rect(0, v.h - 10, v.w, v.h, (0.3, 0.31, 0.32), lift=3, rough=0.4)


def _folds(v, rng, places, deep=3.0):
    """Creases across the cloth, deepest at the given heights (0 the top, 1 the foot)."""
    t = (np.arange(v.h) + 0.5)[:, None] / v.h
    amount = 0.25 + sum(np.exp(-((t - p) / 0.09) ** 2) for p in places)
    warp = fbm(v.h, v.w, 3, 3, 3, rng) * 0.9
    X, Y = np.meshgrid((np.arange(v.w) + 0.5) / v.w, (np.arange(v.h) + 0.5) / v.h)
    out = np.zeros((v.h, v.w))
    for lean, count in ((0.35, 9), (-0.4, 12), (0.1, 17)):
        wave = np.abs(np.sin(np.pi * (Y * count * v.h / 256 + X * lean * 3 + warp * 2.2 + rng.random())))
        out += (1 - wave) ** 2.2 * np.clip(fbm(v.h, v.w, 5, 3, 3, rng) * 1.6 + 0.35, 0, 1)
    v.z += -deep * out * amount


def bark(v, rng):
    """Ridged bark; every tree gives it its own tint."""
    ridge = 1 - np.abs(fbm(v.h, v.w, 5, 14, 4, rng, 0.6)) * 1.5
    v.rgb[:] = np.clip(0.42 + 0.5 * ridge, 0.15, 1)[..., None] * [1.0, 0.97, 0.93]
    v.z[:] = 5 * ridge
    v.rough[:] = 0.95


def birch(v, rng):
    """White bark with dark scars."""
    v.rgb[:] = np.array([0.86, 0.85, 0.81])
    v.rgb += 0.05 * fbm(v.h, v.w, 24, 3, 4, rng)[..., None]
    for _ in range(46):
        x, y, w = rng.random() * v.w, rng.random() * v.h, rng.uniform(5, 34)
        v.line(x - w / 2, y, x + w / 2, y + rng.normal(0, 1), rng.uniform(1, 3.5), (0.16, 0.15, 0.14), opacity=rng.uniform(0.4, 0.95))
    v.rough[:] = 0.8


def cloth(v, rng):
    v.rgb[:] = 0.97
    v.rgb += 0.02 * fbm(v.h, v.w, 6, 4, 4, rng)[..., None]
    _folds(v, rng, (0.1, 0.5, 0.9))
    v.rough[:] = 0.88


def visor(v, rng):
    """Dark mirror glass: a band of sky over the horizon."""
    v.rgb[:] = (0.03, 0.033, 0.04)
    v.rough[:] = 0.05


def drain(v, rng):
    v.rgb[:] = (0.3, 0.3, 0.31)
    for i in range(0, v.w, 4):
        v.rect(i, 3, i + 2, v.h - 3, (0.05, 0.05, 0.055))
    v.rough[:] = 0.5


def shelf(v, rng):
    """Metal shelves with cases, boxes and bottles."""
    v.rgb[:] = (0.1, 0.1, 0.11)
    hues = [(0.16, 0.17, 0.19), (0.55, 0.56, 0.58), (0.72, 0.12, 0.1), (0.85, 0.65, 0.15), (0.2, 0.3, 0.45), (0.8, 0.8, 0.78)]
    for j in range(5):
        foot = (j + 1) * v.h / 5 - 5
        x = 6
        while x < v.w - 24:
            w, h = rng.uniform(16, 48), rng.uniform(22, v.h / 5 - 16)
            w = min(w, v.w - 6 - x)
            c = np.array(hues[rng.integers(len(hues))]) * rng.uniform(0.7, 1.1)
            v.rect(x, foot - h, x + w - 3, foot, c, 3, lift=3)
            v.rect(x + w * 0.25, foot - h * 0.65, x + w * 0.65, foot - h * 0.4, np.clip(c + 0.3, 0, 1), 1)
            x += w
        v.rect(0, foot, v.w, foot + 5, (0.6, 0.61, 0.63), lift=4)
    for x in (0, v.w - 5):
        v.rect(x, 0, x + 5, v.h, (0.6, 0.61, 0.63), lift=5)


def hazard(v, rng):
    v.rgb[:] = (0.95, 0.76, 0.08)
    for i in range(-1, 17):
        v.poly([(i * 16, v.h), (i * 16 + 8, v.h), (i * 16 + 18, 0), (i * 16 + 10, 0)], (0.05, 0.05, 0.05))


def exit_sign(v, rng):
    v.rgb[:] = (0.06, 0.12, 0.24)
    v.text("PADDOCK", v.w / 2, 44, 17, (0.96, 0.96, 0.96), "middle", bold=0.02, fit=v.w - 18)
    v.line(34, 86, 88, 86, 11, (0.96, 0.96, 0.96))
    v.poly([(78, 64), (104, 86), (78, 108)], (0.96, 0.96, 0.96))


def pit_lane(v, rng):
    v.rgb[:] = (0.95, 0.95, 0.94)
    v.text("PIT LANE", v.w / 2, 72, 40, (0.04, 0.04, 0.04), "middle", bold=0.04, fit=v.w - 22)


def race_control(v, rng):
    v.rgb[:] = (0.88, 0.89, 0.9)
    v.text("RACE CONTROL", v.w / 2, 30, 21, (0.1, 0.12, 0.16), "middle", bold=0.03, gap=1.4)


def seats(v, rng):
    v.rgb[:] = 0.93
    n = 20
    for i in range(n):
        x = (i + 0.5) * v.w / n
        v.rect(x - 11, 2, x + 11, v.h * 0.58, (1, 1, 1), 5, lift=3)
        v.rect(x - 11, v.h * 0.6, x + 11, v.h * 0.96, (0.85, 0.85, 0.85), 4, lift=2)
    v.rough[:] = 0.5


def belt(v, rng):
    v.rgb[:] = (0.93, 0.93, 0.92)
    v.rect(0, 0, v.w, v.h, (0.94, 0.94, 0.93))
    v.rect(0, v.h * 0.34, v.w, v.h * 0.67, (0.1, 0.25, 0.6))
    for i in range(12):
        for j in (0.17, 0.5, 0.83):
            v.disc((i + 0.5) / 12 * v.w, j * v.h, 4, (0.6, 0.6, 0.6), lift=2, metal=0.8, rough=0.4)
    v.grime(0.3, rng, 6, (0.16, 0.15, 0.14), streaks=0.2)
    v.rough[:] = 0.75


def tread(v, rng):
    v.rgb[:] = (0.075 + 0.012 * fbm(v.h, v.w, 4, 16, 4, rng))[..., None]
    v.rough[:] = 0.85


def sidewall(v, rng):
    c = v.w / 2
    v.rgb[:] = (0.07, 0.07, 0.072)
    v.rough[:] = 0.75
    v.disc(c, c, c * 0.66, (0.16, 0.16, 0.17), lift=-3, rough=0.4, metal=0.6)
    for i in range(10):
        a = i / 10 * 2 * np.pi
        v.line(c + c * 0.12 * np.cos(a), c + c * 0.12 * np.sin(a), c + c * 0.6 * np.cos(a), c + c * 0.6 * np.sin(a),
               10, (0.3, 0.3, 0.31), lift=4, rough=0.35, metal=0.8)
    v.disc(c, c, c * 0.14, (0.75, 0.75, 0.76), lift=3, metal=1, rough=0.25)


# ---- screens (all invented: no real names, times or tracks)

INK, DIM = (0.94, 0.95, 0.96), (0.45, 0.48, 0.52)
CARS = [(0.93, 0.33, 0.08), (0.12, 0.4, 0.95), (0.85, 0.1, 0.12), (0.1, 0.72, 0.66), (0.05, 0.42, 0.3),
        (0.95, 0.45, 0.7), (0.35, 0.65, 0.95), (0.75, 0.76, 0.78), (0.25, 0.85, 0.3), (0.55, 0.3, 0.8)]


def screen_times(v, rng):
    v.rgb[:] = (0.02, 0.025, 0.04)
    v.rect(0, 0, v.w, 12, (0.1, 0.12, 0.18))
    v.text("LAP 31 / 53", 6, 9.5, 6, INK, bold=0.02)
    rows = 11
    for i in range(rows):
        y = 18 + i * 11.4
        if i % 2:
            v.rect(0, y - 2, v.w, y + 9.4, (0.05, 0.06, 0.09))
        v.text(str(i + 1), 11, y + 7, 6, INK, "right", bold=0.02)
        v.rect(16, y, 19, y + 7, CARS[i % 10])
        v.text("ABCDEFGHJKLMNPRSTVWZ"[(i * 7) % 20] + "AEIOU"[i % 5] + "RNLSTK"[i % 6], 24, y + 7, 6, INK, bold=0.02)
        for j, x in enumerate((92, 134, 172, 210, 250)):
            c = [(0.95, 0.85, 0.2), (0.35, 0.9, 0.35), (0.8, 0.35, 0.95)][int(rng.choice(3, p=(0.6, 0.28, 0.12)))]
            v.text(f"{rng.uniform(20, 39):.3f}" if j else f"+{i * 1.7 + rng.random():.1f}", x, y + 6.5, 5,
                   c if j else INK, "right", "mono", 0.01)


def _loop(w, h, rng, n=240):
    a = np.linspace(0, 2 * np.pi, n)
    r = 1 + 0.28 * np.sin(2 * a + 0.6) + 0.16 * np.sin(3 * a + 2) + 0.1 * np.sin(5 * a)
    return np.stack([w / 2 + r * np.cos(a) * w * 0.3, h / 2 + r * np.sin(a) * h * 0.3], 1)


def screen_map(v, rng):
    v.rgb[:] = (0.015, 0.03, 0.04)
    loop = _loop(v.w, v.h, rng)
    v.path(loop, 6, (0.3, 0.34, 0.38))
    v.path(loop, 2.4, (0.9, 0.92, 0.94))
    for i in range(12):
        x, y = loop[(i * 19 + 7) % len(loop)]
        v.disc(x, y, 4.2, CARS[i % 10])
    v.text("TRACK", 8, 14, 7, INK, bold=0.02)


def screen_trace(v, rng):
    v.rgb[:] = (0.012, 0.015, 0.02)
    for j in range(4):
        y0 = 10 + j * 33
        for i in range(9):
            v.line(i * v.w / 8, y0, i * v.w / 8, y0 + 28, 0.8, (0.12, 0.14, 0.17))
        for c in range(2):
            t = np.linspace(0, 1, 90)
            f = np.abs(np.sin((5 + j * 2) * np.pi * t + 0.7 * j)) ** 0.7
            f = np.clip(f + 0.04 * np.sin(40 * t + c), 0, 1)
            v.path(np.stack([t * v.w, y0 + 26 - 23 * np.roll(f, c)], 1), 1.5, CARS[c if j % 2 else c + 2])


def screen_car(v, rng, team=0, box=0.0):
    """A camera picture: the car ahead from the chasing car's roll hoop, at a fast right-hander,
    with trees, a stand and the kerbs; soft and grainy, like a broadcast frame."""
    w, h = v.w, v.h
    Y, X = np.mgrid[0:h, 0:w] / np.array([h, w])[:, None, None]
    sky = np.array([0.36, 0.53, 0.76]) * (1 - Y[..., None] / 0.42) + np.array([0.76, 0.81, 0.86]) * (Y[..., None] / 0.42)
    v.rgb[:] = np.clip(sky, 0, 1)
    edge = 0.33 - 0.07 * np.abs(fbm(8, w, 2, 14, 4, rng, 0.55))[0] - 0.03 * np.sin(np.linspace(0, 9, w))
    wood = (Y > edge[None, :]) & (Y < 0.44)
    leaf = 0.14 + 0.05 * fbm(h, w, 10, 30, 4, rng, 0.6)
    v.rgb[wood] = (np.stack([leaf * 0.85, leaf * 1.25, leaf * 0.7], -1))[wood]
    stand = (X < 0.36) & (Y > 0.28) & (Y < 0.43)
    dots = rng.random((h, w, 3)) * 0.55 + 0.25
    v.rgb[stand] = (0.55 * dots + 0.15)[stand]
    v.rect(0, h * 0.255, w * 0.38, h * 0.285, (0.82, 0.83, 0.84))
    v.rect(0, h * 0.42, w * 0.37, h * 0.44, (0.15, 0.3, 0.7))
    grass = Y >= 0.44
    g = 0.24 + 0.12 * (Y - 0.44) + 0.025 * fbm(h, w, 6, 18, 3, rng)
    v.rgb[grass] = np.stack([g * 0.95, g * 1.35, g * 0.6], -1)[grass]
    # the road bends right: its edges are curves that meet at the horizon
    t = np.linspace(0, 1, 60)
    vy = h * 0.44
    left = np.stack([w * (0.5 + 0.12 * (1 - t) ** 2 - 0.75 * t ** 1.4), vy + (h * 1.02 - vy) * t ** 1.6], 1)
    right = np.stack([w * (0.56 + 0.1 * (1 - t) ** 2 + 0.7 * t ** 1.3), vy + (h * 1.02 - vy) * t ** 1.6], 1)
    v.poly(np.concatenate([left, right[::-1]]), (0.29, 0.29, 0.3))
    v.path(left + np.stack([w * 0.072 * t ** 2, 0 * t], 1), 1.0 + 3 * t[-1], (0.85, 0.85, 0.83))
    for i in range(len(t) - 1):                          # red and white kerb outside the left edge
        if i % 4 < 2:
            continue
        a, b = left[i], left[i + 1]
        wide = 1 + 14 * t[i] ** 1.5
        v.poly([a, b, b - [wide, 0], a - [wide, 0]], (0.8, 0.12, 0.1) if (i // 4) % 2 else (0.92, 0.92, 0.9))
    v.path(right - np.stack([w * 0.06 * t ** 2, 0 * t], 1), 1.0 + 3 * t[-1], (0.85, 0.85, 0.83))
    line = np.stack([w * (0.52 + 0.1 * (1 - t) ** 2 - 0.05 * t), vy + (h * 1.02 - vy) * t ** 1.6], 1)
    v.path(line, 2 + 9 * t[-1], (0.26, 0.26, 0.27), opacity=0.6)       # the rubbered line
    body = CARS[team]
    dark = (0.05, 0.05, 0.055)
    cx, cy, cw = w * 0.5, h * 0.84, w * 0.36              # the car ahead, from behind
    for sx in (-1, 1):                                    # rear tyres
        v.rect(cx + sx * cw * 0.5 - cw * 0.12, cy - h * 0.13, cx + sx * cw * 0.5 + cw * 0.12, cy + h * 0.13, dark, r=cw * 0.04)
        v.rect(cx + sx * cw * 0.5 - cw * 0.11, cy - h * 0.12, cx + sx * cw * 0.5 + cw * 0.11, cy - h * 0.1, (0.16, 0.16, 0.17))
    v.poly([(cx - cw * 0.34, cy + h * 0.1), (cx + cw * 0.34, cy + h * 0.1), (cx + cw * 0.3, cy - h * 0.02), (cx - cw * 0.3, cy - h * 0.02)], dark)    # diffuser
    v.poly([(cx - cw * 0.22, cy - h * 0.02), (cx + cw * 0.22, cy - h * 0.02), (cx + cw * 0.08, cy - h * 0.2), (cx - cw * 0.08, cy - h * 0.2)], body)  # engine cover
    v.rect(cx - cw * 0.03, cy - h * 0.29, cx + cw * 0.03, cy - h * 0.18, body)          # airbox
    v.rect(cx - cw * 0.36, cy - h * 0.25, cx + cw * 0.36, cy - h * 0.19, body, r=2)       # rear wing
    v.rect(cx - cw * 0.36, cy - h * 0.19, cx + cw * 0.36, cy - h * 0.165, dark)
    for sx in (-1, 1):
        v.rect(cx + sx * cw * 0.36 - 2, cy - h * 0.27, cx + sx * cw * 0.36 + 2, cy - h * 0.05, dark)
    v.rect(cx - 3, cy - h * 0.01, cx + 3, cy + h * 0.025, (1.0, 0.15, 0.1))          # rain light
    ax, ay, aw = w * 0.55, h * 0.5, w * 0.05             # a car further on
    v.rect(ax - aw * 0.5, ay - h * 0.02, ax + aw * 0.5, ay + h * 0.012, dark, r=1)
    v.rect(ax - aw * 0.36, ay - h * 0.035, ax + aw * 0.36, ay - h * 0.022, CARS[(team + 3) % 10])
    v.rgb[:] = np.clip(blur(v.rgb, 0.7) + rng.normal(0, 0.012, v.rgb.shape), 0, 1)
    x = box + 6
    v.rect(x, h - 22 * h / 144, x + 70 * w / 256, h - 6 * h / 144, (0.02, 0.02, 0.03), 2, opacity=0.85)
    v.text("298", x + 6 * w / 256, h - 10 * h / 144, 9 * h / 144, INK, bold=0.03)
    v.text("KM/H", x + 34 * w / 256, h - 10 * h / 144, 6 * h / 144, DIM, bold=0.02)


def big_screen(v, rng):
    screen_car(v, rng, team=1, box=124)
    v.rect(0, 0, 118, v.h, (0.03, 0.035, 0.05), opacity=0.88)
    for i in range(16):
        y = 12 + i * 17
        v.text(str(i + 1), 22, y + 10, 8, INK, "right", bold=0.02)
        v.rect(28, y, 32, y + 11, CARS[(i * 3) % 10])
        v.text("ABCDEFGHJKLMNPRSTVWZ"[(i * 7) % 20] + "AEIOU"[i % 5] + "RNLSTK"[i % 6], 40, y + 10, 9, INK, bold=0.02)


def tower_board(v, rng):
    v.rgb[:] = (0.015, 0.015, 0.02)
    v.text("LAP", v.w / 2, 30, 18, INK, "middle", bold=0.03)
    v.text("31", v.w / 2, 72, 32, (1, 0.8, 0.2), "middle", "mono", 0.03)
    for i in range(10):
        y = 92 + i * 41
        v.rect(8, y, v.w - 8, y + 36, (0.06, 0.06, 0.075), 3)
        v.text(str(i + 1), 44, y + 29, 22, DIM, "right", "mono", 0.02)
        v.text(str([16, 4, 81, 1, 55, 44, 63, 11, 23, 14][i]), 112, y + 29, 22, (1, 0.8, 0.2), "right", "mono", 0.03)


# ---- boards (invented names)

def ad_1(v, rng):
    v.rgb[:] = (0.05, 0.09, 0.2)
    v.poly([(26, 84), (58, 26), (72, 26), (40, 84)], (0.95, 0.55, 0.1))
    v.poly([(54, 84), (78, 40), (92, 40), (68, 84)], (0.95, 0.95, 0.95))
    v.text("SLIPSTREAM", 112, 72, 33, (0.96, 0.96, 0.96), bold=0.03, lean=0.25, fit=380)


def ad_2(v, rng):
    v.rgb[:] = (0.93, 0.93, 0.91)
    v.text("ovalto", v.w / 2 - 20, 78, 46, (0.05, 0.4, 0.32), "middle", bold=0.045, gap=0.92, fit=330)
    v.disc(v.w - 76, 56, 30, (0.05, 0.4, 0.32), hole=17)


def ad_3(v, rng):
    v.rgb[:] = (0.72, 0.08, 0.09)
    v.text("KESTRIN", v.w / 2, 75, 38, (0.97, 0.97, 0.96), "middle", bold=0.06, wide=1.25, fit=440)
    v.rect(38, 86, v.w - 38, 91, (0.97, 0.97, 0.96))


def ad_4(v, rng):
    v.rgb[:] = (0.07, 0.07, 0.075)
    v.text("NORDVIK", 34, 72, 34, (0.95, 0.82, 0.2), bold=0.0, gap=1.35, fit=300)
    v.text("WATCHES", v.w - 34, 70, 20, (0.85, 0.85, 0.85), "right", bold=0.0, gap=1.2)


def ad_5(v, rng):
    v.rgb[:] = (0.1, 0.5, 0.72)
    v.text("aeroluma", v.w / 2 + 34, 76, 42, (0.98, 0.98, 0.98), "middle", bold=0.03, lean=0.12, fit=360)
    for i in range(3):
        v.disc(50 + i * 13, 56, 24 - i * 6, (0.98, 0.98, 0.98), hole=20 - i * 6)


def ad_6(v, rng):
    v.rgb[:] = (0.95, 0.74, 0.1)
    v.text("TORQUE & CO", v.w / 2, 74, 36, (0.08, 0.08, 0.08), "middle", bold=0.05, fit=440)


def ad_bridge(v, rng):
    v.rgb[:] = (0.05, 0.09, 0.2)
    v.poly([(60, 98), (98, 30), (114, 30), (76, 98)], (0.95, 0.55, 0.1))
    v.poly([(92, 98), (120, 48), (136, 48), (108, 98)], (0.95, 0.95, 0.95))
    v.text("SLIPSTREAM", 170, 88, 46, (0.96, 0.96, 0.96), bold=0.03, lean=0.25, fit=470)
    v.text("AIR FREIGHT", v.w - 50, 84, 28, (0.75, 0.8, 0.9), "right", bold=0.01, gap=1.15)


def gantry_name(v, rng):
    v.rgb[:] = (0.04, 0.045, 0.06)
    v.text("GRAND PRIX", v.w / 2, 68, 40, (0.97, 0.97, 0.97), "middle", bold=0.04, gap=1.25)
    for s in (0, 1):
        for i in range(8):
            for j in range(4):
                if (i + j) % 2:
                    x = i * 24 if s else v.w - (i + 1) * 24
                    v.rect(x, j * 24, x + 24, j * 24 + 24, (0.95, 0.95, 0.95))


def _board(v, words):
    v.rgb[:] = (0.95, 0.95, 0.94)
    v.text(words, v.w / 2, v.h / 2 + 27, 54, (0.04, 0.04, 0.04), "middle", bold=0.05, fit=v.w - 14)
    v.rect(0, 0, v.w, v.h, None)
    v.rough[:] = 0.5
    v.grime(0.06, rng=RNG(3), size=8)


def sign_50(v, rng):
    _board(v, "50")


def sign_100(v, rng):
    _board(v, "100")


def sign_150(v, rng):
    _board(v, "150")


def sign_80(v, rng):
    c = v.w / 2
    v.rgb[:] = (0.85, 0.86, 0.87)
    v.disc(c, c, c - 2, (0.78, 0.06, 0.06))
    v.disc(c, c, c * 0.74, (0.96, 0.96, 0.95))
    v.text("80", c, c + 28, 56, (0.03, 0.03, 0.03), "middle", bold=0.05, fit=c * 1.2)


def post_number(v, rng):
    v.rgb[:] = (0.95, 0.5, 0.06)
    v.text("12", v.w / 2, v.h / 2 + 22, 44, (0.03, 0.03, 0.03), "middle", bold=0.04)


def flagged(v, rng):
    v.rgb[:] = (0.03, 0.03, 0.03)
    for j in range(12):
        for i in range(12):
            v.disc((i + 0.5) * 8, (j + 0.5) * 8, 2.8, (1, 1, 1))


def paint_props(seed=11):
    """The whole sheet: colour, normal map and occlusion-roughness-metal, each 0..1."""
    s = Sheet(PROP_SIDE, PROP_SIDE, (0.5, 0.5, 0.5))
    for k, name in enumerate(sorted(PROP)):
        (x, y), (w, h) = _PAT[name], PROP[name][:2]
        v = Sheet(w, h)
        globals()[name](v, RNG(seed * 1000 + k))
        g = 6
        for key in ("rgb", "z", "rough", "metal"):       # a margin, so regions don't run together
            a = getattr(v, key)
            pad = ((g, g), (g, g)) + (((0, 0),) if a.ndim == 3 else ())
            getattr(s, key)[y - g:y + h + g, x - g:x + w + g] = np.pad(a, pad, mode="edge")
    n = normals(s.z, 0.6, wrap=False)
    orm = np.stack([np.ones_like(s.rough), np.clip(s.rough, 0.04, 1), np.clip(s.metal, 0, 1)], -1)
    return np.clip(s.rgb, 0, 1), halve(n), halve(halve(orm))


# ---- team paint: red is the main colour, green the second, blue the accent, black bare carbon

MAIN, SECOND, ACCENT, BARE = (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)


def fascia(v, rng):
    v.rgb[:] = MAIN
    v.poly([(0, 0), (150, 0), (96, v.h), (0, v.h)], SECOND)
    v.poly([(158, 0), (176, 0), (122, v.h), (104, v.h)], ACCENT)
    v.poly([(v.w, 0), (v.w - 96, 0), (v.w - 150, v.h), (v.w, v.h)], SECOND)
    v.poly([(v.w - 104, 0), (v.w - 122, 0), (v.w - 176, v.h), (v.w - 158, v.h)], ACCENT)


def stand_band(v, rng):
    v.rgb[:] = MAIN
    v.rect(0, v.h * 0.8, v.w, v.h, ACCENT)


def suit_front(v, rng):
    """Chest: the second colour on shoulders and sides, a zip, a belt and patches."""
    w, h = v.w, v.h
    v.rgb[:] = MAIN
    v.poly([(0, 0), (w, 0), (w, h * 0.2), (w / 2, h * 0.28), (0, h * 0.2)], SECOND)
    v.path([(0, h * 0.215), (w / 2, h * 0.295), (w, h * 0.215)], 5, ACCENT)
    for s in (0, 1):
        x = s * w
        d = 1 if s == 0 else -1
        v.poly([(x, h * 0.2), (x + d * 26, h * 0.4), (x + d * 24, h), (x, h)], SECOND)
        v.path([(x + d * 4, h * 0.22), (x + d * 29, h * 0.4), (x + d * 27, h)], 3, ACCENT)
    v.rect(w * 0.31, h * 0.34, w * 0.45, h * 0.385, ACCENT, 2)
    v.rect(w * 0.55, h * 0.34, w * 0.69, h * 0.385, SECOND, 2)
    v.rect(w * 0.3, h * 0.45, w * 0.7, h * 0.52, SECOND, 2)
    v.line(w / 2, h * 0.07, w / 2, h * 0.98, 2.5, BARE, lift=2)
    v.rect(0, h * 0.7, w, h * 0.745, BARE, lift=3)
    v.rect(w * 0.45, h * 0.695, w * 0.55, h * 0.75, ACCENT, 2, lift=2)
    v.rect(0, 0, w, h * 0.045, BARE)
    _folds(v, rng, (0.62, 0.82, 0.98), 2.5)


def suit_back(v, rng):
    w, h = v.w, v.h
    v.rgb[:] = MAIN
    v.poly([(0, 0), (w, 0), (w, h * 0.2), (w / 2, h * 0.26), (0, h * 0.2)], SECOND)
    v.path([(0, h * 0.215), (w / 2, h * 0.275), (w, h * 0.215)], 5, ACCENT)
    for s in (0, 1):
        x, d = s * w, 1 if s == 0 else -1
        v.poly([(x, h * 0.2), (x + d * 26, h * 0.4), (x + d * 24, h), (x, h)], SECOND)
    v.rect(w * 0.26, h * 0.35, w * 0.74, h * 0.47, SECOND, 3)
    v.rect(w * 0.31, h * 0.395, w * 0.69, h * 0.425, ACCENT, 1)
    v.rect(0, h * 0.7, w, h * 0.745, BARE, lift=3)
    v.rect(0, 0, w, h * 0.045, BARE)
    _folds(v, rng, (0.1, 0.62, 0.82, 0.98), 2.5)


def arm_front(v, rng):
    """The outside of a sleeve."""
    v.rgb[:] = MAIN
    v.rect(v.w * 0.28, 0, v.w * 0.72, v.h, SECOND)
    for x in (0.26, 0.74):
        v.line(v.w * x, 0, v.w * x, v.h, 4, ACCENT)
    v.rect(v.w * 0.34, v.h * 0.16, v.w * 0.66, v.h * 0.3, ACCENT, 3)
    v.rect(0, v.h * 0.94, v.w, v.h, BARE, lift=2)
    _folds(v, rng, (0.1, 0.5, 0.88), 2.5)


def arm_back(v, rng):
    v.rgb[:] = MAIN
    v.rect(0, v.h * 0.94, v.w, v.h, BARE, lift=2)
    _folds(v, rng, (0.1, 0.5, 0.88), 2.5)


def leg_front(v, rng):
    v.rgb[:] = MAIN
    for s in (0, 1):
        x, d = s * v.w, 1 if s == 0 else -1
        v.rect(x, 0, x + d * 15, v.h, SECOND)
        v.line(x + d * 17, 0, x + d * 17, v.h, 3, ACCENT)
    v.rect(v.w * 0.22, v.h * 0.44, v.w * 0.78, v.h * 0.6, BARE, 8, lift=3)
    v.rect(0, v.h * 0.965, v.w, v.h, BARE)
    _folds(v, rng, (0.06, 0.5, 0.92), 2.5)


def leg_back(v, rng):
    v.rgb[:] = MAIN
    for s in (0, 1):
        x, d = s * v.w, 1 if s == 0 else -1
        v.rect(x, 0, x + d * 15, v.h, SECOND)
    v.rect(0, v.h * 0.965, v.w, v.h, BARE)
    _folds(v, rng, (0.06, 0.5, 0.92), 3)


def helmet(v, rng):
    """All round, ahead in the middle; the crown is the top edge."""
    w, h = v.w, v.h
    v.rgb[:] = MAIN
    v.rect(0, 0, w, h * 0.2, SECOND)
    v.rect(0, h * 0.2, w, h * 0.25, ACCENT)
    for s in (-1, 1):
        x = w / 2 + s * w * 0.3
        v.poly([(x, h * 0.78), (x + s * w * 0.2, h * 0.5), (x + s * w * 0.2, h * 0.62), (x + s * 10, h * 0.9)], SECOND)
    v.rect(0, h * 0.93, w, h, BARE)


def blanket(v, rng):
    """A tyre warmer: quilted cloth with straps."""
    v.rgb[:] = MAIN
    v.rect(0, v.h * 0.62, v.w, v.h * 0.8, SECOND)
    for i in range(16):
        x = (i + 0.5) * v.w / 16
        v.line(x, 0, x, v.h, 1.2, None, lift=-2, bevel=1)
    for x in (30, 158):
        v.rect(x, 0, x + 12, v.h, BARE, lift=2)


def wall_band(v, rng):
    v.rgb[:] = MAIN
    k = v.h
    v.poly([(0, k), (0, k * 0.6), (v.w * 0.45, k)], SECOND)
    v.poly([(v.w * 0.5, k), (v.w * 0.62, 0), (v.w * 0.65, 0), (v.w * 0.53, k)], ACCENT)
    v.poly([(v.w * 0.56, k), (v.w * 0.68, 0), (v.w, 0), (v.w, k)], SECOND)
    for i in range(1, 7):
        v.line(i * v.w / 7, 0, i * v.w / 7, v.h, 1.5, None, lift=-2, bevel=1)


def cabinet(v, rng):
    """Two tall doors with long handles."""
    v.rgb[:] = MAIN
    v.rect(0, v.h * 0.82, v.w, v.h, SECOND)
    v.rect(0, v.h * 0.8, v.w, v.h * 0.82, ACCENT)
    for i in range(2):
        v.rect(i * v.w / 2 + 2, 3, (i + 1) * v.w / 2 - 2, v.h - 3, None, 2, lift=3)
        x = v.w / 2 + (14 if i else -14)
        v.rect(x - 3, v.h * 0.36, x + 3, v.h * 0.6, BARE, 2, lift=3)


def column(v, rng):
    v.rgb[:] = MAIN
    v.poly([(0, v.h), (v.w, v.h), (v.w, v.h * 0.74), (0, v.h * 0.9)], SECOND)
    v.poly([(0, v.h * 0.9), (v.w, v.h * 0.74), (v.w, v.h * 0.705), (0, v.h * 0.865)], ACCENT)
    v.rect(0, 0, v.w, v.h * 0.1, SECOND)


def stand_side(v, rng):
    v.rgb[:] = MAIN
    v.poly([(0, v.h), (v.w, v.h), (v.w, v.h * 0.8), (0, v.h * 0.94)], SECOND)
    v.poly([(0, v.h * 0.18), (v.w, 0), (v.w, v.h * 0.06), (0, v.h * 0.25)], ACCENT)
    v.poly([(0, v.h * 0.18), (v.w, 0), (0, 0)], SECOND)


def box_band(v, rng):
    v.rgb[:] = MAIN
    v.rect(0, 0, v.w, 5, SECOND)
    v.rect(0, v.h - 5, v.w, v.h, SECOND)


def paint_team(seed=5):
    s = Sheet(TEAM_SIDE, TEAM_SIDE, (0, 0, 0))
    flat = {"main": MAIN, "second": SECOND, "accent": ACCENT, "bare": BARE}
    for k, name in enumerate(sorted(TEAM)):
        (x, y), (w, h) = _TAT[name], TEAM[name][:2]
        v = Sheet(w, h)
        if name in flat:
            v.rgb[:] = flat[name]
        else:
            globals()[name](v, RNG(seed * 1000 + k))
        g = 6
        s.rgb[y - g:y + h + g, x - g:x + w + g] = np.pad(v.rgb, ((g, g), (g, g), (0, 0)), mode="edge")
        s.z[y - g:y + h + g, x - g:x + w + g] = np.pad(v.z, g, mode="edge")
    return np.clip(s.rgb, 0, 1), normals(s.z, 0.6, wrap=False)
