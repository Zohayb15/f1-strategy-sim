"""The pit crew in team suits and helmets, in the poses of a stop. They face +x."""

import numpy as np

from world_kit import Kit, matrix, unit
from world_atlas import R, T
from world_body import person
from world_pit import BLACK, DARK, STEEL, wheel

# see Bones in world_body: feet and hands are left (-z), then right (+z)
POSES = {
    # on one knee at the wheel, both hands on the gun
    "gun": dict(hips=(-0.2, 0.5, 0.02), bend=(22, 50), yaw=-4, twist=6, look=(32, 0),
                feet=[((0.2, 0.085, -0.19), (1, 0.7, -0.3), 0, -8), ((-0.47, 0.1, 0.15), (1, -0.5, 0.15), 62, 4)],
                hands=[((0.49, 0.45, -0.075), (0.1, -0.5, -1), (0.5, -0.35, 0.8), (0.1, -1, 0.2), 70),
                       ((0.3, 0.42, 0.045), (-0.5, 0.25, 1), (0.9, -0.5, -0.1), (0.1, -0.2, -1), 75)]),
    # bent over a tyre he holds by its sides
    "wheel": dict(hips=(-0.2, 0.83, 0), bend=(14, 42), look=(26, 4),
                  feet=[((0.0, 0.085, -0.2), (1, 0.1, -0.25), 0, -12), ((-0.28, 0.085, 0.21), (1, 0.1, 0.3), 0, 14)],
                  hands=[((0.33, 0.79, -0.4), (-0.35, 0.1, -1), (0.85, -0.45, 0.1), (0.1, 0.1, 1), 32),
                         ((0.33, 0.79, 0.4), (-0.35, 0.1, 1), (0.85, -0.45, -0.1), (0.1, 0.1, -1), 32)]),
    # both hands on the jack's handle, one leg back
    "jack": dict(hips=(-0.36, 0.9, 0), bend=(10, 27), look=(14, 0),
                 feet=[((-0.12, 0.085, -0.13), (1, 0, -0.1), 0, -6), ((-0.72, 0.11, 0.14), (1, 0, 0.1), 24, 8)],
                 hands=[((0.1, 1.02, -0.2), (-0.4, -0.4, -1), (0.9, -0.3, 0.25), (0.1, -1, 0), 80),
                        ((0.1, 1.02, 0.2), (-0.4, -0.4, 1), (0.9, -0.3, -0.25), (0.1, -1, 0), 80)]),
    # waiting, weight on one leg, a hand on the hip
    "stand": dict(hips=(0, 0.955, 0.03), bend=(0, 5), roll=-2, look=(4, 22),
                  feet=[((0.1, 0.085, -0.15), (1, 0, -0.2), 0, -16), ((-0.04, 0.085, 0.12), (1, 0, 0.1), 0, 10)],
                  hands=[((0.1, 0.9, -0.31), (-0.8, 0, -0.6), (0.25, -1, 0.1), (0.15, 0.1, 1), 38),
                         ((0.07, 1.03, 0.225), (-0.35, 0, 1), (0.5, -0.5, -0.7), (-0.5, -0.5, -0.5), 30)]),
    # on one knee, an arm on the other, looking up the lane
    "kneel": dict(hips=(-0.16, 0.5, 0.02), bend=(6, 20), look=(2, -18),
                  feet=[((0.26, 0.085, -0.17), (1, 0.8, -0.2), 0, -10), ((-0.45, 0.1, 0.13), (1, -0.5, 0.15), 62, 4)],
                  hands=[((0.32, 0.655, -0.14), (-0.3, -0.2, -1), (0.9, -0.35, 0.35), (0, -1, 0), 35),
                         ((0.13, 0.6, 0.19), (-0.6, 0.2, 1), (0.8, -0.5, -0.3), (0, -1, -0.1), 28)]),
}


def wheel_gun(k, lod):
    """The air gun: nose, body, grip and the hose that trails behind."""
    n = (10, 6, 4)[lod]
    y = 0.37
    turn = matrix((0.28, y, 0)) @ matrix(tilt=-90)          # its axis along +x, from the back to the nose
    k.lathe("prop", [(0.0, 0.0), (0.05, 0.004), (0.06, 0.03), (0.062, 0.16), (0.05, 0.19), (0.047, 0.3), (0.036, 0.32), (0.036, 0.4), (0.0, 0.4)] if lod == 0
            else [(0.0, 0.0), (0.058, 0.01), (0.055, 0.3), (0.036, 0.4), (0.0, 0.4)], n, R["plain"], (0.2, 0.2, 0.21), turn, sharp=50)
    if lod < 2:
        k.lathe("team", [(0.064, 0.06), (0.064, 0.13)], n, T["accent"], M=turn)
        k.bar("prop", (0.35, y, 0.0), (0.33, y + 0.02, 0.07), 0.034, 0.05, R["plain"], BLACK)
        t = np.linspace(0, 1, 12 if lod == 0 else 6)
        hose = np.stack([0.29 - 0.75 * t, y * np.clip(1 - 1.5 * t, 0, 1) ** 1.6 + 0.02,
                         0.02 + 0.5 * t ** 1.5], 1)
        k.tube("prop", hose, 0.014, 5 if lod == 0 else 3, R["plain"], (0.85, 0.63, 0.1), caps=False)
    k.anchors["tool"] = (0.68, y, 0)


def jack(k, lod):
    """A low trolley jack with a long handle."""
    n = (8, 5, 3)[lod]
    k.tube("prop", [(0.14, 1.0, -0.27), (0.14, 1.0, 0.27)], 0.019, n, R["plain"], BLACK)
    for z in (-0.06, 0.06):
        k.tube("team", [(0.14, 1.0, z), (0.52, 0.2, z), (0.64, 0.12, z)], 0.02, n, T["main"], caps=False)
        k.box("prop", (0.5, 0.06, z * 2 - 0.02), (1.22, 0.12, z * 2 + 0.02), R["metal"], STEEL, 0.006 if lod == 0 else 0)
        if lod < 2:
            for x in (0.54, 1.14):
                k.tube("prop", [(x, 0.055, z * 2 - 0.045), (x, 0.055, z * 2 + 0.045)], 0.055, (10, 6)[lod], R["plain"], BLACK)
    k.bar("prop", (0.66, 0.12, 0), (1.14, 0.17, 0), 0.1, 0.05, R["plain"], DARK)
    k.box("prop", (1.06, 0.16, -0.16), (1.2, 0.2, 0.16), R["plain"], BLACK, 0.012 if lod == 0 else 0)
    k.anchors["jack"] = (1.13, 0.2, 0)


def figure(pose):
    def build(lod):
        k = Kit(70)
        person(k, "crew_" + pose, POSES[pose], lod, loose=0.007, seed=sorted(POSES).index(pose) + 3)
        if pose == "gun":
            wheel_gun(k, lod)
        if pose == "wheel":
            wheel(k, matrix((0.42, 0.7, 0)) @ matrix(tilt=-90), 0.34, lod)
            k.anchors["wheel"] = (0.42, 0.7, 0)
        if pose == "jack":
            jack(k, lod)
        return k
    return build


CREW = {"crew_" + p: (figure(p), 3, None, dict(reach=0.5, rays=32)) for p in POSES}
