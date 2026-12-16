"""Everybody but the pit crew: engineers on the pit wall, marshals, guests and spectators."""

import numpy as np

from world_body import SKINS, person
from world_kit import Kit, matrix

HAIRS = [(0.1, 0.08, 0.06), (0.2, 0.14, 0.09), (0.36, 0.25, 0.15), (0.6, 0.47, 0.28), (0.5, 0.5, 0.5), (0.08, 0.08, 0.08)]
SHIRTS = [(0.88, 0.87, 0.85), (0.72, 0.1, 0.1), (0.1, 0.13, 0.26), (0.9, 0.42, 0.08), (0.14, 0.14, 0.15), (0.2, 0.42, 0.68),
          (0.56, 0.58, 0.6), (0.85, 0.72, 0.3), (0.1, 0.4, 0.34), (0.6, 0.45, 0.36), (0.86, 0.86, 0.88), (0.12, 0.16, 0.22)]
LEGS = [(0.16, 0.2, 0.3), (0.2, 0.2, 0.21), (0.6, 0.54, 0.43), (0.33, 0.4, 0.5), (0.12, 0.12, 0.13)]

#  sitting on something SEAT high: the feet in front, hands on the knees, clapping, raised, or folded
SEAT = 0.44


def seated(kind, n=0):
    j = (np.random.default_rng(100 + n).random(8) - 0.5) * [0.05, 0.1, 0.1, 0.06, 0.06, 16, 10, 0.1]
    feet = [((0.43 + j[0], 0.085, -0.13 + j[1] * 0.6), (1, 0.8, -0.15), 0, -8), ((0.4 - j[0], 0.085, 0.13 + j[2] * 0.6), (1, 0.8, 0.15), 0, 8)]
    L, Rr = (-0.4, -0.3, -1), (-0.4, -0.3, 1)
    hands = {
        "knees": [((0.34, 0.63, -0.13), L, (1, -0.3, 0.1), (0, -1, 0), 20), ((0.34, 0.63, 0.13), Rr, (1, -0.3, -0.1), (0, -1, 0), 20)],
        "clap": [((0.31, 0.98, -0.07), L, (0.5, 0.75, 0.2), (0, 0, 1), 10), ((0.31, 0.98, 0.07), Rr, (0.5, 0.75, -0.2), (0, 0, -1), 10)],
        "cheer": [((0.13, 1.52, -0.3), (0, 0.2, -1), (0.1, 1, -0.1), (1, 0, 0), 60), ((0.17, 1.49, 0.28), (0, 0.2, 1), (0.1, 1, 0.1), (1, 0, 0), 60)],
        "phone": [((0.33, 1.14, -0.05), L, (0.4, 0.8, 0.35), (-1, 0, 0.3), 60), ((0.33, 1.12, 0.07), Rr, (0.4, 0.8, -0.35), (-1, 0, -0.3), 60)],
        "fold": [((0.24, 0.86, 0.08), L, (0.1, 0.1, 1), (-1, 0, 0), 20), ((0.27, 0.82, -0.05), Rr, (0.1, 0.1, -1), (-1, 0, 0), 20)],
        "lean": [((0.3, 0.7, -0.05), L, (0.5, -0.2, 1), (0, -1, 0), 40), ((0.32, 0.69, 0.07), Rr, (0.5, -0.2, -1), (0, -1, 0), 40)],
        "desk": [((0.44, 0.83, -0.19), L, (1, -0.15, 0.2), (0, -1, 0), 25), ((0.42, 0.83, 0.17), Rr, (1, -0.15, -0.2), (0, -1, 0), 25)],
    }[kind]
    return dict(hips=(0, SEAT + 0.1, 0), bend=(-4 + j[3] * 60, {"lean": 26, "knees": 14, "desk": 12}.get(kind, 5) + j[4] * 60), yaw=j[6], look=(6, j[5]),
                feet=feet, hands=hands)


def standing(kind, n=0):
    j = (np.random.default_rng(200 + n).random(8) - 0.5) * [0.06, 0.1, 0.1, 0.06, 4, 24, 16, 0.1]
    feet = [((0.04 + j[0], 0.085, -0.12), (1, 0, -0.2), 0, -12), ((-0.03 - j[0], 0.085, 0.13), (1, 0, 0.1), 0, 12)]
    hang = [((0.1, 0.86, -0.28), (-0.8, 0, -0.5), None, (0.1, 0, 1), 35), ((0.09, 0.86, 0.28), (-0.8, 0, 0.5), None, (0.1, 0, -1), 35)]
    hands = {
        "hang": hang,
        "rail": [((0.36, 1.08, -0.23), (-0.4, -0.3, -1), (1, -0.1, 0.2), (0, -1, 0), 60), ((0.36, 1.08, 0.21), (-0.4, -0.3, 1), (1, -0.1, -0.2), (0, -1, 0), 60)],
        "drink": [hang[0], ((0.3, 1.16, 0.12), (-0.3, -0.5, 1), (0.8, 0.4, -0.5), (0, 0.2, -1), 70)],
        "point": [((0.5, 1.42, -0.3), (0, -0.6, -1), (1, 0.1, -0.1), (0, -1, 0), 30), hang[1]],
        "fold": [((0.2, 1.22, 0.08), (-0.3, -0.4, -1), (0.1, 0.1, 1), (-1, 0, 0), 20), ((0.23, 1.17, -0.05), (-0.3, -0.4, 1), (0.1, 0.1, -1), (-1, 0, 0), 20)],
    }[kind]
    return dict(hips=(0, 0.955, 0.02), bend=(2 if kind != "rail" else 8, 5 if kind != "rail" else 22), yaw=j[6], look=(8, j[5]), feet=feet, hands=hands)


def clothes(rng, fan=True):
    top = np.array(SHIRTS[rng.integers(len(SHIRTS))]) * rng.uniform(0.85, 1.05)
    o = dict(top=tuple(np.clip(top, 0, 1)), legs=LEGS[rng.integers(len(LEGS))], skin=SKINS[rng.choice(4, p=(0.5, 0.26, 0.14, 0.1))],
             hair=HAIRS[rng.integers(len(HAIRS))], short=bool(rng.random() < (0.75 if fan else 0.3)), shoes=(0.5, 0.5, 0.5) if rng.random() < 0.4 else (0.1, 0.1, 0.1))
    if fan and rng.random() < 0.5:
        o["cap"] = SHIRTS[rng.integers(len(SHIRTS))]
    return o


ROUGHLY = ((620, 40, 50), (620, 40, 50), (620, 40, 50))        # triangles for people in a picture


def row(width, gap, poses, rng, fan=True, missing=0.06, floor=0.0):
    """A row of people along z, all facing +x; the kit is as wide as the picture of it."""
    k = Kit(3)
    n = round(width / gap)
    for i in range(n):
        if rng.random() < missing:
            continue
        kind, number, maker = poses[rng.integers(len(poses))]
        one = Kit(4)
        person(one, f"{maker.__name__} {kind} {number}", maker(kind, number), 1, ROUGHLY, clothes(rng, fan), seed=number + 1)
        k.join(one, (rng.uniform(-0.05, 0.05), floor, -width / 2 + (i + 0.5) * gap + rng.uniform(-0.04, 0.04) * gap / 0.5), rng.uniform(-9, 9), scale=rng.uniform(0.94, 1.03))
    return k


SITTING = [("knees", 1, seated), ("knees", 2, seated), ("fold", 3, seated), ("lean", 4, seated), ("clap", 5, seated), ("phone", 6, seated), ("cheer", 7, seated)]
ABOUT = [("rail", 1, standing), ("rail", 2, standing), ("hang", 3, standing), ("drink", 4, standing), ("point", 5, standing), ("fold", 6, standing)]


def engineer(k, lod, move, turn, number, kind="desk"):
    """Someone with a headset on a stool at the pit wall, in the team's shirt."""
    one = Kit(5)
    o = dict(top="suit", legs=(0.1, 0.1, 0.11), skin=SKINS[number % 3], hair=HAIRS[number % len(HAIRS)], headset=True, short=False)
    pose = seated(kind, 20 + number)
    pose["hips"] = (0, SEAT + 0.1, 0)
    person(one, f"engineer {number}", pose, lod, ((540, 30, 36), (170, 12, 12), (60, 8, 6)), o, seed=number + 1)
    k.join(one, move, turn)


ORANGE = (0.95, 0.36, 0.04)


def marshal(k, lod, move, turn, number, kind):
    """A marshal in orange overalls."""
    one = Kit(6)
    o = dict(top=ORANGE, legs=ORANGE, skin=SKINS[number % 3], hair=HAIRS[number], cap=(0.92, 0.92, 0.9) if number % 2 else ORANGE, gloves=True)
    person(one, f"marshal {number}", standing(kind, 30 + number), lod, ((900, 60, 60), (240, 16, 16), (80, 8, 8)), o, loose=0.012, seed=number + 5)
    k.join(one, move, turn)
