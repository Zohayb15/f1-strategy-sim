"""The pit complex: garages, pit wall, team stands, boxes, gantries and signs.

Where things stand, in metres from a box's origin (where the car's origin stops, nose to +z):
the garages' front wall at x = GARAGE, the line to the fast lane at LINE, the middle of the fast
lane at LANE, the pit wall's face at WALL or further.
"""

import numpy as np

from world_kit import FULL, METRES, WHITE, Kit, light_up, matrix, unit
from world_atlas import R, T
from world_cut import C
from world_people import engineer

GARAGE, LINE, LANE, WALL = -4.4, 1.85, 3.6, 7.35
BAY, DOOR, FASCIA, SLAB, EAVES = 12.0, 3.55, 4.75, 5.1, 8.35
DEEP = -2.0                     # walls go this far into the ground, for lanes that slope
BACK, REAR = -8.2, -14.0        # the garage's inner wall, and the back of the building
BLACK, DARK, GREY = (0.07, 0.07, 0.075), (0.16, 0.165, 0.175), (0.45, 0.46, 0.48)
PALE, STEEL, CLAD = (0.86, 0.87, 0.88), (0.86, 0.87, 0.89), (0.78, 0.79, 0.81)


def soft_box(k, material, lo, hi, reg, tint, fine, bevel=0.02, **how):
    k.box(material, lo, hi, reg, tint, bevel if fine else 0.0, **how)


def tyre_stack(k, x, z, count, sides, material="team", r=0.355, wide=0.33, y0=0.03):
    """Tyres lying on each other, in their warming blankets."""
    for i in range(count):
        y = y0 + i * (wide + 0.012)
        profile = [(r - 0.045, y), (r, y + 0.05), (r, y + wide - 0.05), (r - 0.045, y + wide)]
        k.lathe(material, profile if sides > 9 else [(r, y), (r, y + wide)], sides, T["blanket"], WHITE,
                matrix((x, 0, z), turn=70 * i), sharp=70)
    top = y0 + count * (wide + 0.012) - 0.012
    k.lathe("prop", [(r - 0.045, top), (0.19, top + 0.004)], sides, R["plain"], BLACK, matrix((x, 0, z)))
    k.lathe("prop", [(0.19, top + 0.004), (0.17, top - 0.1), (0.0, top - 0.1)], sides, R["plain"], (0.3, 0.3, 0.31), matrix((x, 0, z)))


def monitor(k, middle, w, h, face, picture, fine=True, deep=0.035):
    """A flat screen with its frame."""
    f = unit(face)
    m = np.asarray(middle, float)
    k.panel("screen", m, w, h, f, R[picture])
    if not fine:
        return
    up = unit(np.array([0, 1.0, 0]) - f * f[1])
    right = np.cross(up, f)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = f, up, -right, m
    b = Kit()
    b.rng = k.rng
    b.box("prop", (-deep, -h / 2 - 0.018, -w / 2 - 0.018), (-0.003, h / 2 + 0.018, w / 2 + 0.018), R["plain"], BLACK)
    k.join(b, M=M)


def side_wall(k, z, s, lod):
    """What stands along one side of a garage; s = 1 looks to +z. x runs from the door inwards."""
    fine = lod == 0
    k.panel("inside", (BACK / 2, 1.2, z), -BACK, 2.4, (0, 0, s), R["panel"], (0.8, 0.81, 0.83), cut=(9, 3) if fine else (4, 2))
    k.panel("team_in", (BACK / 2, 3.15, z + s * 0.01), -BACK, 1.5, (0, 0, s), T["wall_band"], cut=(4, 1) if fine else (1, 1),
            st=(0, 0, 1, 1) if s > 0 else (1, 0, 0, 1))
    if lod == 2:
        k.panel("inside", (-3.6, 1.5, z + s * 0.05), 3.0, 1.3, (0, 0, s), R["tools"])
        return
    lo, hi = min(z, z + s * 0.6), max(z, z + s * 0.6)
    face = "z" if s > 0 else "Z"                      # the side against the wall is left out
    # drawers under a worktop, tools above, two screens
    k.box("inside", (-5.1, 0.1, lo), (-2.1, 0.92, hi), R["plain"], (0.2, 0.2, 0.21), skip=face + "yY")
    for i in range(2):
        k.panel("inside", (-2.85 - i * 1.5, 0.51, z + s * 0.604), 1.5, 0.82, (0, 0, s), R["drawers"])
    soft_box(k, "inside", (-5.15, 0.92, lo), (-2.05, 0.97, hi), R["plain"], (0.75, 0.76, 0.78), fine, 0.008, skip=face)
    k.panel("inside", (-3.6, 1.66, z + s * 0.03), 3.0, 1.34, (0, 0, s), R["tools"], cut=(3, 1) if fine else (1, 1))
    for i, p in enumerate(("screen_times", "screen_trace")):
        monitor(k, (-2.55 - i * 2.1, 1.35, z + s * 0.34), 0.6, 0.34, (0.25 - i * 0.5, 0.0, s), p, fine)
    # tall cabinets, then a shelf
    for i in range(2):
        soft_box(k, "team_in", (-6.15 - i * 0.98, 0.06, lo), (-5.2 - i * 0.98, 2.15, hi), T["cabinet"], WHITE, fine, 0.012, skip=face + "y", whole=True)
    k.panel("inside", (-7.65, 1.1, z + s * 0.25), 0.95, 2.1, (0, 0, s), R["shelf"])
    if fine:
        for i in range(3):                             # odds and ends on the worktop
            x = -2.4 - i * 0.95
            k.box("inside", (x - 0.14, 0.97, z + s * 0.2), (x + 0.1, 1.07 + 0.05 * i, z + s * 0.42), R["plain"],
                  [(0.75, 0.2, 0.12), (0.2, 0.2, 0.21), (0.85, 0.65, 0.15)][i], skip="y")
    sides = 12 if fine else 8
    tyre_stack(k, -0.75, z + s * 0.45, 4, sides, "team_in")
    tyre_stack(k, -1.5, z + s * 0.45, 3, sides, "team_in")


def rig(k, z, lod):
    """The frame of lights over one car, with hoses and screens on it."""
    y = DOOR + 0.02
    x0, x1 = -6.4, -1.5
    for dz in (-1.25, 1.25):
        k.box("lamp", (x0, y, z + dz - 0.07), (x1, y + 0.05, z + dz + 0.07), R["plain"], skip="Y")
    for x in (x0, x1):
        k.box("lamp", (x - 0.07, y, z - 1.25), (x + 0.07, y + 0.05, z + 1.25), R["plain"], skip="Y")
    if lod == 2:
        return
    for dz in (-1.25, 1.25):
        k.box("prop", (x0 - 0.1, y + 0.05, z + dz - 0.11), (x1 + 0.1, y + 0.14, z + dz + 0.11), R["plain"], BLACK)
    for x in (x0, x1):
        k.box("prop", (x - 0.11, y + 0.05, z - 1.35), (x + 0.11, y + 0.14, z + 1.35), R["plain"], BLACK)
    for i, p in enumerate(("screen_map", "screen_times", "screen_trace")):
        monitor(k, (-1.75, 2.95, z - 0.85 + i * 0.85), 0.78, 0.44, (1, -0.2, 0), p, lod == 0)
    if lod == 0:
        k.box("prop", (-1.86, 2.68, z - 1.3), (-1.8, 2.74, z + 1.3), R["plain"], BLACK)
        for dz in (-1.2, 1.2):
            k.rod("prop", (-1.83, 2.7, z + dz), (-1.83, y + 0.08, z + dz), 0.02, 5, R["plain"], BLACK)
        for x, dz in ((-3.2, -0.9), (-4.8, 0.9)):       # coiled air hoses hanging down
            a = np.linspace(0, 5 * 2 * np.pi, 26)
            k.tube("prop", np.stack([x + 0.05 * np.cos(a), y - 0.1 - a * 0.03, z + dz + 0.05 * np.sin(a)], 1), 0.012, 3,
                   R["plain"], (0.8, 0.6, 0.1), caps=False)


def garage(lod):
    k = Kit(1)
    h, fine = BAY / 2, lod == 0
    cut = (16, 11) if fine else (8, 5) if lod == 1 else (4, 2)
    # ---- the room
    k.quad("inside", (0.1, 0.03, h), (0.1, 0.03, -h), (BACK, 0.03, -h), (BACK, 0.03, h), R["floor"], (0.84, 0.85, 0.87), cut=cut)
    k.quad("inside", (BACK, 0, h), (BACK, 0, -h), (BACK, 2.4, -h), (BACK, 2.4, h), R["panel"], (0.82, 0.83, 0.85),
           cut=(cut[0], 3 if fine else 2))
    k.quad("team_in", (BACK, 2.4, h), (BACK, 2.4, -h), (BACK, 3.9, -h), (BACK, 3.9, h), T["wall_band"], cut=(4, 1))
    k.quad("inside", (0, 3.9, -h), (0, 3.9, h), (BACK, 3.9, h), (BACK, 3.9, -h), R["plain"], (0.42, 0.43, 0.45),
           cut=(8, 5) if fine else (4, 2))
    for s in (1, -1):
        side_wall(k, -s * (h - 0.07), s, lod)
        rig(k, s * 3.0, lod)
    for z in (-3.0, 3.0):                                # the back wall: big screens, cabinets, racks
        k.panel("decal:logo_garage", (BACK + 0.02, 3.15, z), 2.7, 0.9, (1, 0, 0), FULL)
        if lod < 2:
            monitor(k, (BACK + 0.12, 1.75, z + 1.2), 1.5, 0.85, (1, 0, 0), "screen_car" if z > 0 else "screen_map", fine)
            soft_box(k, "team_in", (BACK, 0.05, z - 2.1), (BACK + 0.55, 1.15, z - 0.2), T["cabinet"], WHITE, fine, 0.012,
                     skip="xy", whole=True)
            k.panel("inside", (BACK + 0.05, 1.75, z - 1.15), 1.9, 1.05, (1, 0, 0), R["tools"], st=(0, 0, 0.63, 1))
    if lod < 2:                                          # an island between the two cars
        soft_box(k, "team_in", (-6.4, 0.06, -0.42), (-2.4, 1.02, 0.42), T["main"], WHITE, fine, 0.02, skip="yY")
        k.box("inside", (-6.45, 1.02, -0.46), (-2.35, 1.07, 0.46), R["plain"], (0.78, 0.79, 0.8))
        for s in (1, -1):
            for i in range(2):
                k.panel("inside", (-3.4 - i * 1.5, 0.54, s * 0.425), 1.4, 0.82, (0, 0, s), R["drawers"])
            for i, p in enumerate(("screen_trace", "screen_times", "screen_car")):
                monitor(k, (-3.1 - i * 1.25, 1.62, s * 0.1), 0.72, 0.41, (0, -0.1, s), p, False)
        k.box("prop", (-6.2, 1.36, -0.07), (-2.5, 1.88, 0.07), R["plain"], BLACK)
        for x in (-5.6, -3.1):
            k.box("prop", (x - 0.04, 1.07, -0.04), (x + 0.04, 1.4, 0.04), R["plain"], BLACK, skip="yY")
    # ---- the front: pillars, shutters, the team's board
    for a, b in ((-h, -h + 0.38), (h - 0.38, h)):
        k.box("prop", (-0.5, DEEP, a), (0.0, FASCIA, b), R["plain"], CLAD, skip="y", cut=1.4 if fine else None)
    k.box("prop", (-0.5, DEEP, -0.34), (0.0, FASCIA, 0.34), R["plain"], CLAD, skip="yX")
    soft_box(k, "team", (0.0, 0.1, -0.42), (0.1, DOOR + 0.02, 0.42), T["column"], WHITE, fine, 0.015, skip="x", whole=True)
    k.panel("decal:number_garage", (0.104, 2.72, 0), 0.66, 0.66, (1, 0, 0), FULL)
    k.quad("prop", (0.1, DEEP, h), (0.1, DEEP, -h), (0.1, 0.03, -h), (0.1, 0.03, h), R["plain"], GREY)
    k.panel("prop", (0.35, 0.02, 0), BAY, 0.26, (0, 1, 0), R["drain"], up=(-1, 0, 0))
    for z in (-3.0, 3.0):                                # the rolled-up shutters and their rails
        k.box("prop", (-0.42, DOOR - 0.3, z - 2.6), (-0.3, DOOR + 0.05, z + 2.6), R["slats"], (0.8, 0.81, 0.83), st_all=(0, 0.6, 1, 1))
        if fine:
            k.box("prop", (-0.44, DOOR - 0.36, z - 2.6), (-0.28, DOOR - 0.3, z + 2.6), R["plain"], DARK)
            for s in (-1, 1):
                k.box("prop", (-0.46, 0.03, z + s * 2.6 - 0.04), (-0.26, DOOR, z + s * 2.6 + 0.04), R["plain"], GREY, skip="yY")
    k.box("team", (0.0, DOOR + 0.04, -h), (0.2, FASCIA, h), T["main"], WHITE, skip="xzZX")
    k.panel("team", (0.2, (DOOR + 0.04 + FASCIA) / 2, 0), BAY, FASCIA - DOOR - 0.04, (1, 0, 0), T["fascia"], cut=(6, 1) if fine else (1, 1))
    k.panel("decal:logo_garage", (0.204, (DOOR + 0.04 + FASCIA) / 2, 0), 2.94, 0.98, (1, 0, 0), FULL)
    # ---- the terrace: slab with lights under its edge, glass rail, guests
    k.box("prop", (REAR, FASCIA, -h), (1.75, SLAB, h), R["panel"], PALE, skip="zZx", cut=3.0 if fine else 6.0)
    if lod < 2:
        for z in (-4.5, -1.5, 1.5, 4.5):
            k.panel("lamp", (0.95, FASCIA - 0.004, z), 1.1, 0.12, (0, -1, 0), R["plain"], up=(1, 0, 0))
    k.panel("glass", (1.62, SLAB + 0.55, 0), BAY, 0.98, (1, 0, 0), R["plain"], both=True)
    k.box("prop", (1.585, SLAB + 1.06, -h), (1.655, SLAB + 1.11, h), R["plain"], STEEL, skip="zZ")
    if lod < 2:
        for i in range(8):
            z = -h + 0.75 + i * 1.5
            k.box("prop", (1.64, SLAB - 0.2, z - 0.025), (1.67, SLAB + 1.06, z + 0.025), R["plain"], GREY, skip="yY")
    k.panel("crowd", (1.2, SLAB + 0.915, 0), BAY, 1.83, (1, 0, 0), C["guests_1"])
    if lod < 2:
        k.panel("crowd", (0.3, SLAB + 0.915, 0), BAY, 1.83, (1, 0, 0), C["guests_2"])
    # ---- the floor above: glass with the rooms behind it, columns, the roof
    k.panel("prop", (-1.6, (SLAB + EAVES) / 2, 0), BAY, EAVES - SLAB, (1, 0, 0), R["glazing"], cut=(6, 2) if fine else (1, 1))
    if lod < 2:
        for z in (-h, 0.0):
            k.tube("prop", [(1.25, SLAB, z), (1.25, EAVES + 0.2, z)], 0.085, 8 if fine else 5, R["plain"], PALE, caps=False)
    roof = [(2.7, EAVES + 0.42), (2.7, EAVES + 0.6), (1.2, EAVES + 0.75), (REAR - 0.3, EAVES + 0.75), (REAR - 0.3, EAVES), (-1.6, EAVES)]
    k.sweep("prop", roof, -h, h, R["panel"], np.array([PALE, PALE, (0.6, 0.61, 0.62), CLAD, CLAD, (0.93, 0.93, 0.92)]), closed=True, sharp=20)
    if lod < 2:
        k.box("lamp", (1.9, EAVES + 0.27, -h + 0.4), (2.0, EAVES + 0.31, h - 0.4), R["plain"], skip="Y")
        for z, w in ((-3.4, 2.6), (2.2, 1.8)):           # plant on the roof
            k.box("prop", (-8.5, EAVES + 0.75, z - w / 2), (-6.2, EAVES + 1.9, z + w / 2), R["vent"], (0.9, 0.9, 0.9), skip="y", whole=True)
        k.box("prop", (-11.5, EAVES + 0.75, -4.5), (-4.4, EAVES + 0.95, 4.5), R["plain"], GREY, skip="y")
    k.quad("prop", (REAR, DEEP, -h), (REAR, DEEP, h), (REAR, EAVES, h), (REAR, EAVES, -h), R["panel"], CLAD, cut=(4, 4) if fine else (1, 1))
    k.panel("prop", (REAR - 0.01, 6.9, 0), BAY, 1.5, (-1, 0, 0), R["glazing"], st=(0, 0.1, 1, 0.6))
    k.anchors = {"logo": (0.2, 4.2, 0), "number": (0.1, 2.72, 0)}
    return k


def garage_lights(lod):
    """Bakes the garage's own lamps and the daylight from the doors into its inside."""
    lamps = []
    warm = np.array((1.0, 0.97, 0.92))
    for z in (-3.0, 3.0):
        for dz in (-1.25, 1.25):
            lamps.append(((-3.95, DOOR, z + dz), (2.45, 0, 0), (0, 0, 0.07), (0, -1, 0), warm * 44, (7, 1)))
        for x in (-6.4, -1.5):
            lamps.append(((x, DOOR, z), (0, 0, 1.25), (0.07, 0, 0), (0, -1, 0), warm * 44, (4, 1)))
        lamps.append(((0.0, 1.8, z), (0, 0, 2.5), (0, 1.7, 0), (-1, 0, 0), np.array((0.86, 0.94, 1.05)) * 0.95, (5, 4)))
    return light_up(lod, ("inside",), lamps, 0.24, skip=("crowd", "glass"))


def garage_end(lod):
    """The wall that closes the row."""
    k = Kit(2)
    fine = lod == 0
    k.box("prop", (REAR, DEEP, -0.6), (0.0, EAVES + 0.75, 0.6), R["panel"], CLAD, cut=2.5 if fine else 5)
    k.box("prop", (0.0, DEEP, -0.6), (1.75, SLAB + 1.1, 0.6), R["panel"], PALE, cut=2.5 if fine else 5)
    k.box("prop", (REAR - 0.3, EAVES + 0.55, -0.66), (2.7, EAVES + 0.82, 0.66), R["plain"], PALE, 0.03 if fine else 0)
    for s in (-1, 1):
        if fine:
            for i in range(5):
                k.box("prop", (-11.5 + i * 2.2, 5.6, s * 0.6 - 0.03), (-11.1 + i * 2.2, 7.7, s * 0.6 + 0.03), R["plain"], DARK)
        k.panel("prop", (0.9, 2.4, s * 0.606), 1.2, 1.2, (0, 0, s), R["exit_sign"])
    return k


def pitwall(lod):
    """4 m of pit wall: concrete with boards on the track side, a step for the team, mesh on top."""
    k = Kit(3)
    fine = lod == 0
    shape = [(0.0, DEEP), (0.0, 1.02), (-0.04, 1.08), (-0.38, 1.08), (-0.42, 1.02), (-0.42, DEEP)]
    k.sweep("concrete", shape, -2, 2, METRES, (0.98, 0.98, 0.98), sharp=50, metres=True, along_cut=2 if fine else 1)
    for z, name in ((-1.0, "ad_3"), (1.0, "ad_1")):
        k.panel("prop", (-0.424, 0.6, z), 1.94, 0.425, (-1, 0, 0), R[name])
    k.box("prop", (0.0, DEEP, -2), (0.68, 0.3, 2), R["chequer"], STEEL, skip="zZyx", tints={"X": GREY})
    k.panel("prop", (0.684, 0.25, 0), 4.0, 0.08, (1, 0, 0), R["hazard"])
    if lod < 2:
        for z in (-1.97, 0.0, 1.97):
            k.box("prop", (-0.25, 1.05, z - 0.03), (-0.19, 2.72, z + 0.03), R["metal"], STEEL, skip="y")
        for y in (1.2, 1.95, 2.69):
            k.box("prop", (-0.24, y - 0.025, -2), (-0.2, y + 0.025, 2), R["metal"], STEEL, skip="zZ")
        if fine:                                         # brackets and a cable tray
            for z in (-1.2, 1.1):
                k.bar("prop", (-0.2, 1.08, z), (-0.2, 1.95, z + 0.6), 0.03, 0.03, R["metal"], STEEL, caps=False)
            k.box("prop", (0.0, 0.72, -2), (0.06, 0.82, 2), R["plain"], GREY, skip="zZx")
    k.panel("fence", (-0.22, 1.94, 0), 4.0, 1.5, (1, 0, 0), METRES, st=(0, 0, 4.0, 1.5))
    return k


STAND = 6.4


def pitstand(lod):
    """A team's post on the pit wall: desk, two rows of screens, stools and a roof in team colours."""
    k = Kit(4)
    fine, h = lod == 0, STAND / 2
    k.box("prop", (0.02, -0.4, -h), (1.95, 0.34, h), R["chequer"], STEEL, skip="y", tints={"X": DARK, "z": DARK, "Z": DARK})
    side = [(0.02, 0.34), (0.62, 0.34), (0.72, 1.2), (0.98, 1.45), (0.82, 1.75), (0.98, 2.3), (1.62, 2.72), (1.6, 2.92), (0.7, 3.12), (0.02, 3.02)]
    for s in (-1, 1):
        z = s * h
        k.sweep("prop", side, z - 0.04, z + 0.04, R["plain"], PALE, closed=True, sharp=50)
        for f, o in ((1, 0.042), (-1, -0.042)):
            k.plate("team", [(x, y, z + o) for x, y in side], (0, 0, f), T["stand_side"], st=(0, 0, 1, 1) if f > 0 else (1, 0, 0, 1))
        k.panel("decal:logo_garage", (0.36, 0.78, s * (h + 0.046)), 0.6, 0.2, (0, 0, s), FULL)
    # roof: a curved skin, dark inside
    n = 7 if fine else 4
    a = np.linspace(0, 1, n)
    x, y = -0.3 + 2.45 * a, 3.0 + 0.24 * np.sin(np.pi * (0.12 + 0.8 * a)) - 0.1 * a
    k.sweep("team", list(zip(x, y + 0.05))[::-1], -h - 0.15, h + 0.15, T["stand_band"], sharp=60)
    k.sweep("prop", list(zip(x, y)), -h - 0.15, h + 0.15, R["plain"], DARK, sharp=60)
    k.box("team", (x[-1] - 0.03, y[-1] - 0.22, -h - 0.15), (x[-1] + 0.01, y[-1] + 0.05, h + 0.15), T["main"], WHITE, 0.01 if fine else 0)
    k.panel("decal:logo_garage", (x[-1] + 0.014, y[-1] - 0.09, 0), 0.72, 0.24, (1, 0, 0), FULL)
    # desk, back panel, screens
    k.box("team", (0.04, 0.34, -h + 0.04), (0.5, 1.16, h - 0.04), T["second"], WHITE, 0, skip="xyYzZ")
    k.box("prop", (0.04, 1.16, -h + 0.04), (0.86, 1.21, h - 0.04), R["plain"], (0.8, 0.81, 0.82), 0.012 if fine else 0, skip="xzZ")
    k.quad("prop", (0.06, 1.2, h - 0.05), (0.06, 1.2, -h + 0.05), (0.06, 2.98, -h + 0.05), (0.06, 2.98, h - 0.05), R["plain"], DARK)
    k.quad("team", (0.015, 0.34, -h), (0.015, 0.34, h), (0.015, 3.0, h), (0.015, 3.0, -h), T["stand_side"], st=(0, 0, 1, 1))
    names = ["screen_times", "screen_trace", "screen_map", "screen_car", "screen_times", "screen_trace"]
    for i in range(8):
        z = -h + 0.44 + i * (STAND - 0.88) / 7
        monitor(k, (0.36, 1.5, z), 0.68, 0.4, (1, 0.22, 0), names[(i * 5) % 6], fine)
        monitor(k, (0.42, 2.42, z), 0.68, 0.4, (1, -0.3, 0), names[(i * 5 + 2) % 6], fine)
    k.box("prop", (0.1, 2.12, -h + 0.05), (0.34, 2.17, h - 0.05), R["plain"], BLACK, skip="zZ")
    k.box("lamp", (1.0, y[n // 2] - 0.04, -h + 0.3), (1.06, y[n // 2] - 0.02, h - 0.3), R["plain"], skip="Y")
    if lod < 2:
        for i in range(6):                               # stools on bent stems
            z = -h + 0.72 + i * (STAND - 1.44) / 5
            stem = [(1.38, 0.35, z), (1.4, 0.62, z), (1.3, 0.86, z), (1.28, 1.02, z)]
            k.tube("prop", stem, 0.028, 6 if fine else 3, R["metal"], STEEL, caps=False)
            k.box("prop", (1.1, 1.02, z - 0.19), (1.46, 1.09, z + 0.19), R["plain"], BLACK, 0.025 if fine else 0)
            if fine:
                k.box("prop", (1.18, 0.34, z - 0.18), (1.56, 0.365, z + 0.18), R["plain"], DARK)
                k.box("prop", (1.43, 1.1, z - 0.17), (1.48, 1.3, z + 0.17), R["plain"], BLACK, 0.015)
    for i, kind in ((0, "desk"), (1, "lean"), (3, "desk"), (4, "fold")):      # engineers; two stools are free
        if lod < 2:
            engineer(k, lod, (1.3, 0.34 + 0.75 - 0.44, -h + 0.72 + i * (STAND - 1.44) / 5), 180, i, kind)
    for z in (-2.2, 2.4):
        k.rod("prop", (0.3, 3.1, z), (0.3, 4.3, z), 0.012, 4, R["plain"], DARK)
    return k


def pitbox(lod):
    """The paint on the ground: the car's place, stop marks, the crew's spots and the lane's edge."""
    k = Kit(5)
    white, yellow = (0.95, 0.95, 0.93), (0.98, 0.76, 0.1)

    def mark(x0, z0, x1, z1, tint, material="marks", reg=None, y=0.012, st=None):
        """Paint from one corner to the other; the picture's top is towards +z."""
        x0, x1, z0, z1 = min(x0, x1), max(x0, x1), min(z0, z1), max(z0, z1)
        reg = reg or C["worn"]
        k.quad(material, (x1, y, z0), (x0, y, z0), (x0, y, z1), (x1, y, z1), reg, tint, st or reg.piece(x1 - x0, z1 - z0, k.rng))

    # rubber: where the cars turn in, stop and pull away
    k.quad("marks", (1.55, 0.008, 6), (1.55, 0.008, -6), (-1.55, 0.008, -6), (-1.55, 0.008, 6), C["rubber"])
    # the edge of the fast lane: white, colour, white
    k.quad("marks", (LINE + 0.4, 0.01, 6), (LINE + 0.4, 0.01, -6), (LINE - 0.08, 0.01, -6), (LINE - 0.08, 0.01, 6), C["lane_band"])
    # the team's strip of colour along the garage, and the car's box
    k.quad("ground_paint", (GARAGE + 0.55, 0.01, -6), (GARAGE + 0.55, 0.01, 6), (GARAGE + 1.15, 0.01, 6), (GARAGE + 1.15, 0.01, -6), T["box_band"], st=(0, 1, 1, 0))
    for x in (-1.42, 1.42):
        mark(x - 0.05, -3.55, x + 0.05, 3.6, yellow, y=0.014)
    for z in (-3.55, 3.55):
        mark(-1.42, z - 0.05, 1.42, z + 0.05, yellow, y=0.014)
    for i in range(6):                                   # the line the driver steers along
        mark(-0.06, -5.9 + i * 0.62, 0.06, -5.5 + i * 0.62, white)
    for z, w in ((1.8, 0.31), (-1.8, 0.4)):              # where the four tyres stop
        for s in (-1, 1):
            x = s * 0.8
            mark(x - w / 2 - 0.1, z + 0.4, x + w / 2 + 0.1, z + 0.48, white)
            for e in (-1, 1):
                mark(x + e * (w / 2 + 0.07) - 0.035, z - 0.25, x + e * (w / 2 + 0.07) + 0.035, z + 0.4, white)
        x = -1.95                                        # where the gun lies
        k.panel("ground_paint", (x, 0.012, z), 0.42, 0.42, (0, 1, 0), T["second"], up=(0, 0, 1))
    mark(-0.5, 3.15, 0.5, 3.23, white)                   # the nose
    return k


def wheel(k, M, wide=0.34, lod=0, r=0.36):
    """A tyre on its rim, its axle along the matrix's y."""
    n = (18, 10, 7)[lod]
    w = wide / 2
    side = [(r - 0.075, -w), (r - 0.03, -w + 0.012), (r - 0.006, -w + 0.045), (r, 0.0), (r - 0.006, w - 0.045), (r - 0.03, w - 0.012), (r - 0.075, w)]
    k.lathe("prop", side if lod == 0 else [(r - 0.04, -w), (r, -w + 0.05), (r, w - 0.05), (r - 0.04, w)], n, R["tread"], WHITE, M, sharp=60)
    edge = r - (0.075 if lod == 0 else 0.04)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)

    def face(material, rings, D, reg):                   # rings: (radius, height), from outside to inside
        P = np.array([(q * np.sin(b), y, q * np.cos(b)) for q, y in rings for b in a]) @ D[:3, :3].T + D[:3, 3]
        st = [0.49 * min(q / edge, 1) for q, _ in rings]
        UV = np.array([(0.5 + t * np.sin(b), 0.5 + t * np.cos(b)) for t in st for b in a])
        I = np.array([t for j in range(len(rings) - 1) for i in range(n)
                      for t in ((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n), (j * n + i, (j + 1) * n + (i + 1) % n, (j + 1) * n + i))])
        t = P[I[0]]
        if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), D[:3, 1]) < 0:
            I = I[:, ::-1]
        k.add(material, P, np.broadcast_to(D[:3, 1], P.shape), reg.uv(UV), I)

    for s in (1, -1):
        D = M @ (np.eye(4) if s > 0 else matrix(roll=180))
        deep = [(0.235, w - 0.05), (0.001, w - 0.075)] if lod == 0 else [(0.001, w - 0.03)]
        face("prop", [(edge, w), (0.245, w - 0.004)] + deep, D, R["sidewall"])
        if lod < 2:
            face("compound", [(edge - 0.004, w + 0.0025), (edge - 0.026, w + 0.0025)], D, R["plain"])


def pitgantry(lod):
    """Two booms on wheeled posts with the air lines for the guns, and the light the driver waits for."""
    k = Kit(6)
    fine = lod == 0
    n = 10 if fine else 6
    post = GARAGE + 0.75
    for z, out in ((-1.95, 1.75), (2.0, 1.95)):
        k.tube("team", [(post, 0.2, z), (post, 2.9, z)], 0.115, n, T["main"], caps=False)
        bend = [(post, 2.9, z), (post + 0.04, 3.06, z), (post + 0.15, 3.15, z), (post + 0.35, 3.18, z)]
        k.tube("team", bend if fine else [bend[0], bend[3]], 0.11, n, T["main"], caps=False)
        k.tube("team", [(post + 0.35, 3.18, z), (out - 0.5, 3.26, z)], [0.1, 0.075], n, T["bare"], caps=False)
        k.tube("team", [(out - 0.5, 3.26, z), (out, 3.27, z)], [0.077, 0.075], n, T["accent"])
        k.box("prop", (post - 0.3, 0.1, z - 0.36), (post + 0.35, 0.2, z + 0.36), R["plain"], DARK, 0.015 if fine else 0)
        if fine:
            for dz in (-0.3, 0.3):
                for x in (post - 0.22, post + 0.27):
                    k.tube("prop", [(x, 0.07, z + dz - 0.025), (x, 0.07, z + dz + 0.025)], 0.07, 8, R["plain"], BLACK)
        if lod < 2:
            for dz in (-0.2, 0.2):                       # air bottles
                k.lathe("prop", [(0.085, 0.2), (0.09, 1.35), (0.06, 1.46), (0.025, 1.5), (0.025, 1.6), (0, 1.6)], 8 if fine else 5,
                        R["plain"], (0.2, 0.2, 0.21), matrix((post - 0.18, 0, z + dz)), sharp=80)
        if lod == 2:
            continue
        # hoses in loops from the boom to each side of the car
        for x, drop in ((-1.55, 1.15), (1.5, 1.05)):
            reel = (x * 0.82, 3.22, z)
            t = np.linspace(0, 1, 12 if fine else 6)
            along = np.stack([post + 0.15 + (reel[0] - post - 0.15) * t, 3.16 - 0.42 * np.sin(np.pi * t) ** 1.2 * (1 + 0.15 * np.sin(5 * np.pi * t)),
                              np.full_like(t, z + 0.06)], 1)
            k.tube("prop", along, 0.016, 4 if fine else 3, R["plain"], (0.85, 0.63, 0.1) if x < 0 else BLACK, caps=False)
            a = np.linspace(0, 1, 9 if fine else 5)
            down = np.stack([reel[0] + (x - reel[0]) * a, reel[1] - (reel[1] - drop) * a, z + 0.05 + 0.22 * np.sin(np.pi * a)], 1)
            k.tube("prop", down, 0.018, 4 if fine else 3, R["plain"], BLACK, caps=False)
            k.box("prop", (reel[0] - 0.06, 3.0, z - 0.05), (reel[0] + 0.06, 3.2, z + 0.05), R["plain"], DARK)
    k.bar("prop", (1.1, 3.24, -1.95), (1.1, 3.27, 2.0), 0.05, 0.05, R["plain"], BLACK)
    # the driver's light, hung ahead of the nose
    if lod < 2:
        k.bar("team", (0.0, 3.22, 2.0), (0.0, 3.2, 3.5), 0.05, 0.05, T["bare"])
    k.rod("prop", (0.0, 2.35, 3.5), (0.0, 3.2, 3.5), 0.02, 5, R["plain"], BLACK)
    soft_box(k, "prop", (-0.16, 1.72, 3.44), (0.16, 2.36, 3.56), R["plain"], BLACK, fine, 0.02)
    k.panel("signal_red", (0, 2.2, 3.437), 0.22, 0.22, (0, 0, -1), R["plain"])
    k.panel("signal_green", (0, 1.88, 3.437), 0.22, 0.22, (0, 0, -1), R["plain"])
    k.anchors = {"light": (0, 2.04, 3.44)}
    return k


def pitlight(lod):
    """The light at the lane's exit, with hoods and a blue lamp."""
    k = Kit(7)
    n = 12 if lod == 0 else 7
    k.tube("prop", [(0, -0.6, 0), (0, 3.2, 0)], 0.055, n, R["metal"], STEEL)
    k.box("prop", (-0.2, -0.6, -0.2), (0.2, 0.08, 0.2), R["plain"], GREY, 0.02 if lod == 0 else 0)
    k.box("prop", (0.03, 1.95, -0.2), (0.16, 2.95, 0.2), R["plain"], BLACK, 0.02 if lod == 0 else 0)
    k.box("prop", (-0.01, 1.85, -0.28), (0.03, 3.05, 0.28), R["plain"], PALE)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for y, name in ((2.7, "exit_red"), (2.22, "exit_green")):
        ring = [(0.163, y + 0.14 * np.cos(t), -0.14 * np.sin(t)) for t in a]
        k.plate(name, ring, (1, 0, 0), R["plain"])
        hood = np.linspace(-1.75, 1.75, 8 if lod == 0 else 4)
        P = [(x, y + 0.16 * np.cos(t), -0.16 * np.sin(t)) for x in (0.16, 0.36) for t in hood]
        m = len(hood)
        I = [t for i in range(m - 1) for t in ((i, i + 1, i + 1 + m), (i, i + 1 + m, i + m))]
        N = [(0, np.cos(t), -np.sin(t)) for _ in range(2) for t in hood]
        at = R["plain"].uv(np.full((2 * m, 2), 0.5))
        k.add("prop", P, N, at, I, BLACK)
        k.add("prop", P, -np.array(N), at, np.array(I)[:, ::-1], BLACK)
    k.lathe("exit_blue", [(0.07, 3.2), (0.075, 3.26), (0.06, 3.36), (0.0, 3.39)], n, R["plain"])
    return k


def pitsign(lod):
    """The 80 sign where the limit starts."""
    k = Kit(8)
    n = 20 if lod == 0 else 10
    for z in (-0.3, 0.3):
        k.tube("prop", [(-0.05, -0.6, z), (-0.05, 3.0, z)], 0.03, 7 if lod == 0 else 4, R["metal"], STEEL)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([np.zeros(n), 2.5 + 0.48 * np.cos(a), -0.48 * np.sin(a)], 1)
    st = np.stack([0.5 + 0.5 * np.sin(a), 0.5 - 0.5 * np.cos(a)], 1)
    k.add("prop", ring, np.tile([1.0, 0, 0], (n, 1)), R["sign_80"].uv(st), [(0, i + 1, i) for i in range(1, n - 1)])
    k.add("prop", ring - [0.02, 0, 0], np.tile([-1.0, 0, 0], (n, 1)), R["plain"].uv(st), [(0, i, i + 1) for i in range(1, n - 1)], GREY)
    k.box("prop", (-0.02, 1.48, -0.55), (0.0, 1.92, 0.55), R["plain"], GREY)
    k.panel("prop", (0.004, 1.7, 0), 1.1, 0.44, (1, 0, 0), R["pit_lane"])
    return k


def tyrerack(lod):
    """The next set, standing on its trolley."""
    k = Kit(9)
    fine = lod == 0
    k.box("prop", (-0.42, 0.14, -0.95), (0.42, 0.2, 0.95), R["plain"], DARK, 0.012 if fine else 0)
    if fine:
        for x in (-0.34, 0.34):
            for z in (-0.8, 0.8):
                k.tube("prop", [(x, 0.07, z - 0.025), (x, 0.07, z + 0.025)], 0.07, 8, R["plain"], BLACK)
    for x in (-0.3, 0.3):
        k.bar("prop", (x, 0.2, -0.92), (x, 1.2, -0.92), 0.035, 0.035, R["metal"], STEEL)
    k.bar("prop", (-0.3, 1.18, -0.92), (0.3, 1.18, -0.92), 0.035, 0.035, R["metal"], STEEL)
    for i, z in enumerate((-0.5, 0.26)):                 # upright, two and two
        for x in (-0.21, 0.21):
            wheel(k, matrix((x, 0.56, z)) @ matrix(tilt=-90), 0.31 if i else 0.4, lod)
    return k


def trolley(lod):
    """A tool trolley with a screen."""
    k = Kit(10)
    fine = lod == 0
    k.box("team", (-0.32, 0.14, -0.72), (0.32, 1.0, 0.72), T["main"], WHITE, 0.02 if fine else 0)
    for s in (1, -1):
        k.panel("prop", (s * 0.323, 0.56, 0), 1.36, 0.78, (s, 0, 0), R["drawers"])
    k.box("prop", (-0.35, 1.0, -0.75), (0.35, 1.045, 0.75), R["plain"], (0.3, 0.3, 0.31), 0.01 if fine else 0)
    for x in (-0.24, 0.24):
        for z in (-0.58, 0.58):
            k.tube("prop", [(x, 0.075, z - 0.025), (x, 0.075, z + 0.025)], 0.075, 9 if fine else 5, R["plain"], BLACK)
    k.rod("prop", (0.0, 1.04, -0.4), (0.0, 1.45, -0.4), 0.02, 5, R["plain"], BLACK)
    monitor(k, (0.04, 1.62, -0.4), 0.56, 0.33, (1, 0.05, 0), "screen_trace", lod < 2)
    if fine:
        k.lathe("prop", [(0.0, 1.05), (0.06, 1.05), (0.06, 1.28), (0.02, 1.32), (0, 1.32)], 8, R["plain"], (0.75, 0.1, 0.08), matrix((0.05, 0, 0.15)))
        k.box("prop", (-0.15, 1.045, 0.3), (0.15, 1.13, 0.62), R["plain"], (0.85, 0.66, 0.12), 0.01)
        k.tube("prop", [(0.3, 0.9, -0.74), (0.3, 0.9, -0.82), (-0.3, 0.9, -0.82), (-0.3, 0.9, -0.74)], 0.014, 5, R["metal"], STEEL)
    return k


def tower(lod):
    """Race control: a slim block with a glass top floor and the running order on its side."""
    k = Kit(11)
    fine = lod == 0
    k.box("prop", (-11, DEEP, -5.5), (0, 21, 5.5), R["panel"], PALE, cut=3 if fine else 12)
    for y in (1.0, 4.9, 8.8, 12.7):
        for s in (1, -1):
            k.panel("prop", (0.03 if s > 0 else -11.03, y + 1.9, -1.6), 7.0, 2.3, (s, 0, 0), R["glazing"], st=(0, 0, 0.58, 0.8))
            k.panel("prop", (-5.5, y + 1.9, s * 5.53), 9.0, 2.3, (0, 0, s), R["glazing"], st=(0.1, 0, 0.85, 0.8))
        if fine:
            k.box("prop", (-11.1, y + 3.2, -5.6), (0.1, y + 3.35, 5.6), R["plain"], GREY)
    # the control room: glass all round, wider than the rest
    k.box("prop", (-12, 17.0, -6.6), (1.4, 17.5, 6.6), R["plain"], PALE, 0.03 if fine else 0)
    for s in (1, -1):
        k.panel("prop", (1.0 if s > 0 else -11.6, 19.0, 0), 12.4, 3.0, (s, 0, 0), R["glazing"])
        k.panel("prop", (-5.3, 19.0, s * 6.2), 12.6, 3.0, (0, 0, s), R["glazing"])
    k.box("prop", (-12.6, 20.5, -7.2), (2.2, 20.95, 7.2), R["panel"], PALE, 0.04 if fine else 0)
    k.box("prop", (-9, 20.95, -3), (-3, 22.4, 3), R["vent"], WHITE, skip="y", whole=True)
    for x, z, t in ((-2, 4, 4.5), (-4, -4.5, 6.5), (-10, 3.5, 3.5)):
        k.rod("prop", (x, 20.9, z), (x, 20.9 + t, z), 0.05, 5, R["metal"], STEEL)
    k.box("prop", (0.0, 5.6, 2.35), (0.22, 16.2, 5.15), R["plain"], BLACK)
    k.panel("screen", (0.225, 10.9, 3.75), 2.6, 10.4, (1, 0, 0), R["tower_board"])
    k.panel("prop", (1.42, 17.25, 0), 9.0, 0.42, (1, 0, 0), R["race_control"])
    return k


PITS = {                          # name: (build, lods, length, shade, after)
    "garage": (garage, 3, BAY, dict(reach=2.6, rays=48), garage_lights), "garage_end": (garage_end, 2, None, {}),
    "pitwall": (pitwall, 3, 4.0, {}), "pitstand": (pitstand, 3, None, dict(reach=1.6)),
    "pitbox": (pitbox, 1, BAY, None), "pitgantry": (pitgantry, 3, None, dict(reach=1.0)),
    "pitlight": (pitlight, 2, None, {}), "pitsign": (pitsign, 2, None, {}),
    "tyrerack": (tyrerack, 3, None, dict(reach=0.8)), "trolley": (trolley, 3, None, dict(reach=0.8)), "tower": (tower, 2, None, {}),
}
