"""Builds the car of the track view: f1sim/assets/car.tkm and its pictures.

    blender --background --factory-startup --python tools/blender/car.py

An original, generic Formula 1 car of the 2022 to 2025 rules: nobody's livery, logos or exact
shape. Sizes follow the rules of those years: 3.6 m between the axles, 2 m wide, 0.72 m tyres.

Space: metres, x to the car's left, y up from the ground, z forward; the middle of the
wheelbase is z = 0, so the hubs are at z = 1.8 and -1.8. The left half is made, then mirrored.
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import car_paint as cp  # noqa: E402
import forms as fm  # noqa: E402
import tkm  # noqa: E402
from forms import Sheet, join, skin, smooth, table, unit  # noqa: E402

FRONT, REAR = 1.8, -1.8                             # the axles, along z
TYRE = 0.36                                         # radius
HUB = {"front": (0.8475, TYRE, FRONT), "rear": (0.7975, TYRE, REAR)}


class Level:
    """How finely to build. tol: metres the mesh may differ from the true shape; bend: how much
    it may turn between two edges (radians); small: whether to build the small parts; far: only
    what still shows when the car is a few dozen dots long."""

    def __init__(self, tol, bend, small=False, far=False):
        self.tol, self.bend, self.small, self.far = tol, bend, small, far

    def rough(self, k):
        return Level(self.tol * k, min(self.bend * k ** .5, 2.5), self.small, self.far)


LEVELS = [Level(0.0010, 0.46, small=True), Level(0.009, 1.2), Level(0.040, 2.4, far=True)]
# parts that may be coarser than the painted skins: their faults are small, or in the dark
ROUGH = {"driver": 2.2, "front_uprights": 2.4, "rear_uprights": 2.8, "suspension": 2.2, "floor": 2.8, "rear_wing": 1.6, "cockpit": 1.6, "steering": 1, "tail": 2, "halo": .6, "long_body": 1.25, "sidepods": 1.2,
         "airbox": 1.6, "mirrors": 1.4, "small_parts": 1.5}


def ribbon(points, width, along=(0, 0, 1)):
    """A flat strip with two sides, for bars that are far away."""
    P, w = np.asarray(points, float), unit(along) * width / 2
    rows = np.stack([P - w, P + w], 1)
    n = np.broadcast_to(unit(np.cross(P[-1] - P[0], w)), rows.shape)
    one = Sheet(rows, n, n).mesh(rows=np.arange(len(P)), cols=np.array([0, 1]))
    return join([one, one.inside_out()])


class Pile:
    """The parts of one mesh: (material, Mesh, tint, name of the paint chart or None)."""

    def __init__(self):
        self.parts = []

    def add(self, material, mesh, tint=(1, 1, 1), chart=None, both=False):
        """chart: a name for parts that share the painted pictures. both: also on the right."""
        for m in ([mesh, mesh.mirrored()] if both else [mesh]):
            if len(m.F):
                self.parts.append((material, m, tint, chart))


# ---- the long body: nose, tub, engine cover

# Cross-sections along the car, each a row of 15 points from the middle of the top (0) to the
# middle of the bottom (14). From the shoulder (5) down, the tub and the engine cover share
# their points, so they meet without a step. The tables below are [z, x, y] or [z, y].
STATIONS = [2.960, 2.958, 2.945, 2.90, 2.80, 2.62, 2.40, 2.18, 1.96, 1.76, 1.56, 1.36, 1.16, 0.98, 0.80, 0.62, 0.46,
            0.30, 0.14, 0.0, -0.12, -0.25, -0.40, -0.58, -0.78, -0.98, -1.18, -1.38, -1.58, -1.78, -1.95, -2.06]
COVER = STATIONS.index(0.0)                         # where the engine cover starts

CORNER = [[2.958, 0.070, 0.208], [2.90, 0.078, 0.252], [2.80, 0.086, 0.302], [2.62, 0.097, 0.364], [2.40, 0.111, 0.423],
          [2.18, 0.127, 0.478], [1.96, 0.145, 0.528], [1.76, 0.163, 0.567], [1.56, 0.184, 0.599], [1.36, 0.207, 0.622],
          [1.16, 0.230, 0.639], [0.98, 0.254, 0.652], [0.80, 0.278, 0.666], [0.62, 0.297, 0.681], [0.46, 0.309, 0.697],
          [0.30, 0.317, 0.714], [0.14, 0.321, 0.730], [0.0, 0.321, 0.738], [-0.25, 0.300, 0.714], [-0.58, 0.268, 0.684],
          [-0.98, 0.222, 0.638], [-1.38, 0.172, 0.582], [-1.78, 0.126, 0.526], [-2.06, 0.092, 0.494]]
FLANK = [[2.958, 0.066, 0.193], [2.80, 0.082, 0.243], [2.40, 0.104, 0.330], [1.96, 0.130, 0.410], [1.56, 0.158, 0.440], [1.16, 0.200, 0.440],
         [0.80, 0.250, 0.40], [0.46, 0.290, 0.40], [0.14, 0.295, 0.45], [-0.25, 0.272, 0.50], [-0.58, 0.236, 0.47], [-0.98, 0.196, 0.43],
         [-1.38, 0.154, 0.40], [-1.78, 0.114, 0.385], [-2.06, 0.084, 0.385]]
KEEL = [[2.958, 0.062, 0.180], [2.90, 0.070, 0.176], [2.80, 0.074, 0.180], [2.62, 0.081, 0.206], [2.40, 0.090, 0.246], [2.18, 0.099, 0.280],
        [1.96, 0.109, 0.300], [1.76, 0.120, 0.308], [1.56, 0.130, 0.306], [1.36, 0.146, 0.296], [1.16, 0.168, 0.270], [0.98, 0.196, 0.230],
        [0.80, 0.226, 0.180], [0.62, 0.250, 0.130], [0.46, 0.265, 0.100], [0.14, 0.275, 0.085], [-0.58, 0.225, 0.085], [-0.98, 0.176, 0.10],
        [-1.38, 0.132, 0.15], [-1.78, 0.092, 0.24], [-2.06, 0.064, 0.315]]
TOP = [[2.958, 0.228], [2.90, 0.276], [2.80, 0.326], [2.62, 0.386], [2.40, 0.443], [2.18, 0.497], [1.96, 0.546], [1.76, 0.585], [1.56, 0.617],
       [1.36, 0.640], [1.16, 0.657], [0.98, 0.670], [0.80, 0.685], [0.62, 0.705], [0.46, 0.725], [0.30, 0.748], [0.14, 0.776], [0.0, 0.806], [-0.25, 0.86]]
RIDGE = [[0.0, 0.958], [-0.12, 0.962], [-0.25, 0.958], [-0.40, 0.944], [-0.58, 0.918], [-0.78, 0.882], [-0.98, 0.842], [-1.18, 0.798], [-1.38, 0.750],
         [-1.58, 0.698], [-1.78, 0.638], [-1.95, 0.585], [-2.06, 0.555]]


def _body_row(z, size, cover):
    """The 15 points of one cross-section. size shrinks it towards its middle, for the nose tip."""
    (cx, cy), (fx, fy), (kx, ky) = table(CORNER, z), table(FLANK, z), table(KEEL, z)
    lift = 0.012 + 0.012 * smooth(0.6, 0.0, z)
    side = [(0.80 * cx, cy + lift), (0.94 * cx, cy + 0.6 * lift), (1.015 * cx, cy - 0.002), (1.03 * cx, cy - 0.032),
            (cx + 0.40 * (fx - cx), cy + 0.45 * (fy - cy)), (fx, fy), (fx + 0.6 * (kx - fx), fy + 0.6 * (ky - fy)),
            (kx, ky + 0.010), (0.62 * kx, ky - 0.004), (0, ky - 0.008)]
    if cover:
        (ridge,) = table(RIDGE, z)
        fin = float(smooth(-0.12, -0.95, z))        # round over the air intake, a thin fin further back
        near, wide = 0.058 + (0.008 - 0.058) * fin, 0.114 + (0.026 - 0.114) * fin
        tall, out = ridge - cy - lift, 0.80 * cx - wide
        top = [(0, ridge), (near, ridge - 0.002), (wide, ridge - 0.036 - 0.030 * fin), (wide + 0.14 * out, ridge - 0.46 * tall),
               (wide + 0.46 * out, ridge - 0.76 * tall)]
    else:
        (t,) = table(TOP, z)
        drop = cy + lift - t
        top = [(f * cx, t + drop * g) for f, g in ((0, 0), (0.18, 0.02), (0.36, 0.10), (0.52, 0.28), (0.67, 0.62))]
    row = np.array([(x, y, z) for x, y in top + side])
    middle = np.array([0, (row[0, 1] + row[-1, 1]) / 2, z])
    return middle + (row - middle) * [size, size, 1]


def body_net(cover):
    tip = {0: 0.0, 1: 0.45, 2: 0.80, 3: 0.97}
    return np.array([_body_row(z, tip.get(k, 1.0), cover and z <= 0) for k, z in enumerate(STATIONS)])


class Body:
    """The long body as fine sheets, for the parts that must sit on it."""

    def __init__(self):
        up = fm.outward(0, lambda z: table([[r[0], r[2]] for r in FLANK], z)[..., 0])
        ends = ("open", ("mirror", "mirror"))
        self.tub = skin(body_net(False), 10, 10, ends, up, u=(0, COVER))
        self.deck = skin(body_net(False), 10, 10, ends, up, u=(COVER, COVER + 2), v=(0, 6.5))
        self.cover = skin(body_net(True), 10, 10, ends, up, u=(COVER, len(STATIONS) - 1))
        tub, cover = self.tub.P, self.cover.P[1:]
        self.rows = np.concatenate([tub, cover])[:, 65:125]             # the side, from the shoulder down
        self.z = self.rows[:, 0, 2]
        self.pod = pod_net(self)
        self.floor_sheet = floor_sheet()
        self.floor_mesh = self.floor_sheet.mesh(0.002, 0.6)

    def side(self, z, y):
        """x of the body's side at z and height y."""
        z, y = np.broadcast_arrays(np.asarray(z, float), np.asarray(y, float))
        out = np.zeros(z.shape)
        for k in np.ndindex(z.shape):
            i = int(np.clip(np.searchsorted(-self.z, -z[k]) - 1, 0, len(self.z) - 2))
            t = np.clip((self.z[i] - z[k]) / max(self.z[i] - self.z[i + 1], 1e-9), 0, 1)
            row = self.rows[i] * (1 - t) + self.rows[i + 1] * t
            out[k] = np.interp(-y[k], -row[:, 1], row[:, 0])
        return out


# the cockpit's opening from above: [z, half width]
OPENING = [[0.93, 0.0], [0.925, 0.055], [0.90, 0.115], [0.85, 0.168], [0.76, 0.212], [0.62, 0.240], [0.46, 0.252], [0.30, 0.250], [0.18, 0.226],
           [0.11, 0.180], [0.075, 0.115], [0.062, 0.055], [0.06, 0.0]]


def opening_line(count=160):
    """The left half of the opening's edge, front to back, as [x, z]."""
    P = fm.through([(w, 0, z) for z, w in OPENING], 400)[0]
    P = fm.even(P, count)
    P[0, 0] = P[-1, 0] = 0
    return P[:, [0, 2]]


def in_opening(P):
    """Over 0 outside the cockpit's opening, under 0 inside: a distance seen from above."""
    line = opening_line()
    x, z = np.abs(P[:, 0]), P[:, 2]
    a, b = line[:-1], line[1:]
    p = np.stack([x, z], 1)[:, None]
    t = np.clip(np.sum((p - a) * (b - a), -1) / np.maximum(np.sum((b - a) ** 2, -1), 1e-12), 0, 1)
    far = np.linalg.norm(p - a - t[..., None] * (b - a), axis=-1).min(1)
    edge = np.interp(-z, -line[:, 1], line[:, 0], left=-1, right=-1)
    return np.where(x < edge, -far, far)


def long_body(pile, level, body):
    flat = dict(tol=level.tol, bend=level.bend, flat_uv=True)
    tub = body.tub.mesh(**flat).cut(in_opening)
    pile.add("paint", tub, chart="tub", both=True)
    deck = body.deck.mesh(**flat).cut(in_opening).cut(lambda P: P[:, 2] + .09)
    deck.P[:, 1] -= .05 * smooth(-.002, -.09, deck.P[:, 2])         # dives under the engine cover
    pile.add("paint", deck, chart="deck", both=True)
    pile.add("paint", body.cover.mesh(**flat), chart="cover", both=True)


# ---- sidepods

# points from where the pod leaves the body (0) over its top, round its side and back under (13)
POD_LIP = [(0.300, 0.636, 0.868), (0.365, 0.638, 0.866), (0.465, 0.634, 0.856), (0.575, 0.622, 0.836), (0.660, 0.598, 0.802), (0.700, 0.548, 0.772),
           (0.694, 0.484, 0.776), (0.645, 0.430, 0.800), (0.545, 0.404, 0.830), (0.425, 0.398, 0.850), (0.330, 0.398, 0.862), (0.240, 0.398, 0.868)]
POD = [  # z, then x and y of points 2 to 13
    (0.74, [(0, .632), (.37, .634), (.475, .631), (.590, .618), (.682, .590), (.724, .528), (.718, .456), (.668, .392), (.570, .356), (.455, .342), (.350, .335), (.24, .335)]),
    (0.56, [(0, .622), (.385, .622), (.490, .620), (.608, .609), (.704, .580), (.746, .512), (.742, .430), (.694, .350), (.598, .292), (.492, .262), (.390, .250), (.25, .245)]),
    (0.34, [(0, .604), (.390, .602), (.500, .600), (.622, .592), (.716, .564), (.758, .494), (.755, .404), (.710, .312), (.618, .232), (.524, .178), (.440, .150), (.30, .135)]),
    (0.08, [(0, .574), (.385, .568), (.500, .566), (.624, .566), (.716, .542), (.758, .474), (.757, .380), (.718, .282), (.636, .196), (.556, .138), (.490, .108), (.40, .085)]),
    (-0.18, [(0, .532), (.370, .518), (.480, .514), (.606, .526), (.700, .506), (.744, .440), (.745, .346), (.710, .252), (.640, .172), (.572, .122), (.516, .098), (.44, .080)]),
    (-0.44, [(0, .478), (.350, .454), (.450, .444), (.572, .466), (.664, .452), (.710, .390), (.712, .304), (.684, .222), (.626, .156), (.568, .116), (.520, .097), (.45, .080)]),
    (-0.70, [(0, .414), (.326, .380), (.414, .364), (.526, .390), (.612, .382), (.656, .328), (.659, .258), (.638, .194), (.594, .144), (.548, .113), (.508, .098), (.44, .082)]),
    (-0.95, [(0, .348), (.300, .306), (.376, .288), (.470, .308), (.546, .304), (.586, .264), (.590, .212), (.576, .168), (.546, .134), (.514, .114), (.484, .104), (.42, .090)]),
    (-1.18, [(0, .290), (.274, .244), (.336, .226), (.410, .236), (.470, .232), (.502, .206), (.507, .174), (.500, .148), (.484, .128), (.464, .118), (.444, .112), (.39, .100)]),
    (-1.38, [(0, .250), (.250, .200), (.300, .182), (.354, .182), (.396, .176), (.418, .162), (.422, .146), (.419, .134), (.410, .125), (.398, .120), (.384, .118), (.35, .110)]),
    (-1.56, [(0, .212), (.226, .160), (.266, .144), (.306, .140), (.336, .134), (.354, .126), (.358, .118), (.356, .112), (.350, .108), (.342, .106), (.332, .105), (.31, .100)]),
    (-1.72, [(0, .180), (.204, .130), (.236, .118), (.266, .114), (.290, .110), (.304, .104), (.308, .098), (.306, .094), (.301, .092), (.295, .091), (.287, .090), (.27, .088)]),
]


def pod_net(body):
    rows = []
    for k in range(len(POD) + 1):
        if k == 0:
            pts = [np.array(p) for p in POD_LIP]
            z, high = 0.868, 0.636
        else:
            z, sect = POD[k - 1]
            pts = [np.array((x, y, z)) for x, y in sect]
            high = sect[0][1]
        land = []
        for up, off in ((0.075, -0.012), (0.040, -0.004), (0.008, 0.011)):
            y = high + up
            land.append(np.array((float(body.side(z, y)) + off, y, z)))
        rows.append(land + pts[1:])
    return np.array(rows)


def sidepods(pile, level, body):
    sheet = skin(body.pod, 10, 10, ("open", "open"), fm.outward(0.45, 0.35))
    pile.add("paint", sheet.mesh(level.tol, level.bend, flat_uv=True), chart="pod", both=True)
    # the lip of the inlet, then the dark duct behind it with the radiator at its end
    edge, n, ahead = sheet.P[0, 12:], sheet.N[0, 12:], unit(sheet.P[0, 12:] - sheet.P[1, 12:])
    if not level.far:
        pile.add("carbon", fm.rolled(edge, -n, 0.0075, ahead, tol=level.tol, bend=level.bend), both=True)
    if level.far:
        pile.add("black", fm.cap(edge[::6], (0, 0, 1)), (0.1, 0.1, 0.1), both=True)
        return
    start, middle = edge - n * 0.015, np.array([0.45, 0.515, 0.0])
    rows = []
    for t in np.linspace(0, 1, 13):
        shrink = 1 - 0.22 * smooth(0, 1, t)
        row = middle + (start - middle) * [shrink, shrink, 0]
        row[:, 2] = start[:, 2] * (1 - t) + t * 0.50
        rows.append(row)
    pile.add("black", Sheet(rows, lambda P: [.45, .515, 0] * np.array([1, 1, 0]) - P * [1, 1, 0]).mesh(level.tol * 3, level.bend * 1.5), (0.55, 0.55, 0.58), both=True)
    pile.add("black", fm.cap(rows[-1][::4], (0, 0, 1)), (0.35, 0.35, 0.37), both=True)


def louvres(pile, level, body):
    """Gills on the sidepod's top that let the hot air out: each rises towards the back, over a dark slit."""
    if not level.small:
        return
    pod = skin(body.pod, 10, 10, ("open", "open"), fm.outward(0.45, 0.35)).mesh(.0009, .4, flat_uv=True)
    for k in range(9):
        z0, long = .315 - .052 * k, .036
        x = np.linspace(.372 - .006 * k, .555 - .012 * k, 9)
        rows = []
        for t, up in ((0, -.0006), (.35, .0032), (.7, .0078), (1, .0105)):
            soft = np.minimum(1, np.sin(np.linspace(0, np.pi, 9)) * 2.2)
            far, n, uv = fm.cast(pod, np.stack([x, 0 * x + 1, 0 * x + z0 - long * t], 1), (0, -1, 0), uv=True)
            rows.append((np.stack([x, 1 - far, 0 * x + z0 - long * t], 1) + n * (up * soft - .0006 * (1 - soft))[:, None], uv))
        sheet = Sheet([r[0] for r in rows], (0, 1, 0))
        m = sheet.mesh(rows=np.arange(4), cols=np.arange(9))
        m.UV = np.concatenate([r[1] for r in rows])
        pile.add("paint", m, chart="pod", both=True)
        edge = rows[-1][0]
        far, n = fm.cast(pod, edge * [1, 0, 1] + [0, 1, .004], (0, -1, 0))
        foot = np.stack([edge[:, 0], 1 - far, edge[:, 2] + .004], 1) + n * .0004
        slit = Sheet([edge - [0, .0012, 0], foot], (0, 0, -1))
        pile.add("black", slit.mesh(rows=np.array([0, 1]), cols=np.arange(9)), (.12, .12, .12), both=True)


# ---- air intake over the driver

def airbox(pile, level, body):
    half = [(0, 0.9535), (0.030, 0.9535), (0.060, 0.9505), (0.094, 0.934), (0.1085, 0.902), (0.1060, 0.866), (0.088, 0.834), (0.052, 0.817), (0, 0.813)]
    ring = np.array(half + [(-x, y) for x, y in half[-2:0:-1]])
    z = np.array([0.026, 0.0, -0.05, -0.14])
    net = [[(x * k, 0.884 + (y - 0.884) * k + (0.02 * j if y < 0.85 else 0) * (j > 1), at) for x, y in ring]
           for j, (at, k) in enumerate(zip(z, (1.0, 1.005, 0.99, 0.93)))]
    skinned = skin(net, 6, 8, ("open", "loop"), fm.outward(0, 0.884))
    pile.add("paint", skinned.mesh(level.tol, level.bend, flat_uv=True), chart="intake")
    edge, n = skinned.P[0], skinned.N[0]
    if level.far:
        pile.add("black", fm.cap(edge[:-1:8], (0, 0, 1)), (0.1, 0.1, 0.1))
        return
    pile.add("carbon", fm.rolled(edge, -n, 0.0065, np.broadcast_to([0, 0, 1.0], edge.shape), tol=level.tol, bend=level.bend))
    start = edge - n * 0.013
    rows = [np.concatenate([start[:, :1] * k, 0.884 + (start[:, 1:2] - 0.884) * k, np.full((len(start), 1), at)], 1)
            for at, k in ((0.026, 1), (-0.03, 0.95), (-0.12, 0.84), (-0.24, 0.72))]
    pile.add("black", Sheet(rows, lambda P: -fm.outward(0, 0.884)(P), loop=True).mesh(level.tol * 2, level.bend * 1.5), (0.5, 0.5, 0.52))
    pile.add("black", fm.cap(rows[-1][:-1:3], (0, 0, 1)), (0.1, 0.1, 0.1))
    if level.small:                                 # two vanes inside
        for x in (0.032, -0.032):
            pile.add("carbon", fm.arm([(x * 1.1, 0.956, -0.035), (x, 0.884, -0.02), (x * 1.1, 0.812, -0.035)], 0.07, 0.009))


# ---- floor, fences, diffuser

# lines of the floor, each [z, x, y], from under the body out to the edge and down the diffuser's wall
FLOOR = [
    [(1.34, .10, .268), (1.0, .10, .262), (.70, .10, .21), (.40, .10, .14), (.10, .10, .105), (-.5, .10, .105), (-1.0, .10, .118), (-1.4, .10, .205), (-1.8, .08, .325), (-2.16, .07, .395)],
    [(1.34, .26, .286), (1.0, .28, .272), (.70, .30, .212), (.40, .33, .140), (.10, .35, .104), (-.5, .33, .101), (-1.0, .28, .114), (-1.4, .23, .198), (-1.8, .20, .318), (-2.16, .19, .392)],
    [(1.32, .39, .296), (1.0, .43, .268), (.70, .48, .192), (.40, .52, .124), (.10, .54, .096), (-.5, .52, .092), (-1.0, .45, .102), (-1.4, .36, .178), (-1.8, .31, .300), (-2.16, .30, .384)],
    [(1.27, .488, .296), (1.0, .552, .240), (.70, .625, .150), (.40, .68, .098), (.10, .69, .080), (-.5, .68, .078), (-1.0, .61, .085), (-1.4, .46, .145), (-1.8, .42, .262), (-2.16, .41, .352)],
    [(1.19, .548, .278), (1.0, .608, .212), (.70, .696, .115), (.40, .744, .076), (.10, .763, .066), (-.5, .758, .064), (-1.0, .715, .068), (-1.4, .535, .105), (-1.8, .497, .196), (-2.16, .490, .288)],
    [(1.14, .570, .264), (1.0, .620, .200), (.70, .706, .106), (.40, .754, .070), (.10, .775, .061), (-.5, .770, .060), (-1.0, .730, .063), (-1.4, .568, .080), (-1.8, .534, .118), (-2.16, .522, .170)],
    [(1.13, .574, .256), (1.0, .624, .192), (.70, .710, .098), (.40, .758, .062), (.10, .779, .053), (-.5, .774, .052), (-1.0, .734, .055), (-1.4, .574, .058), (-1.8, .545, .060), (-2.16, .532, .066)],
]


def floor_sheet():
    steps = np.array([0, .03, .08, .14, .20, .27, .34, .41, .48, .55, .62, .69, .75, .80, .85, .90, .95, 1.0])
    net = []
    for g in steps:
        row = []
        for line in FLOOR:
            z = line[0][0] + (line[-1][0] - line[0][0]) * g
            x, y = table(line, z)
            row.append((x, y, z))
        net.append(row)
    return skin(net, 8, 8, ("open", "open"), (0, 1, 0))


def floor(pile, level, body):
    sheet = body.floor_sheet
    if level.far:
        (top, under), _ = fm.slab(sheet.P, 0.02, (0, 1, 0), level.tol, level.bend, split=True)
        pile.add("carbon", join([top, under]), both=True)
        pile.add("carbon", ribbon([(.590, .26, 1.30), (.70, .16, .74), (.788, .07, .02)], .25, (0, 1, 0)), both=True)
        return
    pile.add("carbon", fm.slab(sheet.P, 0.007, (0, 1, 0), level.tol, level.bend, edges=(True, True, False, True)), both=True)
    # the plank under the middle, with its tongue ahead of the sidepods
    out = [(0, 1.44), (0.05, 1.432), (0.085, 1.40), (0.105, 1.33), (0.125, 1.15), (0.15, 0.95), (0.15, 0.2), (0.15, -0.8), (0.12, -1.35), (0.06, -1.46), (0, -1.47)]
    keel = []
    for z, wide, low, high in ((1.425, .05, .050, .09), (1.38, .090, .046, .14), (1.15, .122, .046, .20), (.95, .147, .046, .20), (.4, .147, .046, .12), (-.8, .147, .046, .12), (-1.30, .120, .046, .20),
                               (-1.50, .085, .062, .27), (-1.75, .060, .130, .33), (-2.0, .045, .210, .36), (-2.14, .040, .250, .36)):
        keel.append([(0, low, z), (.6 * wide, low, z), (wide, low, z), (wide, low + .25 * (high - low), z), (wide * 1.03, high, z)])
    pile.add("carbon", skin(keel, 4, 5, ("open", ("mirror", "open")), lambda P: np.stack([P[..., 0], P[..., 1] * 0 - .05, P[..., 2] * 0], -1)).mesh(level.tol * 2, level.bend), both=True)
    pile.add("carbon", fm.cap(np.array([(x, y, z) for x, y, z in keel[0]] + [(-x, y, z) for x, y, z in keel[0][:0:-1]]), (0, 0, 1)))
    pile.add("carbon", fm.cap(np.array([(x, y, z) for x, y, z in keel[-1]] + [(-x, y, z) for x, y, z in keel[-1][:0:-1]]), (0, 0, -1)))
    edge = np.array(out)
    for y, up in ((0.052, 1), (0.036, -1)):
        rows = np.stack([np.stack([0 * edge[:, 0], np.full(len(edge), y), edge[:, 1]], 1), np.stack([edge[:, 0], np.full(len(edge), y), edge[:, 1]], 1)], 1)
        pile.add("carbon", Sheet(rows, (0, up, 0)).mesh(rows=np.arange(len(edge)), cols=np.array([0, 1])), (0.8, 0.72, 0.62), both=True)
    wall = np.stack([np.stack([edge[:, 0], np.full(len(edge), y), edge[:, 1]], 1) for y in (0.052, 0.036)], 1)
    pile.add("carbon", Sheet(wall, lambda P: P * [1, 0, 0.2]).mesh(rows=np.arange(len(edge)), cols=np.array([0, 1])), (0.8, 0.72, 0.62), both=True)

    def fence(path, tops, bottoms, lean=0.0, thick=0.005, rows=8):
        """An upright plate along path [(x, z)]; tops and bottoms are heights, None for the floor."""
        path = fm.through([(x, 0, z) for x, z in path], 40)[0]
        t = np.linspace(0, 1, len(path))
        low = table([(a, b) for a, b in zip(np.linspace(0, 1, len(bottoms)), bottoms)], t)[:, 0]
        if tops is None:
            far, _ = fm.cast(body.floor_mesh, path * [1, 0, 1] + [0, 0.01, 0], (0, 1, 0))
            high = np.where(np.isfinite(far), far + 0.012, 0.28)
        else:
            high = table([(a, b) for a, b in zip(np.linspace(0, 1, len(tops)), tops)], t)[:, 0]
        s = np.linspace(0, 1, rows)
        P = path[:, None] * [1, 0, 1] + np.stack([lean * (1 - s) ** 2 * np.ones((len(t), 1)) * np.sin(np.pi * np.clip(t * 1.1, 0, 1))[:, None],
                                                  high[:, None] + (low - high)[:, None] * (1 - s)[::-1][None], np.zeros((len(t), rows))], -1)
        return fm.slab(P, thick, (1, 0, 0), level.tol, level.bend)

    for k, path in enumerate((((.20, 1.36), (.215, 1.15), (.27, .92), (.36, .70)), ((.305, 1.36), (.33, 1.15), (.40, .92), (.50, .68)), ((.41, 1.345), (.445, 1.15), (.525, .92), (.63, .66)))):
        pile.add("carbon", fence(path, None, (.085, .062, .050, .046), 0.02), both=True)
    pile.add("carbon", fence(((.560, 1.335), (.585, 1.17), (.640, .97), (.712, .74), (.762, .50), (.784, .25), (.788, .02)),
                             (.392, .398, .345, .255, .168, .112, .078), (.215, .082, .056, .050, .048, .046, .046), 0.012, 0.006), both=True)
    # the strip along the floor's edge
    z = np.linspace(0.02, -0.92, 24)
    x = table([(-.92, .742), (-.6, .785), (.02, .797)], z)[:, 0]
    y = table([(-.92, .078), (-.5, .070), (.02, .066)], z)[:, 0]
    s = np.linspace(-1, 1, 5)
    P = np.stack([x[:, None] + 0.016 * s, y[:, None] + 0.006 * s ** 2 + 0.004 * s, z[:, None] * np.ones(5)], -1)
    pile.add("carbon", fm.slab(P - [0.013, 0, 0], 0.004, (0, 1, 0), level.tol, level.bend), both=True)
    for x0 in (0.16, 0.31):                         # strakes in the diffuser
        z = np.linspace(-1.50, -2.12, 14)
        xs = x0 + 0.03 * smooth(-1.5, -2.1, z)
        far, _ = fm.cast(body.floor_mesh, np.stack([xs, 0 * z + 0.02, z], 1), (0, 1, 0))
        high = far + 0.03
        low = high - (0.03 + 0.17 * smooth(-1.45, -2.1, z))
        P = np.stack([np.stack([xs, high + (low - high) * k, z], 1) for k in np.linspace(0, 1, 4)], 1)
        pile.add("carbon", fm.slab(P, 0.005, (1, 0, 0), level.tol, level.bend), both=True)


# ---- front wing

SPAN = np.array([0.0, 0.10, 0.20, 0.32, 0.45, 0.58, 0.71, 0.83, 0.92, 0.975])


def front_wing_lines():
    """The front and back lines of the four elements, from the middle outwards."""
    s = SPAN
    lead = table([(0, 3.0), (.1, 2.993), (.2, 2.975), (.45, 2.915), (.71, 2.855), (.9, 2.822), (.955, 2.814)], s)[:, 0]
    rise = table([(0, .186), (.1, .184), (.2, .174), (.32, .158), (.45, .146), (.58, .142), (.71, .144), (.82, .150), (.955, .160)], s)[:, 0]
    elements = []
    plan = (((0.215, 0.215, 0.215, 0.21, 0.205, 0.20, 0.195, 0.19, 0.185, 0.18), (3, 3, 4, 5, 6.5, 7, 6, 5, 4, 3), 0.013, 0.021),
            ((0.12, 0.12, 0.125, 0.13, 0.132, 0.130, 0.124, 0.116, 0.108, 0.104), (9, 10, 12, 15, 17.5, 18, 15, 11, 8, 7), 0.010, 0.013),
            ((0.10, 0.10, 0.105, 0.113, 0.117, 0.115, 0.108, 0.100, 0.094, 0.090), (15, 16, 19, 24, 27.5, 28, 23, 16, 11, 9), 0.009, 0.011),
            ((0.09, 0.09, 0.095, 0.103, 0.108, 0.106, 0.098, 0.090, 0.084, 0.080), (20, 22, 26, 32, 36.5, 36, 29, 20, 13, 11), 0.009, 0.010))
    for k, (chord, angle, hang, thick) in enumerate(plan):
        chord, angle = np.array(chord), np.radians(np.array(angle, float))
        A = np.stack([s, rise, lead], 1)
        B = A + np.stack([0 * s, chord * np.sin(angle), -chord * np.cos(angle)], 1)
        elements.append((A, B, hang, thick))
        rise = B[:, 1] + 0.0125                     # the next one starts just over the tail of this one
        lead = B[:, 2] + 0.013
    return elements


def front_wing(pile, level, body):
    lines = front_wing_lines()
    if level.far:                                   # one blade and two plates
        a, b = fm.through(lines[0][0], 41)[0], fm.through(lines[3][1], 41)[0]
        blade = fm.foil(a, b, .03, .03, n=4, tol=level.tol, bend=level.bend, flat_uv=True, close=(False, False))
        for at, chart in ((lambda P: P[:, 2] - 2.76, "flap0"), (lambda P: 2.76 - P[:, 2], "flap2")):
            piece = blade.cut(at)
            pile.add("paint", piece, chart=chart, both=True)
        pile.add("paint", ribbon([(.985, .31, 2.80), (.985, .31, 2.35)], .30, (0, 1, 0)), chart="plate_in", both=True)
        return
    for k, (A, B, hang, thick) in enumerate(lines):
        first = 0 if k == 0 else 1
        use = slice(first, None)
        a, b = fm.through(A[use], 41)[0], fm.through(B[use], 41)[0]
        surface, *edges = fm.foil(a, b, thick, hang, n=12, tol=level.tol, bend=level.bend, flat_uv=True, split=True, close=(False, True), blunt=0.0022)
        pile.add("paint", surface, chart=f"flap{k}", both=True)
        pile.add("carbon", join(edges), both=True)
    # end plates: the wing's tip rolls up into them
    net = []
    for z, low, high, inward in ((2.816, .158, .172, 0), (2.812, .156, .196, 0), (2.795, .153, .245, .002), (2.755, .150, .325, .006), (2.69, .148, .400, .016), (2.60, .147, .440, .028),
                                 (2.50, .147, .460, .040), (2.42, .147, .470, .049), (2.345, .147, .474, .056)):
        tall = high - low
        net.append([(.925, low + .003, z), (.955, low, z), (.982, low + min(.004, .1 * tall), z), (.993, low + min(.022, .25 * tall), z), (.992 - .10 * inward, low + min(.06, .42 * tall), z),
                    (.988 - .40 * inward, low + .62 * tall, z), (.985 - .75 * inward, low + .84 * tall, z), (.982 - inward, high, z)])
    sheet = skin(net, 8, 8, ("open", "open"), (1, 0, 0))
    sides, rim = fm.slab(sheet.P, 0.006, (1, 0, 0), level.tol, level.bend, flat_uv=True, split=True)
    pile.add("paint", sides[0], chart="plate_out", both=True)
    pile.add("paint", sides[1], chart="plate_in", both=True)
    pile.add("carbon", join(rim), both=True)
    # a small winglet outside the end plate
    z = np.linspace(2.66, 2.36, 12)
    y = table([(2.36, .345), (2.5, .322), (2.66, .285)], z)[:, 0]
    P = np.stack([np.stack([0 * z + x, y + lift, z], 1) for x, lift in ((.955, 0), (.975, .002), (.990, .006), (.998, .014))], 1)
    pile.add("carbon", fm.slab(P, 0.004, (0, 1, 0), level.tol, level.bend), both=True)
    if level.small:                                 # the brackets that hold the gaps, and the flap adjusters
        for k in range(3):
            for x in (.36, .66):                    # small, and inside the gap, so they don't poke through the wing
                (_, Bk, _, _), (An, _, _, _) = lines[k], lines[k + 1]
                tail = np.array([np.interp(x, SPAN, Bk[:, i]) for i in range(3)])
                nose = np.array([np.interp(x, SPAN, An[:, i]) for i in range(3)])
                mid = (tail + nose) / 2
                pile.add("carbon", fm.box((.0020, .0075, .016), mid + [0, .001, 0], .0008), both=True)
        tail = np.array([np.interp(.50, SPAN, lines[2][1][:, i]) for i in range(3)])
        pile.add("carbon", fm.arm([tail + [-.004, .006, .05], tail + [.004, .006, .05]], .075, .020, n=6, close=(True, True)), both=True)


# ---- rear wing

def rear_wing(pile, level, body):
    front = [(0, .694, -2.025), (.12, .698, -2.024), (.24, .716, -2.020), (.34, .744, -2.016), (.415, .766, -2.014), (.470, .764, -2.018), (.500, .728, -2.036), (.505, .680, -2.060),
             (.500, .60, -2.090), (.486, .50, -2.112), (.466, .40, -2.128), (.448, .31, -2.140)]
    back = [(0, .806, -2.262), (.12, .808, -2.262), (.24, .816, -2.262), (.34, .830, -2.262), (.418, .842, -2.262), (.476, .836, -2.268), (.508, .792, -2.284), (.512, .728, -2.304),
            (.505, .62, -2.328), (.489, .51, -2.345), (.467, .41, -2.355), (.449, .31, -2.360)]
    a, b = fm.through(front, 111)[0], fm.through(back, 111)[0]
    far = np.linspace(0, 11, 111)
    thick = table([(0, .032), (4, .027), (6, .012), (7.5, .007), (11, .006)], far)[:, 0]
    hang = table([(0, .034), (3, .029), (5, .012), (6.5, .003), (8, 0), (11, 0)], far)[:, 0]
    surface, *edges = fm.foil(a, b, thick, hang, n=14, tol=level.tol, bend=level.bend, flat_uv=True, split=True, close=(False, True), blunt=0.003)
    pile.add("paint", surface, chart="rear", both=True)
    if not level.far:
        pile.add("carbon", join(edges), both=True)
    front = [(0, .824, -2.246), (.12, .825, -2.246), (.24, .832, -2.246), (.35, .846, -2.246), (.425, .856, -2.248), (.480, .846, -2.258), (.5095, .798, -2.279), (.5125, .730, -2.302),
             (.5055, .62, -2.326), (.4895, .51, -2.343), (.4675, .41, -2.353), (.4495, .31, -2.358)]
    back = [(0, .950, -2.378), (.12, .950, -2.378), (.24, .949, -2.379), (.36, .945, -2.382), (.445, .934, -2.388), (.500, .902, -2.398), (.517, .842, -2.412), (.517, .760, -2.420),
            (.508, .62, -2.414), (.4905, .51, -2.402), (.468, .41, -2.389), (.450, .31, -2.376)]
    a, b = fm.through(front, 111)[0], fm.through(back, 111)[0]
    thick = table([(0, .017), (4, .015), (6, .009), (7.5, .006), (11, .005)], far)[:, 0]
    hang = table([(0, .016), (3, .015), (5, .008), (6, .001), (7, 0), (11, 0)], far)[:, 0]
    surface, *edges = fm.foil(a, b, thick, hang, (0, .7, .7), n=12, tol=level.tol, bend=level.bend, flat_uv=True, split=True, close=(False, True), blunt=0.003)
    pile.add("paint", surface, chart="drs", both=True)
    if level.far:
        pile.add("carbon", ribbon([(0, .60, -1.80), (0, .88, -2.00), (0, .80, -2.12)], .09))
        return
    pile.add("carbon", join(edges), both=True)
    # beam wing: two blades between the crash structure and the end plates
    for front, back, thick in (([(.04, .405, -2.02), (.12, .435, -2.02), (.22, .440, -2.025), (.34, .425, -2.035), (.466, .405, -2.05)], [(.04, .440, -2.17), (.12, .478, -2.17), (.22, .482, -2.17), (.34, .462, -2.175), (.468, .428, -2.19)], .014),
                               ([(.04, .455, -2.155), (.12, .498, -2.155), (.22, .502, -2.157), (.34, .480, -2.162), (.472, .444, -2.175)], [(.04, .505, -2.275), (.12, .566, -2.285), (.22, .568, -2.285), (.34, .536, -2.285), (.474, .478, -2.285)], .012)):
        a, b = fm.through(front, 31)[0], fm.through(back, 31)[0]
        pile.add("carbon", fm.foil(a, b, thick, .016, n=9, tol=level.tol, bend=level.bend, close=(True, True)), both=True)
    # two thin swan necks hold the wing from above, with the pod that opens the flap between them
    path = fm.through([(.030, .50, -1.74), (.030, .62, -1.800), (.030, .74, -1.862), (.030, .822, -1.915), (.030, .858, -1.975), (.030, .850, -2.035), (.030, .806, -2.078), (.030, .750, -2.100)], 61)[0]
    way = unit(np.gradient(path, axis=0))
    chord = table([(0, .150), (.25, .105), (.5, .062), (.8, .050), (1, .080)], np.linspace(0, 1, 61))[:, 0]
    pile.add("carbon", fm.arm(path, chord, .008, np.cross(way, [1.0, 0, 0]), level.tol, level.bend, 7), both=True)
    pod = fm.through([(0, .846, -2.060), (0, .856, -2.10), (0, .872, -2.16), (0, .888, -2.22), (0, .900, -2.275), (0, .906, -2.305)], 31)[0]
    size = table([(0, .002), (.08, .012), (.35, .021), (.7, .019), (.93, .010), (1, .002)], np.linspace(0, 1, 31))[:, 0]
    pile.add("carbon", fm.tube(pod, size, size * 1.15, around=16, tol=level.tol, bend=level.bend))
    if level.small:
        pile.add("carbon", fm.arm([(.040, .862, -2.12), (0, .862, -2.12)], .05, .014, n=6), both=True)
        pile.add("metal", fm.arm([(0, .878, -2.20), (0, .842, -2.175), (0, .800, -2.165)], .030, .008, n=5))


# ---- the back: gearbox, crash structure, light, exhaust

def tail(pile, level, body):
    path = fm.through([(0, .350, -1.60), (0, .350, -1.85), (0, .345, -2.10), (0, .335, -2.30), (0, .331, -2.425)], 41)[0]
    t = np.linspace(0, 1, 41)
    pile.add("carbon", fm.tube(path, table([(0, .095), (.3, .080), (.65, .058), (1, .046)], t)[:, 0], table([(0, .10), (.3, .085), (.65, .062), (1, .052)], t)[:, 0],
                               power=5, around=20, tol=level.tol, bend=level.bend, turn=np.pi / 4))
    if level.far:
        pile.add("rain_light", fm.cap(np.array([(-.045, .256, -2.44), (.045, .256, -2.44), (.045, .396, -2.44), (-.045, .396, -2.44)]), (0, 0, -1)))
        pile.add("black", fm.cap(np.concatenate([body.cover.P[-1][::12], (body.cover.P[-1] * [-1, 1, 1])[-2:0:-12]]), (0, 0, -1)), (.3, .3, .3))
        return
    # rain light: a block of lamps
    pile.add("black", fm.box((.104, .148, .022), (0, .326, -2.432), .005), (.6, .6, .62))
    if level.small:
        for i in range(3):
            for j in range(5):
                a = np.linspace(0, 2 * np.pi, 11)[:-1]
                ring = np.stack([(i - 1) * .031 + .0118 * np.cos(a), .326 + (j - 2) * .0268 + .0118 * np.sin(a), np.full(10, -2.4436)], 1)
                pile.add("rain_light", fm.cap(ring, (0, 0, -1)))
    else:
        pile.add("rain_light", fm.cap(np.array([(-.045, .256, -2.4436), (.045, .256, -2.4436), (.045, .396, -2.4436), (-.045, .396, -2.4436)]), (0, 0, -1)))
    # exhaust, out of the end of the engine cover
    for at, r, n in (((0, .452, -2.175), .056, 28 if level.small else 12),):
        outer = [(r, 0), (r, .12), (r * 1.0, .30)]
        rim = [(r * .93, .30), (r * .93, .02), (r * .95, .004), (r * .975, 0), (r, .004), (r * 1.005, .012), (r, .03), (r, .32)]
        a = np.linspace(0, 2 * np.pi, n + 1)
        P = np.array([[(q * np.cos(b), q * np.sin(b), d) for b in a] for q, d in rim])
        N = np.array([[(np.cos(b) * s, np.sin(b) * s, f) for b in a] for s, f in ((-1, 0), (-1, 0), (-.7, -.7), (0, -1), (.7, -.7), (1, 0), (1, 0), (1, 0))])
        sheet = Sheet(P + at, None, N, loop=True)
        sheet.flip = float(np.sum(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)) * N)) < 0
        pile.add("metal", sheet.mesh(rows=np.arange(len(rim)), cols=np.arange(n + 1)), (.55, .47, .42))
        pile.add("black", fm.cap((P[0] + at)[:-1:2], (0, 0, -1)), (.05, .05, .05))
    # closes the end of the engine cover round the pipe
    ring = body.cover.P[-1]
    ring = np.concatenate([ring, (ring * [-1, 1, 1])[-2:0:-1]]) + [0, 0, .012]
    pile.add("black", fm.cap(ring[::6], (0, 0, -1)), (.3, .3, .3))


# ---- suspension

def suspension(pile, level, body):
    def leg(inner, outer, chord, thick, sink=0.03):
        """A wing-shaped bar from the body's side (its x is found there) to the upright."""
        (y, z), end = inner, np.array(outer, float)
        start = np.array([float(body.side(z, y)) - sink, y, z])
        if not level.small:
            pile.add("carbon", ribbon([start, end], chord) if level.far else fm.arm([start, end], chord, thick * .8, n=2, tol=1, bend=9), both=True)
            return
        t = np.array([0, .05, .10, .17, .5, .86, 1])[:, None]
        wide = chord * (1 + .35 * np.exp(-((t[:, 0] - .08) / .07) ** 2) + .25 * smooth(.85, 1, t[:, 0]))
        tall = thick * (1 + .45 * np.exp(-((t[:, 0] - .06) / .06) ** 2))
        pile.add("carbon", fm.arm(start + (end - start) * t, wide, tall, tol=level.tol * .5, bend=level.bend, n=5), both=True)

    leg((.505, 2.02), (.705, .505, 1.835), .085, .024)                  # front, upper
    leg((.470, 1.46), (.705, .505, 1.80), .078, .024)
    leg((.335, 2.03), (.705, .205, 1.83), .085, .024)                   # front, lower
    leg((.330, 1.40), (.705, .205, 1.79), .078, .024)
    leg((.525, 1.715), (.700, .235, 1.80), .052, .026)                  # pushrod
    leg((.425, 2.00), (.700, .400, 1.925), .050, .018)                  # track rod
    leg((.505, -1.30), (.615, .520, -1.755), .080, .024)                # rear, upper
    leg((.450, -1.97), (.615, .520, -1.80), .070, .022)
    leg((.215, -1.22), (.615, .200, -1.77), .085, .024)                 # rear, lower
    leg((.330, -1.97), (.615, .200, -1.83), .070, .022)
    leg((.360, -1.80), (.620, .360, -1.80), .105, .036)                 # drive shaft in its shroud
    leg((.440, -1.58), (.615, .240, -1.73), .050, .024)                 # pullrod
    leg((.330, -1.99), (.612, .300, -1.965), .050, .018)                # toe link


def drum(pile, level, x0, x1, at):
    shape = [(.0, x0 + .004), (.06, x0 + .003), (.12, x0), (.185, x0 + .001), (.203, x0 + .008), (.210, x0 + .022), (.211, x1)]
    pile.add("carbon", fm.lathe(shape if level.small else [shape[0], shape[3], shape[6]], 28 if level.small else 12, tol=level.tol, bend=level.bend, out=lambda P: P - [x1, 0, 0]).moved(*at), both=True)


def scoop(pile, level, x, z, tall):
    """Feeds air to the brakes."""
    path = fm.through([(x, .365, z + .075), (x + .004, .365, z + .02), (x + .02, .362, z - .04), (x + .055, .36, z - .10)], 21)[0]
    pile.add("carbon", fm.tube(path, np.linspace(.030, .034, 21), np.linspace(tall, tall * 1.1, 21), power=4, around=14, tol=level.tol, bend=level.bend, close=(False, False), turn=np.pi / 4), both=True)
    ring = np.array([(x + .024 * a, .365 + (tall - .006) * b, z + .068) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pile.add("black", fm.cap(ring, (0, 0, 1)), (.1, .1, .1), both=True)


def front_uprights(pile, level, body):
    """The drums inside the front wheels, their scoops, and the winglets over the tyres' inner edge."""
    turn = np.radians(np.linspace(8, 122, 41))
    d = np.degrees(turn)
    low = table([(8, .374), (25, .334), (50, .306), (80, .300), (102, .318), (122, .372)], d)[:, 0]
    high = table([(8, .380), (25, .386), (60, .389), (122, .386)], d)[:, 0]
    over = table([(8, 0), (25, .004), (50, .020), (80, .040), (105, .050), (122, .040)], d)[:, 0]
    rows = []
    for a, r0, r1, w in zip(turn, low, high, over):
        pts = [(.690, r0), (.686, r0 + .35 * (r1 - r0)), (.682, r0 + .7 * (r1 - r0)), (.681, r1 - .008), (.685 + .1 * w, r1 + .003 * min(1, w / .03)), (.694 + .5 * w, r1 + .008 * min(1, w / .03)), (.697 + w, r1 + .011 * min(1, w / .03))]
        rows.append([(x, TYRE + r * np.sin(a), FRONT + r * np.cos(a)) for x, r in pts])
    out = lambda P: np.stack([P[..., 0] * 0 - 1, (P[..., 1] - TYRE) * 1.5, (P[..., 2] - FRONT) * 1.5], -1)      # noqa: E731
    sheet = skin(rows, 3, 8, ("open", "open"), out)
    sides, rim = fm.slab(sheet.P, .0045, out, level.tol * .5, .7 if level.small else level.bend, split=True)
    pile.add("carbon", join(sides if level.far else sides + rim), both=True)
    if level.far:
        return
    drum(pile, level, .700, .80, (0, TYRE, FRONT))
    if level.small:
        scoop(pile, level, .672, 1.935, .085)


def rear_uprights(pile, level, body):
    if level.far:
        return
    drum(pile, level, .602, .73, (0, TYRE, REAR))
    if not level.small:
        return
    scoop(pile, level, .574, -1.64, .075)
    for y in (.17, .235, .30, .365, .43):           # a ladder of small blades behind the drum
        z = np.linspace(-1.985, -2.10, 8)
        P = np.stack([np.stack([0 * z + x, y + .030 * ((z + 1.985) / -.115) ** 1.6 + c, z], 1) for x, c in ((.602, 0), (.565, .002), (.530, .007), (.512, .014))], 1)
        pile.add("carbon", fm.slab(P, .0035, (0, 1, 0), level.tol, level.bend), both=True)
    z = np.linspace(-1.95, -2.12, 10)
    s = np.linspace(0, 1, 5)
    top, bottom = .468 - .030 * ((z + 1.95) / -.17) ** 3, .148 + .055 * ((z + 1.95) / -.17) ** 3
    P = np.stack([0 * z[:, None] + .601 + 0 * s, bottom[:, None] + (top - bottom)[:, None] * s, z[:, None] + 0 * s], -1)
    pile.add("carbon", fm.slab(P, .004, (1, 0, 0), level.tol, level.bend), both=True)


# ---- halo, mirrors, cameras

def halo_line():
    half = [(0, .857, .722), (.09, .857, .712), (.178, .856, .660), (.240, .852, .565), (.270, .844, .450), (.280, .830, .330), (.282, .803, .215), (.281, .760, .130), (.279, .700, .085)]
    return fm.through(half[:0:-1] + [(-x, y, z) for x, y, z in half], 121)


def halo(pile, level, body):
    path = halo_line()[0]
    if level.far:
        pile.add("paint", fm.tube(path[::20], .034, .032, around=2, tol=1, bend=9, flat_uv=True, close=(False, False)), chart="halo")
        pile.add("paint", ribbon([(0, .85, .70), (0, .66, 1.04)], .05), chart="pillar")
        return
    pile.add("paint", fm.tube(path, .0295, .0265, around=20, tol=level.tol, bend=level.bend, flat_uv=True, close=(False, False)), chart="halo")
    path = fm.through([(0, .858, .722), (0, .832, .768), (0, .785, .845), (0, .725, .935), (0, .680, 1.005), (0, .650, 1.050)], 41)[0]
    way = unit(np.gradient(path, axis=0))
    t = np.linspace(0, 1, 41)
    chord = table([(0, .040), (.12, .050), (.3, .060), (.6, .070), (.85, .100), (1, .135)], t)[:, 0]
    thick = table([(0, .024), (.10, .022), (.3, .020), (.7, .020), (.92, .030), (1, .052)], t)[:, 0]
    surface, *edges = fm.arm(path, chord, thick, np.cross(way, [1.0, 0, 0]), level.tol, level.bend, 9, flat_uv=True, split=True, blunt=.008)
    pile.add("paint", surface, chart="pillar")
    pile.add("carbon", join(edges))


def mirrors(pile, level, body):
    if level.far:
        pile.add("paint", fm.box((.19, .055, .07), (.52, .725, .77)), chart="mirror", both=True)
        return
    x = np.array([.418, .422, .432, .456, .52, .582, .608, .619, .623])
    round_off = np.array([.12, .52, .83, .98, 1, 1, .88, .56, .12])
    lean = lambda x: .764 - .07 * (x - .43)         # noqa: E731
    path = np.stack([x, .716 + .02 * (x - .43) / .19, lean(x)], 1)
    housing = fm.tube(path, .041 * round_off, .0290 * round_off, power=3.6, around=20, tol=level.tol, bend=level.bend, flat_uv=True, turn=np.pi / 4)
    ahead = housing.P[:, 2] - lean(housing.P[:, 0])             # slimmer towards its nose
    housing.P[:, 1] += (path[4, 1] - housing.P[:, 1]) * .42 * smooth(0, .045, ahead)
    pile.add("paint", housing, chart="mirror", both=True)
    glass = np.array([(.436, .6975), (.602, .711), (.609, .718), (.610, .750), (.602, .7555), (.440, .7395), (.431, .733), (.430, .704)])
    ring = np.stack([glass[:, 0], glass[:, 1], lean(glass[:, 0]) - .0418], 1)
    pile.add("mirror", fm.cap(ring, (0, 0, -1)), both=True)
    side = float(body.side(.80, .655))
    pile.add("carbon", fm.arm(fm.through([(side - .02, .650, .80), (.345, .678, .79), (.39, .703, .775), (.44, .712, .765)], 15)[0], .040, .0075, tol=level.tol, bend=level.bend, n=6), both=True)
    pile.add("carbon", fm.arm([(.552, .590, .775), (.550, .655, .769), (.548, .705, .760)], .038, .0065, tol=level.tol, bend=level.bend, n=6), both=True)


def small_parts(pile, level, body):
    if level.far:
        pile.add("tcam", fm.box((.29, .03, .08), (0, 1.04, -.085)))
        pile.add("carbon", ribbon([(0, .94, -.085), (0, 1.04, -.085)], .06))
        return
    # camera over the air intake
    pile.add("carbon", fm.arm([(0, .945, -.085), (0, .985, -.085), (0, 1.030, -.080)], [.085, .065, .070], [.040, .026, .030], tol=level.tol, bend=level.bend, n=6))
    x = np.array([-.150, -.149, -.144, -.10, 0, .10, .144, .149, .150])
    s = np.array([.2, .6, .9, 1, 1, 1, .9, .6, .2])
    surface = fm.arm(np.stack([x, 0 * x + 1.040, 0 * x - .080], 1), .098 * s, .036 * s, tol=level.tol, bend=level.bend, n=9, close=(True, True), blunt=.012)
    pile.add("tcam", surface)
    if not level.small:
        return
    for x in (-.02, .02):
        pile.add("black", fm.tube([(x, 1.055, -.09), (x, 1.085, -.096)], [.006, .003], around=8, tol=.0006))
    # cameras beside the nose
    z = 2.10
    side = float(body.side(z, .462))
    x = side + np.array([-.01, .035, .050, .115, .122, .125])
    s = np.array([.55, .55, 1, 1, .85, .3])
    pile.add("carbon", fm.arm(np.stack([x, 0 * x + .462, 0 * x + z], 1), .098 * s, .042 * np.array([.3, .3, 1, 1, .85, .3]), tol=level.tol, bend=level.bend, n=8, close=(False, True), blunt=.014), both=True)
    # speed tube and aerials on the nose
    for at, tall, r in (((0, .600, 1.64), .14, .0022), ((.0, .655, 1.20), .17, .0012)):
        pile.add("black", fm.tube([at, (at[0], at[1] + tall, at[2] - .004)], [r * 1.6, r], around=6, tol=.0004))
    pile.add("black", fm.arm([(0, .592, 1.64), (0, .625, 1.64), (0, .650, 1.638)], [.07, .05, .035], [.011, .008, .006], n=5))
    pile.add("metal", fm.tube([(0, .738, 1.635), (0, .738, 1.70)], [.0028, .0016], around=6, tol=.0004))
    pile.add("metal", fm.tube([(-.034, .712, 1.637), (.034, .712, 1.637)], .0018, around=6, tol=.0004))


# ---- cockpit and driver

EYE = np.array([0, .787, .325])
HEAD = np.array([0, .768, .215])                    # the middle of the helmet
STEER = np.array([0, .612, .615])                   # the middle of the steering wheel
TILT = np.radians(22)
WHEEL_FRAME = np.array([[-1, 0, 0], [0, np.cos(TILT), np.sin(TILT)], [0, np.sin(TILT), -np.cos(TILT)]])     # driver's right, up, towards the driver


def cockpit(pile, level, body):
    line = opening_line(90)
    top = join([body.tub.mesh(.001, .4), body.deck.mesh(.001, .4)])
    far, _ = fm.cast(top, np.stack([np.maximum(line[:, 0], .001), 0 * line[:, 0] + 1.5, line[:, 1]], 1), (0, -1, 0))
    edge = np.stack([line[:, 0], 1.5 - far, line[:, 1]], 1)
    way = unit(np.gradient(edge, axis=0))
    inward = unit(np.cross(way, [0, 1, 0]))
    inward = np.where(np.sum(inward * (edge - [0, 0, .5]) * [1, 0, 1], 1).sum() > 0, -1, 1) * inward
    inward[0], inward[-1] = (0, 0, -1), (0, 0, 1)
    if not level.far:
        pile.add("carbon", fm.rolled(edge - inward * .004 - [0, .0025, 0], inward, .0085, np.broadcast_to([0, 1.0, 0], edge.shape), tol=level.tol, bend=level.bend), both=True)
    inner = edge + inward * .011 - [0, .002, 0]
    rows = [inner, inner + inward * .004 - [0, .06, 0], inner * [1, 0, 1] - inward * .012 + [0, .52, 0], inner * [1, 0, 1] - inward * .004 + [0, .36, 0]]
    pile.add("carbon", Sheet(rows, np.broadcast_to(inward, (4,) + inward.shape)).mesh(level.tol * 3, level.bend * 1.5), (.8, .8, .8), both=True)
    if level.small:
        ahead = edge[edge[:, 2] > .80]
        high = .024 * smooth(.80, .885, ahead[:, 2])[:, None]
        lip = np.stack([ahead + [0, .004, .006] + high * up for up in ([0, 0, 0], [0, .55, .12], [0, 1, .45])], 1)
        pile.add("carbon", fm.slab(lip, .003, (0, .3, -1), level.tol, level.bend, edges=(False, True, False, True)), both=True)
    ring = np.concatenate([rows[-1], (rows[-1] * [-1, 1, 1])[-2:0:-1]])
    pile.add("black", fm.cap(ring[::5], (0, 1, 0)), (.3, .3, .3))
    if level.far:
        return
    # the padding round the helmet
    path = fm.through([(.196, .688, .56), (.200, .700, .44), (.199, .714, .30), (.186, .727, .19), (.150, .740, .115), (.08, .750, .090), (0, .752, .086)], 41)[0]
    t = np.linspace(0, 1, 41)
    wide, tall = table([(0, .012), (.06, .034), (.5, .040), (1, .036)], t)[:, 0], table([(0, .016), (.06, .040), (.5, .048), (1, .050)], t)[:, 0]
    pile.add("cloth", fm.tube(path, wide, tall, power=3.6, around=14, tol=level.tol * 1.5, bend=level.bend, close=(True, False), turn=np.pi / 4), (.17, .17, .19), both=True)


def helmet_net(size=1.0):
    """Control rings of the helmet from the neck up, round its middle."""
    rows = []
    for y, side, front, back, lean in ((-.142, .070, .078, .075, 0), (-.140, .092, .108, .092, .004), (-.122, .108, .143, .106, .008), (-.088, .117, .164, .120, .008), (-.045, .1235, .166, .134, .006),
                                       (0, .1275, .156, .146, 0), (.044, .1265, .146, .152, -.004), (.086, .115, .124, .145, -.006), (.116, .091, .092, .118, -.008), (.134, .054, .052, .070, -.010), (.137, .002, .002, .002, -.010)):
        ring = []
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            c, s = np.cos(a), np.sin(a)             # c: forward, s: left
            ring.append((np.sign(s) * abs(s) ** .92 * side * size, y * size, (front if c > 0 else back) * np.sign(c) * abs(c) ** .95 * size + lean))
        rows.append(ring)
    return np.array(rows)


def driver(pile, level, body):
    away = lambda P: P * [1, .6, 1]                 # noqa: E731
    shell = skin(helmet_net() + HEAD, 6, 6, ("open", "loop"), lambda P: away(P - HEAD))
    pile.add("paint", shell.mesh(level.tol, level.bend, flat_uv=True), chart="helmet")
    if level.far:
        pile.add("suit", fm.tube([(0, .52, .22), (0, .66, .20)], [.21, .12], [.08, .06], up=(0, 0, 1), around=3, tol=1, bend=9))
        return
    visor = skin(helmet_net() + HEAD, 8, 8, ("open", "loop"), lambda P: away(P - HEAD), u=(3.75, 6.35))
    visor.P = visor.P + visor.N * .0024
    keep = lambda P: (P[:, 2] - HEAD[2] - .012) - .10 * np.abs((P[:, 1] - HEAD[1] - .012) / .045) ** 4      # noqa: E731
    pile.add("visor", visor.mesh(level.tol, level.bend).cut(keep))
    if level.small:
        for x in (.1265, -.1265):                   # the visor's pivots
            pile.add("metal", fm.lathe([(0, .004), (.010, .004), (.013, 0), (.013, -.004)], 12).turned(np.diag([np.sign(x), 1, np.sign(x)])).moved(x, HEAD[1] - .004, HEAD[2] + .012), (.5, .5, .52))
    # neck, collar and shoulders
    pile.add("cloth", fm.tube([(0, .60, .185), (0, .665, .195)], [.075, .060], [.080, .065], up=(0, 0, 1), around=14, tol=level.tol * 2, bend=level.bend), (.25, .25, .27))
    P = [[(x, y, z) for x, y, z in row] for row in (
        [(0, .645, .135), (.07, .643, .135), (.13, .628, .135), (.19, .598, .14), (.222, .54, .15), (.22, .46, .16)],
        [(0, .652, .165), (.07, .650, .165), (.135, .636, .17), (.200, .606, .18), (.235, .545, .19), (.232, .46, .20)],
        [(0, .628, .235), (.07, .632, .235), (.135, .625, .235), (.198, .596, .24), (.230, .54, .245), (.228, .46, .25)],
        [(0, .575, .290), (.07, .580, .290), (.130, .580, .285), (.180, .560, .28), (.212, .52, .28), (.212, .46, .28)],
        [(0, .500, .315), (.07, .505, .315), (.130, .505, .310), (.172, .490, .30), (.195, .47, .30), (.196, .44, .30)])]
    chest = skin(P, 4, 4, ("open", ("mirror", "open")), (0, .6, .4))
    pile.add("suit", chest.mesh(level.tol * 2, level.bend), both=True)
    if level.small:
        for x in (.062,):                           # belts over the shoulders
            rows = [chest.P[i, int(x / .032 * 4) + j] for i in range(1, 17) for j in (0, 1, 2, 3)]
            strap = Sheet(np.array(rows).reshape(16, 4, 3) + chest.N[1:17, 8:12] * .003, (0, .6, .4))
            pile.add("cloth", strap.mesh(level.tol * 2, level.bend), (.18, .18, .20), both=True)
    # the sleeves as far as the elbows; the forearms are a part of their own
    sleeve = fm.through([(.196, .580, .185), (.222, .555, .245), (.207, .590, .318)], 13)[0]
    pile.add("suit", fm.tube(sleeve, np.linspace(.060, .052, 13), np.linspace(.058, .050, 13), around=16, tol=level.tol, bend=level.bend, close=(False, True)), both=True)


# the steering wheel's frame: x to the driver's right, y up, z towards the driver
BUTTONS = [((-.0805, .0470), (.12, .62, .22), "N"), ((-.0780, .0240), (.93, .72, .06), "PIT"), ((-.0755, .0010), (.92, .92, .92), "MARK"), ((-.0755, -.0220), (.86, .10, .07), "BB-"),
           ((.0805, .0470), (.92, .92, .92), "DRS"), ((.0780, .0240), (.12, .38, .92), "RADIO"), ((.0755, .0010), (.12, .62, .22), "OT"), ((.0755, -.0220), (.86, .10, .07), "BB+")]
DIALS = [((-.0440, -.0500), (.12, .38, .92), "DIFF"), ((0, -.0540), (.93, .72, .06), "MODE"), ((.0440, -.0500), (.86, .10, .07), "TYRE")]
SCREEN = (.0525, .0400, -.0150)                     # half width, top, bottom
FACE = (.128, .068, -.084)                          # what the face's picture covers: half width, top, bottom


def hand(put, level):
    """The left hand on the wheel's grip: the glove as far as the wrist."""
    dark, tol, bend = (.14, .14, .15), level.tol * 1.2, level.bend * 1.25
    # the back of the hand, from the wrist to the knuckles, along the outside of the grip
    back = fm.through([(-.1655, -.014, .094), (-.1650, -.010, .066), (-.1675, -.003, .034), (-.1700, .000, .008), (-.1685, .001, -.012), (-.1665, .001, -.021)], 21)[0]
    t = np.linspace(0, 1, 21)
    put("suit", fm.tube(back, table([(0, .0215), (.25, .0215), (.55, .0180), (.8, .0165), (.95, .0125), (1, .006)], t)[:, 0], table([(0, .0290), (.25, .0345), (.55, .0405), (.8, .0425), (.95, .0395), (1, .032)], t)[:, 0],
                        power=2.5, around=20, tol=tol, bend=bend))
    for k, (y, r) in enumerate(((.0325, .0103), (.0110, .0108), (-.0105, .0104), (-.0310, .0092))):       # fingers round the far side of the grip
        path = fm.through([(-.1705, y, .004), (-.1690, y + .001, -.018), (-.1580, y + .001, -.034), (-.1400, y, -.0395), (-.1215, y - .001, -.0345), (-.1110, y - .001, -.020), (-.1085, y, -.004)], 25)[0]
        put("cloth", fm.tube(path, r * table([(0, .9), (.22, 1.12), (.36, .98), (.56, 1.06), (.78, .95), (.95, .78), (1, .45)], np.linspace(0, 1, 25))[:, 0], around=12, tol=tol, bend=bend), dark)
    put("cloth", fm.ball(np.array([.0150, .0250, .0290]), 14, 8).turned(fm.around_z(.25)).moved(-.1540, .0120, .0260), dark)        # the web between thumb and fingers
    thumb = fm.through([(-.1590, -.014, .0600), (-.1490, .004, .0520), (-.1390, .023, .0420), (-.1290, .040, .0325), (-.1205, .0520, .0270)], 21)[0]
    put("cloth", fm.tube(thumb, table([(0, .0150), (.25, .0165), (.5, .0130), (.66, .0136), (.9, .0112), (1, .0055)], t)[:, 0], table([(0, .0150), (.25, .0160), (.5, .0122), (.66, .0122), (.9, .0095), (1, .005)], t)[:, 0],
                         around=14, tol=tol, bend=bend), dark)
    # the strap round the wrist and the forearm are a part of their own (see forearms)


WRIST = np.array([-.1655, -.0150, .0960])          # the left wrist in the wheel's frame
ELBOW = np.array([.200, .601, .298])                # the left elbow on the car, where the sleeve ends


def forearms(pile, level, body):
    """The forearms from the elbows to the wrists. In the finest level each is a mesh of its own:
    the page points it from the elbow at the wrist, which turns with the wheel, and stretches it."""
    if level.far:
        return
    wrist = STEER + WHEEL_FRAME.T @ WRIST
    way = unit(wrist - ELBOW)
    path = [ELBOW - way * .03 + (wrist - ELBOW + way * .03) * k for k in np.linspace(0, 1, 13)]
    t = np.linspace(0, 1, 13)
    wide = table([(0, .0500), (.15, .0500), (.55, .0410), (.9, .0300), (1, .0262)], t)[:, 0]
    tall = table([(0, .0500), (.15, .0500), (.55, .0430), (.9, .0350), (1, .0335)], t)[:, 0]
    pile.add("suit", fm.tube(path, wide, tall, power=2.2, around=18, tol=level.tol * 1.5, bend=level.bend * 1.25), both=True)
    if level.small:                                 # the glove's cuff over the end of the sleeve, so the hand turns inside it
        cuff = [wrist - way * .030, wrist - way * .022, wrist - way * .004, wrist + way * .006]
        pile.add("cloth", fm.tube(cuff, [.0318, .0320, .0302, .0292], [.0390, .0390, .0370, .0358], up=(0, 1, 0), power=2.4, around=20, tol=level.tol * .5, bend=level.bend), (.16, .16, .17), both=True)


def steering(pile, level, body):
    if level.far:
        return

    def put(material, mesh, tint=(1, 1, 1), both=False):
        pile.add(material, mesh.turned(WHEEL_FRAME.T).moved(*STEER), tint, both=both)
    # the body of the wheel: an outline (its right half, from the top to the bottom), front, back and edge
    half = [(0, .0650), (.040, .0650), (.085, .0640), (.108, .0600), (.121, .0540), (.119, .0440), (.103, .0400), (.0935, .0290), (.0900, .0020), (.0885, -.0270), (.0930, -.0470), (.1060, -.0580),
            (.1080, -.0690), (.0920, -.0755), (.050, -.0800), (0, -.0810)]
    half = fm.curve([(x, y, 0) for x, y in half], 61 if level.small else 16, "mirror")[0]
    half = half[fm._keep(half[None], np.zeros((1, len(half), 3)) + [0, 0, 1], level.tol * .4, 9, False), :2]
    ring = np.concatenate([half, (half * [-1, 1])[-2:0:-1]])
    way = unit(np.roll(ring, -1, 0) - np.roll(ring, 1, 0)) @ np.array([[0, -1.0], [1, 0]])
    way = way if np.sum(way * ring) > 0 else -way
    front, behind, soft = .0100, -.0150, .0030
    at = lambda inset, z: np.concatenate([ring - way * inset, np.full((len(ring), 1), z)], 1)      # noqa: E731
    face = fm.cap(at(soft, front), (0, 0, 1))
    face.UV = np.stack([(face.P[:, 0] + FACE[0]) / (2 * FACE[0]), (FACE[1] - face.P[:, 1]) / (FACE[1] - FACE[2])], 1)
    put("dash", face)
    put("carbon", fm.cap(at(soft, behind), (0, 0, -1)))
    edge = np.stack([np.concatenate([r, r[:1]]) for r in (at(soft, front), at(.0008, front - .0011), at(0, front - soft), at(0, behind + soft), at(soft, behind))])
    flat = np.concatenate([way, way[:1]])
    normal = np.stack([np.concatenate([flat * k, np.full((len(flat), 1), z)], 1) for k, z in ((.35, .94), (.8, .6), (1, 0), (1, 0), (.6, -.8))])
    rim = Sheet(edge, None, normal, loop=True)
    rim.flip = float(np.sum(np.cross(np.gradient(edge, axis=0), np.gradient(edge, axis=1)) * normal)) < 0
    put("carbon", rim.mesh(rows=np.arange(5), cols=np.arange(len(flat))))
    grip = fm.through([(.1080, .0560, -.0040), (.1270, .0520, -.0030), (.1385, .0330, -.0015), (.1405, .0040, -.0005), (.1380, -.0270, -.0005), (.1270, -.0560, -.0020), (.1040, -.0680, -.0030)], 31)[0]
    thick = table([(0, .0105), (.12, .0135), (.35, .0160), (.65, .0165), (.88, .0135), (1, .0105)], np.linspace(0, 1, 31))[:, 0]
    put("cloth", fm.tube(grip, thick, thick * 1.18, up=(0, 0, 1), around=16, tol=level.tol, bend=level.bend), (.17, .17, .18), both=True)
    put("carbon", fm.tube([(0, -.004, -.014), (0, -.004, -.150)], .024, around=14, tol=level.tol, bend=level.bend), (.8, .8, .8))
    wide, top, bottom = SCREEN
    glass = Sheet([[(-wide, top, front + .0008), (wide, top, front + .0008)], [(-wide, bottom, front + .0008), (wide, bottom, front + .0008)]], (0, 0, 1)).mesh(rows=np.array([0, 1]), cols=np.array([0, 1]))
    glass.UV = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    put("screen", glass)
    if not level.small:
        return
    for k in range(15):                             # shift lights
        col = (.1, 1, .2) if k < 5 else (1, .1, .08) if k < 10 else (.25, .35, 1)
        put("lamp", fm.box((.0044, .0042, .0016), (-.0476 + .0068 * k, .0515, front + .0006)), col)
    face_up = fm.around_y(-np.pi / 2)
    for (x, y), col, _ in BUTTONS:                  # a black collar with a coloured cap
        put("plastic", fm.lathe([(.0092, 0), (.0090, .0036), (.0070, .0040)], 14).turned(face_up).moved(x, y, front), (.10, .10, .11))
        put("plastic", fm.lathe([(.0068, .0030), (.0064, .0062), (.0040, .0070), (0, .0072)], 12).turned(face_up).moved(x, y, front), col)
    for (x, y), col, _ in DIALS:
        put("plastic", fm.lathe([(.0120, 0), (.0118, .0030), (.0098, .0042), (.0092, .0120), (.0076, .0134), (0, .0136)], 18).turned(face_up).moved(x, y, front), col)
        put("plastic", fm.box((.0024, .0080, .0014), (x, y + .0042, front + .0140), .0005), (.96, .96, .96))
    for s in (1, -1):                               # shift paddles behind the wheel
        P = [[(s * x, y, -.034 + .004 * k) for k, x in enumerate((.060, .088, .114))] for y in (.034, .012, -.012, -.032)]
        put("carbon", fm.slab(np.array(P), .003, (0, 0, 1), level.tol, level.bend))
    hand(lambda material, mesh, tint=(1, 1, 1): put(material, mesh, tint, both=True), level)


# ---- wheels (their own meshes, round the hub, outside to +x)

TYRES = {  # half the section: [radius, distance from the wheel's middle], from the rim to the middle of the tread
    "front": [(.2365, .1265), (.2420, .1355), (.2520, .1445), (.2660, .1502), (.2820, .1525), (.2980, .1518), (.3140, .1470), (.3290, .1370), (.3415, .1215), (.3500, .1010), (.3550, .0750), (.3582, .0400), (.3592, .0)],
    "rear": [(.2365, .1745), (.2420, .1840), (.2520, .1935), (.2660, .1998), (.2820, .2025), (.2980, .2012), (.3140, .1955), (.3290, .1840), (.3410, .1665), (.3495, .1420), (.3548, .1080), (.3582, .0600), (.3592, .0)]}
MARKS = (.2625, .3300)                              # the side wall's coloured ring and lettering, by radius


def wheel(pile, level, which):
    half = fm.through([(r, x, 0) for r, x in TYRES[which]], 161)[0][:, :2]
    around = 48 if level.small else 12 if level.far else 22
    cut = [int(np.argmin(np.abs(half[:, 0] - r))) for r in MARKS]
    wide = half[0, 1]

    def ring(profile, material, out, fine=True, tint=(1, 1, 1), mark=None, wave=None, every=1):
        """Turns a profile of [radius, x] round the axle. fine: leave out rows that hardly
        matter. mark: uv for the side wall's picture. every: a coarser circle."""
        Q, angle = np.asarray(profile, float), np.linspace(0, 2 * np.pi, around // every + 1)
        P = np.stack([np.broadcast_to(Q[:, 1:2], (len(Q), len(angle))), Q[:, :1] * np.cos(angle), Q[:, :1] * np.sin(angle)], -1)
        if wave is not None:
            P[..., 0] += wave(Q[:, :1], angle[None])
        sheet = Sheet(P, out, loop=True)
        keep = np.arange(len(Q)) if not fine and level.small else fm._keep(np.swapaxes(sheet.P, 0, 1), np.swapaxes(sheet.N, 0, 1), level.tol * .8, level.bend, False)
        m, chart = sheet.mesh(rows=keep, cols=np.arange(len(angle))), None
        if mark:                                    # twice round the tyre, letters' tops outwards
            turn = np.tile(angle, len(keep)) / np.pi
            rim = (Q[keep, 0] - MARKS[0]) / (MARKS[1] - MARKS[0])
            m.UV = np.stack([-turn if mark > 0 else turn, 1 - np.repeat(rim, len(angle))], 1)
        elif material == "paint":                   # one plain colour: a dot of the picture will do
            m.UV, chart = .004 + .004 * m.P[:, 1:] / .25, "ring"
        elif material == "rubber":
            m.UV = np.stack([np.tile(angle, len(keep)) * TYRE, np.repeat(np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q[keep], axis=0), axis=1))]), len(angle))], 1)
        pile.add(material, m, tint, chart)

    middle = lambda P: np.stack([P[..., 0] * .7, P[..., 1] * .5, P[..., 2] * .5], -1)      # noqa: E731
    ring(half[:cut[0] + 1], "rubber", lambda P: P * [1, 0, 0])
    ring(half[cut[0]:cut[1] + 1], "compound", lambda P: P * [1, 0, 0], mark=1)
    tread, back = half[cut[1]:], half * [1, -1]
    if level.small:
        ring(back[:cut[0] + 1], "rubber", lambda P: P * [1, 0, 0])
        ring(back[cut[0]:cut[1] + 1], "compound", lambda P: P * [1, 0, 0], mark=-1)
        ring(np.concatenate([tread, back[cut[1]:][-2::-1]]), "rubber", middle)
    else:
        ring(np.concatenate([tread, back[::-1][1:]]), "rubber", middle)
    out = lambda P: np.broadcast_to([1.0, 0, 0], P.shape)      # noqa: E731
    face = wide - .010
    if level.far:
        ring([(.2400, wide), (.2080, face)], "rim", out)
        ring([(.2080, face), (0, face - .01)], "cover", out)
        ring([(.2400, -wide), (0, -wide + .05)], "black", lambda P: -out(P), tint=(.4, .4, .4))
        return
    # the rim's edge and its inside
    edge = [(.2400, -.006), (.2405, .004), (.2385, .0075), (.2345, .0075), (.2315, .003), (.2290, -.010)]
    ring([(r, wide + x) for r, x in edge], "rim", lambda P: P * [1, -.4, -.4], fine=False)
    ring([(.2400, -wide + .006), (.2375, -wide - .0075), (.2290, -wide + .010)], "rim", lambda P: P * [1, -.4, -.4], fine=False)
    ring([(.2290, -wide + .010), (.2230, -wide + .035), (.2200, wide - .05)], "rim", lambda P: -P * [0, 1, 1], tint=(.6, .6, .6))
    # the cover: a dished disc with a soft wave pressed in it, a coloured ring, and the nut
    wave = lambda r, a: -.0045 * smooth(.105, .135, r) * (1 - smooth(.165, .192, r)) * (.5 + .5 * np.cos(5 * a))      # noqa: E731
    ring([(.2290, face), (.2240, face - .004), (.2180, face - .003)], "rim", out, fine=False)
    ring([(.2180, face - .003), (.2165, face - .0005), (.2095, face - .0005), (.2080, face - .002)], "paint", out, fine=False)
    disc = [(.2080, face - .002), (.200, face - .001), (.185, face + .001), (.165, face + .0015), (.150, face + .0015), (.135, face + .001), (.120, face), (.105, face - .003), (.088, face - .010), (.078, face - .020), (.074, face - .030)]
    ring(disc, "cover", out, wave=wave if level.small else None)
    ring([(.074, face - .030), (.062, face - .034), (.050, face - .034)], "black", out, every=2)
    ring([(.050, face - .034), (.046, face - .012), (.040, face - .006), (.031, face - .005), (.028, face - .010), (.027, face - .026), (0, face - .026)], "metal",
         lambda P: P * [0, 1, 1] + [.02, 0, 0], fine=False, tint=(.62, .62, .66), every=2)
    if level.small:
        for r, count, size in ((.1965, 10, .0052), (.094, 10, .0040)):      # bolt holes
            for k in range(count):
                a, b = 2 * np.pi * (k + .5) / count, np.linspace(0, 2 * np.pi, 9)[:-1]
                x = np.interp(-r, [-q[0] for q in disc], [q[1] for q in disc]) + .0012
                hole = np.stack([0 * b + x, r * np.cos(a) + size * np.cos(b), r * np.sin(a) + size * np.sin(b)], 1)
                pile.add("black", fm.cap(hole, (1, 0, 0)), (.2, .2, .2))


PARTS = (long_body, sidepods, louvres, airbox, floor, front_wing, rear_wing, tail, suspension, front_uprights, rear_uprights, halo, mirrors, small_parts, cockpit, driver, steering, forearms)
APART = (front_uprights, steering, forearms)                  # in the finest level these are meshes of their own


def build(level, only=None):
    """The body's pile of parts at one level of detail. only: names of parts; otherwise all that
    belong to the body at that level."""
    body, pile = Body(), Pile()
    for part in PARTS:
        if part.__name__ in only if only is not None else not (level.small and part in APART):
            part(pile, level.rough(ROUGH.get(part.__name__, 1)), body)
    return pile


def build_apart(level):
    """{mesh name: (pile, where it goes)} of the parts that turn."""
    out = {}
    for name, part, side, at in (("upright_fl", "front_uprights", 1, ANCHORS["hub_fl"]), ("upright_fr", "front_uprights", -1, ANCHORS["hub_fr"]), ("steering", "steering", 0, ANCHORS["steer"]),
                                ("forearm_l", "forearms", 1, ANCHORS["elbow_l"]), ("forearm_r", "forearms", -1, ANCHORS["elbow_r"])):
        pile = build(level, [part])
        pile.parts = [(material, mesh.moved(*-np.array(at)), tint, chart) for material, mesh, tint, chart in pile.parts if side * mesh.P[:, 0].mean() >= 0]
        out[name] = (pile, at)
    return out


def assembled(level):
    """The whole car with its wheels on: (mesh name, material, Mesh, chart) for each part."""
    out = [("body", p[0], p[1], p[3]) for p in build(level).parts]
    if level.small:
        for name, (pile, at) in build_apart(level).items():
            out += [(name, p[0], p[1].moved(*at), p[3]) for p in pile.parts]
    for which, (x, y, z) in HUB.items():
        for p in build_wheel(level, which).parts:
            out += [("wheel_" + which, p[0], p[1].moved(x, y, z), p[3]), ("wheel_" + which, p[0], p[1].turned(np.diag([-1, 1, -1])).moved(-x, y, z), p[3])]
    return out


def build_wheel(level, which):
    pile = Pile()
    wheel(pile, level, which)
    return pile


# ---- prints: thin skins over the body, for the numbers and logos the page draws

def prints(pile, lift=.003, tol=.0005):
    """Each place: its middle, the way its picture runs to the right and down, its size in metres,
    and the charts it lies on. Lines are cast from outside, square to the picture. lift: how far
    the print floats over the paint."""
    on = {}
    for material, mesh, _, chart in pile.parts:
        if chart:
            on.setdefault(chart, []).append(mesh)
    tilt = lambda degrees: (np.cos(np.radians(degrees)), np.sin(np.radians(degrees)))      # noqa: E731
    c14, s14 = tilt(14)                             # the nose's slope
    places = [("number_nose", (0, .526, 2.060), (1, 0, 0), (0, -s14, c14), (.235, .22), ("tub",)),
              ("logo_nose", (0, .425, 2.475), (1, 0, 0), (0, -s14, c14), (.165, .18), ("tub",)),
              ("logo_rearwing", (0, .885, -2.325), (-1, 0, 0), (0, -.69, .724), (.76, .128), ("drs",))]
    for k, s in (("l", 1), ("r", -1)):
        (up, out), (c9, s9) = tilt(33), tilt(9)
        places += [(f"number_cover_{k}", (s * .16, .775, -.560), (0, 0, -s), (s * out, -up, 0), (.42, .215), ("cover",)),
                   (f"logo_cover_{k}", (s * .75, .418, .045), (0, -s * s9, -s * c9), (0, -c9, s9), (.72, .165), ("pod",))]
    for name, middle, right, down, (wide, tall), charts in places:
        right, down = np.array(right, float), np.array(down, float)
        way = np.cross(right, down)                 # v runs down, so this points into the body
        a, b = np.linspace(-.5, .5, 25), np.linspace(-.5, .5, 13)
        start = np.array(middle) - way * .3 + a[None, :, None] * wide * right + b[:, None, None] * tall * down
        far, normal = fm.cast(join([m for c in charts for m in on[c]]), start.reshape(-1, 3), way)
        if not np.isfinite(far).all():
            raise ValueError(f"the place for {name} runs off the body at {start.reshape(-1, 3)[~np.isfinite(far)][:3].round(3).tolist()}")
        normal = normal.reshape(start.shape)
        sheet = Sheet(start + far.reshape(start.shape[:2])[..., None] * way + normal * lift, None, normal)
        sheet.flip = float(np.sum(np.cross(np.gradient(sheet.P, axis=0), np.gradient(sheet.P, axis=1)) * normal)) < 0
        add_print(pile, name, sheet, a + .5, b + .5, tol)
    # the three letters wrap round the front of the halo
    path, way = halo_line()
    path, way = path[np.abs(path[:, 0]) < .145], way[np.abs(path[:, 0]) < .145]
    if path[0, 0] > 0:
        path, way = path[::-1], -way[::-1]
    up = unit(np.cross(np.cross(way, [0, 1.0, 0]), way))
    ahead = np.cross(way, up) * np.sign(np.cross(way, up)[:, 2:3])
    turn = np.radians(np.linspace(105, -12, 13))
    ring = path + np.sin(turn)[:, None, None] * up * .0265 + np.cos(turn)[:, None, None] * ahead * .0295
    normal = unit(np.sin(turn)[:, None, None] * up / .0265 + np.cos(turn)[:, None, None] * ahead / .0295)
    sheet = Sheet(ring + normal * lift * .8, None, normal)
    sheet.flip = float(np.sum(np.cross(np.gradient(sheet.P, axis=0), np.gradient(sheet.P, axis=1)) * normal)) < 0
    add_print(pile, "code_halo", sheet, np.linspace(0, 1, len(path)), np.linspace(0, 1, 13), tol)


def add_print(pile, name, sheet, u, v, tol):
    rows = fm._keep(np.swapaxes(sheet.P, 0, 1), np.swapaxes(sheet.N, 0, 1), tol, .25 if tol < .001 else 2, False)
    cols = fm._keep(sheet.P, sheet.N, tol, .25 if tol < .001 else 2, False)
    mesh = sheet.mesh(rows=rows, cols=cols)
    mesh.UV = np.stack(np.meshgrid(u[cols], v[rows]), -1).reshape(-1, 2)
    pile.add("decal:" + name, mesh)
    if tol < .001:
        s, t = sheet.lengths()
        print(f"print {name}: {t[:, -1].mean():.3f} x {s[-1].mean():.3f} m")


# ---- how open each place is to the sky

class Shade:
    """Looks round from places on the car for what stands in the way of the light."""

    def __init__(self, meshes, rays=64, ground=True):
        from mathutils.bvhtree import BVHTree
        whole = join(meshes)
        self.tree, self.ground = BVHTree.FromPolygons(whole.P.tolist(), whole.F.tolist()), ground
        k = np.arange(rays) + .5                    # spread evenly, more of them near the normal
        high, turn = np.sqrt(1 - k / rays), np.pi * (1 + 5 ** .5) * k
        flat = np.sqrt(1 - high ** 2)
        self.ways = np.stack([flat * np.cos(turn), flat * np.sin(turn), high], 1)

    def at(self, P, N, lift=.003):
        """0 (shut in) to 1 (open) at each place."""
        cast, out = self.tree.ray_cast, np.zeros(len(P))
        side = unit(np.cross(N, np.where(np.abs(N[:, 1:2]) < .9, [[0, 1.0, 0]], [[1.0, 0, 0]])))
        other = np.cross(N, side)
        start = P + N * lift
        for i in range(len(P)):
            ways = self.ways @ np.stack([side[i], other[i], N[i]])
            at, total = start[i], 0.0
            here = at.tolist()
            for w in ways.tolist():
                hit = cast(here, w, 3.0)
                if hit[0] is not None:
                    total += min(hit[3] / 3.0, 1) ** 2 * .5     # far things still pass some light on
                elif self.ground and w[1] < -1e-3:
                    far = -here[1] / w[1]           # the ground: bright beside the car, dark under it
                    x, z = abs(here[0] + far * w[0]), here[2] + far * w[2]
                    beside = max(x - .72, z - 2.75, -2.25 - z) / .35
                    total += .12 + .88 * min(max(beside, 0), 1)
                else:
                    total += 1
            out[i] = total / len(ways)
        return out


# ---- the file

MATERIALS = {
    "paint": {"kind": "paint", "mask": "car_mask.webp", "normal": "car_paint_n.webp", "orm": "car_orm.webp", "coat": 1},
    "suit": {"kind": "paint", "metal": 0, "rough": .9, "coat": 0},
    "carbon": {"kind": "carbon", "color": [.21, .21, .22], "rough": .42, "coat": .45},
    "cover": {"kind": "carbon", "color": [.16, .16, .165], "rough": .5, "coat": .15},
    "black": {"kind": "solid", "color": [.11, .11, .115], "rough": .85},
    "metal": {"kind": "solid", "color": [.80, .80, .82], "metal": 1, "rough": .34},
    "rim": {"kind": "solid", "color": [.30, .30, .315], "metal": .8, "rough": .42},
    "rubber": {"kind": "rubber", "color": [.165, .165, .17], "rough": .72, "albedo": "car_rubber.webp", "normal": "car_rubber_n.webp", "repeat": [3, 3]},
    "compound": {"kind": "compound", "albedo": "car_tyre.webp", "rough": .72},
    "cloth": {"kind": "solid", "rough": .92},
    "plastic": {"kind": "solid", "rough": .45},
    "visor": {"kind": "solid", "color": [.10, .11, .15], "metal": .4, "rough": .08, "coat": 1},
    "mirror": {"kind": "solid", "color": [.86, .88, .92], "metal": 1, "rough": .05},
    "tcam": {"kind": "solid", "color": [.13, .13, .135], "rough": .35, "coat": .5},
    "dash": {"kind": "solid", "albedo": "car_wheel.webp", "rough": .42, "coat": .25},
    "screen": {"kind": "light", "albedo": "car_screen.webp", "glow": 1.1},
    "lamp": {"kind": "light", "glow": 1.4},
    "rain_light": {"kind": "light", "color": [1, .10, .07], "glow": .7},
}
PICTURED = ("paint", "rubber", "compound", "screen", "dash")       # the others need no uv
ANCHORS = {"hub_fl": HUB["front"], "hub_fr": (-HUB["front"][0],) + HUB["front"][1:], "hub_rl": HUB["rear"], "hub_rr": (-HUB["rear"][0],) + HUB["rear"][1:],
           "eye": EYE.tolist(), "steer": STEER.tolist(), "steer_axis": WHEEL_FRAME[2].tolist(),
           "elbow_l": ELBOW.tolist(), "elbow_r": (ELBOW * [-1, 1, 1]).tolist(), "wrist_l": (STEER + WHEEL_FRAME.T @ WRIST).tolist(), "wrist_r": (STEER + WHEEL_FRAME.T @ (WRIST * [-1, 1, 1])).tolist(), "rain_light": (0, .326, -2.444), "tcam": (0, 1.040, -.030)}
WEIGHTS = {"intake": .7, "plate_in": .7, "flap0": .75, "flap1": .75, "flap2": .75, "flap3": .75, "halo": .7, "pillar": .7, "mirror": .8, "helmet": 1.25}


def collect(pile, atlas, shade, level, at=(0, 0, 0)):
    """The pile as parts for tkm.write, one per material, with the shade in the tint's alpha.
    at: where the mesh stands on the car."""
    bags = {}
    for material, mesh, tint, chart in pile.parts:
        if material.startswith("decal:") or material in PICTURED:
            uv = atlas.place(chart, mesh.UV) if material == "paint" else mesh.UV
            tangent = None
        else:
            uv, tangent = np.zeros((len(mesh.P), 2)), np.broadcast_to([1.0, 0, 0, 1], (len(mesh.P), 4))
        bags.setdefault(material, []).append((mesh, uv, tangent, np.broadcast_to(tint, (len(mesh.P), 3))))
    parts = []
    for material, bag in sorted(bags.items()):
        whole = join([b[0] for b in bag])
        open_to_sky = np.ones(len(whole.P)) if MATERIALS.get(material, {}).get("kind") == "light" else shade.at(whole.P + at, whole.N)
        color = np.concatenate([np.concatenate([b[3] for b in bag]), open_to_sky[:, None]], 1)
        parts.append({"material": material, "position": whole.P, "normal": whole.N, "uv": np.concatenate([b[1] for b in bag]),
                      "tangent": None if bag[0][2] is None else np.concatenate([b[2] for b in bag]), "color": color, "index": whole.F})
    return parts


def main(folder):
    import gzip
    import time
    start = time.time()
    say = lambda text: print(f"{time.time() - start:6.1f} s  {text}", flush=True)      # noqa: E731
    os.makedirs(folder, exist_ok=True)
    piles = [build(level) for level in LEVELS]
    apart = build_apart(LEVELS[0])
    wheels = {which: [build_wheel(level, which) for level in LEVELS] for which in HUB}
    solid = [part[2] for part in assembled(LEVELS[0])]
    prints(piles[0])
    prints(piles[1], .007, .003)
    count = [sum(len(p[1].F) for p in pile.parts) + 2 * sum(len(p[1].F) for w in wheels.values() for p in w[k].parts) for k, pile in enumerate(piles)]
    count[0] += sum(len(p[1].F) for pile, _ in apart.values() for p in pile.parts)
    say(f"shapes: {count} triangles with wheels")
    charts = {}
    for material, mesh, _, chart in piles[0].parts + wheels["front"][0].parts:
        if chart and chart not in charts:
            charts[chart] = mesh
    atlas = cp.Atlas(charts, WEIGHTS)
    say(f"atlas: {atlas.scale:.0f} dots a metre, {(atlas.chart >= 0).mean():.0%} used")
    mask, normal, orm = cp.paint_pictures(atlas)
    import bpy
    font = os.path.join(bpy.utils.resource_path("LOCAL"), cp.FONT)
    light, bumps = cp.rubber()
    sizes = {}
    for name, picture, quality in (("car_mask.webp", mask, 88), ("car_paint_n.webp", normal, 86), ("car_orm.webp", orm, 80), ("car_rubber.webp", light, 70),
                                   ("car_rubber_n.webp", bumps, 75), ("car_tyre.webp", cp.tyre_marks(font), 88), ("car_screen.webp", cp.dashboard(font), 88), ("car_wheel.webp", cp.wheel_face(font, FACE, SCREEN, BUTTONS, DIALS), 84)):
        sizes[name] = cp.save(folder, name, picture, quality)
    say("pictures: " + ", ".join(f"{k} {v // 1000}" for k, v in sizes.items()) + f" = {sum(sizes.values()) // 1000} KB")
    shade = Shade(solid)
    meshes = {"body": {"lods": [collect(pile, atlas, shade, k) for k, pile in enumerate(piles)], "anchors": ANCHORS}}
    for name, (pile, at) in apart.items():
        meshes[name] = {"lods": [collect(pile, atlas, shade, 0, at)]}
    for which in HUB:
        alone = Shade([p[1] for p in wheels[which][0].parts], ground=False)
        meshes["wheel_" + which] = {"lods": [collect(pile, atlas, alone, k) for k, pile in enumerate(wheels[which])]}
    say("shade")
    used = {p["material"] for mesh in meshes.values() for lod in mesh["lods"] for p in lod}
    looks = {k: v for k, v in MATERIALS.items() if k in used}
    looks.update({k: {"kind": "decal"} for k in sorted(used) if k.startswith("decal:")})
    path = os.path.join(folder, "car.tkm")
    tkm.write(path, meshes, looks)
    with open(path, "rb") as f:
        data = f.read()
    say(f"car.tkm: {len(data) // 1000} KB, {len(gzip.compress(data, 9)) // 1000} KB gzipped")


if __name__ == "__main__":
    main(os.path.join(HERE, "..", "..", "f1sim", "assets"))
