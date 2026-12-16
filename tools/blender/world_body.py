"""People. A pose (where the hips, feet and hands are) becomes a body of soft shapes melted together,
then a mesh, thinned to a number of triangles and dressed with the team's paint mask.

A figure faces +x, y is up, its right hand is towards +z. Sizes are those of a person of 1.78 m.
"""

import hashlib
import math
import os
import tempfile

import bpy
import numpy as np

from world_kit import WHITE, Kit, unit
from world_atlas import R, T

THIGH, SHIN, UPPER, FORE, ANKLE = 0.445, 0.435, 0.295, 0.262, 0.085
HIP, SHOULDER = 0.094, 0.194
SKINS = [(0.86, 0.68, 0.57), (0.78, 0.58, 0.46), (0.56, 0.39, 0.29), (0.37, 0.25, 0.19)]


# ---- shapes as distances: below zero inside

class Field:
    """A block of points in space, step apart, and how far each is from a surface."""

    def __init__(self, lo, hi, step):
        self.lo, self.step = np.asarray(lo, float), step
        self.n = np.ceil((np.asarray(hi, float) - lo) / step).astype(int) + 1
        self.d = np.full(tuple(self.n), 1.0, np.float32)

    def add(self, shape, middle, reach, k=0.03):
        """Melt a shape in; k is how far the two run together, reach how far the shape goes."""
        middle = np.asarray(middle, float)
        a = np.maximum(((middle - reach - self.lo) / self.step).astype(int), 0)
        b = np.minimum(((middle + reach - self.lo) / self.step).astype(int) + 2, self.n)
        if np.any(a >= b):
            return
        box = tuple(slice(i, j) for i, j in zip(a, b))
        P = np.stack(np.meshgrid(*[self.lo[i] + self.step * np.arange(a[i], b[i]) for i in range(3)], indexing="ij"), -1)
        e, d = shape(P), self.d[box]
        h = np.maximum(k - np.abs(d - e), 0) / k
        self.d[box] = np.minimum(d, e) - h * h * k / 4

    def points(self, limit):
        """The points closer to the surface than limit: their numbers and places."""
        at = np.nonzero(np.abs(self.d) < limit)
        return at, self.lo + self.step * np.stack(at, -1)

    def mesh(self):
        import openvdb
        grid = openvdb.FloatGrid(1.0)
        grid.copyFromArray(self.d)
        p, _, q = grid.convertToPolygons(0.0, 0.0)
        q = np.asarray(q, int)
        F = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        P = self.lo + np.asarray(p, float) * self.step
        t = P[F]
        if np.sum(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]) * self.normal(t.mean(1))) < 0:
            F = F[:, ::-1]
        return P, F

    def value(self, P):
        q = np.clip((P - self.lo) / self.step, 0, self.n - 1.001)
        i = q.astype(int)
        f = q - i
        out = 0
        for c in range(8):
            o = np.array([c >> 2 & 1, c >> 1 & 1, c & 1])
            w = np.prod(np.where(o, f, 1 - f), -1)
            j = i + o
            out = out + w * self.d[j[..., 0], j[..., 1], j[..., 2]]
        return out

    def normal(self, P):
        h = self.step * 1.2
        return unit(np.stack([self.value(P + h * e) - self.value(P - h * e) for e in np.eye(3)], -1))


def cone(a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a
    size = max(float(ab @ ab), 1e-9)

    def d(P):
        t = np.clip(((P - a) @ ab) / size, 0, 1)
        return np.linalg.norm(P - a - t[..., None] * ab, axis=-1) - (ra + (rb - ra) * t)
    return d, (a + b) / 2, math.sqrt(size) / 2 + max(ra, rb) + 0.07


def egg(middle, frame, radii):
    """frame: three directions as rows, radii: the half size along each."""
    middle, frame, radii = np.asarray(middle, float), np.asarray(frame, float), np.asarray(radii, float)

    def d(P):
        q = (P - middle) @ frame.T
        a, b = np.linalg.norm(q / radii, axis=-1), np.linalg.norm(q / radii ** 2, axis=-1)
        return a * (a - 1) / np.maximum(b, 1e-6)
    return d, middle, radii.max() + 0.07


def thin(P, F, count):
    """The same surface in about ``count`` triangles."""
    if len(F) <= count:
        return P, F
    me = bpy.data.meshes.new("thin")
    me.from_pydata(P.tolist(), [], F.tolist())
    ob = bpy.data.objects.new("thin", me)
    bpy.context.scene.collection.objects.link(ob)
    mod = ob.modifiers.new("thin", "DECIMATE")
    mod.ratio = count / len(F)
    out = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    out.calc_loop_triangles()
    p = np.array([v.co[:] for v in out.vertices])
    f = np.array([t.vertices[:] for t in out.loop_triangles])
    bpy.data.objects.remove(ob)
    bpy.data.meshes.remove(me)
    return p, f


# ---- the bones

def turned(pitch, yaw=0.0, roll=0.0):
    """Front, up and right of something pitched forward, then turned to its right (degrees)."""
    a, b, c = math.radians(pitch), math.radians(yaw), math.radians(roll)
    front, up, right = np.array([math.cos(a), -math.sin(a), 0]), np.array([math.sin(a), math.cos(a), 0]), np.array([0, 0, 1.0])
    up, right = up * math.cos(c) + right * math.sin(c), right * math.cos(c) - up * math.sin(c)
    Y = np.array([[math.cos(b), 0, -math.sin(b)], [0, 1, 0], [math.sin(b), 0, math.cos(b)]])
    return np.array([Y @ front, Y @ up, Y @ right])


def joint(a, b, l1, l2, hint):
    """Knee or elbow between a and b, bent towards hint; and where the limb really ends."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    v = b - a
    far = np.linalg.norm(v)
    d, far = v / far, min(far, (l1 + l2) * 0.995)
    x = (l1 * l1 - l2 * l2 + far * far) / (2 * far)
    side = unit(np.asarray(hint, float) - d * np.dot(hint, d))
    return a + d * x + side * math.sqrt(max(l1 * l1 - x * x, 0)), a + d * far


class Bones:
    """Places of the joints for a pose:

    hips (x, y, z); bend (pitch of the hips, pitch of the chest); yaw, twist, roll of the trunk; look (pitch, yaw);
    feet and hands: [left, right], each ((x, y, z), bend the knee or elbow towards (x, y, z), ...) and then for a
    foot (pitch, yaw), for a hand (direction, palm, curl)."""

    def __init__(self, hips, bend=(0, 0), yaw=0.0, twist=0.0, roll=0.0, look=(0, 0), feet=None, hands=None):
        self.f0, self.f1 = turned(bend[0], yaw), turned(bend[1], yaw + twist, roll)
        fm = turned((bend[0] + bend[1]) / 2, yaw + twist / 2, roll / 2)
        self.hips = np.asarray(hips, float)
        self.waist = self.hips + self.f0[1] * 0.13
        self.chest = self.waist + fm[1] * 0.21
        self.neck = self.chest + self.f1[1] * 0.175
        self.fh = turned(look[0], yaw + twist + look[1])
        self.head = self.neck + self.f1[1] * 0.085 + self.fh[1] * 0.105 + self.fh[0] * 0.025
        self.legs, self.arms = [], []
        for s, (at, hint, pitch, turn) in zip((-1, 1), feet):
            hip = self.hips - self.f0[1] * 0.035 + self.f0[2] * s * HIP
            knee, ankle = joint(hip, at, THIGH, SHIN, hint)
            self.legs.append((hip, knee, ankle, turned(pitch, yaw + turn), unit(hint)))
        for s, (at, hint, way, palm, curl) in zip((-1, 1), hands):
            shoulder = self.neck - self.f1[1] * 0.06 + self.f1[2] * s * SHOULDER
            elbow, wrist = joint(shoulder, at, UPPER, FORE, hint)
            h = unit(way if way is not None else wrist - elbow)
            n = unit(np.asarray(palm, float) - h * np.dot(palm, h))
            self.arms.append((shoulder, elbow, wrist, np.array([h, n, np.cross(h, n)]), curl))


# ---- the body

def _suit(b, loose=0.0, seed=1):
    """Trunk, arms and legs in their clothes."""
    joints = np.array([b.hips, b.neck] + [p for leg in b.legs for p in leg[:3]] + [p for arm in b.arms for p in arm[:3]])
    f = Field(joints.min(0) - 0.24, joints.max(0) + 0.24, 0.0085)
    g = loose
    trunk = [egg(b.hips - b.f0[1] * 0.01, b.f0, (0.112 + g, 0.125, 0.166 + g)), egg(b.waist, b.f0, (0.104 + g, 0.14, 0.145 + g)),
             egg((b.waist + b.chest) / 2, b.f1, (0.114 + g, 0.15, 0.156 + g)), egg(b.chest + b.f1[1] * 0.02, b.f1, (0.12 + g, 0.15, 0.172 + g)),
             cone(b.arms[0][0] + b.f1[2] * 0.035, b.arms[1][0] - b.f1[2] * 0.035, 0.066, 0.066), cone(b.neck - b.f1[1] * 0.03, b.neck + b.f1[1] * 0.05, 0.07, 0.056)]
    for s in (-1, 1):
        trunk.append(egg(b.hips - b.f0[0] * 0.045 - b.f0[1] * 0.045 + b.f0[2] * s * 0.07, b.f0, (0.085, 0.09, 0.085)))
        trunk.append(cone(b.neck - b.f1[1] * 0.005 + b.f1[2] * s * 0.03, b.arms[(s + 1) // 2][0] + b.f1[1] * 0.012, 0.05, 0.05))
    for shape in trunk:
        f.add(*shape, k=0.06)
    for hip, knee, ankle, foot, _ in b.legs:
        low = ankle + (knee - ankle) * 0.1
        for shape, k in ((cone(hip, knee, 0.087 + g, 0.066 + g), 0.05), (cone(knee, ankle + (knee - ankle) * 0.3, 0.066 + g, 0.059 + g), 0.03),
                         (cone(ankle + (knee - ankle) * 0.34, low, 0.058 + g, 0.061 + g), 0.02)):
            f.add(*shape, k=k)
    for shoulder, elbow, wrist, _, _ in b.arms:
        for shape, k in ((cone(shoulder, elbow, 0.06 + g, 0.05 + g), 0.04), (cone(elbow, wrist, 0.05 + g, 0.037 + g), 0.025)):
            f.add(*shape, k=k)
    # folds: rings of cloth round the bent places
    rng = np.random.default_rng(seed)
    at, P = f.points(0.03)
    push = np.zeros(len(P))
    zones = [(b.waist + b.f0[1] * 0.05, b.f0[1], 0.1, 0.05, 0.006), (b.hips - b.f0[1] * 0.1, b.f0[1], 0.1, 0.055, 0.006)]
    for hip, knee, ankle, _, _ in b.legs:
        bent = 1 - np.dot(unit(knee - hip), unit(ankle - knee))
        zones += [(knee, unit(ankle - hip), 0.12, 0.05, 0.004 + 0.007 * min(bent, 1)), (ankle + (knee - ankle) * 0.2, unit(ankle - knee), 0.1, 0.04, 0.0075),
                  (hip + (knee - hip) * 0.18, unit(knee - hip), 0.1, 0.06, 0.005)]
    for shoulder, elbow, wrist, _, _ in b.arms:
        bent = 1 - np.dot(unit(elbow - shoulder), unit(wrist - elbow))
        zones += [(elbow, unit(wrist - shoulder), 0.1, 0.045, 0.004 + 0.005 * min(bent, 1)), (wrist + (elbow - wrist) * 0.2, unit(wrist - elbow), 0.07, 0.035, 0.005),
                  (shoulder + (elbow - shoulder) * 0.15, unit(elbow - shoulder), 0.08, 0.05, 0.005)]
    for middle, axis, reach, wave, deep in zones:
        q = P - middle
        near = np.exp(-np.sum(q * q, 1) / reach ** 2)
        tilt = unit(np.cross(axis, rng.normal(0, 1, 3)))
        t = q @ axis + 0.35 * (q @ tilt) + 0.012 * np.sin(q @ np.cross(axis, tilt) * 45 + rng.random() * 6)
        push += near * deep * (np.abs(np.sin(np.pi * t / wave + rng.random() * 3)) ** 0.8 * 2 - 1.2)
    f.d[at] += push.astype(np.float32)
    return f


def _boots(b):
    fields = []
    for _, knee, ankle, foot, _ in b.legs:
        t, u, w = foot
        f = Field(ankle - 0.24, ankle + 0.24, 0.008)
        for shape in (cone(ankle + unit(knee - ankle) * 0.1, ankle, 0.046, 0.046), egg(ankle - t * 0.012 - u * 0.04, foot, (0.06, 0.05, 0.043)),
                      egg(ankle + t * 0.085 - u * 0.047, foot, (0.1, 0.04, 0.047)), egg(ankle + t * 0.04 - u * 0.02, foot, (0.07, 0.045, 0.038))):
            f.add(*shape, k=0.035)
        P = f.lo + f.step * np.stack(np.meshgrid(*[np.arange(n) for n in f.n], indexing="ij"), -1)
        f.d = np.maximum(f.d, -((P - ankle) @ u + ANKLE)).astype(np.float32)
        fields.append(f)
    return fields


def _hands(b):
    fields = []
    for s, (_, elbow, wrist, (h, n, w), curl) in zip((-1, 1), b.arms):
        f = Field(wrist - 0.2, wrist + 0.2, 0.0065)
        w = w * (1 if np.dot(np.cross(h, n), w) > 0 else -1)
        f.add(*cone(wrist + unit(elbow - wrist) * 0.05, wrist + h * 0.02, 0.037, 0.031), k=0.02)
        f.add(*egg(wrist + h * 0.055, (h, n, w), (0.055, 0.022, 0.043)), k=0.02)
        c = math.radians(curl)
        for i in range(4):
            a = wrist + h * 0.092 + w * (i - 1.5) * 0.0195
            m = a + (h * math.cos(c * 0.6) + n * math.sin(c * 0.6)) * 0.04
            e = m + (h * math.cos(c * 1.5) + n * math.sin(c * 1.5)) * 0.036
            f.add(*cone(a, m, 0.0115, 0.0105), k=0.008)
            f.add(*cone(m, e, 0.0105, 0.009), k=0.008)
        thumb = wrist + h * 0.03 + w * 0.04 * s + n * 0.008
        f.add(*cone(thumb, thumb + unit(h * 0.6 + w * 0.5 * s + n * 0.6) * 0.06, 0.0135, 0.011), k=0.012)
        fields.append(f)
    return fields


def _along(P, joints):
    """Metres along a chain of joints, and the vector from the chain, for each point."""
    best = np.full(len(P), 1e9)
    s, off = np.zeros(len(P)), np.zeros((len(P), 3))
    run = 0.0
    for i, (a, b) in enumerate(zip(joints[:-1], joints[1:])):
        ab = b - a
        size = np.linalg.norm(ab)
        t = (P - a) @ ab / size ** 2
        c = np.clip(t, -9 if i == 0 else 0, 9 if i == len(joints) - 2 else 1)
        q = P - a - c[:, None] * ab
        d = np.linalg.norm(P - a - np.clip(t, 0, 1)[:, None] * ab, axis=1)
        win = d < best
        best = np.where(win, d, best)
        s = np.where(win, run + c * size, s)
        off = np.where(win[:, None], q, off)
        run += size
    return s, off, best


def _place(b, P, N, F):
    """Cuts the body into front and back of each piece of clothing; gives (points, normals, uv, triangles)."""
    mid, face = P[F].mean(1), unit(N[F].sum(1))
    parts = [("trunk", [b.hips - b.f0[1] * 0.1, b.waist, b.chest, b.neck + b.f1[1] * 0.04], 0.1, None)]
    parts += [("leg", leg, 0.066, leg[4]) for leg in b.legs]
    parts += [("arm", arm, 0.045, None) for arm in b.arms]
    score = []
    for kind, j, r, _ in parts:
        chain = [np.asarray(p) for p in j[:4 if kind == "trunk" else 3]]
        s, off, d = _along(mid, chain)
        d = d - r
        if kind == "trunk":
            side = np.abs(off @ b.f1[2])
            d = np.linalg.norm(off, axis=1) - 0.1 - 0.35 * np.minimum(side, 0.16)
            d = np.where((s < 0.02), d + (0.02 - s) * 2, d)
        else:
            d = np.where(s < (0.07 if kind == "arm" else 0.05), d + 0.08, d)
        score.append(d)
    who = np.argmin(score, 0)
    out = []
    for i, (kind, j, _, hint) in enumerate(parts):
        mine = who == i
        if not mine.any():
            continue
        chain = [np.asarray(p) for p in j[:4 if kind == "trunk" else 3]]
        long = sum(np.linalg.norm(y - x) for x, y in zip(chain[:-1], chain[1:]))
        for back in (0, 1):
            if kind == "trunk":
                front = b.f1[0]
            elif kind == "leg":
                front = hint
            else:
                front = unit(b.f1[2] * (1 if i == len(parts) - 1 else -1) - 0.2 * b.f1[0])
            sign = -1 if back else 1
            pick = mine & ((face @ front * sign > 0) | ((face @ front == 0) & (back == 0)))
            if not pick.any():
                continue
            used, inv = np.unique(F[pick].reshape(-1), return_inverse=True)
            p, n = P[used], N[used]
            s, off, _ = _along(p, chain)
            axis = unit(chain[-1] - chain[0])
            side = unit(np.cross(unit(front - axis * np.dot(front, axis)), axis)) if kind != "trunk" else b.f1[2]
            u = off @ side
            if kind == "trunk":
                st = np.stack([0.5 + u / 0.46, 1 - s / long], 1)
            else:
                st = np.stack([0.5 + u / (0.2 if kind == "leg" else 0.14), s / long], 1)
            if back:
                st[:, 0] = 1 - st[:, 0]
            name = {"trunk": "suit", "leg": "leg", "arm": "arm"}[kind] + ("_back" if back else "_front")
            out.append((name, p, n, np.clip(st, 0.005, 0.995), inv.reshape(-1, 3)))
    return out


def dome(k, material, middle, frame, radii, az, el, n, m, reg, tint=WHITE, chin=0.0, lift=0.0):
    """Part of a head-shaped shell: az and el are ranges in degrees (0 ahead, positive to the right)."""
    front, up, right = frame
    a, e = np.radians(np.linspace(*az, n + 1)), np.radians(np.linspace(*el, m + 1))
    A, E = np.meshgrid(a, e)
    x, y, z = np.cos(E) * np.cos(A), np.sin(E), np.cos(E) * np.sin(A)
    rx = np.where(x > 0, radii[0], radii[1]) + chin * np.clip(-y * 2.2, 0, 1) * np.clip(x, 0, 1)
    local = np.stack([x * rx, y * np.where(y > 0, radii[2], radii[3]), z * radii[4]], -1)
    local *= 1 + lift / np.linalg.norm(local, axis=-1, keepdims=True)
    nl = unit(np.stack([x / rx, y / np.where(y > 0, radii[2], radii[3]), z / radii[4]], -1))
    M = np.stack([front, up, right], 1)
    P, N = np.asarray(middle) + local @ M.T, nl @ M.T
    S_, T_ = np.meshgrid(np.linspace(0, 1, n + 1), np.linspace(1, 0, m + 1))
    i = (np.arange(m)[:, None] * (n + 1) + np.arange(n)[None, :]).reshape(-1)
    I = np.stack([i, i + n + 2, i + 1, i, i + n + 1, i + n + 2], 1).reshape(-1, 3)
    q = P.reshape(-1, 3)
    good = np.linalg.norm(np.cross(q[I[:, 1]] - q[I[:, 0]], q[I[:, 2]] - q[I[:, 0]]), axis=1) > 1e-9
    I = I[good]
    t = q[I[len(I) // 2]]
    if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), N.reshape(-1, 3)[I[len(I) // 2][0]]) < 0:
        I = I[:, ::-1]
    k.add(material, q, N.reshape(-1, 3), reg.uv(np.stack([S_, T_], -1)).reshape(-1, 2), I, tint)


HELMET = (0.142, 0.138, 0.142, 0.15, 0.12)
HEAD = (0.098, 0.1, 0.118, 0.125, 0.078)


def _helmet(k, b, lod, material="helmet", tint=WHITE):
    n, m = ((18, 9), (10, 5), (6, 3))[lod]
    c = b.head + b.fh[1] * 0.012
    dome(k, material, c, b.fh, HELMET, (-180, 180), (-62, 90), n, m, T["helmet"] if material == "helmet" else R["plain"], tint, chin=0.02)
    if lod < 2:
        dome(k, "prop", c, b.fh, HELMET, (-72, 72), (-15, 21), (10, 5)[lod], (3, 1)[lod], R["visor"], WHITE, chin=0.02, lift=0.004 if lod == 0 else 0.008)
    if lod == 0:                                       # the rim over the visor, and its hinges
        dome(k, "prop", c, b.fh, HELMET, (-78, 78), (20, 25), 10, 1, R["plain"], (0.06, 0.06, 0.065), chin=0.02, lift=0.008)


def _face(k, b, lod, skin, hair, cap=None, headset=False):
    n, m = ((14, 8), (8, 5), (5, 3))[lod]
    c = b.head
    dome(k, "prop", c, b.fh, HEAD, (-180, 180), (-70, 90), n, m, R["plain"], skin, chin=0.004)
    if lod == 0:                                       # nose and brow give the face a shape
        k.join(_egg_kit(c + b.fh[0] * 0.1 - b.fh[1] * 0.012, b.fh, (0.02, 0.024, 0.013), skin))
    top = cap if cap is not None else hair
    dome(k, "prop", c + b.fh[1] * 0.006, b.fh, HEAD, (-180, 180), (14 if cap is not None else 20, 90), n, max(2, m // 2), R["plain"], top, lift=0.01)
    if lod < 2:
        dome(k, "prop", c, b.fh, HEAD, (70, 290), (-38, 18), n // 2, 2, R["plain"], hair, lift=0.008)
    if cap is not None and lod < 2:                    # the peak
        f, u, r = b.fh
        a = np.linspace(-1.1, 1.1, 7 if lod == 0 else 4)
        inner = [c + f * (0.1 * math.cos(t)) + r * (0.084 * math.sin(t)) + u * 0.035 for t in a]
        outer = [c + f * (0.1 * math.cos(t) + 0.075 * math.cos(t * 0.8)) + r * (0.086 * math.sin(t)) + u * 0.022 for t in a]
        P, q = np.array(inner + outer), len(a)
        I = np.array([t for i in range(q - 1) for t in ((i, i + 1, i + 1 + q), (i, i + 1 + q, i + q))])
        uv = R["plain"].uv(np.full((len(P), 2), 0.5))
        if np.dot(np.cross(P[I[0][1]] - P[I[0][0]], P[I[0][2]] - P[I[0][0]]), u) < 0:
            I = I[:, ::-1]
        k.add("prop", P, np.tile(u, (len(P), 1)), uv, I, top)
        k.add("prop", P, np.tile(-u, (len(P), 1)), uv, I[:, ::-1], np.array(top) * 0.7)
    if headset and lod < 2:
        f, u, r = b.fh
        a = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 9 if lod == 0 else 5)
        k.tube("prop", [c + r * 0.1 * math.sin(t) + u * (0.135 * math.cos(t) + 0.004) for t in a], 0.009, 4 if lod == 0 else 3, R["plain"], (0.06, 0.06, 0.065), caps=False)
        for s in (-1, 1):
            k.tube("prop", [c + r * s * 0.076, c + r * s * 0.108], 0.036, 8 if lod == 0 else 5, R["plain"], (0.08, 0.08, 0.085))


def _egg_kit(middle, frame, radii, tint):
    k = Kit()
    dome(k, "prop", middle, frame, (radii[0], radii[0], radii[1], radii[1], radii[2]), (-100, 100), (-70, 80), 4, 3, R["plain"], tint)
    return k


_made = {}
KEPT = os.path.join(tempfile.gettempdir(), "f1sim_bodies")      # finished bodies, so a rebuild is quick
with open(__file__, "rb") as _f:
    _SOURCE = _f.read()


def _kept(what, make):
    """make()'s arrays, from the last run if nothing about them changed."""
    path = os.path.join(KEPT, hashlib.sha1(_SOURCE + repr(what).encode()).hexdigest() + ".npz")
    if os.path.exists(path):
        with np.load(path) as f:
            return [f[f"a{i}"] for i in range(len(f.files))]
    out = make()
    os.makedirs(KEPT, exist_ok=True)
    np.savez_compressed(path, **{f"a{i}": a for i, a in enumerate(out)})
    return out


def person(k, name, pose, lod, counts=((2100, 130, 170), (480, 36, 40), (120, 12, 10)), outfit=None, loose=0.0, seed=1):
    """Adds a figure to the kit. ``name`` keeps its body for the other levels of detail.

    outfit: None for a team's suit and helmet, or a dict: top, legs (tints; "suit": team paint), skin, hair, and
    perhaps cap, headset, short (bare arms), helmet (a tint).
    """
    b = Bones(**pose)
    o = outfit or {}

    def make():
        if name not in _made:
            fields = [_suit(b, loose, seed), *_boots(b), *_hands(b)]
            _made[name] = [(f, f.mesh()) for f in fields]
        out = []
        for (f, mesh), count in zip(_made[name], (counts[lod][0], counts[lod][1], counts[lod][1], counts[lod][2], counts[lod][2])):
            p, t = thin(*mesh, count)
            out += [p, f.normal(p), t]
        return out
    made = _kept((name, pose, loose, seed, counts[lod]), make)
    P, N, F = made[:3]
    for region, p, n, st, tri in _place(b, P, N, F):
        what = region.split("_")[0]
        look = "suit" if outfit is None else o["legs"] if what == "leg" else o["top"]
        if isinstance(look, str):
            k.add("suit", p, n, T[region].uv(st), tri)
        else:
            tint = np.tile(np.asarray(look, float), (len(p), 1))
            if what == "arm" and o.get("short"):
                tint[st[:, 1] > 0.45] = o["skin"]
            k.add("prop", p, n, R["cloth"].uv(np.stack([st[:, 0], st[:, 1]], 1)), tri, tint)
    for p, n, t in (made[3:6], made[6:9]):
        k.add("prop", p, n, np.tile(R["plain"].uv([0.5, 0.5]), (len(p), 1)), t, o.get("shoes", (0.075, 0.075, 0.08)))
    for p, n, t in (made[9:12], made[12:15]):
        k.add("prop", p, n, np.tile(R["plain"].uv([0.5, 0.5]), (len(p), 1)), t, o["skin"] if o and not o.get("gloves") else (0.09, 0.09, 0.095))
    if not o:
        _helmet(k, b, lod)
    elif o.get("helmet"):
        _helmet(k, b, lod, "prop", o["helmet"])
    else:
        _face(k, b, lod, o["skin"], o["hair"], o.get("cap"), o.get("headset", False))
    return b
