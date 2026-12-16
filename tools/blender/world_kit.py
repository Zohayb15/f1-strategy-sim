"""A small mesh kit for the circuit's props: boxes, tubes, plates and picture regions.

Everything is modelled straight in the file's space: x to the front, y up, z along the module.
A Kit collects triangles with normals, picture coordinates and tints; ``finish`` welds them into
a lod, ``shade`` bakes the ambient occlusion, and ``parts`` gives what tkm.write wants.
"""

import math

import numpy as np

WHITE = (1.0, 1.0, 1.0)


# ---- picture regions

class Region:
    """A rectangle of a picture. s goes left to right and t top to bottom, both 0..1."""

    def __init__(self, box, metres):
        self.u0, self.v0, self.u1, self.v1 = box
        self.w, self.h = metres

    def uv(self, st):
        st = np.asarray(st, float)
        return np.stack([self.u0 + (self.u1 - self.u0) * st[..., 0],
                         self.v0 + (self.v1 - self.v0) * st[..., 1]], -1)

    def piece(self, w, h, rng=None):
        """(s0, t0, s1, t1): a piece w by h metres, at a random place; all of it if it's too small."""
        fw, fh = min(1.0, w / self.w), min(1.0, h / self.h)
        a, b = (rng.random(), rng.random()) if rng is not None else (0.5, 0.5)
        return (a * (1 - fw), b * (1 - fh), a * (1 - fw) + fw, b * (1 - fh) + fh)

    def part(self, s0, t0, s1, t1):
        """A smaller region inside this one."""
        (a, b), (c, d) = self.uv([s0, t0]), self.uv([s1, t1])
        return Region((a, b, c, d), (self.w * abs(s1 - s0), self.h * abs(t1 - t0)))


class Metres:
    """Picture coordinates in metres, for the tiling ground pictures."""
    w = h = 1.0

    def uv(self, st):
        return np.asarray(st, float)

    def piece(self, w, h, rng=None):
        return (0.0, 0.0, w, h)


METRES = Metres()
FULL = Region((0, 0, 1, 1), (1, 1))      # the whole of a picture, as decals want it


def pack(sizes, width, height, gap=6):
    """Places {name: (px, px)} on shelves; returns {name: (x, y)}. Same input, same result."""
    spots, x, y, shelf = {}, gap, gap, 0
    for name in sorted(sizes, key=lambda k: (-sizes[k][1], -sizes[k][0], k)):
        w, h = sizes[name]
        if x + w + gap > width:
            x, y, shelf = gap, y + shelf + gap, 0
        if y + h + gap > height or w + 2 * gap > width:
            raise ValueError(f"picture is full at {name} ({x}, {y}, {w}, {h})")
        spots[name] = (x, y)
        x, shelf = x + w + gap, max(shelf, h)
    return spots


# ---- vectors

def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def matrix(move=(0, 0, 0), turn=0.0, tilt=0.0, roll=0.0, scale=1.0):
    """Scale, then roll about x, tilt about z, turn about y (degrees), then move."""
    a, b, c = math.radians(turn), math.radians(tilt), math.radians(roll)
    Y = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Z = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    X = np.array([[1, 0, 0], [0, math.cos(c), -math.sin(c)], [0, math.sin(c), math.cos(c)]])
    M = np.eye(4)
    M[:3, :3] = Y @ Z @ X @ np.diag(np.broadcast_to(np.asarray(scale, float), 3))
    M[:3, 3] = move
    return M


def frames(path, closed=False, up=None):
    """Two directions across a path at each of its points, turning as little as possible."""
    path = np.asarray(path, float)
    n = len(path)
    if closed:
        along = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    else:
        along = np.zeros_like(path)
        along[1:-1] = unit(unit(path[2:] - path[1:-1]) + unit(path[1:-1] - path[:-2]))
        along[0], along[-1] = unit(path[1] - path[0]), unit(path[-1] - path[-2])
    if up is None:
        up = (0, 1, 0) if abs(along[0][1]) < 0.9 else (1, 0, 0)
    side = np.cross(up, along[0])
    sides = []
    for i in range(n):
        side = unit(side - along[i] * np.dot(side, along[i]))
        sides.append(side)
    sides = np.array(sides)
    return sides, np.cross(along, sides), along


# ---- the kit

class Kit:
    def __init__(self, seed=1):
        self.chunks = []                 # (material, points, normals, uv, tint, triangles)
        self.anchors = {}
        self.rng = np.random.default_rng(seed)

    # -- plumbing
    def add(self, material, P, N, UV, I, tint=WHITE):
        P = np.asarray(P, float).reshape(-1, 3)
        C = np.empty((len(P), 4))
        tint = np.asarray(tint, float)
        C[:, :3] = tint[..., :3]
        C[:, 3] = 1.0 if tint.shape[-1] < 4 else tint[..., 3]
        self.chunks.append((material, P, unit(np.asarray(N, float).reshape(-1, 3)),
                            np.asarray(UV, float).reshape(-1, 2), C,
                            np.asarray(I, np.int64).reshape(-1, 3)))
        return self

    def join(self, other, move=(0, 0, 0), turn=0.0, tilt=0.0, roll=0.0, scale=1.0, M=None,
             tint=None, swap=None):
        """Copy another kit in. ``swap`` renames materials; a mirroring scale keeps faces outside."""
        M = matrix(move, turn, tilt, roll, scale) if M is None else M
        A = M[:3, :3]
        flip = np.linalg.det(A) < 0
        B = np.linalg.inv(A).T
        for material, P, N, UV, C, I in other.chunks:
            C = C.copy()
            if tint is not None:
                C[:, :3] *= np.asarray(tint, float)
            self.chunks.append(((swap or {}).get(material, material), P @ A.T + M[:3, 3],
                                unit(N @ B.T), UV, C, I[:, ::-1] if flip else I))
        return self

    def triangles(self):
        return sum(len(c[5]) for c in self.chunks)

    def points(self):
        return np.concatenate([c[1] for c in self.chunks])

    # -- flat pieces
    def quad(self, material, a, b, c, d, reg, tint=WHITE, st=(0, 0, 1, 1), cut=(1, 1), both=False,
             normal=None):
        """a b c d: bottom left, bottom right, top right, top left, seen from outside."""
        a, b, c, d = (np.asarray(v, float) for v in (a, b, c, d))
        nu, nv = cut
        u, v = np.meshgrid(np.linspace(0, 1, nu + 1), np.linspace(0, 1, nv + 1))
        u, v = u.reshape(-1, 1), v.reshape(-1, 1)
        P = (a * (1 - u) + b * u) * (1 - v) + (d * (1 - u) + c * u) * v
        N = np.cross(b - a, d - a) + np.cross(c - b, a - b) if normal is None else np.asarray(normal, float)
        s0, t0, s1, t1 = st
        UV = reg.uv(np.hstack([s0 + (s1 - s0) * u, t1 + (t0 - t1) * v]))
        i = (np.arange(nv)[:, None] * (nu + 1) + np.arange(nu)[None, :]).reshape(-1)
        I = np.stack([i, i + 1, i + nu + 2, i, i + nu + 2, i + nu + 1], 1).reshape(-1, 3)
        tints = np.asarray(tint, float)
        if tints.ndim == 2 and len(tints) == 4:          # one tint per corner
            tints = ((tints[0] * (1 - u) + tints[1] * u) * (1 - v)
                     + (tints[3] * (1 - u) + tints[2] * u) * v)
        self.add(material, P, np.broadcast_to(N, P.shape), UV, I, tints)
        if both:
            self.add(material, P, np.broadcast_to(-np.asarray(N), P.shape), UV, I[:, ::-1], tints)
        return self

    def panel(self, material, middle, w, h, face, reg, tint=WHITE, st=(0, 0, 1, 1), cut=(1, 1),
              up=(0, 1, 0), both=False):
        """A flat rectangle w by h round a middle point, facing ``face``."""
        n, up = unit(face), np.asarray(up, float)
        up = unit(up - n * np.dot(up, n))
        right = np.cross(up, n)
        m, r, t = np.asarray(middle, float), right * w / 2, up * h / 2
        return self.quad(material, m - r - t, m + r - t, m + r + t, m - r + t, reg, tint, st, cut, both, n)

    def box(self, material, lo, hi, reg, tint=WHITE, bevel=0.0, skip="", cut=None, whole=False,
            tints=None, st_all=None):
        """A box from lo to hi. ``skip`` leaves sides out: any of "x X y Y z Z" (capital: the high side).

        With a bevel the 24 corner points are shared with the bevel, so light runs round the edge.
        ``cut`` is the longest piece in metres (for the baked shade); ``whole`` shows the whole
        region on every side instead of a piece at true scale, ``st_all`` a chosen window of it;
        ``tints`` gives a side its own tint.
        """
        lo, hi = np.minimum(lo, hi).astype(float), np.maximum(lo, hi).astype(float)
        size = hi - lo
        b = min(bevel, 0.45 * size.min())
        sides = {"x": ((-1, 0, 0), 2, 1), "X": ((1, 0, 0), 2, 1), "y": ((0, -1, 0), 2, 0),
                 "Y": ((0, 1, 0), 2, 0), "z": ((0, 0, -1), 0, 1), "Z": ((0, 0, 1), 0, 1)}
        corner = {}
        P, N, UV, C, I, at = [], [], [], [], [], 0
        for key, (n, iu, iv) in sides.items():
            if key in skip:
                continue
            n = np.array(n, float)
            axis = int(np.argmax(np.abs(n)))
            up = np.zeros(3)
            up[iv] = 1.0
            if axis == 1:
                up = np.array([0, 0, 1.0]) if n[1] > 0 else np.array([0, 0, 1.0])
            right = np.cross(up, n)
            ui, vi = int(np.argmax(np.abs(right))), int(np.argmax(np.abs(up)))
            w, h = size[ui], size[vi]
            nu = nv = 1
            if cut:
                nu, nv = max(1, math.ceil(w / cut)), max(1, math.ceil(h / cut))
            middle = (lo + hi) / 2 + n * size[axis] / 2
            s0, t0, s1, t1 = st_all or ((0, 0, 1, 1) if whole else reg.piece(w, h, self.rng))
            col = (tints or {}).get(key, tint)
            for j in range(nv + 1):
                for i in range(nu + 1):
                    a, c = i / nu - 0.5, j / nv - 0.5
                    P.append(middle + right * a * (w - 2 * b) + up * c * (h - 2 * b))
                    N.append(n)
                    UV.append((s0 + (s1 - s0) * (a + 0.5), t1 + (t0 - t1) * (c + 0.5)))
                    C.append(col)
                    if i in (0, nu) and j in (0, nv):
                        where = [0, 0, 0]
                        where[axis] = int(n[axis])
                        where[ui] = int(np.sign(a * right[ui]))
                        where[vi] = int(np.sign(c * up[vi]))
                        corner[key, tuple(where)] = at + j * (nu + 1) + i
            for j in range(nv):
                for i in range(nu):
                    k = at + j * (nu + 1) + i
                    I += [(k, k + 1, k + nu + 2), (k, k + nu + 2, k + nu + 1)]
            at = len(P)
        if b > 0 and not cut:
            names = {(0, -1): "x", (0, 1): "X", (1, -1): "y", (1, 1): "Y", (2, -1): "z", (2, 1): "Z"}
            P3 = np.array(P)
            centre = (lo + hi) / 2

            def face(ids):
                q = P3[ids]
                n = np.cross(q[1] - q[0], q[2] - q[0])
                if np.dot(n, q.mean(0) - centre) < 0:
                    ids = ids[::-1]
                for k in range(1, len(ids) - 1):
                    I.append((ids[0], ids[k], ids[k + 1]))

            for a in range(3):
                for c in range(a + 1, 3):
                    e = 3 - a - c
                    for sa in (-1, 1):
                        for sc in (-1, 1):
                            fa, fc = names[a, sa], names[c, sc]
                            if fa in skip or fc in skip:
                                continue
                            w = [0, 0, 0]
                            w[a], w[c] = sa, sc
                            lo_, hi_ = list(w), list(w)
                            lo_[e], hi_[e] = -1, 1
                            face([corner[fa, tuple(lo_)], corner[fa, tuple(hi_)],
                                  corner[fc, tuple(hi_)], corner[fc, tuple(lo_)]])
            for sx in (-1, 1):
                for sy in (-1, 1):
                    for sz in (-1, 1):
                        f = [names[0, sx], names[1, sy], names[2, sz]]
                        if any(k in skip for k in f):
                            continue
                        face([corner[k, (sx, sy, sz)] for k in f])
        return self.add(material, P, N, reg.uv(UV), I, np.array([np.asarray(c, float)[:3] for c in C]))

    # -- round and swept pieces
    def tube(self, material, path, radius, sides=8, reg=None, tint=WHITE, caps=True, closed=False,
             flat=False, st=(0, 0, 1, 1), up=None, squash=None, phase=0.0):
        """A tube along a path; radius is one number or one per point. ``squash``: (a, b) factors."""
        path = np.asarray(path, float)
        n, r = len(path), np.broadcast_to(np.asarray(radius, float), len(path))
        S, U, along = frames(path, closed, up)
        a = np.linspace(0, 2 * np.pi, sides + 1) + phase
        ka, kb = squash or (1.0, 1.0)
        ring = np.cos(a)[None, :, None] * S[:, None] * ka + np.sin(a)[None, :, None] * U[:, None] * kb
        nrm = np.cos(a)[None, :, None] * S[:, None] / ka + np.sin(a)[None, :, None] * U[:, None] / kb
        P = path[:, None] + ring * r[:, None, None]
        if not closed and n > 1:                             # lean the normals where it gets thinner
            far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            slope = np.gradient(r, np.maximum(far, np.arange(n) * 1e-6)) if n > 2 else np.full(
                n, (r[-1] - r[0]) / max(far[-1], 1e-6))
            nrm = unit(nrm) - along[:, None] * slope[:, None, None]
        s0, t0, s1, t1 = st
        rows = n + 1 if closed else n
        S_, T_ = np.meshgrid(np.linspace(s0, s1, sides + 1), np.linspace(t0, t1, rows))
        if closed:
            P, nrm = np.concatenate([P, P[:1]]), np.concatenate([nrm, nrm[:1]])
        tints = np.asarray(tint, float)
        if tints.ndim == 2:                                   # one tint per path point
            tints = np.repeat(tints if not closed else np.concatenate([tints, tints[:1]]), sides + 1, 0)
        k = sides + 1
        i = (np.arange(rows - 1)[:, None] * k + np.arange(sides)[None, :]).reshape(-1)
        I = np.stack([i, i + 1, i + k + 1, i, i + k + 1, i + k], 1).reshape(-1, 3)
        UV = reg.uv(np.stack([S_, T_], -1)).reshape(-1, 2)
        if flat:
            P2, N2, UV2, I2 = [], [], [], []
            P_, UV_ = P.reshape(-1, 3), UV
            for j in i:
                q = [j, j + 1, j + k + 1, j + k]
                m = unit(np.cross(P_[q[1]] - P_[q[0]], P_[q[3]] - P_[q[0]]))
                o = len(P2)
                P2 += [P_[x] for x in q]
                N2 += [m] * 4
                UV2 += [UV_[x] for x in q]
                I2 += [(o, o + 1, o + 2), (o, o + 2, o + 3)]
            self.add(material, P2, N2, UV2, I2, tint)
        else:
            self.add(material, P.reshape(-1, 3), nrm.reshape(-1, 3), UV, I, tints)
        if caps and not closed:
            for e, sign in ((0, -1), (n - 1, 1)):
                if r[e] < 1e-4:
                    continue
                ring_ = P[e, :sides]
                mid = reg.uv(np.stack([0.5 + 0.5 * np.cos(a[:sides]), 0.5 + 0.5 * np.sin(a[:sides])], -1)
                             * [s1 - s0, t1 - t0] + [s0, t0])
                I_ = [(0, j, j + 1) if sign > 0 else (0, j + 1, j) for j in range(1, sides - 1)]
                c = tints[e * k] if tints.ndim == 2 else tint
                self.add(material, ring_, np.broadcast_to(along[e] * sign, ring_.shape), mid, I_, c)
        return self

    def rod(self, material, a, b, radius, sides=6, reg=None, tint=WHITE, caps=False):
        return self.tube(material, [a, b], radius, sides, reg, tint, caps)

    def bar(self, material, a, b, w, h, reg, tint=WHITE, up=(0, 1, 0), caps=True, bevel=0.0):
        """A square bar from a to b, w wide and h high."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        f = unit(b - a)
        s = np.cross(up, f)
        if np.linalg.norm(s) < 1e-6:
            s = np.cross((1, 0, 0), f)
        s = unit(s)
        t = np.cross(f, s)
        k = Kit()
        k.rng = self.rng
        k.box(material, (-w / 2, -h / 2, 0), (w / 2, h / 2, np.linalg.norm(b - a)), reg, tint, bevel,
              "" if caps else "zZ")
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = s, t, f, a
        return self.join(k, M=M)

    def lathe(self, material, profile, sides=12, reg=None, tint=WHITE, M=None, st=(0, 0, 1, 1),
              sharp=40, arc=(0.0, 360.0)):
        """A profile [(radius, height), ...] turned round the y axis; corners over ``sharp`` degrees
        stay sharp. Give the profile from the bottom to the top for an outside surface."""
        profile = np.asarray(profile, float)
        pieces, start = [], 0
        step = unit(np.diff(profile, axis=0))
        for i in range(1, len(profile) - 1):
            if math.degrees(math.acos(np.clip(np.dot(step[i - 1], step[i]), -1, 1))) > sharp:
                pieces.append((start, i))
                start = i
        pieces.append((start, len(profile) - 1))
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(profile, axis=0), axis=1))])
        far /= max(far[-1], 1e-9)
        a = np.radians(np.linspace(arc[0], arc[1], sides + 1))
        s0, t0, s1, t1 = st
        M = np.eye(4) if M is None else M
        B = np.linalg.inv(M[:3, :3]).T
        flip = np.linalg.det(M[:3, :3]) < 0
        tints = np.asarray(tint, float)
        for e0, e1 in pieces:
            q = profile[e0:e1 + 1]
            d = np.zeros_like(q)
            ds = unit(np.diff(q, axis=0))
            d[:-1] += ds
            d[1:] += ds
            d = unit(d)
            nr, ny = d[:, 1], -d[:, 0]                        # right of the way up: outside
            m = len(q)
            P = np.stack([q[:, 0][:, None] * np.sin(a), np.broadcast_to(q[:, 1][:, None], (m, sides + 1)),
                          q[:, 0][:, None] * np.cos(a)], -1)
            N = np.stack([nr[:, None] * np.sin(a), np.broadcast_to(ny[:, None], (m, sides + 1)),
                          nr[:, None] * np.cos(a)], -1)
            S_, T_ = np.meshgrid(np.linspace(s0, s1, sides + 1), t1 + (t0 - t1) * far[e0:e1 + 1])
            k = sides + 1
            i = (np.arange(m - 1)[:, None] * k + np.arange(sides)[None, :]).reshape(-1)
            I = np.stack([i, i + 1, i + k + 1, i, i + k + 1, i + k], 1).reshape(-1, 3)
            P_ = P.reshape(-1, 3)
            area = np.linalg.norm(np.cross(P_[I[:, 1]] - P_[I[:, 0]], P_[I[:, 2]] - P_[I[:, 0]]), axis=1)
            I = I[area > 1e-10]
            c = tints
            if tints.ndim == 2:
                c = np.repeat(tints[e0:e1 + 1], sides + 1, 0)
            self.add(material, P_ @ M[:3, :3].T + M[:3, 3], N.reshape(-1, 3) @ B.T,
                     reg.uv(np.stack([S_, T_], -1)).reshape(-1, 2), I[:, ::-1] if flip else I, c)
        return self

    def sweep(self, material, profile, a, b, reg, tint=WHITE, closed=False, sharp=35, st=(0, 0, 1, 1),
              caps=False, along_cut=1, metres=False):
        """A profile [(x, y), ...] pushed along z from a to b. Seen from the end a (looking along +z)
        the profile runs with the outside on its left when it goes up."""
        profile = np.asarray(profile, float)
        if closed:
            profile = np.concatenate([profile, profile[:1]])
        step = np.diff(profile, axis=0)
        size = np.linalg.norm(step, axis=1)
        d = unit(step)
        n2 = np.stack([d[:, 1], -d[:, 0]], 1)
        far = np.concatenate([[0], np.cumsum(size)])
        s0, t0, s1, t1 = st
        P, N, UV, I = [], [], [], []
        m = len(step)
        col = np.asarray(tint, float)
        C = []
        for i in range(m):
            ends = []
            for j, other in ((i, i - 1), (i + 1, i + 1)):
                n = n2[i]
                o = other % m if closed else other
                if 0 <= o < m and math.degrees(math.acos(np.clip(np.dot(n2[i], n2[o]), -1, 1))) < sharp:
                    n = unit(n2[i] + n2[o])
                ends.append((profile[j], n, far[j]))
            o = len(P)
            for e, (q, n, f) in enumerate(ends):
                for k in range(along_cut + 1):
                    w = k / along_cut
                    P.append((q[0], q[1], a + (b - a) * w))
                    N.append((n[0], n[1], 0))
                    if metres:
                        UV.append((a + (b - a) * w, f))
                    else:
                        UV.append((s0 + (s1 - s0) * w, t1 + (t0 - t1) * f / far[-1]))
                    C.append(col if col.ndim == 1 else col[min(i, len(col) - 1)])
            r = along_cut + 1
            for k in range(along_cut):
                q0 = [o + k, o + r + k, o + r + k + 1, o + k + 1]
                I += [(q0[0], q0[1], q0[2]), (q0[0], q0[2], q0[3])]
        P, I = np.array(P), np.array(I)
        t = P[I[0]]
        if np.dot(np.cross(t[1] - t[0], t[2] - t[0]), N[I[0][0]]) < 0:
            I = I[:, ::-1]
        self.add(material, P, N, reg.uv(UV), I, np.array([np.asarray(c, float)[:3] for c in C]))
        if caps and closed:
            for z, sign in ((a, -1), (b, 1)):
                self.plate(material, [(q[0], q[1], z) for q in profile[:-1]], (0, 0, sign), reg,
                           tint if col.ndim == 1 else col[0])
        return self

    def plate(self, material, ring, normal, reg, tint=WHITE, st=None):
        """A flat polygon (any simple shape) facing ``normal``."""
        from mathutils import Vector
        from mathutils.geometry import tessellate_polygon
        P = np.asarray(ring, float)
        n = unit(normal)
        I = np.array(tessellate_polygon([[Vector(p) for p in P]]))
        q = P[I]
        face = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) @ n
        I[face < 0] = I[face < 0][:, ::-1]
        up = np.array([0, 1.0, 0]) if abs(n[1]) < 0.9 else np.array([0, 0, 1.0])
        right = np.cross(up, n)
        s, t = P @ right, P @ up
        w, h = np.ptp(s), np.ptp(t)
        box = st or reg.piece(w, h, self.rng)
        s = box[0] + (s - s.min()) / max(w, 1e-9) * (box[2] - box[0])
        t = box[3] + (t - t.min()) / max(h, 1e-9) * (box[1] - box[3])
        return self.add(material, P, np.broadcast_to(n, P.shape), reg.uv(np.stack([s, t], 1)), I, tint)

    # -- the end
    def finish(self, order=None):
        """Weld equal corners and return a lod."""
        groups = {}
        for c in self.chunks:
            if len(c[5]):
                groups.setdefault(c[0], []).append(c)
        names = sorted(groups, key=lambda k: (order.index(k) if order and k in order else 99, k))
        P, N, UV, C, M, F = [], [], [], [], [], []
        at = 0
        for m, name in enumerate(names):
            for _, p, n, uv, c, i in groups[name]:
                P.append(p), N.append(n), UV.append(uv), C.append(c)
                M.append(np.full(len(i), m)), F.append(i + at)
                at += len(p)
        P, N, UV, C = (np.concatenate(x) for x in (P, N, UV, C))
        M, F = np.concatenate(M), np.concatenate(F)
        q = P[F]
        good = np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-9
        M, F = M[good], F[good]
        owner = np.zeros(len(P))
        owner[F.reshape(-1)] = np.repeat(M, 3)
        key = np.hstack([np.round(P / 1e-4), np.round(N * 127), np.round(UV / 1e-5), np.round(C * 255), owner[:, None]])
        key = np.ascontiguousarray(key.astype(np.int64))
        _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        F = back.reshape(-1)[F]
        used, pos = np.unique(F.reshape(-1), return_index=True)     # keep the order of first use
        rank = used[np.argsort(pos)]
        new = np.full(len(first), -1)
        new[rank] = np.arange(len(rank))
        F, keep = new[F], first[rank]
        P, N, UV, C = P[keep], N[keep], UV[keep], C[keep]
        return {"p": P, "n": N, "uv": UV, "c": C,
                "parts": [(name, F[M == m]) for m, name in enumerate(names) if np.any(M == m)]}


def parts(lod, snap=0.0005):
    """The lod as tkm.write's parts. Places are snapped to about ``snap`` metres: too fine to
    see, and the file zips a good deal smaller."""
    lo, hi = lod["p"].min(0), lod["p"].max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    step = np.maximum(1, 2 ** np.floor(np.log2(np.maximum(snap / span * 65535, 1))))
    q = (lod["p"] - lo) / span * 65535
    q = np.where((q < 0.5) | (q > 65534.5), np.round(q), np.round(q / step) * step)
    P = lo + np.clip(q, 0, 65535) / 65535 * span
    return [{"material": name, "position": P, "normal": lod["n"], "uv": lod["uv"], "color": lod["c"],
             "index": F} for name, F in lod["parts"]]


# ---- baked shade

def directions(n):
    """n directions over the +z half space, more of them near its middle (cosine weighted)."""
    i = np.arange(n) + 0.5
    r, a = np.sqrt(i / n), i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - i / n)], 1)


def shade(lod, reach=2.5, rays=40, ground=True, repeat=None, skip=(), floor=0.0, power=1.0,
          blockers=None):
    """Ambient occlusion into the tint's alpha: how much of the sky each point sees within reach.

    ``repeat``: the module's length, so the neighbours shade the ends too. ``skip``: materials
    that let light through. ``blockers``: another lod to cast against instead of this one.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    src = blockers or lod
    F = [i for m, i in src["parts"] if m not in skip]
    if not F:
        return lod
    F, V = np.concatenate(F), src["p"]
    if repeat:
        n = len(V)
        V = np.concatenate([V, V + [0, 0, repeat], V - [0, 0, repeat]])
        F = np.concatenate([F, F + n, F + 2 * n])
    tree = BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(k) for k in f) for f in F])
    key = np.hstack([np.round(lod["p"] / 1e-3), np.round(lod["n"] * 20)]).astype(np.int64)
    _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
    D = directions(rays)
    out = np.ones(len(first))
    for k, i in enumerate(first):
        n = lod["n"][i]
        p = lod["p"][i] + n * 0.012
        t = unit(np.cross(n, (0, 1, 0) if abs(n[1]) < 0.9 else (1, 0, 0)))
        b = np.cross(n, t)
        a = (k * 0.754877) % 1 * 2 * math.pi
        ca, sa = math.cos(a), math.sin(a)
        R = np.outer(D[:, 0] * ca - D[:, 1] * sa, t) + np.outer(D[:, 0] * sa + D[:, 1] * ca, b) + np.outer(D[:, 2], n)
        seen, at = 0.0, Vector(p)
        for d in R:
            hit = tree.ray_cast(at, Vector(d), reach)[3]
            block = 0.0 if hit is None else 1 - (hit / reach) ** 2
            if ground and d[1] < -1e-3:
                g = max(p[1], 0) / -d[1]
                if g < reach and (hit is None or g < hit):
                    block = 0.55 * (1 - (g / reach) ** 2)     # the ground gives some light back
            seen += 1 - block
        out[k] = seen / rays
    ao = floor + (1 - floor) * np.clip(out, 0, 1) ** power
    lod["c"][:, 3] = np.round(np.clip(ao[back.reshape(-1)] * lod["c"][:, 3], 0, 1) * 63) / 63
    return lod


def tree_of(lod, skip=(), repeat=None):
    """The lod's triangles ready for casting rays."""
    from mathutils.bvhtree import BVHTree
    F, V = np.concatenate([i for m, i in lod["parts"] if m not in skip]), lod["p"]
    if repeat:
        n = len(V)
        V = np.concatenate([V, V + [0, 0, repeat], V - [0, 0, repeat]])
        F = np.concatenate([F, F + n, F + 2 * n])
    return BVHTree.FromPolygons([tuple(v) for v in V], [tuple(int(k) for k in f) for f in F])


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def light_up(lod, materials, lamps, bounce=0.25, skip=()):
    """Bakes lamps into the tints of some materials, so a room looks lit whatever the page's light.

    lamps: [(middle, half side, other half side, facing, colour, (n, m) samples)]: glowing
    rectangles. ``bounce`` is the light that comes from everywhere, less of it in corners.
    """
    from mathutils import Vector
    tree = tree_of(lod, skip)
    spots = []
    for middle, a, b, facing, colour, (n, m) in lamps:
        a, b, f = np.asarray(a, float), np.asarray(b, float), unit(facing)
        area = 4 * np.linalg.norm(a) * np.linalg.norm(b) / (n * m)
        for i in range(n):
            for j in range(m):
                spots.append((np.asarray(middle, float) + a * ((i + 0.5) / n * 2 - 1) + b * ((j + 0.5) / m * 2 - 1),
                              f, np.asarray(colour, float) * area))
    at = np.array([s[0] for s in spots])
    face, power = np.array([s[1] for s in spots]), np.array([s[2] for s in spots])
    for material, F in lod["parts"]:
        if material not in materials:
            continue
        for i in np.unique(F):
            n, p = lod["n"][i], lod["p"][i] + lod["n"][i] * 0.015
            d = at - p
            r = np.linalg.norm(d, axis=1)
            d = d / r[:, None]
            w = np.clip(d @ n, 0, 1) * np.clip(-np.sum(d * face, 1), 0, 1) / np.maximum(r * r, 0.05) / np.pi
            e = np.zeros(3)
            for k in np.nonzero(w > 1e-5)[0]:
                if tree.ray_cast(Vector(p), Vector(d[k]), r[k] - 0.03)[0] is None:
                    e += power[k] * w[k]
            e += bounce * (0.35 + 0.65 * lod["c"][i, 3])
            lod["c"][i, :3] = to_srgb(to_linear(lod["c"][i, :3]) * e)
    return lod
