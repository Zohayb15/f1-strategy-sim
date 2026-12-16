"""Curves, skins and solids the car is made from (numpy only, no Blender).

Everything is in the model's own space: metres, x to the car's left, y up, z forward.

- A curve or skin follows a net of control points as a cubic B-spline: it runs close to the
  points, not through them, so it is always smooth. A row given three times makes an edge.
- A Sheet is a fine grid of points with their true normals. mesh(tol) keeps only the rows and
  columns needed to stay within tol metres of it, so one description serves every level of
  detail, and the shading stays that of the fine one.
- A Mesh is triangles with normals and uv (in metres on the surface).
"""

from __future__ import annotations

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth(a, b, x):
    """0 up to a, 1 from b, and a soft step between."""
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def table(rows, at):
    """Values between rows of [place, value, value, ...], without overshoot (monotone cubic)."""
    rows = np.asarray(sorted(rows, key=lambda r: r[0]), float)
    x, y, at = rows[:, 0], rows[:, 1:], np.asarray(at, float)
    if len(x) == 1:
        return np.repeat(y, at.size, 0).reshape(at.shape + (y.shape[1],))
    h, d = np.diff(x), np.diff(y, axis=0) / np.diff(x)[:, None]
    m = np.zeros_like(y)
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, len(x) - 1):
        a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
        same = d[i - 1] * d[i] > 0
        m[i] = np.where(same, (a + b) / np.where(same, a / np.where(same, d[i - 1], 1) + b / np.where(same, d[i], 1), 1), 0)
    flat = np.clip(at.ravel(), x[0], x[-1])
    i = np.clip(np.searchsorted(x, flat, side="right") - 1, 0, len(x) - 2)
    t = ((flat - x[i]) / h[i])[:, None]
    out = ((1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * h[i][:, None] * m[i]
           + t * t * (3 - 2 * t) * y[i + 1] + t * t * (t - 1) * h[i][:, None] * m[i + 1])
    return out.reshape(at.shape + (y.shape[1],))


# ---- splines

def _weights(count, t, ends):
    """Rows of B-spline weights (and of their slopes) for places t in 0..count-1. ends: "open"
    (the curve reaches the last points), "loop", or "mirror" (its other half is at -x)."""
    t = np.asarray(t, float)
    loop = ends == "loop"
    spans = count if loop else count - 1
    i = np.clip(np.floor(t + 1e-12).astype(int), 0, spans - 1)
    f = t - i
    w = np.stack([(1 - f) ** 3, 3 * f ** 3 - 6 * f ** 2 + 4, -3 * f ** 3 + 3 * f ** 2 + 3 * f + 1, f ** 3], 1) / 6
    s = np.stack([-3 * (1 - f) ** 2, 9 * f ** 2 - 12 * f, -9 * f ** 2 + 6 * f + 3, 3 * f ** 2], 1) / 6
    W, S = np.zeros((len(t), count + 2)), np.zeros((len(t), count + 2))
    rows = np.arange(len(t))
    for k in range(4):
        np.add.at(W, (rows, (i + k) if not loop else (i + k - 1) % count + 1), w[:, k])
        np.add.at(S, (rows, (i + k) if not loop else (i + k - 1) % count + 1), s[:, k])
    return W, S


def _padded(C, ends, axis):
    """The net with the extra row each end needs."""
    C = np.moveaxis(np.asarray(C, float), axis, 0)
    if ends == "loop":
        first, last = C[:1] * 0, C[:1] * 0
    else:
        a, b = (ends, ends) if isinstance(ends, str) else ends
        turn = np.array([-1.0, 1.0, 1.0])
        first = C[1:2] * turn if a == "mirror" else 2 * C[:1] - C[1:2]
        last = C[-2:-1] * turn if b == "mirror" else 2 * C[-1:] - C[-2:-1]
    return np.moveaxis(np.concatenate([first, C, last]), 0, axis)


def curve(points, count, ends="open"):
    """count places along the smooth curve near the points, and its directions there."""
    C = np.asarray(points, float)
    t = np.linspace(0, len(C) - (0 if ends == "loop" else 1), count, endpoint=ends != "loop")
    W, S = _weights(len(C), t, "loop" if ends == "loop" else "open")
    C = _padded(C, ends, 0)
    return W @ C, unit(S @ C)


def through(points, count):
    """Like curve, but exactly through the points."""
    P = np.asarray(points, float)
    n = len(P)
    A = np.zeros((n, n))
    A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1):
        A[i, i - 1:i + 2] = [1 / 6, 4 / 6, 1 / 6]
    return curve(np.linalg.solve(A, P), count)


def even(points, count, closed=False):
    """count places spaced evenly along a line of points."""
    P = np.asarray(points, float)
    if closed:
        P = np.concatenate([P, P[:1]])
    far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    at = np.linspace(0, far[-1], count, endpoint=not closed)
    return np.stack([np.interp(at, far, P[:, k]) for k in range(P.shape[1])], 1)


# ---- grids

def _keep(P, N, tol, bend, loop):
    """Which columns of a fine grid (its second axis) to keep so that straight pieces between
    them stay within tol, and turn by no more than bend (radians)."""
    n = P.shape[1]
    most = (n + 1) // 3 if loop else n              # a ring keeps three sides at least
    keep, i = [0], 0
    while i < n - 1:
        j = min(i + 1, n - 1)
        while j + 1 < n and j + 1 - i <= most:
            k = j + 1
            t = np.linspace(0, 1, k - i + 1)[None, 1:-1, None]
            # compare with the straight piece at the same share of the way
            a, b, mid = P[:, i:i + 1], P[:, k:k + 1], P[:, i + 1:k]
            along = b - a
            size = np.maximum(np.sum(along * along, -1, keepdims=True), 1e-14)
            s = np.clip(np.sum((mid - a) * along, -1, keepdims=True) / size, 0, 1)
            off = np.linalg.norm(mid - a - s * along, axis=-1).max() if t.size else 0
            turn = np.sum(N[:, i] * N[:, k], -1)
            turn = turn[np.linalg.norm(b[:, 0] - a[:, 0], axis=-1) > 2e-4]
            if off > tol or (turn.size and turn.min() < np.cos(bend)):
                break
            j = k
        keep.append(j)
        i = j
    return np.array(keep)


class Mesh:
    """Triangles: P places, N normals, UV (metres on the surface), F corner numbers."""

    def __init__(self, P, N, UV, F):
        self.P, self.N = np.asarray(P, float).reshape(-1, 3), np.asarray(N, float).reshape(-1, 3)
        self.UV, self.F = np.asarray(UV, float).reshape(-1, 2), np.asarray(F, int).reshape(-1, 3)

    def copy(self):
        return Mesh(self.P.copy(), self.N.copy(), self.UV.copy(), self.F.copy())

    def mirrored(self):
        """The same on the car's other side."""
        turn = np.array([-1.0, 1.0, 1.0])
        return Mesh(self.P * turn, self.N * turn, self.UV, self.F[:, ::-1])

    def both(self):
        return join([self, self.mirrored()])

    def moved(self, x=0.0, y=0.0, z=0.0):
        return Mesh(self.P + [x, y, z], self.N, self.UV, self.F)

    def turned(self, matrix, about=(0, 0, 0)):
        M = np.asarray(matrix, float)
        return Mesh((self.P - about) @ M.T + about, unit(self.N @ np.linalg.inv(M)), self.UV,
                    self.F if np.linalg.det(M) > 0 else self.F[:, ::-1])

    def inside_out(self):
        return Mesh(self.P, -self.N, self.UV, self.F[:, ::-1])

    def cut(self, keep):
        """Keeps the side where keep(P) > 0, cutting triangles exactly along keep = 0."""
        d = keep(self.P)
        P, N, UV, F = [self.P], [self.N], [self.UV], [self.F[(d[self.F] > 0).all(1)]]
        made, count = {}, len(self.P)

        def between(a, b):
            nonlocal count
            key = (min(a, b), max(a, b))
            if key not in made:
                t = d[a] / (d[a] - d[b])
                P.append((self.P[a] + t * (self.P[b] - self.P[a]))[None])
                N.append(unit(self.N[a] + t * (self.N[b] - self.N[a]))[None])
                UV.append((self.UV[a] + t * (self.UV[b] - self.UV[a]))[None])
                made[key], count = count, count + 1
            return made[key]

        new = []
        for tri in self.F[((d[self.F] > 0).sum(1) % 3) > 0]:
            for k in range(3):
                a, b, c = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
                if d[a] > 0 >= d[b] and d[c] <= 0:
                    new.append([a, between(a, b), between(a, c)])
                elif d[a] <= 0 < d[b] and d[c] > 0:
                    p, q = between(a, b), between(a, c)
                    new += [[p, b, c], [p, c, q]]
        F.append(np.array(new, int).reshape(-1, 3))
        return Mesh(np.concatenate(P), np.concatenate(N), np.concatenate(UV), np.concatenate(F))


def join(meshes):
    meshes = [m for m in meshes if m is not None and len(m.F)]
    at = np.cumsum([0] + [len(m.P) for m in meshes])
    return Mesh(np.concatenate([m.P for m in meshes]), np.concatenate([m.N for m in meshes]),
                np.concatenate([m.UV for m in meshes]), np.concatenate([m.F + k for m, k in zip(meshes, at)]))


class Sheet:
    """A fine grid of points P[row, column] with true normals N. out says which way its outside
    is: a direction, or a function of P giving one for each point."""

    def __init__(self, P, out=None, N=None, loop=False):
        P = np.asarray(P, float)
        if N is None:
            du = np.gradient(P, axis=0)
            if loop:                                # the last column is the first one again
                wide = np.concatenate([P[:, -2:-1], P, P[:, 1:2]], 1)
                dv = (wide[:, 2:] - wide[:, :-2]) / 2
            else:
                dv = np.gradient(P, axis=1)
            N = np.cross(du, dv)
        size = np.linalg.norm(N, axis=-1, keepdims=True)
        bad = size[..., 0] < 1e-12
        N = np.where(size > 1e-12, N / np.maximum(size, 1e-12), 0)
        for _ in range(4):                          # where the grid closes to a point: the neighbours' normals
            if not bad.any():
                break
            near = sum(np.roll(N, k, 0) for k in (-1, 1)) + sum(np.roll(N, k, 1) for k in (-1, 1))
            ends = np.zeros_like(near)
            ends[0], ends[-1] = N[1], N[-2]
            near = np.where((np.arange(len(N))[:, None, None] % (len(N) - 1) == 0), ends, near)
            N = np.where(bad[..., None], unit(near), N)
            bad = np.linalg.norm(N, axis=-1) < 0.5
        self.flip = False
        if out is not None:
            way = out(P) if callable(out) else np.asarray(out, float)
            self.flip = float(np.sum(N * way)) < 0
        self.P, self.N, self.loop = P, -N if self.flip else N, loop

    def lengths(self):
        """Metres along the rows and columns, for uv."""
        s = np.concatenate([np.zeros((1, self.P.shape[1])), np.cumsum(np.linalg.norm(np.diff(self.P, axis=0), axis=-1), 0)], 0)
        t = np.concatenate([np.zeros((self.P.shape[0], 1)), np.cumsum(np.linalg.norm(np.diff(self.P, axis=1), axis=-1), 1)], 1)
        return s, t

    def mesh(self, tol=0.001, bend=0.6, flat_uv=False, rows=None, cols=None):
        """The grid with only the rows and columns it needs. flat_uv: rectangular uv, for the
        pictures that cover the whole body; otherwise uv are true lengths, for weaves."""
        P, N = self.P, self.N
        cols = _keep(P, N, tol, bend, self.loop) if cols is None else cols
        rows = _keep(np.swapaxes(P, 0, 1), np.swapaxes(N, 0, 1), tol, bend, False) if rows is None else rows
        s, t = self.lengths()
        if flat_uv:
            s, t = np.broadcast_to(s.mean(1, keepdims=True), s.shape), np.broadcast_to(t.mean(0, keepdims=True), t.shape)
        pick = np.ix_(rows, cols)
        p, n, uv = P[pick], N[pick], np.stack([s[pick], t[pick]], -1)
        R, C = len(rows), len(cols)
        a = (np.arange(R - 1)[:, None] * C + np.arange(C - 1)[None]).ravel()
        b, c, d = a + C, a + C + 1, a + 1
        q, m = p.reshape(-1, 3), n.reshape(-1, 3)
        # the diagonal whose ends agree best keeps the skin smooth
        one = np.sum(m[a] * m[c], 1) - 0.2 * np.linalg.norm(q[a] - q[c], axis=1)
        two = np.sum(m[b] * m[d], 1) - 0.2 * np.linalg.norm(q[b] - q[d], axis=1)
        first = one >= two
        F = np.concatenate([np.where(first[:, None], np.stack([a, b, c], 1), np.stack([a, b, d], 1)),
                            np.where(first[:, None], np.stack([a, c, d], 1), np.stack([b, c, d], 1))])
        if self.flip:
            F = F[:, ::-1]
        x = q[F]
        big = np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1) > 1e-10
        return Mesh(q, m, uv.reshape(-1, 2), F[big])


def skin(net, rows=12, cols=12, ends=("open", "open"), out=None, u=None, v=None):
    """A Sheet over a net of control points [row][column]; rows and cols: places per point.
    ends: for the rows and for the columns, as in _weights; a pair for two different ends.
    u, v: only between these rows and columns."""
    C = np.asarray(net, float)
    loops = [e == "loop" for e in ends]
    nu, nv = C.shape[0] - (0 if loops[0] else 1), C.shape[1] - (0 if loops[1] else 1)
    u, v = (np.linspace(*(span or (0, n)), int(np.ceil(((span or (0, n))[1] - (span or (0, n))[0]) * k)) + 1)
            for span, n, k in ((u, nu, rows), (v, nv, cols)))
    Wu, Su = _weights(C.shape[0], u % C.shape[0] if loops[0] else u, "loop" if loops[0] else "open")
    Wv, Sv = _weights(C.shape[1], v % C.shape[1] if loops[1] else v, "loop" if loops[1] else "open")
    full = _padded(_padded(C, ends[0], 0), ends[1], 1)
    P = np.einsum("ai,ijk,bj->abk", Wu, full, Wv, optimize=True)
    du = np.einsum("ai,ijk,bj->abk", Su, full, Wv, optimize=True)
    dv = np.einsum("ai,ijk,bj->abk", Wu, full, Sv, optimize=True)
    return Sheet(P, out, np.cross(du, dv), loops[1])


def outward(x=0.0, y=0.0):
    """For closed bodies along z: away from the line at x, y (or from a line given by z)."""
    def way(P):
        middle = np.stack([np.broadcast_to(v(P[..., 2]) if callable(v) else v, P.shape[:-1]) for v in (x, y)], -1)
        return np.concatenate([P[..., :2] - middle, np.zeros(P.shape[:-1] + (1,))], -1)
    return way


# ---- solids

def foil(front, back, thick, camber=0.0, up=(0, 1, 0), n=15, blunt=0.0016, close=(True, True), tol=0.0008, bend=0.5, flat_uv=False, split=False):
    """A wing between a front and a back line of points (one each per station). thick: the most
    thickness, in metres. camber: how far its middle hangs below the straight line, in metres.
    up: which side is the top (one direction, or one per station). close: end caps."""
    A, B = np.asarray(front, float), np.asarray(back, float)
    count = len(A)
    thick, camber = np.broadcast_to(thick, count).astype(float), np.broadcast_to(camber, count).astype(float)
    chord = B - A
    size = np.linalg.norm(chord, axis=1)
    span = np.gradient((A + B) / 2, axis=0)
    middle = [k for k in (0, -1) if abs(A[k, 0]) + abs(B[k, 0]) < 1e-9 and np.ptp(A[:, 0]) > 1e-6]      # meets its mirror image there
    span[middle] *= [1, 0, 0]
    top = unit(np.cross(chord, span))
    up = np.broadcast_to(np.asarray(up, float), (count, 3))
    top = -top if np.sum(top * up) < 0 else top
    t = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, 4 * n + 1))
    body = 5 * (0.2969 * np.sqrt(t) - 0.1260 * t - 0.3516 * t ** 2 + 0.2843 * t ** 3 - 0.1036 * t ** 4)
    half = body[None] * thick[:, None] + blunt / 2 * t[None] ** 2
    hang = -4 * camber[:, None] * (t * (1 - t))[None]
    line = A[:, None] + chord[:, None] * t[None, :, None]
    upper = line + top[:, None] * (hang + half)[..., None]
    lower = line + top[:, None] * (hang - half)[..., None]
    loop = np.concatenate([upper[:, ::-1], lower[:, 1:]], 1)
    sheet = Sheet(loop, lambda P: P - P.mean(1, keepdims=True))
    sheet.N[middle] = unit(sheet.N[middle] * [0, 1, 1])
    parts = [sheet.mesh(tol, bend, flat_uv)]
    tail = Sheet(np.stack([upper[:, -1], lower[:, -1]], 1), lambda P: np.broadcast_to(chord[:, None], P.shape))
    rows = _keep(np.swapaxes(sheet.P, 0, 1), np.swapaxes(sheet.N, 0, 1), tol, bend, False)
    parts.append(tail.mesh(rows=rows, cols=np.array([0, 1])))
    for end, on in zip((0, -1), close):
        if on:
            pick = np.unique(np.round(np.linspace(0, 1, max(4, n // 2)) ** 1.0 * (len(t) - 1)).astype(int))
            cap = np.stack([upper[end][pick], lower[end][pick]], 0)
            away = (A[0] - A[1]) if end == 0 else (A[-1] - A[-2])
            parts.append(Sheet(cap, away, np.broadcast_to(unit(np.cross(chord[end], top[end])), cap.shape)).mesh(rows=np.array([0, 1]), cols=np.arange(len(pick))))
    return parts if split else join(parts)


def arm(points, chord, thick, along=(0, 0, 1), tol=0.0008, bend=0.5, n=8, close=(False, False), blunt=0.003, **more):
    """A bar with the section of a wing, from a line of points; chord runs along the given way."""
    P = np.asarray(points, float)
    chord = np.broadcast_to(chord, len(P)).astype(float)[:, None]
    way = unit(np.gradient(P, axis=0))
    c = np.broadcast_to(np.asarray(along, float), P.shape)
    c = unit(c - way * np.sum(c * way, 1, keepdims=True))
    up = np.cross(c, way)
    up = np.where(up[:, 1:2] < 0, -up, up) if abs(up[:, 1]).mean() > 0.3 else up
    return foil(P + c * chord * 0.42, P - c * chord * 0.58, np.broadcast_to(thick, len(P)), 0.0, up, n, blunt, close, tol, bend, **more)


def tube(points, rx, ry=None, up=(0, 1, 0), around=32, tol=0.0008, bend=0.55, close=(True, True), power=2.0, flat_uv=False, turn=0.0):
    """A round (or, with power over 2, squarer) bar: rx across, ry along up."""
    P = np.asarray(points, float)
    rx = np.broadcast_to(rx, len(P)).astype(float)
    ry = rx if ry is None else np.broadcast_to(ry, len(P)).astype(float)
    way = unit(np.gradient(P, axis=0))
    hint = np.broadcast_to(np.asarray(up, float), P.shape)
    v = unit(hint - way * np.sum(hint * way, 1, keepdims=True))
    r = np.cross(way, v)
    a = np.linspace(0, 2 * np.pi, around * 2 + 1) + turn
    c, s = np.cos(a), np.sin(a)
    e = 2 / power
    c, s = np.sign(c) * np.abs(c) ** e, np.sign(s) * np.abs(s) ** e
    ring = P[:, None] + r[:, None] * (rx[:, None] * c)[..., None] + v[:, None] * (ry[:, None] * s)[..., None]
    sheet = Sheet(ring, lambda Q: Q - P[:, None], loop=True)
    cols = _keep(sheet.P, sheet.N, tol, bend, True)
    parts = [sheet.mesh(tol, bend, flat_uv, cols=cols)]
    for end, on in zip((0, -1), close):
        if on:
            parts.append(cap(ring[end][cols[:-1]], way[end] * (-1 if end == 0 else 1)))
    return join(parts)


def cast(mesh, start, way, uv=False):
    """Where lines from the start points along way first meet a mesh: (distance, normal) for
    each, and the uv there if asked; the distance is inf where they miss."""
    start = np.atleast_2d(np.asarray(start, float))
    way = np.broadcast_to(unit(way), start.shape)
    a, b, c = (mesh.P[mesh.F[:, k]] for k in range(3))
    e1, e2 = b - a, c - a
    far, normal, place = np.full(len(start), np.inf), np.zeros((len(start), 3)), np.zeros((len(start), 2))
    for i, (o, d) in enumerate(zip(start, way)):
        p = np.cross(d, e2)
        det = np.sum(e1 * p, 1)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        t = o - a
        u = np.sum(t * p, 1) * inv
        q = np.cross(t, e1)
        v = (q @ d) * inv
        s = np.sum(e2 * q, 1) * inv
        hit = ok & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6) & (s > 1e-6)
        if hit.any():
            k = np.flatnonzero(hit)[np.argmin(s[hit])]
            f = mesh.F[k]
            far[i] = s[k]
            share = np.array([1 - u[k] - v[k], u[k], v[k]])
            normal[i], place[i] = unit(share @ mesh.N[f]), share @ mesh.UV[f]
    return (far, normal, place) if uv else (far, normal)


def cap(ring, out):
    """A flat lid over a ring of points."""
    ring, out = np.asarray(ring, float), unit(out)
    n = len(ring)
    a = unit(np.cross(out, [0.3, 1, 0.2]))
    b = np.cross(out, a)
    mid = ring.mean(0)
    uv = np.stack([(ring - mid) @ a, (ring - mid) @ b], 1)
    # strips across the ring are better shaped than a fan
    F, lo, hi = [], 0, n - 1
    while hi - lo > 1:
        F.append([lo, lo + 1, hi])
        lo += 1
        if hi - lo > 1:
            F.append([lo, hi - 1, hi])
            hi -= 1
    F = np.array(F, int)
    face = np.cross(ring[F[:, 1]] - ring[F[:, 0]], ring[F[:, 2]] - ring[F[:, 0]]).sum(0)
    return Mesh(ring, np.repeat(out[None], n, 0), uv, F if face @ out > 0 else F[:, ::-1])


def slab(P, thick, out=(1, 0, 0), tol=0.0008, bend=0.5, flat_uv=False, edges=(True, True, True, True), split=False):
    """A plate around a grid of points (its middle), thick metres thick, with softened edges.
    edges: first row, last row, first column, last column."""
    P = np.asarray(P, float)
    mid = Sheet(P, out)
    half = np.broadcast_to(np.asarray(thick, float), P.shape[:2])[..., None] / 2
    rows = _keep(np.swapaxes(P, 0, 1), np.swapaxes(mid.N, 0, 1), tol, bend, False)
    cols = _keep(P, mid.N, tol, bend, False)
    sides = []
    for s in (1, -1):
        face = Sheet(P + mid.N * half * s, None, mid.N * s)
        face.flip = mid.flip if s > 0 else not mid.flip
        sides.append(face)
    parts = [f.mesh(rows=rows, cols=cols, flat_uv=flat_uv) for f in sides]
    rim, lines = [], lambda Q: (Q[0], Q[-1], Q[:, 0], Q[:, -1])
    for on, a, b, here, next_in, n, pick in zip(edges, lines(sides[0].P), lines(sides[1].P), lines(P), (P[1], P[-2], P[:, 1], P[:, -2]),
                                                lines(mid.N), (cols, cols, rows, rows)):
        if on:
            away = unit(here - next_in)
            edge = Sheet(np.stack([a, b], 1), None, np.stack([unit(away + 0.6 * n), unit(away - 0.6 * n)], 1))
            edge.flip = float(np.sum(np.cross(np.gradient(a, axis=0), b - a) * away)) < 0
            rim.append(edge.mesh(rows=pick, cols=np.array([0, 1])))
    return (parts, rim) if split else join(parts + rim)


def lathe(profile, around, axis="x", tol=0.0006, bend=0.5, flat_uv=False, out=None, fine=1):
    """A profile of [radius, place along the axis] turned about the x axis. out: as in Sheet;
    otherwise away from the middle of the axis."""
    Q = np.asarray(profile, float)
    if out is None:
        out = lambda P: P - [Q[:, 1].mean(), 0, 0]  # noqa: E731
    a = np.linspace(0, 2 * np.pi, around * fine + 1)
    P = np.stack([np.broadcast_to(Q[:, 1:2], (len(Q), len(a))), Q[:, :1] * np.cos(a), Q[:, :1] * np.sin(a)], -1)
    sheet = Sheet(P, out, loop=True)
    return sheet.mesh(tol, bend, flat_uv, cols=np.arange(0, len(a), fine))


def ball(size, around=24, rings=12, out=True):
    """An egg: size is its half length along x, y and z."""
    a, b = np.linspace(0, 2 * np.pi, around + 1), np.linspace(-np.pi / 2, np.pi / 2, rings + 1)
    P = np.stack([np.cos(b)[:, None] * np.cos(a), np.sin(b)[:, None] * np.ones_like(a), np.cos(b)[:, None] * np.sin(a)], -1)
    sheet = Sheet(P * size, None, P / np.asarray(size))
    sheet.flip = True
    m = sheet.mesh(rows=np.arange(rings + 1), cols=np.arange(around + 1))
    x = m.P[m.F]
    if np.sum(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) * m.N[m.F].mean(1)) < 0:
        m.F = m.F[:, ::-1]
    return m


def box(size, at=(0, 0, 0), soft=0.0):
    """A block with slightly rounded edges: size is its full length along x, y and z."""
    s, parts = np.asarray(size, float) / 2, []
    soft = min(soft, s.min() * 0.9)
    for axis in range(3):
        for sign in (1, -1):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            n = np.zeros(3)
            n[axis] = sign
            P = np.zeros((4, 3))
            P[:, axis] = sign * s[axis]
            P[:, u] = np.array([-1, 1, 1, -1]) * (s[u] - soft)
            P[:, v] = np.array([-1, -1, 1, 1]) * (s[v] - soft)
            N = np.repeat(n[None], 4, 0)
            F = np.array([[0, 1, 2], [0, 2, 3]])
            parts.append(Mesh(P, N, P[:, [u, v]], F if sign > 0 else F[:, ::-1]))
    if soft:                                        # slanted strips along the edges, triangles at the corners
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for a in (1, -1):
                for b in (1, -1):
                    P, N = np.zeros((4, 3)), np.zeros((4, 3))
                    for k, (end, side) in enumerate(((-1, 0), (1, 0), (1, 1), (-1, 1))):
                        P[k, axis] = end * (s[axis] - soft)
                        P[k, u] = a * (s[u] - (0 if side == 0 else soft))
                        P[k, v] = b * (s[v] - (soft if side == 0 else 0))
                        N[k, u if side == 0 else v] = a if side == 0 else b
                    F = np.array([[0, 1, 2], [0, 2, 3]])
                    flat = np.cross(P[1] - P[0], P[2] - P[0])
                    parts.append(Mesh(P, N, P[:, [axis, v]], F if flat @ N.sum(0) > 0 else F[:, ::-1]))
        for a in (1, -1):
            for b in (1, -1):
                for c in (1, -1):
                    sign = np.array([a, b, c])
                    P = np.array([(s - soft * (np.arange(3) != k)) * sign for k in range(3)])
                    N = np.eye(3) * sign
                    F = np.array([[0, 1, 2]])
                    flat = np.cross(P[1] - P[0], P[2] - P[0])
                    parts.append(Mesh(P, N, P[:, :2], F if flat @ sign > 0 else F[:, ::-1]))
    return join(parts).moved(*at)


def rolled(line, across, radius, out, steps=5, sweep=np.pi, tol=0.0008, bend=0.6, flat_uv=False):
    """A lip along a line of points: part of a round edge. across points from the outer skin's
    edge to the inner one's, out is the way the lip bulges (one of each per point)."""
    L, A, O = np.asarray(line, float), unit(across), unit(out)
    a = np.linspace(0, sweep, steps * 4 + 1)
    radius = np.broadcast_to(radius, len(L)).astype(float)[:, None, None]
    P = L[:, None] + radius * (A[:, None] * (1 - np.cos(a))[None, :, None] + O[:, None] * np.sin(a)[None, :, None])
    N = -A[:, None] * np.cos(a)[None, :, None] + O[:, None] * np.sin(a)[None, :, None]
    sheet = Sheet(P, None, N)
    turn = np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))
    sheet.flip = float(np.sum(turn * N)) < 0
    return sheet.mesh(tol, bend, flat_uv)


def around_x(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def around_y(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def around_z(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
