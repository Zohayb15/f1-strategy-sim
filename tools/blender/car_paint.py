"""The car's pictures: livery mask, panel gaps, carbon weave, tyre lettering, dashboard.

The painted parts share one picture (an atlas). Each part is a rectangle in it, called a chart;
the car's right side uses the left side's charts, mirrored. Every dot of the atlas knows which
place on the car it covers, so the livery, the gaps and the screws are drawn in metres on the
body itself and run on from one part to the next.
"""

from __future__ import annotations

import os

import numpy as np

from forms import smooth, table

SIZE = 2048
PAD = 5                                             # dots of space round a chart


# ---- the atlas

def pack(sizes, weights):
    """Places rectangles of {name: (metres, metres)} in the square, as large as they fit.
    Returns {name: (x, y, turned)} in dots, and dots per metre."""
    def attempt(scale):
        spots, shelves, y = {}, [], 0
        boxes = []
        for name, (a, b) in sizes.items():
            k = scale * weights.get(name, 1.0)
            w, h = int(np.ceil(a * k)) + 2 * PAD, int(np.ceil(b * k)) + 2 * PAD
            turned = h > w
            boxes.append((max(w, h), min(w, h), name, turned))
        for w, h, name, turned in sorted(boxes, key=lambda b: (-b[1], -b[0], b[2])):
            if w > SIZE:
                return None
            best = None
            for shelf in shelves:                   # [y, height, filled]
                if shelf[2] + w <= SIZE and h <= shelf[1] and (best is None or shelf[1] < best[1]):
                    best = shelf
            if best is None:
                best = [y, h, 0]
                shelves.append(best)
                y += h
                if y > SIZE:
                    return None
            spots[name] = (best[2] + PAD, best[0] + PAD, turned)
            best[2] += w
        return spots

    low, high = 50.0, 3000.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (middle, high) if attempt(middle) else (low, middle)
    return attempt(low), low


class Atlas:
    """Where the painted parts lie in the picture, and what each dot of it covers."""

    def __init__(self, meshes, weights):
        """meshes: {chart: Mesh} of the finest level, left side, uv in metres."""
        self.low = {k: m.UV.min(0) for k, m in meshes.items()}
        self.size = {k: np.maximum(m.UV.max(0) - m.UV.min(0), 1e-4) for k, m in meshes.items()}
        self.weights = weights
        self.spots, self.scale = pack({k: tuple(v) for k, v in self.size.items()}, weights)
        self.names = sorted(meshes)
        self.P = np.zeros((SIZE, SIZE, 3), np.float32)
        self.N = np.zeros((SIZE, SIZE, 3), np.float32)
        self.chart = np.full((SIZE, SIZE), -1, np.int16)
        for name, mesh in meshes.items():
            self._draw(self.names.index(name), self.place(name, mesh.UV) * SIZE, mesh)

    def place(self, name, uv):
        """uv in metres on a part, as uv (0..1) in the picture; v = 0 is the top."""
        x, y, turned = self.spots[name]
        t = np.clip(uv - self.low[name], 0, self.size[name]) * self.scale * self.weights.get(name, 1.0)
        if turned:
            t = t[:, ::-1]
        return (t + [x, y]) / SIZE

    def _draw(self, number, at, mesh):
        for tri in mesh.F:
            a, b, c = at[tri]
            x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c) - 1.5).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c) + 1.5).astype(int), SIZE)
            if x1 <= x0 or y1 <= y0:
                continue
            det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
            if abs(det) < 1e-9:
                continue
            X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
            u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
            v = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
            slack = 1e-4
            inside = (u >= -slack) & (v >= -slack) & (u + v <= 1 + slack)
            if not inside.any():
                continue
            u, v = u[inside][:, None], v[inside][:, None]
            ys, xs = np.nonzero(inside)
            ys, xs = ys + y0, xs + x0
            p, n = mesh.P[tri], mesh.N[tri]
            self.P[ys, xs] = (1 - u - v) * p[0] + u * p[1] + v * p[2]
            self.N[ys, xs] = (1 - u - v) * n[0] + u * n[1] + v * n[2]
            self.chart[ys, xs] = number

    def steps(self):
        """Metres on the body from each dot to the next, across and down the picture."""
        on = self.chart >= 0
        across, down = np.full((SIZE, SIZE), np.nan, np.float32), np.full((SIZE, SIZE), np.nan, np.float32)
        same = on[:, 1:] & (self.chart[:, 1:] == self.chart[:, :-1])
        across[:, 1:][same] = np.linalg.norm(self.P[:, 1:] - self.P[:, :-1], axis=-1)[same]
        same = on[1:] & (self.chart[1:] == self.chart[:-1])
        down[1:][same] = np.linalg.norm(self.P[1:] - self.P[:-1], axis=-1)[same]
        usual = 1 / self.scale
        return [np.clip(np.where(np.isfinite(d), d, usual), usual * .2, usual * 4) for d in (across, down)]

    def spread(self, picture, times=8):
        """Runs the charts' edges out into the space round them, so no seam shows."""
        picture, have = picture.copy(), self.chart >= 0
        for _ in range(times):
            total, count = np.zeros_like(picture), np.zeros(have.shape + (1,), np.float32)
            for axis, way in ((0, 1), (0, -1), (1, 1), (1, -1)):
                near = np.roll(have, way, axis)
                total += np.roll(picture, way, axis) * near[..., None]
                count += near[..., None]
            new = ~have & (count[..., 0] > 0)
            picture[new] = (total / np.maximum(count, 1))[new]
            have = have | new
        return picture


# ---- livery

def _band(d, half, soft):
    """1 within half of the line d = 0."""
    return np.clip((half - np.abs(d)) / soft + .5, 0, 1)


def _over(d, soft):
    """1 where d > 0, with an edge soft metres wide."""
    return np.clip(d / soft + .5, 0, 1)


def _by(rows, z):
    """A line given by [z, value] rows."""
    return table(rows, z)[:, 0]


def _true(line, P, N):
    """The distance on the surface to where line(x, y, z) is 0, so that a stripe is equally wide
    on steep and on flat places."""
    P = P * [1, 1, 1]
    P[:, 0] = np.abs(P[:, 0])
    N = N * [1, 1, 1]
    d, h = line(*P.T), 1e-3
    side = np.cross(N, np.where(np.abs(N[:, 1:2]) < .9, [[0, 1.0, 0]], [[1.0, 0, 0]]))
    side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
    other = np.cross(N, side)
    slope = np.hypot(*[(line(*(P + h * w).T) - line(*(P - h * w).T)) / (2 * h) for w in (side, other)])
    return d / np.maximum(slope, .05)


def livery(chart, P, N, soft):
    """How much main, second and accent colour covers each place of a chart (the rest is bare
    carbon): an n x 3 array. soft: the width of a dot, for clean edges."""
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    true = lambda line: _true(line, P, N)           # noqa: E731
    main, second, accent = np.ones(len(P)), np.zeros(len(P)), np.zeros(len(P))

    def lay(paint, how_much):
        nonlocal main, second, accent
        main, second, accent = main * (1 - how_much), second * (1 - how_much), accent * (1 - how_much)
        if paint == 1:
            main = main + how_much
        elif paint == 2:
            second = second + how_much
        elif paint == 3:
            accent = accent + how_much

    bare, dark, line = 0, 2, 3
    if chart in ("tub", "deck"):
        # an arrow down the nose that widens towards the cockpit, with a thin edge
        arrow = true(lambda x, y, z: _by([(.0, .40), (.62, .40), (.98, .206), (1.16, .176), (1.45, .132), (1.70, .080), (1.92, .004), (2.1, -.06), (3.0, -.36)], z) - x)
        upper = _over(N[:, 1] - .35, .1)
        lay(line, _over(arrow + .010, soft) * upper)
        lay(dark, _over(arrow, soft) * upper)
        # bare carbon low on the sides, under a thin line
        low = true(lambda x, y, z: _by([(-.2, .46), (.5, .50), (.9, .515), (1.2, .505), (1.5, .470), (1.8, .390), (2.1, .300), (2.35, .20), (3, .05)], z) - y)
        lay(line, _over(low + .012, soft) * _over(2.2 - z, .05))
        lay(bare, _over(low, soft))
    elif chart == "cover":
        low = true(lambda x, y, z: _by([(-2.1, .470), (-1.4, .560), (-.8, .625), (-.3, .665), (.1, .690)], z) - y)
        lay(line, _over(low + .012, soft))
        lay(dark, _over(low, soft))
        # the tail end of the ridge
        back = true(lambda x, y, z: -(z + 1.30) - .85 * (y - .70))
        lay(line, _over(back + .014, soft) * _over(-low - .012, soft))
        lay(dark, _over(back, soft) * _over(-low - .012, soft))
    elif chart == "pod":
        sweep = true(lambda x, y, z: -(z + .50) + 1.10 * (y - .46))        # the back, behind a slanted line
        lay(line, _over(sweep + .022, soft))
        lay(dark, _over(sweep, soft))
        low = true(lambda x, y, z: _by([(-1.4, .16), (-.9, .185), (-.4, .205), (.1, .240), (.5, .325), (.9, .43)], z) - y)
        lay(line, _over(low + .010, soft))
        lay(bare, _over(low, soft))
    elif chart == "intake":
        lay(line, np.ones(len(P)))
    elif chart.startswith("flap"):
        lay(line, _over(x - .790, soft))
        lay(dark, _over(x - .803, soft) if chart != "flap0" else np.ones(len(P)))
        lay(bare, _over(-N[:, 1] + .1, .05))
    elif chart in ("plate_out", "plate_in"):
        d = (z - 2.63) * .9 + (y - .30)
        lay(line, _over(-d + .012, soft))
        lay(dark, _over(-d, soft))
        lay(bare, _over(.172 - y, soft))
    elif chart in ("rear", "drs"):
        side = _over(x - .440, .004)                # the end plates, from where the wing turns down
        if chart == "drs":
            lay(dark, 1 - side * _over(.83 - y, soft))
        low = .600 + .35 * (z + 2.2) - y
        lay(line, side * _over(low + .012, soft))
        lay(dark, side * _over(low, soft))
        lay(bare, _over(.42 - y, soft))
        if chart == "rear":
            lay(bare, _over(-N[:, 1] - .2, .1) * _over(.46 - x, .02))
    elif chart in ("halo", "pillar"):
        lay(bare, np.ones(len(P)))
    elif chart == "ring":
        lay(line, np.ones(len(P)))
    elif chart == "helmet":
        dy, dz = y - .768, z - .215
        crown = dy - .062 + .25 * dz
        lay(line, _over(crown + .012, soft))
        lay(dark, _over(crown, soft))
        lay(1, _over(.028 - x, soft) * _over(crown, soft))
        lay(dark, _over(-dy - .062 + .3 * dz, soft))
        lay(line, _band(-dy - .062 + .3 * dz, .006, soft))
    return np.stack([main, second, accent], 1)


# ---- panel gaps, screws, seams

class Relief:
    """Heights (metres) drawn on the dots of one chart, with what lies in them."""

    def __init__(self, P, N, soft):
        self.P, self.N, self.soft = P, N, soft
        self.high, self.metal, self.shade = np.zeros(len(P)), np.zeros(len(P)), np.zeros(len(P))

    def gap(self, d, where=None, width=.0028, deep=.0016):
        """A groove along d = 0 (d: metres from the line)."""
        w = max(width / 2, self.soft * .7)
        dip = np.exp(-(d / w) ** 2)
        if where is not None:
            dip = dip * where
        self.high -= deep * dip
        self.shade = np.maximum(self.shade, .75 * dip)

    def screws(self, along, across, every, offset, where=None, size=.0046):
        """Round heads every so many metres along a line, offset metres to its side."""
        a = along - np.round(along / every) * every
        r = np.sqrt(a ** 2 + (across - offset) ** 2)
        on = np.clip((size - r) / self.soft + .5, 0, 1)
        ring = np.exp(-((r - size - .0008) / max(.0010, self.soft * .6)) ** 2)
        if where is not None:
            on, ring = on * where, ring * where
        self.high += .0004 * on - .0007 * ring
        self.metal = np.maximum(self.metal, on)
        self.shade = np.maximum(self.shade, .45 * ring)


def relief(chart, P, N, soft):
    r = Relief(P, N, soft)
    x, y, z = np.abs(P[:, 0]), P[:, 1], P[:, 2]
    if chart in ("tub", "deck"):
        r.gap(z - 2.02)                             # the nose comes off here
        r.screws(y + x * .9, z - 2.02, .085, -.016)
        r.gap(z - 2.775 - .35 * (y - .3))           # and its tip
        top = (N[:, 1] > .5).astype(float)
        # the hatch over the pedals, and a small one round the aerial
        for x0, z0, z1, round_off in ((.118, 1.24, 1.56, .03), (.052, 1.585, 1.715, .02)):
            qx, qz = x - x0 + round_off, np.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2 + round_off
            d = np.hypot(np.maximum(qx, 0), np.maximum(qz, 0)) + np.minimum(np.maximum(qx, qz), 0) - round_off
            r.gap(d, top)
            inset = np.abs(d + .012) < .0075
            corner = (np.abs(np.abs(z - (z0 + z1) / 2) - (z1 - z0) / 2 + .016) < .012) | (np.abs(z - (z0 + z1) / 2) < .010)
            r.screws(z - (z0 + z1) / 2 - (z1 - z0) / 2 + .016, x - x0 + .014, 1.0 if not inset.any() else (z1 - z0) / 2 - .016, 0.0, top * corner)
        r.gap(z - 1.02 + .5 * (y - .65), (y < .652).astype(float))
        r.screws(y, z - 1.02 + .5 * (y - .65), .075, .016, (y < .640).astype(float))
    elif chart == "cover":
        for at, lean in ((-.30, .55), (-1.02, .45)):
            d = z - at - lean * (y - .75)
            r.gap(d)
            r.screws(y, d, .072, .017)
        shoulder = y - _by([(-2.1, .462), (-1.4, .535), (-.8, .60), (-.3, .640), (.1, .655)], z)
        r.gap(shoulder, (z < -.04).astype(float))
        r.screws(z, shoulder, .155, -.017, (z < -.04).astype(float))
    elif chart == "pod":
        d = z - .60 + .42 * (y - .5) + .30 * np.clip(x - .55, -1, 1)
        r.gap(d)
        r.screws(y * .8 + x * .9, d, .088, -.017)
        d = z + .43 - .35 * (y - .4)
        r.gap(d)
        r.screws(y * .8 + x * .9, d, .088, -.017)
        flank = y - _by([(-1.4, .145), (-.9, .210), (-.4, .262), (.1, .300), (.6, .375), (.9, .45)], z)
        out = (N[:, 0] > .1).astype(float) * (z < .57)
        r.gap(flank, out)
        r.screws(z, flank, .140, .017, out)
    elif chart in ("plate_out", "rear"):
        if chart == "rear":
            r.gap(y - .66, (x > .45).astype(float))
        for at in ((2.40, .30), (2.40, .40)) if chart == "plate_out" else ((-2.17, .70), (-2.25, .70), (-2.20, .44), (-2.28, .44)):
            r.screws(z - at[0], y - at[1], 10, 0.0, (x > .45).astype(float), .004)
    elif chart == "helmet":
        r.gap(y - .768 + .060 - .3 * (z - .215), (z > .19).astype(float), .002, .001)
    return r


def blur(a, times=1):
    """A small soft focus."""
    for _ in range(times):
        for axis in (0, 1):
            a = .25 * np.roll(a, 1, axis) + .5 * a + .25 * np.roll(a, -1, axis)
    return a


def paint_pictures(atlas):
    """The livery mask, the normal map and the occlusion, roughness and metal of the paint."""
    mask, high = np.zeros((SIZE, SIZE, 3), np.float32), np.zeros((SIZE, SIZE), np.float32)
    orm = np.zeros((SIZE, SIZE, 3), np.float32) + np.array([1, .34, 0], np.float32)
    across, down = atlas.steps()
    for number, name in enumerate(atlas.names):
        on = atlas.chart == number
        P, N = atlas.P[on].astype(float), atlas.N[on].astype(float)
        soft = np.maximum(across[on], down[on]).astype(float)
        colors = livery(name, P, N, soft * 1.2)
        mask[on] = colors
        r = relief(name, P, N, float(np.median(soft)))
        high[on] = r.high
        painted = colors.sum(1)
        bare = 1 - np.clip(painted, 0, 1)
        rough = .30 + .12 * bare
        rough = rough * (1 - r.metal) + .38 * r.metal
        rough = np.maximum(rough, .8 * r.shade)
        orm[on] = np.stack([1 - .8 * r.shade, rough, r.metal], 1)
    h = atlas.spread(high[..., None])[..., 0]
    sx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * across)
    sy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * down)
    n = np.stack([-sx, sy, np.ones_like(h)], -1)    # green points up the picture
    n[atlas.chart < 0] = [0, 0, 1]
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return atlas.spread(mask), n * .5 + .5, atlas.spread(orm)


# ---- small repeating pictures

def carbon(size=128, tows=8):
    """A twill weave: (albedo, normal). Each tow is a soft ridge, going over two and under two."""
    at = (np.arange(size) + .5) / size * tows
    X, Y = np.meshgrid(at, at)
    i, j = np.floor(X).astype(int), np.floor(Y).astype(int)
    over = ((i + j) % 4) < 2                        # True: the upright tow is on top
    fx, fy = X - i - .5, Y - j - .5
    # along a tow the height dips where it goes under
    def wave(k, f, first):
        start = np.where(first, 0, 1)
        return np.cos((((k % 4) - start) + f) * np.pi / 2)
    tilt = np.where(over, fx, fy) * 2
    run = np.where(over, np.sin(np.pi * fy), np.sin(np.pi * fx))
    nx, ny = np.where(over, tilt * .20, run * .05), np.where(over, run * .05, tilt * .20)
    edge = np.maximum(np.abs(tilt) - .78, 0) / .22
    light = np.where(over, .92, .70) * (1 - .45 * edge ** 2)
    n = np.stack([nx, -ny, np.ones_like(nx)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.repeat(light[..., None], 3, -1), n * .5 + .5


def rubber(size=256, seed=4):
    """Worn tread: (albedo, normal), grained along the way the tyre rolls."""
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.standard_normal((size, size)))
    k = np.fft.fftfreq(size) * size
    KX, KY = np.meshgrid(k, k)                      # u runs round the tyre, v across it
    fine = np.real(np.fft.ifft2(f * np.exp(-((KX / 46) ** 2 + (KY / 60) ** 2))))
    streak = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) * np.exp(-((KX / 3.0) ** 2 + (KY / 34) ** 2))))
    fine, streak = fine / fine.std(), streak / streak.std()
    h = .6 * fine + .5 * streak
    sx, sy = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * .045, (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * .045
    n = np.stack([-sx, sy, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    light = np.clip(.90 + .022 * fine + .030 * streak, .6, 1)
    return np.repeat(light[..., None], 3, -1), n * .5 + .5


# ---- lettering

def letters(text, font=None):
    """Triangles (n x 3 x 2) of a line of text, about 1 high, starting at 0, 0."""
    import bpy
    data = bpy.data.curves.new("t", "FONT")
    data.body = text
    if font:
        data.font = bpy.data.fonts.load(font, check_existing=True)
    ob = bpy.data.objects.new("t", data)
    mesh = ob.to_mesh()
    mesh.calc_loop_triangles()
    P = np.array([v.co[:2] for v in mesh.vertices])
    F = np.array([t.vertices[:] for t in mesh.loop_triangles])
    ob.to_mesh_clear()
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(data)
    return P[F]


def fill(picture, tris):
    """Sets the dots whose middles lie in any of the triangles (dots, y down) to 1."""
    H, W = picture.shape
    for a, b, c in tris:
        x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(a, b), c)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1, (W, H))
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if x1 <= x0 or y1 <= y0 or abs(det) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        u = ((X - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (Y - a[1])) / det
        v = ((b[0] - a[0]) * (Y - a[1]) - (X - a[0]) * (b[1] - a[1])) / det
        picture[y0:y1, x0:x1][(u >= -1e-6) & (v >= -1e-6) & (u + v <= 1 + 1e-6)] = 1


def shrink(picture, k):
    H, W = picture.shape
    return picture.reshape(H // k, k, W // k, k).mean((1, 3))


FONT = os.path.join("datafiles", "fonts", "Inter.woff2")


def tyre_marks(font, width=2048, height=128, words=("GRAND PRIX", "RACING 18")):
    """Half the side wall's ring: two arcs and two invented words, white on rubber (true of every compound,
    slick, intermediate or wet: the colour says which)."""
    k = 4
    W, H = width * k, height * k
    big, signs = np.zeros((H, W)), []
    for word in words:
        tris = letters(word, font)
        low, high = tris.reshape(-1, 2).min(0), tris.reshape(-1, 2).max(0)
        size = .50 * H / (high[1] - low[1])
        signs.append(((tris - low) * [size * 1.12, size], (high[0] - low[0]) * size * 1.12))
    for n, (tris, wide) in enumerate(signs):
        middle = W * (.25 + .5 * n)
        fill(big, np.stack([tris[..., 0] + middle - wide / 2, H * .74 - tris[..., 1]], -1))
        # the arc from this word to the next
        a, b = middle + wide / 2 + .028 * W, middle + .5 * W - signs[(n + 1) % len(signs)][1] / 2 - .028 * W
        for at in (0, -W):
            x0, x1 = int(np.clip(a + at, 0, W)), int(np.clip(b + at, 0, W))
            big[int(H * .33):int(H * .70), x0:x1] = 1
    mark = shrink(big, k)[..., None]
    base = np.array([.150, .150, .154])             # bare rubber
    # alpha says where the compound's colour goes; never 0, or the file loses the rubber's grey
    return np.concatenate([base + (np.array([1.0, 1.0, 1.0]) - base) * mark, .02 + .98 * mark], -1)


def dashboard(font, width=512, height=256):
    """The screen on the steering wheel."""
    k = 4
    W, H = width * k, height * k
    out = np.zeros((height, width, 3)) + [.010, .012, .016]

    def put(text, x, y, tall, color, stretch=1.0):
        big = np.zeros((H, W))
        tris = letters(text, font)
        low, high = tris.reshape(-1, 2).min(0), tris.reshape(-1, 2).max(0)
        size = tall * H / .73                       # capital letters are about .73 high
        wide = (high[0] - low[0]) * size * stretch
        fill(big, np.stack([(tris[..., 0] - low[0]) * size * stretch + x * W - wide / 2, y * H - tris[..., 1] * size], -1))
        m = shrink(big, k)[..., None]
        out[:] = out * (1 - m) + np.array(color) * m

    def bar(x0, y0, x1, y1, color):
        out[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = color

    bar(.02, .04, .335, .30, (.03, .22, .10))
    bar(.665, .04, .98, .30, (.06, .10, .30))
    bar(.02, .72, .335, .96, (.10, .10, .12))
    bar(.665, .72, .98, .96, (.28, .16, .02))
    for x in (.348, .645):
        bar(x, .04, x + .007, .96, (.25, .25, .28))
    put("7", .5, .70, .46, (1, 1, 1), 1.1)
    put("294", .18, .245, .13, (.5, 1, .6))
    put("+0.4", .82, .245, .12, (.65, .8, 1))
    put("82%", .18, .905, .11, (.9, .9, .9))
    put("MODE 4", .82, .895, .08, (1, .8, .3), .9)
    put("98", .12, .50, .09, (1, .9, .3)), put("101", .26, .50, .09, (1, .9, .3))
    put("96", .12, .65, .09, (.4, 1, .5)), put("97", .26, .65, .09, (.4, 1, .5))
    put("1:21.6", .82, .56, .12, (1, 1, 1), .9)
    put("KM/H", .5, .92, .07, (.6, .6, .65))
    return out


def wheel_face(font, face, screen, buttons, dials, width=1024, height=512):
    """The front of the steering wheel: carbon, the screen's frame, rings, scales and labels."""
    wide, top, bottom = face
    X, Y = np.meshgrid((np.arange(width) + .5) / width * 2 * wide - wide, top - (np.arange(height) + .5) / height * (top - bottom))
    dot = 2 * wide / width
    weave = carbon(128, 16)[0][..., 0]
    out = np.repeat((.085 + .075 * np.tile(weave, (height // 128, width // 128)))[..., None], 3, -1)

    def lay(how_much, color):
        out[:] = out * (1 - how_much[..., None]) + np.array(color) * how_much[..., None]

    def text(word, x, y, tall, color, stretch=1.0):
        k = 3
        big, tris = np.zeros((height * k, width * k)), letters(word, font)
        low, high = tris.reshape(-1, 2).min(0), tris.reshape(-1, 2).max(0)
        size = tall / .73
        at = (tris - [(low[0] + high[0]) / 2, 0]) * [size * stretch, size] + [x, y]
        fill(big, np.stack([(at[..., 0] + wide) / (2 * wide) * width * k, (top - at[..., 1]) / (top - bottom) * height * k], -1))
        lay(shrink(big, k), color)

    half, high, low = screen
    d = np.maximum(np.abs(X) - half - .0035, np.maximum(Y - .0570, low - .0035 - Y))        # the dark frame round the screen and its lights
    lay(_over(-d, dot), (.045, .045, .05))
    lay(_band(d, .0004, dot), (.34, .34, .36))
    for (x, y), color, word in buttons:
        r = np.hypot(X - x, Y - y)
        lay(_band(r - .0103, .0005, dot), tuple(.35 + .6 * c for c in color))
        text(word, x * 1.0, y - .0147, .0030, (.93, .93, .93))
    for (x, y), color, word in dials:
        r, turn = np.hypot(X - x, Y - y), np.degrees(np.arctan2(X - x, Y - y))
        step = np.abs(turn / 30 - np.round(turn / 30)) * 30
        lay(_band(r - .0152, .0012, dot) * (np.abs(turn) < 136) * np.clip((1.4 - step) / .5, 0, 1), (.93, .93, .93))
        text(word, x, y - .0178, .0030, color)
    text("F1 STRATEGY", 0, .0595, .0028, (.75, .75, .77), 1.15)
    return out


# ---- saving

def save(folder, name, picture, quality):
    """Writes an H x W x 3 (or 4, with alpha) array (0..1, top row first) as WebP."""
    import bpy
    H, W, parts = picture.shape
    image = bpy.data.images.new(name, W, H, alpha=parts == 4, float_buffer=False)
    image.colorspace_settings.name = "Non-Color"    # the numbers go to the file as they are
    dots = np.ones((H, W, 4), np.float32)
    dots[..., :parts] = np.clip(picture, 0, 1)
    image.pixels.foreach_set(dots[::-1].ravel())
    path = os.path.join(folder, name)
    image.file_format = "WEBP"
    image.save(filepath=path, quality=quality)
    bpy.data.images.remove(image)
    return os.path.getsize(path)
