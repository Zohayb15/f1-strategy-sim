"""Painting pictures with numpy: shapes, lettering, noise that tiles, and WebP files.

A Sheet holds colour (sRGB 0..1), cover (alpha), height in pixels (for the normal map), roughness
and metal. Shapes are distance fields, so edges are smooth and can be raised or sunk.
"""

import math
import os

import numpy as np

RNG = np.random.default_rng


# ---- noise that tiles

def _cubic(u):
    """Weights of a smooth curve through four lattice points."""
    return np.stack([(1 - u) ** 3, 3 * u ** 3 - 6 * u ** 2 + 4, -3 * u ** 3 + 3 * u ** 2 + 3 * u + 1, u ** 3]) / 6


def lattice(h, w, ch, cw, rng):
    """Smooth noise about -1..1 with ch by cw blobs; its edges meet."""
    g = rng.uniform(-1, 1, (ch, cw)) * 2.2
    def axis(n, c):
        x = (np.arange(n) + 0.5) / n * c
        i = np.floor(x).astype(int)
        return np.stack([(i + k - 1) % c for k in range(4)]), _cubic(x - i)
    iy, wy = axis(h, ch)
    ix, wx = axis(w, cw)
    rows = sum(wx[k][None, :] * g[:, ix[k]] for k in range(4))
    return sum(wy[k][:, None] * rows[iy[k]] for k in range(4))


def fbm(h, w, ch, cw, octaves, rng, gain=0.5):
    """Cloudy noise: ever finer layers of ``lattice``."""
    out, amp, total = np.zeros((h, w)), 1.0, 0.0
    for _ in range(octaves):
        if ch > h or cw > w:
            break
        out += amp * lattice(h, w, ch, cw, rng)
        total += amp
        amp, ch, cw = amp * gain, ch * 2, cw * 2
    return out / total


def spectrum(h, w, slope, rng, low=0.0, high=1.0):
    """Noise with power falling as 1 / frequency^slope between two limits (1: the finest)."""
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    f = np.sqrt(fx * fx + fy * fy) * 2
    amp = np.where(f > 0, np.maximum(f, 1e-6) ** (-slope), 0) * (f >= low) * (f <= high)
    wave = np.fft.rfft2(rng.standard_normal((h, w))) * amp
    out = np.fft.irfft2(wave, (h, w))
    return out / max(out.std(), 1e-9)


def cells(h, w, ch, cw, rng, jitter=0.9, squash=None):
    """Stones: distance to the nearest and second nearest point (in cells) and the nearest's number."""
    py = np.arange(ch)[:, None] + 0.5 + jitter * rng.uniform(-0.5, 0.5, (ch, cw))
    px = np.arange(cw)[None, :] + 0.5 + jitter * rng.uniform(-0.5, 0.5, (ch, cw))
    big = rng.uniform(0.75, 1.25, (ch, cw)) if squash is None else squash
    y, x = np.meshgrid((np.arange(h) + 0.5) / h * ch, (np.arange(w) + 0.5) / w * cw, indexing="ij")
    iy, ix = np.floor(y).astype(int), np.floor(x).astype(int)
    d1, d2, who = np.full((h, w), 9.0), np.full((h, w), 9.0), np.zeros((h, w), int)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            j, i = (iy + a) % ch, (ix + b) % cw
            dy, dx = y - (py[j, i] + (iy + a - j)), x - (px[j, i] + (ix + b - i))
            d = np.sqrt(dx * dx + dy * dy) * big[j, i]
            near = d < d1
            d2 = np.where(near, d1, np.minimum(d2, d))
            who = np.where(near, j * cw + i, who)
            d1 = np.where(near, d, d1)
    return d1, d2, who


def blur(a, r):
    """A soft blur that wraps round, r pixels wide."""
    h, w = a.shape[:2]
    fy, fx = np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]
    g = np.exp(-2 * (math.pi * r) ** 2 * (fx * fx + fy * fy))
    if a.ndim == 3:
        return np.stack([blur(a[..., k], r) for k in range(a.shape[2])], -1)
    return np.fft.irfft2(np.fft.rfft2(a) * g, (h, w))


def normals(height, strength=1.0, wrap=True):
    """A height picture as a normal map (0..1, green pointing up the picture)."""
    z = np.asarray(height, float)
    if wrap:
        dx = (np.roll(z, -1, 1) - np.roll(z, 1, 1)) / 2
        dy = (np.roll(z, -1, 0) - np.roll(z, 1, 0)) / 2
    else:
        dy, dx = np.gradient(z)
    n = np.stack([-dx * strength, dy * strength, np.ones_like(z)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    """a where t is 0, b where it is 1; colours (3 numbers) and pictures go together."""
    a, b, t = np.asarray(a, float), np.asarray(b, float), np.asarray(t, float)
    color = any(x.ndim and x.shape[-1] == 3 and x.ndim != t.ndim for x in (a, b))
    if color and t.ndim:
        t = t[..., None]
    return a * (1 - t) + b * t


# ---- shapes

def fill(tris, w, h, fine=4):
    """How much of each pixel the triangles (n, 3, 2) cover, 0..1."""
    W, H = w * fine, h * fine
    hit = np.zeros((H, W), bool)
    for a, b, c in np.asarray(tris, float) * fine - 0.5:
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int) + 1
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        area = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(area) < 1e-9:
            continue
        X, Y = np.arange(x0, x1)[None, :], np.arange(y0, y1)[:, None]
        s = np.sign(area)
        e0 = ((b[0] - a[0]) * (Y - a[1]) - (b[1] - a[1]) * (X - a[0])) * s
        e1 = ((c[0] - b[0]) * (Y - b[1]) - (c[1] - b[1]) * (X - b[0])) * s
        e2 = ((a[0] - c[0]) * (Y - c[1]) - (a[1] - c[1]) * (X - c[0])) * s
        hit[y0:y1, x0:x1] |= (e0 >= -1e-6) & (e1 >= -1e-6) & (e2 >= -1e-6)
    return hit.reshape(h, fine, w, fine).mean((1, 3))


_fonts, _words = {}, {}


def lettering(text, font="sans", bold=0.0, lean=0.0, wide=1.0, gap=1.0):
    """Triangles of a line of text with capitals 1 high, from x = 0, baseline y = 0 and y down."""
    key = (text, font, bold, lean, wide, gap)
    if key in _words:
        return _words[key]
    import bpy
    if font not in _fonts:
        name = {"sans": "Inter.woff2", "mono": "DejaVuSansMono.woff2"}[font]
        folder = bpy.utils.system_resource("DATAFILES", path="fonts")
        _fonts[font] = bpy.data.fonts.load(os.path.join(folder, name))
    curve = bpy.data.curves.new("words", "FONT")
    curve.font, curve.body, curve.size = _fonts[font], text, 1.0
    curve.offset, curve.shear, curve.space_character, curve.resolution_u = bold, lean, gap, 4
    ob = bpy.data.objects.new("words", curve)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    mesh = ob.to_mesh()
    mesh.calc_loop_triangles()
    P = np.array([v.co[:2] for v in mesh.vertices]).reshape(-1, 2)
    I = np.array([t.vertices[:] for t in mesh.loop_triangles], int).reshape(-1, 3)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(curve)
    caps = {"sans": 0.5155, "mono": 0.5293}[font]
    P = P / caps * [wide, -1]
    P[:, 0] -= P[:, 0].min() if len(P) else 0
    _words[key] = P[I]
    return _words[key]


class Sheet:
    """A picture being painted; ``view`` gives a window on it that paints into the same picture."""

    def __init__(self, w, h, color=(1, 1, 1), alpha=1.0, rough=0.6, metal=0.0):
        self.w, self.h = w, h
        self.rgb = np.empty((h, w, 3)); self.rgb[:] = color
        self.a = np.full((h, w), float(alpha))
        self.z = np.zeros((h, w))
        self.rough = np.full((h, w), float(rough))
        self.metal = np.full((h, w), float(metal))

    def view(self, x, y, w, h):
        s = object.__new__(Sheet)
        s.w, s.h = w, h
        for k in ("rgb", "a", "z", "rough", "metal"):
            setattr(s, k, getattr(self, k)[y:y + h, x:x + w])
        return s

    # -- putting things down
    def cover(self, m, color=None, lift=0.0, rough=None, metal=None, alpha=None, at=(0, 0), level=None):
        """Paint through a cover m (0..1) whose top left corner is at ``at``."""
        x, y = at
        H, W = m.shape
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + W, self.w), min(y + H, self.h)
        if x0 >= x1 or y0 >= y1:
            return self
        m = m[y0 - y:y1 - y, x0 - x:x1 - x]
        box = (slice(y0, y1), slice(x0, x1))
        if color is not None:
            c = np.asarray(color, float)
            if c.ndim == 3:
                c = c[y0 - y:y1 - y, x0 - x:x1 - x]
            self.rgb[box] += (c - self.rgb[box]) * m[..., None]
        if np.ndim(lift) or lift:
            self.z[box] += lift * m
        if level is not None:
            self.z[box] += (level - self.z[box]) * m
        for name, value in (("rough", rough), ("metal", metal), ("a", alpha)):
            if value is not None:
                k = getattr(self, name)
                k[box] += (value - k[box]) * m
        return self

    def shape(self, field, box, color=None, lift=0.0, bevel=1.5, soft=1.0, opacity=1.0, rough=None,
              metal=None, alpha=None):
        """Paint a distance field (a function of X, Y; negative inside) within a box of pixels."""
        x0, y0 = max(0, math.floor(box[0] - 2)), max(0, math.floor(box[1] - 2))
        x1, y1 = min(self.w, math.ceil(box[2] + 2)), min(self.h, math.ceil(box[3] + 2))
        if x0 >= x1 or y0 >= y1:
            return self
        X, Y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        d = field(X, Y)
        m = np.clip(0.5 - d / soft, 0, 1) * opacity
        if lift:
            self.z[y0:y1, x0:x1] += lift * smooth(0, 1, -d / max(bevel, 1e-3) + 0.3)
        return self.cover(m, color, 0.0, rough, metal, alpha, (x0, y0))

    def rect(self, x0, y0, x1, y1, color=None, r=0.0, **how):
        cx, cy, hw, hh = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
        r = min(r, hw, hh)

        def field(X, Y):
            qx, qy = np.abs(X - cx) - hw + r, np.abs(Y - cy) - hh + r
            return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        return self.shape(field, (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), color, **how)

    def disc(self, cx, cy, r, color=None, hole=None, **how):
        def field(X, Y):
            d = np.hypot(X - cx, Y - cy)
            return d - r if hole is None else np.abs(d - (r + hole) / 2) - (r - hole) / 2
        return self.shape(field, (cx - r, cy - r, cx + r, cy + r), color, **how)

    def line(self, x0, y0, x1, y1, width, color=None, **how):
        dx, dy = x1 - x0, y1 - y0
        size = max(dx * dx + dy * dy, 1e-9)

        def field(X, Y):
            t = np.clip(((X - x0) * dx + (Y - y0) * dy) / size, 0, 1)
            return np.hypot(X - x0 - t * dx, Y - y0 - t * dy) - width / 2
        b = width / 2
        return self.shape(field, (min(x0, x1) - b, min(y0, y1) - b, max(x0, x1) + b, max(y0, y1) + b), color, **how)

    def path(self, points, width, color=None, **how):
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
            self.line(x0, y0, x1, y1, width, color, **how)
        return self

    def poly(self, points, color=None, **how):
        from mathutils import Vector
        from mathutils.geometry import tessellate_polygon
        P = np.asarray(points, float)
        lo, hi = np.floor(P.min(0)).astype(int) - 1, np.ceil(P.max(0)).astype(int) + 1
        I = tessellate_polygon([[Vector((x, y, 0)) for x, y in P]])
        m = fill((P - lo)[np.array(I)], *(hi - lo))
        return self.cover(m * how.pop("opacity", 1.0), color, at=tuple(lo), **how)

    def text(self, words, x, y, size, color=None, align="left", font="sans", bold=0.0, lean=0.0, wide=1.0,
             gap=1.0, fit=None, opacity=1.0, **how):
        """Capitals ``size`` pixels high with their foot at y. ``fit``: squeeze to this width at most."""
        T = lettering(words, font, bold, lean, wide, gap) * size
        if not len(T):
            return self
        wide_ = T[..., 0].max()
        if fit and wide_ > fit:
            T = T * [fit / wide_, 1]
            wide_ = fit
        T = T + [x - {"left": 0, "middle": wide_ / 2, "right": wide_}[align], y]
        lo = np.floor(T.reshape(-1, 2).min(0)).astype(int) - 1
        hi = np.ceil(T.reshape(-1, 2).max(0)).astype(int) + 1
        m = fill(T - lo, *(hi - lo))
        return self.cover(m * opacity, color, at=tuple(lo), **how)

    def grime(self, amount, rng, size=8, color=(0.25, 0.23, 0.2), streaks=0.0):
        """Uneven dirt, with streaks running down if asked."""
        c = lambda n: max(1, round(n / size))
        m = fbm(self.h, self.w, max(1, c(self.h) // 4), max(1, c(self.w) // 4), 5, rng, 0.6)
        m = np.clip(m * 0.5 + 0.5, 0, 1) * amount
        if streaks:
            s = fbm(self.h, self.w, 1, max(2, self.w // 10), 3, rng, 0.7)
            m = m + np.clip(s, 0, 1) * streaks * np.linspace(1, 0.15, self.h)[:, None]
        self.rgb += (np.asarray(color) - self.rgb) * np.clip(m, 0, 1)[..., None]
        return self


# ---- files

def halve(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    return a[:h, :w].reshape(h // 2, 2, w // 2, 2, *a.shape[2:]).mean((1, 3))


def save(path, a, quality=80):
    """Save 0..1 numbers as WebP; quality None keeps every pixel (for masks). Returns the size."""
    import OpenImageIO as oiio
    a = np.asarray(a, float)
    a = np.clip(np.round(np.atleast_3d(a) * 255), 0, 255).astype(np.uint8)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, 2)
    a = np.ascontiguousarray(a)
    spec = oiio.ImageSpec(a.shape[1], a.shape[0], a.shape[2], oiio.UINT8)
    spec.attribute("compression", "lossless:100" if quality is None else f"webp:{quality}")
    spec.attribute("oiio:UnassociatedAlpha", 1)
    out = oiio.ImageOutput.create(path)
    if not out.open(path, spec) or not out.write_image(a):
        raise OSError(out.geterror())
    out.close()
    return os.path.getsize(path)


def load(path):
    import OpenImageIO as oiio
    ask = oiio.ImageSpec()
    ask.attribute("oiio:UnassociatedAlpha", 1)
    f = oiio.ImageInput.open(path, ask)
    if not f:
        raise OSError(oiio.geterror())
    a = np.asarray(f.read_image(oiio.FLOAT))
    f.close()
    return a


def bleed(rgb, a, rounds=12):
    """Spread the colours of covered pixels into the empty ones, so edges don't pick up black."""
    rgb, w = rgb * a[..., None], a.copy()
    out, have = rgb.copy(), w.copy()
    for k in range(rounds):
        rgb, w = blur(rgb, 1.5 * 1.5 ** k), blur(w, 1.5 * 1.5 ** k)
        take = np.clip(1 - have, 0, 1) * (w > 1e-4)
        out += rgb / np.maximum(w, 1e-4)[..., None] * take[..., None]
        have = np.maximum(have, (w > 1e-4).astype(float))
        if have.min() > 0.99:
            break
    return out / np.maximum(have, 1e-4)[..., None]
