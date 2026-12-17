"""The tiling ground pictures: asphalt, pit lane, grass, gravel, concrete and sand, with normal maps.

Nothing in them stands out (no single crack, stain or tuft), because the same picture repeats
along a whole circuit. The page breaks the repeat further by mixing in a second, larger scale.
Its shader is tuned to the mean colours in MEAN, so a picture may change but its mean may not.
"""

import numpy as np

from world_paint import RNG, blur, cells, fbm, halve, mix, normals, smooth, spectrum

# name: (pixels, metres a side, roughness, albedo quality, normal quality)
GROUND = {
    "asphalt": (1024, 4.0, 0.93, 60, 66),
    "asphalt_pit": (1024, 4.0, 0.9, 58, 66),
    "grass": (1024, 4.0, 0.95, 56, 62),
    "gravel": (512, 2.0, 0.95, 62, 58),
    "concrete": (512, 4.0, 0.85, 66, 56),
    "sand": (512, 2.0, 0.95, 60, 56),
}
MEAN = {"asphalt": (0.284, 0.282, 0.28), "asphalt_pit": (0.446, 0.443, 0.435), "grass": (0.227, 0.28, 0.137),
        "gravel": (0.501, 0.467, 0.402), "concrete": (0.598, 0.591, 0.575),
        "sand": (0.74, 0.64, 0.5)}
HALF = ("asphalt", "asphalt_pit", "grass", "sand")                  # their normal maps are half the size


def _linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.04045) + 0.055) / 1.055) ** 2.4)


def _srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0031308) ** (1 / 2.4) - 0.055)


def _even(rgb, r, name):
    """Take the slow changes out, so no patch of the tile is darker than another, and set the mean."""
    c = _linear(np.clip(rgb, 0, 1))
    slow = blur(c, r)
    c = c / np.maximum(slow, 1e-3) * np.median(slow, (0, 1))
    return _srgb(np.clip(c * (_linear(np.array(MEAN[name])) / c.mean((0, 1))), 0, 1))


def _warp(n, size, amount, rng):
    """Pixel places moved about by soft noise, to make cell patterns irregular."""
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    return ((y + amount * fbm(n, n, size, size, 3, rng)).round().astype(int) % n,
            (x + amount * fbm(n, n, size, size, 3, rng)).round().astype(int) % n)


def _cracks(n, count, rng, there=0.55):
    """Hairline cracks: the edges of big irregular cells, with most of their length left out."""
    iy, ix = _warp(n, 14, 26, rng)
    jy, jx = _warp(n, 60, 5, rng)
    d1, d2, _ = cells(n, n, count, count, rng)
    line = smooth(1.3 * count / n, 0.2 * count / n, (d2 - d1)[iy, ix][jy, jx])
    return line * smooth(there, there + 0.25, fbm(n, n, 7, 7, 2, rng) * 0.5 + 0.5)


def asphalt(n, rng, pit=False):
    """Crushed stone in binder, rolled and driven flat: greys close to each other, dark pits between."""
    v, h = np.full((n, n), 0.0), np.zeros((n, n))
    for count, there, lift in ((560, 0.0, 0.55), (390, 0.35, 0.8), (285, 0.62, 1.0)):      # 7, 10 and 14 mm
        d1, d2, who = cells(n, n, count, count, rng)
        r = rng.random((count * count, 3))[who]
        top = smooth(0.02, 0.4, d2 - d1) * (r[..., 0] > there) * (0.5 + 0.5 * r[..., 1]) * lift
        tone = 0.5 + (r[..., 2] - 0.5) * (1.0 if lift < 1 else 0.8)
        take = top > h
        v, h = np.where(take, tone, v), np.where(take, top, h)
    fine = spectrum(n, n, 0.35, rng, 0.2)
    cloud = fbm(n, n, 9, 9, 4, rng, 0.6)
    crack = _cracks(n, 5, rng)
    worn = smooth(0.1, 0.6, h + 0.12 * cloud)                # where the binder is gone from the stone
    if pit:                                                  # older, paler, polished
        g = 0.33 + worn * (0.1 + 0.075 * (v - 0.5)) + 0.008 * fine + 0.012 * cloud - 0.03 * crack
        rgb = np.stack([g, g, g * 0.985], -1)
        h = blur(h, 0.8) + 0.25 * cloud - 0.5 * crack
        return _even(rgb, 90, "asphalt_pit"), h, 2.4
    g = 0.2 + worn * (0.1 + 0.11 * (v - 0.5)) + 0.01 * fine + 0.012 * cloud - 0.03 * crack
    warm = 0.012 * (v - 0.5)[..., None] * [1, 0, -1]
    return _even(g[..., None] + warm, 80, "asphalt"), blur(h, 0.5) + 0.2 * cloud - 0.6 * crack, 1.7


def grass(n, rng):
    """Mown grass from standing height: short blades in tufts, over dark thatch."""
    m = 2 * n                                                # painted twice as fine
    count, tufts, steps = 170000, 46, 13
    x, y = rng.random(count) * m, rng.random(count) * m
    _, _, who = cells(256, 256, tufts, tufts, rng)
    tuft = who[(y * 256 / m).astype(int) % 256, (x * 256 / m).astype(int) % 256]
    own = rng.normal(0, 1, (tufts * tufts, 4))[tuft]         # each tuft: its lean, shade, hue and height
    lean = rng.random(tufts * tufts)[tuft] * 2 * np.pi + rng.normal(0, 0.75, count)
    size = rng.uniform(11, 30, count) * (1 + 0.12 * own[:, 3])
    tall = np.clip(rng.random(count) * 0.9 + 0.1 * own[:, 3], 0, 1.2)
    bend = rng.normal(0, 0.6, count)
    lit = rng.normal(0, 0.11, count) + 0.07 * own[:, 1]
    dry = np.clip(rng.random(count) + 0.05 * own[:, 2], 0, 1) > 0.9
    warm = rng.normal(0, 0.05, count) + 0.045 * own[:, 2]
    px, py, pz, pv, pw, pd = [], [], [], [], [], []
    u = np.arange(steps) / (steps - 1)
    for k in range(steps):
        a = lean + bend * u[k]
        cx, cy = x + np.cos(a) * size * u[k], y + np.sin(a) * size * u[k]
        for side in ((-0.8, 0.0, 0.8) if u[k] < 0.75 else (0.0,)):
            px.append(cx - np.sin(a) * side * 1.1)
            py.append(cy + np.cos(a) * side * 1.1)
            pz.append(tall * (0.35 + 0.65 * u[k]))
            pv.append(0.16 + 0.62 * tall * (0.4 + 0.6 * u[k]) + lit + 0.07 * side)
            pw.append(warm), pd.append(dry)
    px, py, pz, pv, pw, pd = (np.concatenate(a) for a in (px, py, pz, pv, pw, pd))
    order = np.argsort(pz)
    at = (py[order].astype(int) % m) * m + px[order].astype(int) % m
    z, v, w, d = np.zeros(m * m), np.full(m * m, 0.05), np.zeros(m * m), np.zeros(m * m)
    z[at], v[at], w[at], d[at] = pz[order], pv[order], pw[order], pd[order]         # the last one written is on top
    z, v, w, d = (a.reshape(m, m) for a in (z, v, w, d))
    v = np.clip(v, 0, 1)[..., None]
    green = np.array([0.13, 0.17, 0.07]) * (1 - v) + np.array([0.4, 0.47, 0.24]) * v
    straw = np.array([0.2, 0.18, 0.1]) * (1 - v) + np.array([0.52, 0.48, 0.31]) * v
    rgb = green + (straw - green) * d[..., None] * 0.8 + w[..., None] * [0.7, 0.35, -0.12] * (0.3 + v)
    c = _srgb(halve(_linear(np.clip(rgb, 0, 1))))
    return _even(c, 60, "grass"), blur(halve(z), 0.7), 3.2


def gravel(n, rng):
    """Rounded stones of 8 to 25 mm, beige to grey."""
    h, rgb = np.zeros((n, n)), np.zeros((n, n, 3)) + [0.3, 0.27, 0.22]
    for count, there, high in ((150, 0.0, 0.45), (112, 0.3, 0.7), (84, 0.55, 1.0)):    # small ones under bigger ones
        iy, ix = _warp(n, 64, 2.2, rng)
        d1, d2, who = cells(n, n, count, count, rng, squash=rng.uniform(0.8, 1.35, (count, count)))
        r = rng.random((count * count, 5))[who[iy, ix]]
        d1, gap = d1[iy, ix], (d2 - d1)[iy, ix]
        dome = np.sqrt(np.clip(1 - (d1 / 0.64) ** 2, 0, 1)) * (r[..., 3] > there) * smooth(0, 0.18, gap)
        z = dome * high * (0.8 + 0.2 * r[..., 4])
        grey = 0.6 + 0.17 * (r[..., 0] - 0.5) + 0.1 * (r[..., 4] > 0.93)
        hue = r[..., 1] - 0.4
        c = np.stack([grey * (1 + 0.05 * hue), grey * (0.945 + 0.005 * hue), grey * (0.84 - 0.12 * hue)], -1) * (0.5 + 0.5 * smooth(0, 0.8, dome))[..., None]
        win = z > h
        h, rgb = np.where(win, z, h), np.where(win[..., None], c, rgb)
    rgb = rgb * (0.95 + 0.05 * spectrum(n, n, 0.4, rng, 0.3))[..., None]
    return _even(rgb, 40, "gravel"), blur(h, 0.6), 2.3


def concrete(n, rng):
    """Floated concrete: soft clouds, fine sand and a few pores."""
    fine = spectrum(n, n, 0.5, rng, 0.12)
    cloud = fbm(n, n, 7, 7, 5, rng, 0.62)
    d1, _, who = cells(n, n, 90, 90, rng)
    pores = smooth(0.2, 0.06, d1) * (rng.random(90 * 90)[who] > 0.86)
    crack = _cracks(n, 3, rng, 0.62)
    v = 0.6 + 0.028 * cloud + 0.012 * fine - 0.12 * pores - 0.07 * crack
    rgb = np.stack([v, v * 0.988, v * 0.962 - 0.01 * cloud], -1)
    return _even(rgb, 70, "concrete"), 0.12 * fine + 0.15 * cloud - 1.0 * pores - 0.8 * crack, 0.8


def sand(n, rng):
    """Desert sand the wind has combed into ripples about 9 cm apart: a long gentle side up
    the wind and a short steep one down it, crests that wander, split and join; the coarse
    darker grains gather on the crests."""
    waves = 22                                               # across the tile, so it repeats
    y, x = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    bend = 2.2 * fbm(n, n, 3, 3, 3, rng, 0.5) + 0.5 * fbm(n, n, 7, 7, 2, rng)
    split = 0.5 * smooth(0.3, 0.6, fbm(n, n, 5, 5, 3, rng) * 0.5 + 0.5)     # where one crest becomes two
    phase = x / n * waves + bend + 0.15 * np.sin(y / n * 2 * np.pi * 3)
    f = phase % 1
    up = smooth(0.0, 0.78, f) * smooth(1.0, 0.78, f)         # gentle rise, steep fall
    h = up + split * 0.35 * np.cos(2 * np.pi * phase * 2) * (1 - up)
    grain = spectrum(n, n, 0.15, rng, 0.35)
    cloud = fbm(n, n, 4, 4, 4, rng, 0.6)
    crest = smooth(0.55, 0.95, h)
    tone = 0.5 + 0.035 * grain + 0.04 * cloud - 0.05 * crest + 0.03 * smooth(0.8, 0.2, h)
    d1, _, who = cells(n, n, 110, 110, rng)
    dark = smooth(0.28, 0.1, d1) * (rng.random(110 * 110)[who] > 0.78) * (0.3 + crest)     # a few dark grains
    tone = tone - 0.12 * dark
    rgb = np.stack([tone * 1.0, tone * 0.9, tone * 0.72], -1)
    return _even(rgb, 50, "sand"), h * 2.2 + 0.25 * grain - 0.8 * dark, 1.6


def paint(name, seed=7):
    """(albedo, normal map) as 0..1 arrays."""
    n = GROUND[name][0]
    rng = RNG(seed + sorted(GROUND).index(name))
    if name.startswith("asphalt"):
        rgb, h, k = asphalt(n, rng, name.endswith("pit"))
    else:
        rgb, h, k = globals()[name](n, rng)
    if name in HALF:
        h, k = halve(h), k / 2
    return np.clip(rgb, 0, 1), normals(h, k)
