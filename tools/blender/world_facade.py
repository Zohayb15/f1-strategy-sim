"""The city's walls: tiling pictures of windows, one per kind of building (world_facade_<name>).

Each picture is ``cells`` windows across and floors up, and repeats. Its alpha is the window's
glass (1) or wall (0); the page lights some windows at night from that. The wall is painted near
white and plain, because the page colours it with each building's tint; the glass keeps its own
colour. A window sits in the middle of its cell; the bottom of a cell is the floor.

``FACADES[name]``: pixels across and up, metres across and up, cells across and up, and per row of
the picture (top first) the window: width, height, sill (metres).
"""

import numpy as np

from world_paint import RNG, Sheet, blur, fbm, smooth

FACADES = {
    # Monaco: rendered walls, louvred shutters; French windows to the balconies on every other floor
    "old": dict(px=(1024, 512), tile=(12.0, 6.6), cells=(4, 2), rows=[(1.35, 1.75, 0.95), (1.35, 2.35, 0.12)]),
    # Baku: ashlar, tall windows in carved surrounds
    "stone": dict(px=(1024, 512), tile=(12.8, 7.0), cells=(4, 2), rows=[(1.5, 2.0, 0.85), (1.5, 2.5, 0.12)]),
    # flats: plain render, windows, doors to the balconies
    "flat": dict(px=(512, 512), tile=(7.2, 6.0), cells=(3, 2), rows=[(1.6, 1.5, 0.9), (1.6, 2.35, 0.1)]),
    # towers (Singapore): a cool blue-grey curtain wall, thin mullions, a white band at each floor
    "glass": dict(px=(512, 512), tile=(6.0, 7.0), cells=(4, 2), rows=[(1.44, 2.45, 0.55), (1.44, 2.45, 0.55)]),
    # towers and offices: warm glass between vertical fins
    "fins": dict(px=(512, 512), tile=(6.0, 7.0), cells=(3, 2), rows=[(1.6, 2.8, 0.35), (1.6, 2.8, 0.35)]),
    # warehouses: ribbed sheet steel, a strip of windows high up
    "shed": dict(px=(512, 512), tile=(8.0, 8.0), cells=(4, 1), rows=[(1.6, 0.9, 5.9)]),
    # the Strip's resort slabs: pale walls, a hotel room's window to each cell, lit at night by coloured floodlight
    "wash": dict(px=(512, 512), tile=(8.0, 6.4), cells=(4, 2), rows=[(1.6, 1.75, 0.8), (1.6, 1.75, 0.8)],
                 material="wash", extra={"wash": True}),
}


def spec(name):
    f = FACADES[name]
    (W, H), (cx, cy) = f["tile"], f["cells"]
    return W / cx, H / cy, f["rows"]


def floor_row(name, k):
    """The picture's row (top first) of the k-th floor over the ground floor's top."""
    cy = FACADES[name]["cells"][1]
    return cy - 1 - k % cy


class _Cells:
    """Painting in metres, cell by cell, on a picture that repeats."""

    def __init__(self, name, wall=(0.9, 0.9, 0.9)):
        f = FACADES[name]
        self.w, self.h = f["px"]
        self.W, self.H = f["tile"]
        self.cx, self.cy = f["cells"]
        self.cw, self.ch = self.W / self.cx, self.H / self.cy
        self.sx, self.sy = self.w / self.W, self.h / self.H
        self.s = Sheet(self.w, self.h, wall, alpha=0.0)
        self.rows = f["rows"]

    def px(self, x, y):
        return x * self.sx, y * self.sy

    def rect(self, x0, y0, x1, y1, color=None, **how):
        """A rectangle in metres from the tile's top left."""
        return self.s.rect(x0 * self.sx, y0 * self.sy, x1 * self.sx, y1 * self.sy, color, **how)

    def window(self, i, j):
        """(left, top, right, bottom) of cell i, j's window, in metres from the tile's top left."""
        ww, wh, sill = self.rows[j]
        x = (i + 0.5) * self.cw
        bottom = (j + 1) * self.ch - sill
        return x - ww / 2, bottom - wh, x + ww / 2, bottom


def _wall(c, rng, grain=0.018, stains=0.05):
    """Render or paint: a faint cloud and fine grain, a little dirt."""
    s = c.s
    cloud = fbm(s.h, s.w, 4, 8, 5, rng, 0.6)
    fine = fbm(s.h, s.w, 64, 128, 2, rng, 0.5)
    s.rgb *= (1 + grain * cloud + 0.01 * fine)[..., None]
    s.grime(stains, rng, 24, color=(0.55, 0.53, 0.5))


def _streaks(c, rng, x0, x1, y, long, amount=0.12):
    """Dirt washed down from a sill."""
    s = c.s
    a, b = int(x0 * c.sx), int(x1 * c.sx)
    top, bot = int(y * c.sy), int(min(c.H, y + long) * c.sy)
    if b <= a or bot <= top:
        return
    t = np.linspace(1, 0, bot - top)[:, None] ** 1.5
    n = rng.random(b - a)[None, :]
    m = np.clip(t * (0.4 + 0.6 * blur(n, 1.2)) * amount, 0, 1)
    s.rgb[top:bot, a:b] *= 1 - m[..., None] * 0.5


def _glass(c, rng, x0, y0, x1, y1, tone=(0.12, 0.14, 0.16), sky=0.18, curtains=0.0, blind=0.0):
    """Window glass: dark, a soft reflection of the sky at the top, sometimes a curtain or blind."""
    s = c.s
    a, b, t, u = int(round(x0 * c.sx)), int(round(x1 * c.sx)), int(round(y0 * c.sy)), int(round(y1 * c.sy))
    if b <= a or u <= t:
        return
    h, w = u - t, b - a
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    lean = rng.uniform(-0.4, 0.4)
    refl = sky * smooth(0.95, 0.0, y + lean * (x - 0.5)) + 0.04 * rng.random()
    col = np.asarray(tone)[None, None, :] * rng.uniform(0.85, 1.15) + refl[..., None] * np.array([0.75, 0.85, 1.0])
    if curtains:                                         # pale cloth drawn to the sides
        side = smooth(curtains, curtains * 0.6, np.minimum(x, 1 - x)) * (0.75 + 0.25 * np.sin(x * 60 + rng.random() * 6))
        col = col + (np.array([0.62, 0.6, 0.55]) * rng.uniform(0.8, 1.1) - col) * (side[..., None] * 0.85)
    if blind:                                            # a blind let down from the top
        down = (y < blind).astype(float)
        col = col + (np.array([0.66, 0.64, 0.6]) * rng.uniform(0.8, 1.05) - col) * down[..., None] * 0.85
    shade = 1 - 0.45 * smooth(0.12, 0.0, y) - 0.25 * smooth(0.08, 0.0, x)  # the reveal's shadow, light from top right
    s.rgb[t:u, a:b] = col * shade[..., None]
    s.a[t:u, a:b] = 1.0


def _frame(c, x0, y0, x1, y1, bar, color, cross=None):
    """Window frame and its bars (wall, not glass)."""
    c.rect(x0, y0, x1, y0 + bar, color, alpha=0.0)
    c.rect(x0, y1 - bar, x1, y1, color, alpha=0.0)
    c.rect(x0, y0, x0 + bar, y1, color, alpha=0.0)
    c.rect(x1 - bar, y0, x1, y1, color, alpha=0.0)
    m = (x0 + x1) / 2
    c.rect(m - bar / 2, y0, m + bar / 2, y1, color, alpha=0.0)
    if cross:
        c.rect(x0, y0 + cross, x1, y0 + cross + bar * 0.8, color, alpha=0.0)


def _louvres(c, x0, y0, x1, y1, color, rng):
    """A louvred shutter leaf: a frame and slats with their shadows."""
    color = np.asarray(color, float)
    c.rect(x0, y0, x1, y1, color * 0.8, alpha=0.0)
    f = 0.05
    c.rect(x0 + f, y0 + f, x1 - f, y1 - f, color, alpha=0.0)
    n = int((y1 - y0) / 0.055)
    a, b = int(round((x0 + f) * c.sx)), int(round((x1 - f) * c.sx))
    t, u = int(round((y0 + f) * c.sy)), int(round((y1 - f) * c.sy))
    if b > a and u > t:
        y = (np.arange(u - t) + 0.5) / (u - t) * n % 1
        k = (0.78 + 0.3 * smooth(0.15, 0.6, y) - 0.25 * smooth(0.75, 0.98, y))[:, None, None]
        c.s.rgb[t:u, a:b] = color * k * rng.uniform(0.95, 1.05)
    c.rect(x0 + f, (y0 + y1) / 2 - 0.025, x1 - f, (y0 + y1) / 2 + 0.025, color * 0.85, alpha=0.0)


def _ledge(c, x0, x1, y, deep, color=(0.95, 0.95, 0.94)):
    """A sill or a hood: light on top, a shadow under it."""
    c.rect(x0, y, x1, y + deep, color, alpha=0.0)
    c.rect(x0 + 0.02, y + deep, x1 - 0.02, y + deep + 0.07, (0.55, 0.55, 0.55), alpha=0.0, opacity=0.45, soft=3)


def paint_old(seed=3):
    """Monaco: render, moulded surrounds, sills and louvred shutters, open, half or shut."""
    c = _Cells("old", (0.9, 0.895, 0.885))
    rng = RNG(seed)
    _wall(c, rng)
    shutters = [(0.3, 0.42, 0.33), (0.42, 0.52, 0.55), (0.82, 0.8, 0.74), (0.36, 0.44, 0.3), (0.5, 0.36, 0.26)]
    colour = shutters[rng.integers(len(shutters))]
    for j in range(c.cy):
        c.rect(0, (j + 1) * c.ch - 0.06, c.W, (j + 1) * c.ch, (0.82, 0.82, 0.8), alpha=0.0)       # a thin band at each floor
        for i in range(c.cx):
            x0, y0, x1, y1 = c.window(i, j)
            if rng.random() < 0.2:
                colour = shutters[rng.integers(len(shutters))]
            _streaks(c, rng, x0 + 0.1, x1 - 0.1, y1 + 0.08, 1.4, 0.1)
            m = 0.12                                                     # the moulded surround
            c.rect(x0 - m - 0.02, y0 - m - 0.02, x1 + m + 0.02, y1 + 0.02, (0.72, 0.72, 0.7), alpha=0.0, opacity=0.4, soft=2)
            c.rect(x0 - m, y0 - m, x1 + m, y1, (0.97, 0.965, 0.955), alpha=0.0)
            if j == c.cy - 1:                                            # a hood over the French windows
                _ledge(c, x0 - m - 0.1, x1 + m + 0.1, y0 - m - 0.12, 0.1)
            _glass(c, rng, x0, y0, x1, y1, curtains=0.3 if rng.random() < 0.6 else 0.0)
            _frame(c, x0, y0, x1, y1, 0.05, (0.93, 0.93, 0.92), cross=0.45 if j == 0 else 0.55)
            _ledge(c, x0 - m - 0.04, x1 + m + 0.04, y1, 0.07)
            state = rng.random()                                         # open, one leaf shut, both shut
            half = (x1 - x0) / 2
            if state < 0.62:
                _louvres(c, x0 - m - half, y0, x0 - m, y1, colour, rng)
                _louvres(c, x1 + m, y0, x1 + m + half, y1, colour, rng)
            elif state < 0.82:
                _louvres(c, x0, y0, x0 + half, y1, colour, rng)
                _louvres(c, x1 + m, y0, x1 + m + half, y1, colour, rng)
            else:
                _louvres(c, x0, y0, x0 + half, y1, colour, rng)
                _louvres(c, x0 + half, y0, x1, y1, colour, rng)
    return np.dstack([np.clip(c.s.rgb, 0, 1), c.s.a])


def paint_stone(seed=5):
    """Baku: ashlar courses, carved surrounds with a keystone, a cornice over each window."""
    c = _Cells("stone", (0.88, 0.87, 0.85))
    rng = RNG(seed)
    s = c.s
    course = 0.35                                                       # the blocks: each its own tone, dark joints
    n = round(c.H / course)
    course = c.H / n
    for r in range(n):
        y0 = r * course
        x = rng.uniform(0, 0.8)
        lengths = []
        while x < c.W + 1.2:
            lengths.append(x)
            x += rng.uniform(0.55, 1.1)
        for a, b in zip(lengths[:-1], lengths[1:]):
            tone = rng.uniform(0.95, 1.04)
            for off in (0, -c.W, c.W):
                c.rect(a + off, y0, b + off, y0 + course, (0.88 * tone, 0.87 * tone, 0.845 * tone), alpha=0.0)
                c.rect(a + off, y0, a + off + 0.012, y0 + course, (0.6, 0.59, 0.57), alpha=0.0)
        c.rect(0, y0, c.W, y0 + 0.014, (0.62, 0.61, 0.59), alpha=0.0)
    _wall(c, rng, 0.03, 0.08)
    for j in range(c.cy):
        c.rect(0, (j + 1) * c.ch - 0.22, c.W, (j + 1) * c.ch - 0.12, (0.93, 0.92, 0.9), alpha=0.0)       # string course
        c.rect(0, (j + 1) * c.ch - 0.12, c.W, (j + 1) * c.ch - 0.08, (0.6, 0.6, 0.58), alpha=0.0, opacity=0.5)
        for i in range(c.cx):
            x0, y0, x1, y1 = c.window(i, j)
            _streaks(c, rng, x0, x1, y1 + 0.15, 1.2, 0.14)
            m = 0.2
            c.rect(x0 - m - 0.03, y0 - m, x1 + m + 0.03, y1 + 0.03, (0.62, 0.61, 0.59), alpha=0.0, opacity=0.5, soft=2)
            c.rect(x0 - m, y0 - m, x1 + m, y1, (0.94, 0.93, 0.91), alpha=0.0)
            c.rect(x0 - m + 0.06, y0 - m + 0.06, x1 + m - 0.06, y1, (0.86, 0.85, 0.83), alpha=0.0)
            c.rect((x0 + x1) / 2 - 0.12, y0 - m - 0.05, (x0 + x1) / 2 + 0.12, y0 + 0.08, (0.96, 0.95, 0.93), alpha=0.0)  # keystone
            _ledge(c, x0 - m - 0.15, x1 + m + 0.15, y0 - m - 0.2, 0.13, (0.97, 0.96, 0.94))
            _glass(c, rng, x0, y0, x1, y1, (0.1, 0.11, 0.12), curtains=0.28 if rng.random() < 0.5 else 0.0)
            _frame(c, x0, y0, x1, y1, 0.06, (0.9, 0.9, 0.88) if j else (0.42, 0.3, 0.2), cross=0.5)
            _ledge(c, x0 - m - 0.06, x1 + m + 0.06, y1, 0.09, (0.96, 0.95, 0.93))
            if j == 0:                                                   # a panel under the sill
                c.rect(x0, y1 + 0.2, x1, y1 + 0.75, (0.82, 0.81, 0.79), alpha=0.0)
                c.rect(x0 + 0.05, y1 + 0.25, x1 - 0.05, y1 + 0.7, (0.9, 0.89, 0.87), alpha=0.0)
    return np.dstack([np.clip(s.rgb, 0, 1), s.a])


def paint_flat(seed=7):
    """Flats: smooth render, dark aluminium frames, blinds at different heights."""
    c = _Cells("flat", (0.9, 0.9, 0.9))
    rng = RNG(seed)
    _wall(c, rng, 0.012, 0.04)
    for j in range(c.cy):
        for i in range(c.cx):
            x0, y0, x1, y1 = c.window(i, j)
            _streaks(c, rng, x0, x1, y1 + 0.05, 0.9, 0.06)
            c.rect(x0 - 0.04, y0 - 0.04, x1 + 0.04, y1 + 0.03, (0.6, 0.6, 0.6), alpha=0.0, opacity=0.6, soft=2)
            blind = rng.choice([0.0, 0.0, 0.15, 0.35, 0.6, 0.9])
            _glass(c, rng, x0, y0, x1, y1, (0.1, 0.12, 0.14), 0.22, curtains=0.25 if rng.random() < 0.3 else 0.0, blind=blind)
            bar = 0.055
            frame = (0.26, 0.27, 0.28)
            _frame(c, x0, y0, x1, y1, bar, frame)
            if j == 0:
                c.rect(x0 + (x1 - x0) * 0.33, y0, x0 + (x1 - x0) * 0.33 + bar, y1, frame, alpha=0.0)
            _ledge(c, x0 - 0.06, x1 + 0.06, y1, 0.05, (0.8, 0.8, 0.8))
    return np.dstack([np.clip(c.s.rgb, 0, 1), c.s.a])


def paint_glass(seed=9):
    """Singapore's curtain wall: cool blue-grey vision glass with the sky in it, thin light mullions,
    and a white band (the slab's edge and the spandrel) across each floor."""
    c = _Cells("glass", (0.9, 0.91, 0.92))
    rng = RNG(seed)
    s = c.s
    s.rgb *= (1 + 0.02 * fbm(s.h, s.w, 2, 8, 3, rng))[..., None]
    for j in range(c.cy):
        for i in range(c.cx):
            x0, y0, x1, y1 = c.window(i, j)
            _glass(c, rng, x0, y0, x1, y1, (0.2, 0.27, 0.33), 0.32, blind=rng.choice([0.0, 0.0, 0.0, 0.0, 0.15, 0.4]))
            c.s.rgb[int(y0 * c.sy):int(y1 * c.sy), int(x0 * c.sx):int(x1 * c.sx)] *= (0.92, 0.97, 1.04)
            g = (0.72, 0.74, 0.77)
            c.rect(x0 - 0.03, y0, x0, y1, g, alpha=0.0)                             # mullions
            c.rect(x1, y0, x1 + 0.03, y1, g, alpha=0.0)
            c.rect(i * c.cw, y0 + (y1 - y0) * 0.78, (i + 1) * c.cw, y0 + (y1 - y0) * 0.78 + 0.03, g, alpha=0.0)  # a transom
        y = (j + 1) * c.ch                                                          # the white band's shadow line under it
        c.rect(0, y - c.rows[j][2] - 0.04, c.W, y - c.rows[j][2], (0.62, 0.63, 0.65), alpha=0.0, opacity=0.5)
    return np.dstack([np.clip(s.rgb, 0, 1), s.a])


def paint_fins(seed=15):
    """Warm glass behind vertical fins: bronze-tinted panes, a dark spandrel, a fin at each cell's edge
    with a lit side and a shaded side, and its shadow on the glass."""
    c = _Cells("fins", (0.86, 0.84, 0.8))
    rng = RNG(seed)
    s = c.s
    for j in range(c.cy):
        top = j * c.ch
        c.rect(0, top, c.W, top + c.ch, (0.38, 0.33, 0.27), alpha=0.0)              # spandrel: dark bronze
        for i in range(c.cx):
            x0, y0, x1, y1 = c.window(i, j)
            _glass(c, rng, x0, y0, x1, y1, (0.26, 0.21, 0.15), 0.28, blind=rng.choice([0.0, 0.0, 0.0, 0.25, 0.6]))
            c.rect(x0, y0, x0 + 0.18, y1, (0.0, 0.0, 0.0), opacity=0.35, soft=3)   # the fin's shadow
        c.rect(0, top + c.ch - c.rows[j][2] - 0.08, c.W, top + c.ch - c.rows[j][2], (0.72, 0.66, 0.56), alpha=0.0)
    f = 0.4                                                                         # the fins, over everything
    for i in range(c.cx + 1):
        x = i * c.cw
        c.rect(x - f / 2, 0, x + f / 2, c.H, (0.93, 0.9, 0.84), alpha=0.0)
        c.rect(x - f / 2, 0, x - f / 2 + 0.12, c.H, (0.99, 0.97, 0.93), alpha=0.0)
        c.rect(x + f / 2 - 0.1, 0, x + f / 2, c.H, (0.68, 0.65, 0.6), alpha=0.0)
    return np.dstack([np.clip(s.rgb, 0, 1), s.a])


def paint_shed(seed=11):
    """Ribbed steel sheet, a strip of windows high up."""
    c = _Cells("shed", (0.8, 0.8, 0.8))
    rng = RNG(seed)
    s = c.s
    rib = 0.2
    x = (np.arange(s.w) + 0.5) / c.sx / rib % 1
    k = 0.86 + 0.16 * smooth(0.0, 0.3, x) * smooth(0.7, 0.4, x) - 0.12 * smooth(0.75, 0.95, x)
    s.rgb[:] = (0.82 * k)[None, :, None]
    s.grime(0.06, rng, 30, (0.5, 0.48, 0.45), streaks=0.06)
    for i in range(c.cx):
        x0, y0, x1, y1 = c.window(i, 0)
        c.rect(x0 - 0.08, y0 - 0.08, x1 + 0.08, y1 + 0.08, (0.55, 0.56, 0.57), alpha=0.0)
        _glass(c, rng, x0, y0, x1, y1, (0.3, 0.33, 0.34), 0.15)
        for q in range(1, 4):
            c.rect(x0 + (x1 - x0) * q / 4 - 0.03, y0, x0 + (x1 - x0) * q / 4 + 0.03, y1, (0.5, 0.51, 0.52), alpha=0.0)
    c.rect(0, c.H - 0.12, c.W, c.H, (0.55, 0.55, 0.55), alpha=0.0)       # the base rail
    return np.dstack([np.clip(s.rgb, 0, 1), s.a])


def paint_wash(seed=13):
    """A resort's slab: smooth pale render, a shallow band at each floor, bronze glass, curtains drawn."""
    c = _Cells("wash", (0.92, 0.915, 0.9))
    rng = RNG(seed)
    _wall(c, rng, 0.012, 0.03)
    for j in range(c.cy):
        y = (j + 1) * c.ch
        c.rect(0, y - 0.55, c.W, y - 0.25, (0.84, 0.835, 0.82), alpha=0.0)              # the band at the floor
        c.rect(0, y - 0.25, c.W, y - 0.2, (0.66, 0.66, 0.65), alpha=0.0, opacity=0.5)
        for i in range(c.cx):
            x0, y0, x1, y1 = c.window(i, j)
            c.rect(x0 - 0.06, y0 - 0.06, x1 + 0.06, y1 + 0.04, (0.62, 0.62, 0.62), alpha=0.0, opacity=0.6, soft=2)
            _glass(c, rng, x0, y0, x1, y1, (0.2, 0.15, 0.1), 0.25, curtains=0.32 if rng.random() < 0.7 else 0.0,
                   blind=rng.choice([0.0, 0.0, 0.3, 0.9]))
            _frame(c, x0, y0, x1, y1, 0.045, (0.7, 0.66, 0.6))
    return np.dstack([np.clip(c.s.rgb, 0, 1), c.s.a])


def paint(name):
    """The picture as rgba. Wall keeps an alpha of 1 in 255, not 0: WebP throws away the colour
    of pixels that are wholly transparent, and here that colour is the wall."""
    out = globals()["paint_" + name]()
    out[..., 3] = np.maximum(out[..., 3], 1 / 255)
    return out
