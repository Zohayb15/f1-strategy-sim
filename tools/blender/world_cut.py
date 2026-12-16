"""The cut-out picture (world_cut): leaves, rows of spectators and far trees, with alpha.
"""

import numpy as np

from world_atlas import regions
from world_paint import RNG, Sheet, bleed, fbm, mix, smooth

CUT_W, CUT_H = 2048, 1024
#  pixels, metres
CUT = {f"crowd_{i}": (1012, 128, 10.0, 1.36) for i in range(1, 5)}
CUT.update({f"guests_{i}": (1012, 148, 12.0, 1.83) for i in (1, 2)})
CUT.update({k: (240, 240, 1.5, 1.5) for k in ("leaf_1", "leaf_2", "leaf_3", "leaf_4", "needle_1", "needle_2")})
CUT.update({"far_" + k: (round(160 * w / h), 160, w, h) for k, (w, h) in
            {"a": (13.5, 14.2), "b": (11.5, 17.8), "c": (6.8, 13.8), "d": (9.5, 11.8), "e": (8.4, 19.6), "f": (9.6, 17.4)}.items()})
CUT["far_bush"] = (124, 80, 3.4, 2.2)
CUT.update({"rubber": (496, 128, 12.0, 3.1), "lane_band": (1012, 40, 12.0, 0.48), "worn": (128, 128, 2.0, 2.0)})


def _regions():
    from world_kit import Region, pack
    spots = pack({k: v[:2] for k, v in CUT.items()}, CUT_W, CUT_H)
    return {k: Region(((x + 1) / CUT_W, (y + 1) / CUT_H, (x + CUT[k][0] - 1) / CUT_W, (y + CUT[k][1] - 1) / CUT_H),
                      CUT[k][2:]) for k, (x, y) in spots.items()}, spots


C, _AT = _regions()

def _picture(v, a):
    v.rgb[:], v.a[:] = a[..., :3], a[..., 3]


def crowd(v, rng):
    """A row of seated spectators, taken from figures like the pit crew's."""
    import world_people as people
    import world_shot
    world_shot.show(people.row(10.0, 0.5, people.SITTING, rng), reach=0.35)
    _picture(v, world_shot.take(-5, 5, 0.0, CUT["crowd_1"][3], (v.w, v.h)))


def guests(v, rng):
    """People standing on the terrace above the garages."""
    import world_people as people
    import world_shot
    world_shot.show(people.row(12.0, 0.6, people.ABOUT, rng, fan=False, missing=0.3), reach=0.35)
    _picture(v, world_shot.take(-6, 6, 0.0, CUT["guests_1"][3], (v.w, v.h)))


def rubber(v, rng):
    """Dark marks where the cars stop and pull away; the left of the picture is ahead of them."""
    x, z = (np.arange(v.h) + 0.5) / v.h * 3.1 - 1.55, 6 - (np.arange(v.w) + 0.5) / v.w * 12
    Z, X = np.meshgrid(z, x)
    streak = fbm(v.h, v.w, 64, 3, 3, rng, 0.6) * 0.5 + 0.5
    cloud = fbm(v.h, v.w, 4, 10, 4, rng, 0.6) * 0.5 + 0.5
    a = np.zeros((v.h, v.w))
    for n in range(7):                                   # each car a little off the last one
        off, lean = rng.normal(0, 0.07), rng.normal(0, 0.006)
        stop, w = rng.normal(0, 0.15), rng.uniform(0.12, 0.17)
        for s in (-1, 1):
            d = np.abs(X - s * 0.8 - off - lean * Z)
            track = smooth(w, w - 0.06, d)
            brake = smooth(-6, -3.2, Z - stop) * smooth(1.95, 1.6, Z - stop) * 0.16
            away = smooth(-2.0, -1.6, Z - stop) * smooth(6.5, 0, Z - stop) * 0.3
            a += track * (brake + away) * rng.uniform(0.6, 1.2)
    edge = smooth(0, 0.5, 6 - np.abs(Z)) * smooth(0, 0.2, 1.55 - np.abs(X))
    v.rgb[:] = (0.05, 0.05, 0.052)
    v.a[:] = np.clip(a * (0.45 + 0.8 * streak) + 0.1 * cloud * smooth(1.5, 0.3, np.abs(X)), 0, 0.72) * edge


def _wear(v, rng, most=0.93):
    """Paint on the ground: thin and cracked in places."""
    a = fbm(v.h, v.w, 4, 4 * max(1, v.w // v.h), 6, rng, 0.72)
    v.a[:] = np.clip(most - 1.5 * smooth(0.22, 0.75, a), 0.12, 1)


def worn(v, rng):
    v.rgb[:] = 1.0
    _wear(v, rng)


def lane_band(v, rng):
    v.rgb[:] = (0.07, 0.2, 0.46)
    v.rect(0, 0, v.w, 10, (0.95, 0.95, 0.93))
    v.rect(0, v.h - 10, v.w, v.h, (0.95, 0.95, 0.93))
    for x in (0.25, 0.75):
        v.text("SLIPSTREAM", v.w * x, v.h / 2 + 6.5, 13, (0.93, 0.93, 0.92), "middle", bold=0.03, gap=1.5, wide=1.4)
    _wear(v, rng)


def _sprig(v, rng, name):
    import world_shot
    from world_trees import sprig
    world_shot.show(sprig(name, rng), ao=False)
    a = world_shot.take(-0.75, 0.75, 0, 1.5, (v.w, v.h), sun=(0.6, 0.8, 0.2), power=1.5, sky=0.85)
    a[..., 3] = smooth(0.12, 0.62, a[..., 3])            # thin parts keep their place when cut at a half
    edge = np.minimum(np.arange(v.w), np.arange(v.w)[::-1])
    a[..., 3] *= smooth(0, 5, np.minimum(edge[None, :], np.r_[np.arange(v.h)[:-6], np.full(6, 9)][:, None]))
    _picture(v, a)


def _tree(v, rng, name, leaves):
    """A whole tree, for its furthest level; leaves is the sheet so far, as rgba."""
    import world_shot
    from world_trees import TREES
    kind = name.replace("far_", "")
    kit = TREES["bush" if kind == "bush" else "tree_" + kind][0](0)
    for c in kit.chunks:                                 # the shade kept beside the tints
        c[4][:, :3] *= (0.45 + 0.55 * c[4][:, 3:]) if c[0] == "leaf" else 1.0
    world_shot.show(kit, {"leaf": world_shot.image(leaves, "leaves")}, ao=False)
    w, h = CUT[name][2:]
    a = world_shot.take(-w / 2, w / 2, 0, h, (v.w, v.h), sun=(0.5, 0.85, 0.3), power=1.3, sky=0.9)
    a[..., 3] = smooth(0.15, 0.6, a[..., 3])
    _picture(v, a)


def paint_cut(seed=31):
    s = Sheet(CUT_W, CUT_H, (0.2, 0.25, 0.12), alpha=0.0)
    for k, name in enumerate(sorted(CUT, key=lambda n: (n.startswith("far"), n))):
        (x, y), (w, h) = _AT[name], CUT[name][:2]
        v, rng = s.view(x, y, w, h), RNG(seed * 1000 + k)
        what = name.partition("_")[0]
        if what == "far":
            _tree(v, rng, name, np.dstack([s.rgb, s.a]))
        elif what in ("leaf", "needle"):
            _sprig(v, rng, name)
        else:
            (globals().get(name) or globals()[what])(v, rng)
    return np.dstack([np.clip(bleed(s.rgb, s.a), 0, 1), s.a])


def paint_mesh(n=128, holes=4):
    """Fence mesh that tiles: crossed wires with empty squares."""
    s = Sheet(n, n, (0.62, 0.64, 0.66), alpha=0.0)
    step = n / holes
    for i in range(holes + 1):
        s.line(i * step, -9, i * step, n + 9, 2.6, (0.66, 0.68, 0.7), alpha=1)
        s.line(-9, i * step, n + 9, i * step, 2.6, (0.58, 0.6, 0.62), alpha=1)
    return np.dstack([s.rgb, s.a])
