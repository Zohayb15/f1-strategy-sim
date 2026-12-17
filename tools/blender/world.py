"""Builds the circuit's kit of parts: f1sim/assets/world.tkm and its pictures.

    blender --background --factory-startup --python tools/blender/world.py
    ... -- --only garage,crew_gun     rebuild some meshes and keep the rest of the file
    ... -- --only none --pictures prop,team,cut,mesh,ground     only some pictures
    ... -- --only old_a,palm --pictures facade,palm,sand          the city's and the desert's
"""

import argparse
import gzip
import json
import os
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

import tkm
import world_atlas
import world_cut
import world_facade
import world_ground
import world_kit
import world_marks
import world_paint
from world_city import CITY
from world_crew import CREW
from world_desert import DESERT, paint_palm
from world_pit import PITS
from world_resort import RESORTS
from world_track import CIRCUIT
from world_trees import TREES

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "f1sim", "assets"))
PROPS = {**PITS, **CREW, **CIRCUIT, **TREES, **CITY, **RESORTS, **DESERT, **world_marks.MARKS}

MATERIALS = {
    "prop": {"kind": "solid", "albedo": "world_prop.webp", "normal": "world_prop_n.webp", "orm": "world_prop_orm.webp",
             "metal": 1, "rough": 1},
    "concrete": {"kind": "solid", "albedo": "world_concrete.webp", "normal": "world_concrete_n.webp", "rough": 0.85,
                 "repeat": [0.25, 0.25]},
    "inside": {"kind": "solid", "albedo": "world_prop.webp", "normal": "world_prop_n.webp", "orm": "world_prop_orm.webp",
               "metal": 1, "rough": 1, "glow": 1.6},
    "lamp": {"kind": "light", "color": [1, 0.98, 0.94], "glow": 4},
    "screen": {"kind": "light", "albedo": "world_prop.webp", "glow": 1.4},
    "team": {"kind": "paint", "mask": "world_team.webp", "normal": "world_team_n.webp", "rough": 0.35, "coat": 0.4},
    "team_in": {"kind": "paint", "mask": "world_team.webp", "normal": "world_team_n.webp", "rough": 0.4, "coat": 0.2,
                "glow": 0.5},
    "ground_paint": {"kind": "paint", "mask": "world_team.webp", "rough": 0.8, "coat": 0, "metal": 0},
    "suit": {"kind": "paint", "mask": "world_team.webp", "normal": "world_team_n.webp", "rough": 0.85, "coat": 0,
             "metal": 0},
    "helmet": {"kind": "paint", "mask": "world_team.webp", "rough": 0.25, "coat": 1},
    "glass": {"kind": "glass", "color": [0.05, 0.06, 0.065], "rough": 0.04},
    "fence": {"kind": "cutout", "albedo": "world_mesh.webp", "repeat": [5, 5], "doubleSided": True, "blend": True,
              "rough": 0.5, "metal": 0.5},
    "marks": {"kind": "cutout", "albedo": "world_cut.webp", "blend": True, "rough": 0.7},
    "compound": {"kind": "compound", "rough": 0.7},
    "leaf": {"kind": "cutout", "albedo": "world_cut.webp", "doubleSided": True, "rough": 0.8},
    "tree_far": {"kind": "cutout", "albedo": "world_cut.webp", "doubleSided": True, "rough": 0.9},
    "crowd": {"kind": "cutout", "albedo": "world_cut.webp", "rough": 0.9},
    "flag": {"kind": "light", "albedo": "world_prop.webp", "color": [0.2, 0.9, 0.25], "glow": 1.5},
    "signal_red": {"kind": "light", "color": [1, 0.06, 0.04], "glow": 3},
    "signal_green": {"kind": "light", "color": [0.1, 1, 0.3], "glow": 3},
    "exit_red": {"kind": "light", "color": [0.2, 0.03, 0.03], "glow": 1},
    "exit_green": {"kind": "light", "color": [0.1, 1, 0.3], "glow": 4},
    "exit_blue": {"kind": "light", "color": [0.15, 0.4, 1], "glow": 3},
    "decal:logo_garage": {"kind": "decal"}, "decal:number_garage": {"kind": "decal"},
}
MATERIALS.update({
    # the city and the desert (FORMAT.md): walls with windows, lit shops and signs, palms and railings
    "neon": {"kind": "light", "albedo": "world_palm.webp", "color": [1, 0.97, 0.9], "glow": 2.2},
    "frond": {"kind": "cutout", "albedo": "world_palm.webp", "doubleSided": True, "rough": 0.75},
    "railing": {"kind": "cutout", "albedo": "world_palm.webp", "doubleSided": True, "rough": 0.55, "metal": 0.3},
    "trunk": {"kind": "solid", "albedo": "world_palm.webp", "rough": 0.9},
    # the Strip's LED bands and wordless signs, in the placed building's accent colour
    "band": {"kind": "light", "color": [1, 1, 1], "glow": 2.4},
})
for name, f in world_facade.FACADES.items():
    MATERIALS[f.get("material", "facade_" + name)] = {
        "kind": "facade", "albedo": f"world_facade_{name}.webp", "cells": list(f["cells"]),
        "repeat": [round(1 / f["tile"][0], 6), round(1 / f["tile"][1], 6)],
        "rough": 0.25 if name in ("glass", "fins") else 0.8, **f.get("extra", {})}
MATERIALS.update({
    # the landmarks (FORMAT.md, "The landmarks")
    "sphere_skin": {"kind": "light", "color": [1, 1, 1], "glow": 1, "sphere": True},
    "lattice": {"kind": "cutout", "albedo": "world_lattice.webp", "repeat": [round(1 / 3.5, 6)] * 2, "doubleSided": True, "blend": True,
                "rough": 0.6, "metal": 0.4, "floodlit": [1, 0.72, 0.32]},
    "gridshell": {"kind": "cutout", "albedo": "world_grid.webp", "repeat": [0.2, 0.2], "doubleSided": True, "blend": True,
                  "rough": 0.3, "glows": True},
    "flame_skin": {**MATERIALS["facade_glass"], "led": True},
    "facade_hotel": {**MATERIALS["facade_glass"], "warm": True},
    # the three towers' terrace: its lit edge (a strip 2.6 m deep round y 199.6, never thinner than a few pixels
    # on screen) and its underside, washed with light after dark
    "terrace_edge": {"kind": "light", "color": [1, 0.97, 0.9], "glow": 3.5, "grow": [199.6, 1.3]},
    "terrace_under": {"kind": "light", "color": [1, 0.96, 0.9], "glow": 1.6, "rough": 0.7, "soffit": True},
    "limestone": {"kind": "solid", "albedo": "world_ashlar.webp", "normal": "world_concrete_n.webp", "rough": 0.85,
                  "repeat": [0.25, 0.25]},
})
for i in range(1, 6):
    MATERIALS[f"start_{i}"] = {"kind": "light", "color": [1, 0.05, 0.03], "glow": 4}
for name, (_, size, rough, _, _) in world_ground.GROUND.items():
    MATERIALS.setdefault(name, {"kind": "solid", "albedo": f"world_{name}.webp", "normal": f"world_{name}_n.webp",
                                "rough": rough, "repeat": [1 / size, 1 / size]})

ORDER = ["prop", "concrete", "team", "suit", "helmet", "inside", "screen", "lamp"]


def build(name):
    make, lods, length, shade, after = (*PROPS[name], None)[:5]
    out, anchors = [], {}
    for lod in range(lods):
        kit = make(lod)
        anchors.update(kit.anchors if lod == 0 else {})
        mesh = kit.finish(ORDER)
        if shade is not None:
            world_kit.shade(mesh, **{"repeat": length, "skip": ("leaf", "crowd", "fence", "tree_far", "glass", "frond", "railing"), **shade})
        if after:
            after(mesh)
        out.append(world_kit.parts(mesh))
    return {"lods": out, "length": length, "anchors": anchors}


def keep(path):
    """The meshes of the file that is there, as tkm.write wants them."""
    model = tkm.read(path)
    out = {}
    for name, mesh in model["meshes"].items():
        lods = []
        for e in mesh["lods"]:
            a = {k: np.array(e[k]).reshape(-1, n) for k, n in (("position", 3), ("normal", 3), ("uv", 2), ("color", 4), ("tangent", 4))}
            lods.append([dict(a, material=p["material"], index=np.array(p["index"]).reshape(-1, 3)) for p in e["parts"]])
        out[name] = {"lods": lods, "length": mesh.get("length"), "anchors": mesh.get("anchors")}
    return out


def add_header(path, more):
    with open(path, "rb") as f:
        data = f.read()
    size = struct.unpack("<I", data[4:8])[0]
    head = json.loads(data[8:8 + size])
    head.update(more)
    text = json.dumps(head, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    data = data[:4] + struct.pack("<I", len(text)) + text + data[8 + size:]
    with open(path, "wb") as f:
        f.write(data)
    return len(data), len(gzip.compress(data, 9))


def pictures(out, which):
    sizes = {}

    def save(name, a, quality):
        sizes[name] = world_paint.save(os.path.join(out, f"world_{name}.webp"), a, quality)
    if "prop" in which:
        rgb, n, orm = world_atlas.paint_props()
        save("prop", rgb, 82), save("prop_n", n, 70), save("prop_orm", orm, 85)
    if "team" in which:
        mask, n = world_atlas.paint_team()
        save("team", mask, None), save("team_n", n, 80)
    if "cut" in which:
        save("cut", world_cut.paint_cut(), 72)
    if "mesh" in which:
        save("mesh", world_cut.paint_mesh(), 90)
    if "facade" in which:
        for name in world_facade.FACADES:
            save("facade_" + name, world_facade.paint(name), 80)
    if "palm" in which:
        save("palm", paint_palm(), 75)
    if "marks" in which:
        save("lattice", world_marks.paint_lattice(), 80)
        save("grid", world_marks.paint_grid(), 80)
        save("ashlar", world_marks.paint_ashlar(), 78)
    if "ground" in which or "sand" in which:
        for name, (_, _, _, qa, qn) in world_ground.GROUND.items():
            if "ground" not in which and name != "sand":
                continue
            a, n = world_ground.paint(name)
            save(name, a, qa), save(name + "_n", n, qn)
    for name, size in sizes.items():
        print(f"  world_{name}.webp {size / 1024:.0f} kB")


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--only", default="")
    ask.add_argument("--pictures", default="")
    ask.add_argument("--out", default=OUT)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = ask.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "world.tkm")
    names = [n for n in a.only.split(",") if n and n != "none"]
    old = keep(path) if a.only and os.path.exists(path) else {}
    meshes = {}
    for name in PROPS:
        t = time.time()
        if a.only and name in old and not any(name == n or name.startswith(n + "_") for n in names):
            meshes[name] = old[name]
            continue
        meshes[name] = build(name)
        tris = [sum(len(p["index"]) for p in lod) for lod in meshes[name]["lods"]]
        verts = [len(lod[0]["position"]) for lod in meshes[name]["lods"]]
        print(f"  {name}: triangles {tris}, points {verts}, {time.time() - t:.1f} s")
    tkm.write(path, meshes, MATERIALS)
    raw, packed = add_header(path, {})
    print(f"world.tkm: {len(meshes)} meshes, {raw / 1e6:.2f} MB, {packed / 1e6:.2f} MB gzipped")
    which = [w for w in a.pictures.split(",") if w] if a.only or a.pictures else ["prop", "team", "cut", "mesh", "ground", "facade", "palm", "marks"]
    pictures(a.out, which)
    files = [f for f in os.listdir(a.out) if f.startswith("world_") and f.endswith(".webp")]
    print(f"pictures: {len(files)}, {sum(os.path.getsize(os.path.join(a.out, f)) for f in files) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
