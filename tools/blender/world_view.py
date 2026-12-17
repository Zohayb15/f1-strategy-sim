"""Pictures of the finished kit, from the files the page uses (world.tkm and its WebP pictures).

    blender --background --factory-startup --python tools/blender/world_view.py -- \
        --out folder garage pitlane pitstop straight corner

A name is either a scene below or a mesh (``garage``, ``tree_a:1`` for its second lod).
Light is a sky and one sun, as on the page.
"""

import argparse
import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bpy
import numpy as np
from mathutils import Matrix

from world_kit import matrix

ASSETS = os.path.normpath(os.path.join(HERE, "..", "..", "f1sim", "assets"))
SUN = np.array([0.458, 0.814, 0.356])
TEAMS = {"orange": ((0.95, 0.42, 0.06), (0.11, 0.12, 0.13), (0.25, 0.65, 0.85)),
         "blue": ((0.06, 0.12, 0.32), (0.75, 0.1, 0.14), (0.95, 0.78, 0.1)),
         "red": ((0.75, 0.05, 0.06), (0.93, 0.93, 0.92), (0.95, 0.8, 0.15)),
         "silver": ((0.07, 0.08, 0.09), (0.05, 0.7, 0.63), (0.75, 0.77, 0.79)),
         "green": ((0.03, 0.32, 0.26), (0.75, 0.85, 0.1), (0.93, 0.94, 0.94)),
         "pink": ((0.08, 0.35, 0.8), (0.95, 0.4, 0.65), (0.95, 0.95, 0.95)),
         "white": ((0.93, 0.94, 0.95), (0.1, 0.2, 0.6), (0.8, 0.1, 0.12)),
         "lime": ((0.25, 0.8, 0.2), (0.06, 0.06, 0.07), (0.95, 0.95, 0.95)),
         "sky": ((0.35, 0.65, 0.92), (0.05, 0.12, 0.3), (0.95, 0.95, 0.95)),
         "black": ((0.7, 0.72, 0.73), (0.06, 0.06, 0.07), (0.75, 0.1, 0.1))}
NAMES = list(TEAMS)

LAYOUT = np.dtype([("p", "<u2", 3), ("pad", "<u2"), ("n", "i1", 4), ("t", "i1", 4), ("uv", "<u2", 2), ("c", "u1", 4)])
S = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1.0]])       # file space to Blender's


def lin(c):
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


class Model:
    """A .tkm file; ``place`` puts copies of its meshes into the scene."""

    def __init__(self, path):
        with open(path, "rb") as f:
            data = f.read()
        size = struct.unpack("<I", data[4:8])[0]
        self.head, self.body, self.folder = json.loads(data[8:8 + size]), data[8 + size:], os.path.dirname(path)
        self.done = {}

    def mesh(self, name, lod, team):
        key = (name, lod, team)
        if key in self.done:
            return self.done[key]
        lods = self.head["meshes"][name]["lods"]
        e = lods[min(lod, len(lods) - 1)]
        v = np.frombuffer(self.body, LAYOUT, e["count"], e["vertices"])
        lo, hi = np.array(e["min"]), np.array(e["max"])
        p = lo + v["p"] / 65535.0 * (hi - lo)
        n = v["n"][:, :3] / 127.0
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        total = sum(q["count"] for q in e["parts"])
        tris = np.frombuffer(self.body, "<u4" if e["wide"] else "<u2", total, e["indices"]).reshape(-1, 3).astype(np.int32)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(p)); me.vertices.foreach_set("co", (p @ S[:3, :3].T).ravel())
        me.loops.add(len(tris) * 3); me.loops.foreach_set("vertex_index", tris.ravel())
        me.polygons.add(len(tris)); me.polygons.foreach_set("loop_start", np.arange(len(tris), dtype=np.int32) * 3)
        me.polygons.foreach_set("material_index", np.concatenate([np.full(q["count"] // 3, i, np.int32) for i, q in enumerate(e["parts"])]))
        me.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
        ulo, uhi = np.array(e["uvMin"]), np.array(e["uvMax"])
        uv = ulo + v["uv"] / 65535.0 * (uhi - ulo)
        layer = me.uv_layers.new(name="uv")
        layer.uv.foreach_set("vector", (uv * [1, -1] + [0, 1])[tris.ravel()].ravel())
        c = me.color_attributes.new("tint", "BYTE_COLOR", "POINT")
        c.data.foreach_set("color_srgb", (v["c"] / 255.0).ravel())
        me.update()
        me.normals_split_custom_set_from_vertices((n @ S[:3, :3].T).tolist())
        for q in e["parts"]:
            me.materials.append(material(q["material"], self.head["materials"].get(q["material"], {"kind": "solid"}), self.folder, team))
        self.done[key] = me
        return me

    def place(self, name, move=(0, 0, 0), turn=0.0, lod=0, team="orange", scale=1.0, slope=0.0, tint=None):
        """turn in degrees: 0 looks along +z, 90 along +x. ``tint`` colours a building's walls."""
        ob = bpy.data.objects.new(name, self.mesh(name, lod, team))
        if tint is not None:
            ob.color = (*lin(tint), 1)
        bpy.context.scene.collection.objects.link(ob)
        M = matrix(move, turn, 0, -math.degrees(math.atan(slope)), scale)
        ob.matrix_world = Matrix((S @ M @ np.linalg.inv(S)).tolist())
        return ob


_looks = {}
DECALS = {}


def material(name, look, folder, team):
    key = (name, folder, team if look.get("kind") == "paint" or look.get("kind") == "decal" else None)
    if key in _looks:
        return _looks[key]
    mat = _looks[key] = bpy.data.materials.new(name)
    mat.use_nodes = True
    t = mat.node_tree
    nodes, links = t.nodes, t.links
    nodes.clear()
    out, skin = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeBsdfPrincipled")
    kind = look.get("kind", "solid")

    def link(a, b):
        links.new(a, b)

    def picture(file, data):
        path = os.path.join(folder, file) if not os.path.isabs(file) else file
        if not os.path.exists(path):
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(path, check_existing=True)
        node.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        node.image.alpha_mode = "CHANNEL_PACKED"
        if look.get("repeat"):
            where, size = nodes.new("ShaderNodeUVMap"), nodes.new("ShaderNodeMapping")
            size.inputs["Scale"].default_value = (*look["repeat"], 1)
            size.inputs["Location"].default_value = (0, 1 - look["repeat"][1], 0)
            link(where.outputs[0], size.inputs[0]); link(size.outputs[0], node.inputs[0])
        return node

    def mix(blend, fac, a, b):
        node = nodes.new("ShaderNodeMix")
        node.data_type, node.blend_type = "RGBA", blend
        for socket, value in ((node.inputs[0], fac), (node.inputs[6], a), (node.inputs[7], b)):
            if hasattr(value, "links"):
                link(value, socket)
            else:
                socket.default_value = value
        return node.outputs[2]

    def number(op, a, b):
        node = nodes.new("ShaderNodeMath")
        node.operation = op
        for socket, value in zip(node.inputs, (a, b)):
            if hasattr(value, "links"):
                link(value, socket)
            else:
                socket.default_value = value
        return node.outputs[0]

    tint = nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "tint"
    base = (*lin(look.get("color", [1, 1, 1])[:3]), 1)
    albedo = picture(look["albedo"], False) if look.get("albedo") else None
    if albedo:
        base = mix("MULTIPLY", 1, base, albedo.outputs[0])
    rough, metal, coat = look.get("rough", 0.5), look.get("metal", 0.0), look.get("coat", 0.0)
    if kind == "paint":
        main, second, accent = [(*lin(c), 1) for c in TEAMS[team]]
        mask = picture(look["mask"], True) if look.get("mask") else None
        shown = main
        if mask:
            split = nodes.new("ShaderNodeSeparateColor")
            link(mask.outputs[0], split.inputs[0])
            shown = mix("MIX", split.outputs[0], (*lin([0.16, 0.16, 0.165]), 1), main)
            shown = mix("MIX", split.outputs[2], mix("MIX", split.outputs[1], shown, second), accent)
        base = mix("MULTIPLY", 1, base, shown)
    if kind == "compound":
        base = (*lin((0.95, 0.8, 0.12)), 1)
    base = mix("MULTIPLY", 1, base, tint.outputs[0])
    if kind == "facade" and albedo:                      # the walls take the building's tint, the glass doesn't
        own = nodes.new("ShaderNodeObjectInfo")
        base = mix("MIX", albedo.outputs[1], mix("MULTIPLY", 1, base, own.outputs["Color"]), base)
    if kind == "light":
        glow = nodes.new("ShaderNodeEmission")
        link(base, glow.inputs[0])
        glow.inputs[1].default_value = look.get("glow", 1.0) * 1.0
        link(glow.outputs[0], out.inputs[0])
        return mat
    ao = tint.outputs[1]
    if look.get("orm"):
        split = nodes.new("ShaderNodeSeparateColor")
        link(picture(look["orm"], True).outputs[0], split.inputs[0])
        ao = number("MULTIPLY", ao, split.outputs[0])
        rough, metal = split.outputs[1], split.outputs[2]
    if kind == "facade" and albedo:                      # glass is smooth
        rough = number("ADD", number("MULTIPLY", albedo.outputs[1], 0.05 - rough), rough)
    grey = nodes.new("ShaderNodeCombineColor")
    for k in range(3):
        link(ao, grey.inputs[k])
    base = mix("MULTIPLY", 1, base, grey.outputs[0])
    link(skin.outputs[0], out.inputs[0])
    if look.get("normal"):
        bump = picture(look["normal"], True)
        if bump:
            turn = nodes.new("ShaderNodeNormalMap")
            turn.uv_map = "uv"
            link(bump.outputs[0], turn.inputs["Color"]); link(turn.outputs[0], skin.inputs["Normal"])
    alpha = None
    if kind == "cutout" and albedo:
        alpha = albedo.outputs[1] if look.get("blend") else number("GREATER_THAN", albedo.outputs[1], 0.5)
        skin.inputs["Subsurface Weight"].default_value = 0.0
        geo, turn = nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeVectorMath")
        turn.operation = "SCALE"                         # as on the page: a cut-out's back keeps its front's normal
        link(geo.outputs["Normal"], turn.inputs[0])
        link(number("SUBTRACT", 1.0, number("MULTIPLY", geo.outputs["Backfacing"], 2.0)), turn.inputs["Scale"])
        link(turn.outputs[0], skin.inputs["Normal"])
    if kind == "decal":
        what = DECALS.get((team, "number" if "number" in name else "logo"))
        if what:
            art = picture(what, False)
            base, alpha = art.outputs[0], art.outputs[1]
        else:
            alpha = 0.0
    if kind == "glass":
        rough, metal = 0.03, 0.0
        alpha = 0.55
    for socket, value in (("Base Color", base), ("Roughness", rough), ("Metallic", metal), ("Coat Weight", coat), ("Alpha", alpha)):
        if value is None:
            continue
        if hasattr(value, "links"):
            link(value, skin.inputs[socket])
        else:
            skin.inputs[socket].default_value = value
    skin.inputs["Coat Roughness"].default_value = 0.05
    if look.get("glow") and kind != "light":
        if hasattr(base, "links"):
            link(base, skin.inputs["Emission Color"])
        skin.inputs["Emission Strength"].default_value = look["glow"]
    if alpha is not None:
        mat.surface_render_method = "DITHERED"
    mat.use_backface_culling = not look.get("doubleSided", False)
    mat.use_backface_culling_shadow = False
    return mat


def ground(name, x0, z0, x1, z1, y=0.0, tint=(1, 1, 1), folder=None, size=None):
    """A flat piece of ground with one of the tiling pictures, its repeat hidden as on the page."""
    from world_ground import GROUND
    folder = folder or ASSETS
    size = size or GROUND[name][1]
    mat = bpy.data.materials.new("ground " + name)
    mat.use_nodes = True
    t = mat.node_tree
    nodes, links = t.nodes, t.links
    skin = nodes["Principled BSDF"]
    place = nodes.new("ShaderNodeTexCoord")

    def tex(scale, turn, file, data):
        m, im = nodes.new("ShaderNodeMapping"), nodes.new("ShaderNodeTexImage")
        m.inputs["Scale"].default_value = (scale, scale, 1)
        m.inputs["Rotation"].default_value = (0, 0, turn)
        im.image = bpy.data.images.load(os.path.join(folder, file), check_existing=True)
        im.image.colorspace_settings.name = "Non-Color" if data else "sRGB"
        links.new(place.outputs["Object"], m.inputs[0]); links.new(m.outputs[0], im.inputs[0])
        return im.outputs[0], im.image
    a, im = tex(1 / size, 0, f"world_{name}.webp", False)
    b, _ = tex(0.137 / size, 0.64, f"world_{name}.webp", False)
    mean = np.array(im.pixels[:]).reshape(-1, im.channels)[:, :3].mean(0)
    mean = lin(mean)
    div = nodes.new("ShaderNodeMix"); div.data_type, div.blend_type = "RGBA", "DIVIDE"
    div.inputs[0].default_value = 1; div.inputs[7].default_value = (*mean, 1); links.new(b, div.inputs[6])
    half = nodes.new("ShaderNodeMix"); half.data_type, half.blend_type = "RGBA", "MULTIPLY"
    half.inputs[0].default_value = 0.55; links.new(a, half.inputs[6]); links.new(div.outputs[2], half.inputs[7])
    noise = nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 0.05
    links.new(place.outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeMapRange")
    ramp.inputs[1].default_value, ramp.inputs[2].default_value = 0.3, 0.7
    ramp.inputs[3].default_value, ramp.inputs[4].default_value = 0.8, 1.15
    links.new(noise.outputs[0], ramp.inputs[0])
    tone = nodes.new("ShaderNodeMix"); tone.data_type, tone.blend_type = "RGBA", "MULTIPLY"
    tone.inputs[0].default_value = 1
    links.new(half.outputs[2], tone.inputs[6]); links.new(ramp.outputs[0], tone.inputs[7])
    last = nodes.new("ShaderNodeMix"); last.data_type, last.blend_type = "RGBA", "MULTIPLY"
    last.inputs[0].default_value = 1; last.inputs[7].default_value = (*tint, 1); links.new(tone.outputs[2], last.inputs[6])
    links.new(last.outputs[2], skin.inputs["Base Color"])
    n, _ = tex(1 / size, 0, f"world_{name}_n.webp", True)
    bump = nodes.new("ShaderNodeNormalMap"); bump.space = "WORLD" if False else "TANGENT"
    links.new(n, bump.inputs["Color"]); links.new(bump.outputs[0], skin.inputs["Normal"])
    skin.inputs["Roughness"].default_value = GROUND[name][2]
    me = bpy.data.meshes.new("ground")
    me.from_pydata([(x0, -z1, y), (x1, -z1, y), (x1, -z0, y), (x0, -z0, y)], [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new(name="UVMap")
    for i, (a_, b_) in enumerate(((x0, -z1), (x1, -z1), (x1, -z0), (x0, -z0))):
        uv.data[i].uv = (a_ / size, b_ / size)
    me.materials.append(mat)
    ob = bpy.data.objects.new("ground", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def strip(x0, z0, x1, z1, y, color, rough=0.7):
    mat = bpy.data.materials.new("strip")
    mat.use_nodes = True
    mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*lin(color), 1)
    mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = rough
    me = bpy.data.meshes.new("strip")
    me.from_pydata([(x0, -z1, y), (x1, -z1, y), (x1, -z0, y), (x0, -z0, y)], [], [(0, 1, 2, 3)])
    me.materials.append(mat)
    ob = bpy.data.objects.new("strip", me)
    bpy.context.scene.collection.objects.link(ob)


def light(sun=SUN, strength=4.2, sky=1.0):
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    nodes.clear()
    out, back = nodes.new("ShaderNodeOutputWorld"), nodes.new("ShaderNodeBackground")
    ramp, sep, geo = nodes.new("ShaderNodeValToRGB"), nodes.new("ShaderNodeSeparateXYZ"), nodes.new("ShaderNodeTexCoord")
    links.new(geo.outputs["Generated"], sep.inputs[0]); links.new(sep.outputs[2], ramp.inputs[0])
    e = ramp.color_ramp.elements
    e[0].position, e[0].color = 0.0, (0.17, 0.18, 0.14, 1)
    e[1].position, e[1].color = 1.0, (0.1, 0.23, 0.52, 1)
    for at, c in ((0.499, (0.2, 0.21, 0.17, 1)), (0.505, (0.78, 0.84, 0.9, 1)), (0.6, (0.5, 0.64, 0.82, 1)), (0.75, (0.24, 0.41, 0.7, 1))):
        k = e.new(at); k.color = c
    ramp_in = nodes.new("ShaderNodeMapRange"); ramp_in.inputs[1].default_value = -1; ramp_in.inputs[2].default_value = 1
    links.new(sep.outputs[2], ramp_in.inputs[0]); links.new(ramp_in.outputs[0], ramp.inputs[0])
    links.new(ramp.outputs[0], back.inputs[0]); back.inputs[1].default_value = sky
    links.new(back.outputs[0], out.inputs[0])
    lamp = bpy.data.lights.new("sun", "SUN")
    lamp.energy, lamp.color, lamp.angle = strength, (1.0, 0.93, 0.82), math.radians(0.6)
    ob = bpy.data.objects.new("sun", lamp)
    d = S[:3, :3] @ sun
    from mathutils import Vector
    ob.rotation_euler = Vector(d).to_track_quat("Z", "Y").to_euler()
    scene.collection.objects.link(ob)


def look(eye, to, fov=0.9):
    """The page's camera: places in file space, fov up and down in radians."""
    from mathutils import Vector
    cam = bpy.data.cameras.new("cam")
    cam.sensor_fit, cam.angle_y = "VERTICAL", fov
    cam.sensor_fit = "VERTICAL"
    cam.angle = fov
    cam.clip_start, cam.clip_end = 0.1, 6000
    ob = bpy.data.objects.new("cam", cam)
    e, d = S[:3, :3] @ np.array(eye, float), S[:3, :3] @ (np.array(to, float) - eye)
    ob.matrix_world = Matrix.Translation(Vector(e)) @ Vector(d).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.scene.camera = ob


def shoot(path, w=1280, h=720, samples=24):
    s = bpy.context.scene
    s.render.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = samples
    s.eevee.use_raytracing = False
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = 0.15
    s.render.image_settings.file_format = "PNG" if path.endswith("png") else "JPEG"
    s.render.image_settings.quality = 90
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("wrote", path)


def clear():
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)


def decals(folder):
    """Stand-in numbers and logos for the pictures."""
    from world_paint import Sheet, save
    words = ["VELOCE", "NORTH", "ROSSO", "ARGENT", "VERDE", "ALPES", "BIANCO", "SAUBEX", "WILLOW", "AMERI"]
    for i, team in enumerate(NAMES):
        for what, w, h in (("number", 256, 256), ("logo", 384, 128)):
            s = Sheet(w, h, (1, 1, 1), 0.0)
            c = (0.97, 0.97, 0.97)
            if what == "number":
                s.text(str([4, 1, 16, 63, 14, 10, 31, 27, 23, 87][i]), w / 2, h * 0.82, h * 0.62, c, "middle", bold=0.04, lean=0.1, fit=w * 0.9, alpha=1)
            else:
                s.text(words[i], w / 2, h * 0.78, h * 0.5, c, "middle", bold=0.04, lean=0.2, fit=w * 0.94, alpha=1)
            path = os.path.join(folder, f"decal_{team}_{what}.webp")
            save(path, np.dstack([s.rgb, s.a]), None)
            DECALS[team, what] = path


# ---- scenes

def alone(m, name, lod=0, team="orange"):
    """One prop on a piece of ground, from the front and a little to the side."""
    e = m.head["meshes"][name]["lods"][0]
    lo, hi = np.array(e["min"]), np.array(e["max"])
    lo[1] = max(lo[1], 0)
    ground("asphalt_pit", -80, -80, 80, 80)
    m.place(name, lod=lod, team=team)
    middle, size = (lo + hi) / 2, np.linalg.norm(hi - lo)
    d = np.array([1.0, 0.28, -0.75])
    if name in ("gantry", "bridge"):
        d = np.array([0.5, 0.2, -1.0])
    d /= np.linalg.norm(d)
    fov = 0.6
    look(middle + d * size * 0.62 / math.tan(fov / 2) / 1.15, middle, fov)


def pit_row(m, z0, z1, side=1, fine=40):
    """The whole complex: garages, boxes, stands and wall, the fast lane along +z at x = 0."""
    from world_pit import GARAGE, LANE, WALL
    box, z, i = -LANE, z0, 0
    while z < z1:
        team, lod = NAMES[i % 10], 0 if abs(z) < fine else 1
        m.place("garage", (box + GARAGE, 0, z + 6), team=team, lod=lod)
        m.place("pitbox", (box, 0, z + 6), team=team)
        m.place("pitgantry", (box, 0, z + 6), team=team, lod=lod)
        m.place("pitstand", (WALL - LANE, 0, z + 6), 180, team=team, lod=lod)
        m.place("tyrerack", (box - 3.0, 0, z + 1.4), team=team, lod=lod)
        m.place("trolley", (box - 3.4, 0, z + 10.8), team=team, lod=lod)
        z += 12
        i += 1
    for end in (z0 - 0.6, z + 0.6):
        m.place("garage_end", (box + GARAGE, 0, end))
    for j in range(round((z - z0) / 4)):
        m.place("pitwall", (WALL - LANE, 0, z0 + 2 + 4 * j), 180, lod=0 if abs(z0 + 4 * j) < fine else 1)


def pit_stop(m, cars, x, z, team):
    """The crew round a car that stands at x, z with its nose to +z."""
    if cars:
        cars(x, z, team)
    g = lambda n, dx, dz, turn: m.place(n, (x + dx, 0, z + dz), turn, team=team)
    for zz in (1.8, -1.8):
        g("crew_gun", 1.78, zz, 180); g("crew_gun", -1.78, zz, 0)
        g("crew_wheel", 2.2, zz + 0.95, 200); g("crew_wheel", -2.2, zz - 0.95, -20)
        g("crew_kneel", 2.0, zz - 0.8, 165); g("crew_kneel", -2.0, zz + 0.8, 15)
    g("crew_jack", 0, 4.45, 90); g("crew_jack", 0, -4.0, -90)
    g("crew_stand", -1.6, 0.1, 0)


def the_car(folder):
    path = os.path.join(folder, "car.tkm") if folder else ""
    if not folder or not os.path.exists(path):
        return None
    c = Model(path)

    def put(x, z, team, turn=0.0, lod=0):
        c.place("body", (x, 0, z), turn, team=team, lod=lod)
        a = c.head["meshes"]["body"].get("anchors", {})
        for hub, mesh, left in (("hub_fl", "wheel_front", 1), ("hub_fr", "wheel_front", 0), ("hub_rl", "wheel_rear", 1), ("hub_rr", "wheel_rear", 0)):
            if hub in a and mesh in c.head["meshes"]:
                h, t = np.array(a[hub]), math.radians(turn)
                p = (x + h[0] * math.cos(t) + h[2] * math.sin(t), h[1], z - h[0] * math.sin(t) + h[2] * math.cos(t))
                c.place(mesh, p, turn + (0 if left else 180), team=team, lod=lod)
    return put


def sheet(paths, path, across=2):
    """All the pictures on one."""
    import OpenImageIO as oiio
    shots = [oiio.ImageBuf(p) for p in paths]
    w, h = shots[0].spec().width, shots[0].spec().height
    rows = -(-len(shots) // across)
    out = oiio.ImageBuf(oiio.ImageSpec(w * across, h * rows, 3, oiio.UINT8))
    for i, s in enumerate(shots):
        oiio.ImageBufAlgo.paste(out, i % across * w, i // across * h, 0, 0, s)
    out.specmod().attribute("compression", "jpeg:88")
    out.write(path)
    print("wrote", path)


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("names", nargs="+")
    ask.add_argument("--out", default=".")
    ask.add_argument("--assets", default=ASSETS)
    ask.add_argument("--car", default="")
    ask.add_argument("--team", default="orange")
    ask.add_argument("--size", default="1280x720")
    ask.add_argument("--samples", type=int, default=24)
    ask.add_argument("--sheet", default="")
    a = ask.parse_args(sys.argv[sys.argv.index("--") + 1:])
    os.makedirs(a.out, exist_ok=True)
    w, h = (int(x) for x in a.size.split("x"))
    clear()
    decals(a.out)
    m = Model(os.path.join(a.assets, "world.tkm"))
    cars = the_car(a.car)
    paths = []
    for name in a.names:
        clear()
        light()
        if name in SCENES:
            SCENES[name](m, cars)
        else:
            mesh, _, lod = name.partition(":")
            alone(m, mesh, int(lod or 0), a.team)
        paths.append(os.path.join(os.path.abspath(a.out), name.replace(":", "-") + ".jpg"))
        shoot(paths[-1], w, h, a.samples)
    if a.sheet:
        sheet(paths, os.path.join(os.path.abspath(a.out), a.sheet + ".jpg"))


def pit_ground():
    ground("grass", -300, -300, 300, 300, -0.05)
    ground("asphalt_pit", -8.6, -120, 1.8, 200, 0)
    ground("asphalt_pit", 1.8, -120, 4.0, 200, 0)
    ground("asphalt", 6.0, -300, 19, 300, 0)
    strip(6.2, -300, 6.35, 300, 0.01, (0.9, 0.9, 0.9))


def scene_pitlane(m, cars):
    """100 m of pit lane from a car's chase camera."""
    pit_ground()
    pit_row(m, -24, 96)
    pit_stop(m, cars, -3.6, 30, NAMES[4])
    if cars:
        cars(0, 8, "orange")
    look((0, 2.05, 0.8), (0, 0.6, 17), 0.85)


def scene_pitstop(m, cars):
    pit_ground()
    pit_row(m, -24, 36)
    pit_stop(m, cars, -3.6, 6, NAMES[2])
    look((1.2, 1.7, 11.5), (-3.8, 0.75, 5.2), 0.8)


def scene_pithigh(m, cars):
    """The complex from above and from the track's side."""
    pit_ground()
    pit_row(m, -36, 60)
    pit_stop(m, cars, -3.6, 6, NAMES[3])
    look((34, 24, -26), (-3, 1, 8), 0.7)


def scene_garage(m, cars):
    """One bay from the lane."""
    pit_ground()
    pit_row(m, -12, 24)
    look((2.4, 1.9, 13.2), (-8.6, 2.3, 4.6), 0.95)


def scene_pitprops(m, cars):
    """The small things of the pit lane side by side."""
    ground("asphalt_pit", -60, -60, 60, 60)
    for i, (n, z) in enumerate((("pitsign", -5.2), ("pitlight", -3.4), ("trolley", -1.6), ("tyrerack", 0.8), ("pitgantry", 5.4))):
        m.place(n, (1.0 if n == "pitgantry" else 0, 0, z), 0, team=NAMES[i])
    m.place("pitstand", (-7.5, 0, 0.5), 0, team="red")
    for j in range(4):
        m.place("pitwall", (-7.5, 0, -5.5 + 4 * j), 0)
    look((8.6, 2.5, -2.4), (-2.6, 1.4, 1.4), 0.85)


def scene_straight(m, cars):
    ground("grass", -400, -300, 400, 900, -0.05)
    ground("asphalt", -6.5, -100, 6.5, 900, 0)
    for s in (-1, 1):
        strip(s * 6.3 - 0.1, -100, s * 6.3 + 0.1, 900, 0.01, (0.9, 0.9, 0.9))
    for i in range(50):
        z = -20 + i * 4
        m.place("fence", (11.5, 0, z), 180, lod=0 if z < 60 else 1)
        m.place("fence", (-11.5, 0, z), 0, lod=0 if z < 60 else 1)
    for i in range(8):
        m.place("stand_a" if i % 4 else "stand_b", (20, 0, -10 + i * 20), 180, lod=0 if i < 3 else 1)
    for i in range(6):
        m.place("stand_b", (-20, 0, 10 + i * 20), 0, lod=0 if i < 3 else 1)
    m.place("gantry", (0, 0, 60))
    m.place("bridge", (0, 0, 190))
    for i, z in enumerate((20, 26, 45, 70)):
        m.place("hoarding", (10.9, 0, z), 180)
    if cars:
        cars(-1.5, 7, "blue"); cars(1.5, 22, "red")
    look((-1.5, 2.05, 0), (-1.5, 1.0, 16), 0.9)


def scene_corner(m, cars):
    rng = np.random.default_rng(4)
    ground("grass", -400, -300, 400, 900, -0.05)
    ground("asphalt", -6.5, -100, 6.5, 400, 0)
    ground("gravel", 8.5, 10, 24, 80, -0.02)
    for i in range(36):
        z = -20 + i * 4
        m.place("armco", (25, 0, z), 180)
        m.place("armco", (-13, 0, z), 0)
        if 4 < i < 24:
            m.place("tyrewall", (24.2, 0, z), 180)
    m.place("marshal", (27.5, 0, 34), 180)
    for n, z in (("board_150", 8), ("board_100", 30), ("board_50", 52)):
        m.place(n, (-9, 0, z), 90)
    for i in range(420):
        x = rng.choice([-1, 1]) * rng.uniform(0, 130) ** 1.0
        z = rng.uniform(-10, 260)
        if -18 < x < 32:
            continue
        near = math.hypot(x, z)
        m.place("tree_" + "abcdef"[rng.integers(6)], (x, -0.1, z), rng.uniform(0, 360), lod=0 if near < 60 else 1 if near < 130 else 2,
                scale=rng.uniform(0.75, 1.25))
    if cars:
        cars(0, 7, "green")
    look((0, 2.05, 0), (2, 1.6, 16), 0.9)


def scene_crew(m, cars):
    """The five crew figures side by side, from four metres."""
    ground("asphalt_pit", -60, -60, 60, 60)
    for i, (n, team) in enumerate((("crew_gun", "red"), ("crew_wheel", "orange"), ("crew_jack", "blue"), ("crew_stand", "silver"), ("crew_kneel", "lime"))):
        m.place(n, (0, 0, -2.7 + 1.35 * i), -28, team=team)
    look((5.6, 1.65, 1.0), (0, 0.8, 0.05), 0.5)


def scene_crewback(m, cars):
    ground("asphalt_pit", -60, -60, 60, 60)
    for i, (n, team) in enumerate((("crew_gun", "green"), ("crew_wheel", "sky"), ("crew_jack", "white"), ("crew_stand", "red"), ("crew_kneel", "pink"))):
        m.place(n, (0, 0, -2.7 + 1.35 * i), 150, team=team)
    look((5.6, 1.65, 1.0), (0, 0.8, 0.05), 0.5)


def scene_crewfar(m, cars):
    """The same in their two coarser levels."""
    ground("asphalt_pit", -60, -60, 60, 60)
    for lod in (1, 2):
        for i, n in enumerate(("crew_gun", "crew_wheel", "crew_jack", "crew_stand", "crew_kneel")):
            m.place(n, (2.0 - 2.2 * lod, 0, -2.7 + 1.35 * i), -28, lod=lod, team="red" if lod == 1 else "sky")
    look((5.6, 2.2, 1.0), (-1, 0.7, 0.05), 0.5)


def scene_trees(m, cars):
    """The six trees and the bush, with their coarser levels behind them."""
    ground("grass", -300, -300, 300, 300, 0)
    for i, n in enumerate(("tree_a", "tree_b", "tree_c", "tree_d", "tree_e", "tree_f", "bush")):
        for lod in (0, 1, 2):
            m.place(n, (-24.0 * lod, 4.0 * lod, -33 + 11 * i), 20, lod=lod)
    look((46, 8, 0), (0, 8.4, 0), 0.62)


def scene_treeclose(m, cars):
    """Two trees from a car's distance."""
    ground("grass", -300, -300, 300, 300, 0)
    m.place("tree_a", (0, 0, 6), 40)
    m.place("tree_c", (2, 0, -5), 40)
    m.place("tree_e", (-5, 0, 0), 40)
    m.place("bush", (6, 0, 1), 40)
    look((20, 2.2, 0), (0, 4.6, 0), 0.75)


def scene_dressing(m, cars):
    """The circuit's small things side by side."""
    ground("grass", -300, -300, 300, 300, -0.03)
    ground("asphalt", 0, -60, 60, 60, 0)
    for j in range(3):
        m.place("fence", (-1, 0, -11 + 4 * j), 0)
        m.place("armco", (-1, 0, 1 + 4 * j), 0)
    m.place("tyrewall", (0.4, 0, 1), 0)
    m.place("tyrewall", (0.4, 0, 5), 0)
    m.place("marshal", (-3.6, 0, 3), 0)
    for i, n in enumerate(("board_150", "board_100", "board_50")):
        m.place(n, (0.6, 0, -6 + 1.7 * i), 0)
    for i, n in enumerate(("hoarding", "hoarding_b", "hoarding_c", "hoarding_d")):
        m.place(n, (-6, 1.2, -15 + 6.1 * i), 0)
    m.place("screen", (-12, 0, 9.5), 0)
    m.place("lightpole", (-8, 0, -13), 0)
    look((15.5, 3.4, -1.5), (-2, 2.4, -1.2), 0.75)


def scene_stand(m, cars):
    """Both stands from across the road."""
    ground("grass", -300, -300, 300, 300, -0.05)
    ground("asphalt", 8, -100, 21, 100, 0)
    for i in range(3):
        m.place("stand_a", (0, 0, -20 * i), 0)
        m.place("stand_b", (0, 0, 20 + 20 * i), 0)
    for i in range(30):
        m.place("fence", (8.0, 0, -58 + 4 * i), 0)
    look((24, 2.2, 14), (0, 4.2, 1), 0.85)


TINTS = [(0.98, 0.86, 0.68), (0.96, 0.8, 0.72), (0.95, 0.93, 0.86), (0.99, 0.9, 0.62), (0.88, 0.86, 0.8), (0.97, 0.78, 0.62), (0.9, 0.92, 0.94)]


def street_row(m, names, z0, tints=TINTS, x=0.0, lod=0):
    """Buildings side by side along z from z0, fronts at x, looking to +x."""
    z = z0
    for i, n in enumerate(names):
        long = m.head["meshes"][n].get("length") or 20
        m.place(n, (x, 0, z + long / 2), 0, lod=lod, tint=tints[i % len(tints)])
        z += long + 0.4
    return z


def city_ground():
    ground("concrete", -300, -300, 300, 300, -0.02)
    ground("asphalt", 4.0, -300, 16, 300, 0)
    strip(0.0, -300, 3.8, 300, 0.01, (0.62, 0.6, 0.56))


def scene_street(m, cars):
    """The old town at street level, as a chase camera sees it."""
    city_ground()
    street_row(m, ["old_a", "old_b", "old_c", "flat_c", "old_a", "flat_a"], -40)
    for z in range(-38, 80, 14):
        m.place("streetlamp", (3.2, 0, z), 0)
    for z in (-30, -2, 26, 54):
        m.place("palm_b", (2.2, 0, z + 7), 0)
    look((12, 1.6, -22), (0, 6, 18), 0.9)


def scene_streetup(m, cars):
    """The same street from across the road, higher up."""
    city_ground()
    street_row(m, ["old_a", "old_b", "old_c", "flat_c", "old_a", "flat_a"], -40)
    for z in range(-38, 80, 14):
        m.place("streetlamp", (3.2, 0, z), 0)
    for z in (-30, -2, 26, 54):
        m.place("palm_b", (2.2, 0, z + 7), 0)
    look((34, 9, 14), (0, 12, 10), 0.95)


def scene_shops(m, cars):
    """The ground floors from 10 m, as a car passing sees them."""
    city_ground()
    street_row(m, ["old_b", "old_a", "flat_c", "old_c"], -30)
    for z in range(-28, 60, 14):
        m.place("streetlamp", (3.2, 0, z), 0)
    m.place("palm_b", (2.2, 0, 8), 0)
    look((10, 1.5, -12), (0, 5.5, 6), 1.0)


def scene_skyline(m, cars):
    """Towers and flats from far away."""
    city_ground()
    street_row(m, ["flat_b", "glass_a", "flat_a", "glass_b", "low_a", "glass_c", "flat_b", "low_b"], -120, x=-10)
    look((260, 30, -60), (0, 70, 0), 0.7)


def scene_towers(m, cars):
    """The towers' feet from the road."""
    city_ground()
    street_row(m, ["glass_a", "glass_b", "glass_c", "flat_b"], -60)
    for z in range(-58, 120, 16):
        m.place("streetlamp", (3.2, 0, z), 0)
    look((14, 1.8, -50), (0, 22, 10), 1.0)


def scene_desert(m, cars):
    """Palms, scrub and rocks on sand, a flood mast over the road."""
    ground("sand", -300, -300, 300, 300, -0.02)
    ground("asphalt", 4.0, -300, 16, 300, 0)
    for i, (n, z) in enumerate((("palm_a", -12), ("palm_b", -4), ("palm_c", 3), ("palm_a", 10), ("palm_b", 18))):
        m.place(n, (-3 - 2 * (i % 2), 0, z), 40 * i)
    for i in range(8):
        m.place("scrub", (-8 - 3 * (i % 3), 0, -14 + 4.5 * i), 37 * i)
    for z in (-8, 8):
        m.place("rock", (-12, 0, z), 30 * z)
    m.place("floodmast", (-1.5, 0, 24), 0)
    m.place("low_b", (-20, 0, 6), 0, tint=(0.93, 0.85, 0.7))
    look((14, 2.0, -24), (-4, 5, 6), 0.9)


def scene_palms(m, cars):
    """The three palms near, and their coarser levels behind."""
    ground("sand", -300, -300, 300, 300, 0)
    for i, n in enumerate(("palm_a", "palm_b", "palm_c")):
        for lod in (0, 1, 2):
            m.place(n, (-22.0 * lod, 0, -12 + 11 * i), 0, lod=lod)
    look((30, 5, 0), (0, 6.5, 0), 0.8)


def scene_palmclose(m, cars):
    """Palms by the road from a car's camera, 10 m away."""
    ground("sand", -300, -300, 300, 300, -0.02)
    ground("asphalt", 4.0, -300, 16, 300, 0)
    m.place("palm_a", (1.5, 0, 0), 10)
    m.place("palm_b", (1.0, 0, 9), 80)
    m.place("palm_c", (2.0, 0, -7), 140)
    m.place("palm_b", (1.2, 0, 22), 200)
    m.place("palm_a", (1.5, 0, 34), 260)
    look((11, 1.5, -12), (0, 5.0, 6), 1.0)


def scene_strip(m, cars):
    """The Strip's resorts from across the road, a forecourt of palms before them."""
    city_ground()
    street_row(m, ["resort_a", "resort_b", "resort_c"], -110, tints=[(0.95, 0.9, 0.8), (0.97, 0.86, 0.62), (0.92, 0.93, 0.95)], x=-12)
    for z in range(-108, 120, 14):
        m.place("palm_b", (-4, 0, z), 37 * z)
        m.place("streetlamp", (3.2, 0, z + 7), 0)
    look((70, 6, -150), (-20, 55, 10), 0.85)


def scene_stripclose(m, cars):
    """A resort's front from a car's camera."""
    city_ground()
    street_row(m, ["resort_c", "resort_a", "resort_b"], -100, tints=[(0.92, 0.93, 0.95), (0.95, 0.9, 0.8), (0.97, 0.86, 0.62)], x=-2)
    for z in range(-98, 120, 14):
        m.place("palm_b", (1.5, 0, z), 37 * z)
    look((13, 1.6, -40), (0, 9, 0), 1.0)


def scene_raintrees(m, cars):
    """Rain trees over a Singapore street, from a car's camera; the far levels behind."""
    city_ground()
    street_row(m, ["flat_b", "glass_a", "flat_a", "glass_b"], -40, x=-8)
    for i, z in enumerate(range(-30, 90, 18)):
        m.place("raintree", (-1.5, 0, z), 47 * i)
    for lod, z in ((1, 40), (2, 60)):
        m.place("raintree", (22, 0, z), 0, lod=lod)
    m.place("raintree", (22, 0, 20), 0)
    look((12, 1.7, -30), (0, 7, 10), 1.0)


def scene_vegas(m, cars):
    """The Strip's landmarks from the road: the sphere, the lattice tower, the big wheel."""
    city_ground()
    m.place("sphere", (-120, 0, 40), 0)
    m.place("lattice_tower", (-70, 0, -140), 0)
    m.place("bigwheel", (-90, 0, 230), 0)
    look((40, 3, -330), (-60, 70, 40), 0.85)


def scene_tunnel(m, cars):
    """Monaco's tunnel from the road before it, the harbour beside, yachts at a jetty."""
    city_ground()
    strip(9.0, -300, 300, 300, -0.4, (0.06, 0.12, 0.14), 0.08)
    for i in range(8):
        m.place("tunnel", (0, 0, 5 + 10 * i), 0)
    m.place("tunnel_end", (0, 0, 0), 180)
    m.place("tunnel_end", (0, 0, 80), 0)
    for i in range(3):
        m.place("jetty", (30, -0.4, -40 + 20 * i), 0)
    m.place("yacht_a", (40, -0.4, -10), 0)
    m.place("yacht_b", (22, -0.4, -30), 180)
    m.place("boat", (33, -0.4, -45), 0)
    m.place("boat", (27, -0.4, -48), 180)
    look((2.5, 1.6, -40), (1, 3, 10), 1.0)


def scene_inside(m, cars):
    """Inside the tunnel, from a car."""
    city_ground()
    strip(9.0, -300, 300, 300, -0.4, (0.06, 0.12, 0.14), 0.08)
    for i in range(8):
        m.place("tunnel", (0, 0, 5 + 10 * i), 0)
    m.place("tunnel_end", (0, 0, 0), 180)
    look((1.5, 1.4, 12), (0.5, 2.2, 40), 1.0)


def scene_harbour(m, cars):
    """The yachts and the casino from across the harbour."""
    city_ground()
    strip(-60.0, -300, 300, 300, -0.4, (0.06, 0.12, 0.14), 0.08)
    m.place("casino", (-75, 0, 0), 0)
    for i in range(4):
        m.place("jetty", (-30, -0.4, -60 + 20 * i), 0)
    m.place("yacht_a", (-20, -0.4, -20), 0)
    m.place("yacht_b", (-40, -0.4, -40), 0)
    m.place("yacht_b", (-20, -0.4, 15), 180)
    m.place("boat", (-38, -0.4, 5), 0)
    m.place("boat", (-38, -0.4, 15), 20)
    look((25, 6, -70), (-50, 8, 0), 0.8)


def scene_baku(m, cars):
    """The old town's wall and its tower, the Maiden Tower, the flame towers on their hill."""
    city_ground()
    for i in range(10):
        m.place("oldwall_tower" if i in (3, 8) else "oldwall", (0, 0, -40 + 8 * i), 0, tint=(0.97, 0.94, 0.86))
    m.place("maiden_tower", (-40, 0, 20), 0)
    for i, (x, z, s) in enumerate(((-300, -80, 1.0), (-340, -20, 0.92), (-280, 40, 0.85))):
        m.place("flame_tower", (x, 40, z), 120 * i + 30, scale=s)
    look((14, 2, -60), (-30, 20, 10), 0.95)


def scene_asia(m, cars):
    """Singapore's three towers and its wheel, Yas Marina's hotel, Suzuka's fair wheel."""
    city_ground()
    m.place("three_towers", (-260, 0, -60), 0)
    m.place("bigwheel", (-200, 0, 260), 0)
    m.place("marina_hotel", (-30, 0, -120), 0)
    m.place("ferris", (-40, 0, 120), 0)
    look((60, 10, -330), (-120, 80, 60), 0.85)


def scene_yachts(m, cars):
    """The yachts at their jetty, from the quay 20 m away."""
    ground("concrete", -8, -300, 300, 300, -0.02)
    strip(-300, -300, -8.0, 300, -0.4, (0.06, 0.12, 0.14), 0.08)
    for i in range(3):
        m.place("jetty", (-30, -0.4, -30 + 20 * i), 0)
    m.place("yacht_a", (-22, -0.4, 0), 0)
    m.place("yacht_b", (-37, -0.4, -12), 180)
    m.place("boat", (-27, -0.4, -30), 0)
    look((-2, 3.0, -38), (-25, 2, 0), 0.9)


def scene_yas(m, cars):
    """Yas Marina's hotel from the road beside it."""
    city_ground()
    m.place("marina_hotel", (0, 0, 0), 0, tint=(0.95, 0.96, 0.98))
    look((2, 1.6, -150), (0, 22, 0), 0.95)


def scene_yasin(m, cars):
    """Under Yas Marina's bridge, from a car."""
    city_ground()
    m.place("marina_hotel", (0, 0, 0), 0, tint=(0.95, 0.96, 0.98))
    look((-2, 1.4, -20), (0, 12, 40), 1.0)


def scene_park(m, cars):
    """Monaco's garden and pool from a helicopter."""
    city_ground()
    m.place("garden", (-25, 0, -10), 0)
    m.place("pool", (25, 0, 0), 0)
    look((70, 55, -70), (0, 0, 0), 0.9)


def scene_parkroad(m, cars):
    """The pool and the garden from the road beside them."""
    city_ground()
    m.place("garden", (-25, 0, -40), 0)
    m.place("pool", (-20, 0, 20), 0)
    look((4, 1.5, -60), (-15, 2, 10), 0.95)


def scene_fair(m, cars):
    """Suzuka's fair wheel from the road 60 m away."""
    city_ground()
    m.place("ferris", (-30, 0, 30), 0)
    look((12, 2.0, -40), (-30, 22, 30), 0.95)


def scene_sphere(m, cars):
    """The sphere from the road beside it."""
    city_ground()
    m.place("sphere", (-95, 0, 60), 0)
    look((10, 2.0, -110), (-95, 50, 60), 0.95)


def scene_wall(m, cars):
    """The old town's wall from a car 6 m away."""
    city_ground()
    for i in range(10):
        m.place("oldwall_tower" if i in (3, 8) else "oldwall", (-2, 0, -40 + 8 * i), 0, tint=(0.97, 0.94, 0.86))
    look((6, 1.4, -45), (-2, 4, 0), 1.0)


def scene_lods(m, cars):
    """Each building in its three levels, side by side."""
    city_ground()
    z = -90
    for n in ("old_a", "old_b", "old_c", "flat_a", "flat_b", "flat_c", "low_a", "low_b"):
        long = m.head["meshes"][n].get("length") or 20
        for lod in (0, 1, 2):
            m.place(n, (-40.0 * lod, 0, z + long / 2), 0, lod=lod, tint=TINTS[lod])
        z += long + 3
    look((160, 60, -10), (-30, 0, -10), 0.75)


SCENES = {"street": scene_street, "shops": scene_shops, "streetup": scene_streetup, "skyline": scene_skyline, "towers": scene_towers, "desert": scene_desert,
          "palms": scene_palms, "palmclose": scene_palmclose, "lods": scene_lods, "strip": scene_strip,
          "stripclose": scene_stripclose, "raintrees": scene_raintrees, "vegas": scene_vegas, "tunnel": scene_tunnel,
          "inside": scene_inside, "harbour": scene_harbour, "baku": scene_baku, "asia": scene_asia, "yachts": scene_yachts, "yas": scene_yas, "yasin": scene_yasin, "park": scene_park, "parkroad": scene_parkroad, "fair": scene_fair, "sphere": scene_sphere, "wall": scene_wall,
          "crew": scene_crew, "crewback": scene_crewback, "crewfar": scene_crewfar, "pitlane": scene_pitlane, "pitstop": scene_pitstop, "pithigh": scene_pithigh, "garagefront": scene_garage,
          "pitprops": scene_pitprops, "straight": scene_straight, "corner": scene_corner, "trees": scene_trees, "treeclose": scene_treeclose,
          "dressing": scene_dressing, "stand": scene_stand}

if __name__ == "__main__":
    main()
