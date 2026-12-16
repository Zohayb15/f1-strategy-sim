"""Model files of the track view (.tkm), as FORMAT.md describes them.

    write(path, meshes, materials)   numbers in, one file out (needs numpy, which Blender has)
    read(path)                       the same numbers back, with the standard library only
    from_objects(objects)            Blender objects as parts, one per material
    to_blender(path)                 a file as Blender objects, to look at what really ships

A part is a dict: "material" (a name), "position" (n x 3, metres, y up and z forward),
"normal" (n x 3), "uv" (n x 2, v = 0 at the top of the picture), "color" (n x 4, 0..1: an
sRGB tint and how open the place is to the sky), "index" (m x 3). Only position, normal and
index are needed. "tangent" (n x 4) is worked out from the uv when it is missing.

meshes: {"name": {"lods": [[part, ...], ...], "length": 4.0, "anchors": {"eye": [x, y, z]}}}
"""

from __future__ import annotations

import json
import struct
from array import array

MAGIC = b"TKM1"
STRIDE = 24


# ---- writing (numpy)

def _tangents(position, normal, uv, index):
    """Tangents from the uv: along +u on the surface. w says which side is up in the picture
    (bitangent = cross(normal, tangent) * w), so normal maps have green pointing up, as usual."""
    import numpy as np
    a, b, c = (position[index[:, k]] for k in range(3))
    ta, tb, tc = (uv[index[:, k]] for k in range(3))
    e1, e2, d1, d2 = b - a, c - a, tb - ta, tc - ta
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-14
    r = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    along = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    across = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    tan, bit = np.zeros_like(position), np.zeros_like(position)
    for k in range(3):
        np.add.at(tan, index[:, k], along)
        np.add.at(bit, index[:, k], across)
    tan -= normal * np.sum(tan * normal, axis=1, keepdims=True)
    size = np.linalg.norm(tan, axis=1, keepdims=True)
    spare = np.cross(normal, np.where(np.abs(normal[:, 1:2]) < 0.9, [[0.0, 1.0, 0.0]], [[1.0, 0.0, 0.0]]))
    spare /= np.maximum(np.linalg.norm(spare, axis=1, keepdims=True), 1e-9)
    tan = np.where(size > 1e-9, tan / np.maximum(size, 1e-9), spare)
    side = np.where(np.sum(np.cross(normal, tan) * bit, axis=1) > 0, -1.0, 1.0)      # v runs down
    return np.concatenate([tan, side[:, None]], axis=1)


def _bytes_of_directions(n):
    """Unit vectors as int8 x 3. Trying a few lengths close to 1 and keeping the one that
    rounds best makes the direction several times finer, which shows in glossy paint."""
    import numpy as np
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    best, error = np.zeros((len(n), 3), np.int8), np.full(len(n), 9.0)
    for scale in np.linspace(127.0, 114.0, 27):
        q = np.round(n * scale)
        wrong = np.linalg.norm(q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9) - n, axis=1)
        take = wrong < error - 1e-7
        best[take], error[take] = q[take].astype(np.int8), wrong[take]
    return best


def _lod(parts):
    """One level of detail: header fields, vertex bytes and index list."""
    import numpy as np
    parts = [p for p in parts if len(p["index"])]
    pos = [np.asarray(p["position"], np.float64).reshape(-1, 3) for p in parts]
    uvs = [np.asarray(p["uv"], np.float64).reshape(-1, 2) if p.get("uv") is not None
           else np.zeros((len(q), 2)) for p, q in zip(parts, pos)]
    lo, hi = np.min([q.min(0) for q in pos], 0), np.max([q.max(0) for q in pos], 0)
    ulo, uhi = np.min([t.min(0) for t in uvs], 0), np.max([t.max(0) for t in uvs], 0)
    span, uspan = np.where(hi > lo, hi - lo, 1.0), np.where(uhi > ulo, uhi - ulo, 1.0)
    blocks, index, table, total, first = [], [], [], 0, 0
    for p, q, t in zip(parts, pos, uvs):
        idx = np.asarray(p["index"], np.int64).reshape(-1, 3)
        nor = np.asarray(p["normal"], np.float64).reshape(-1, 3)
        nor = nor / np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        tan = p.get("tangent")
        tan = _tangents(q, nor, t, idx) if tan is None else np.asarray(tan, np.float64).reshape(-1, 4)
        col = p.get("color")
        col = np.ones((len(q), 4)) if col is None else np.asarray(col, np.float64).reshape(-1, 4)
        corner = np.zeros(len(q), np.dtype([("p", "<u2", 3), ("zero", "<u2"), ("n", "i1", 3), ("zero2", "i1"),
                                            ("t", "i1", 3), ("w", "i1"), ("uv", "<u2", 2), ("c", "u1", 4)]))
        corner["p"] = np.round((q - lo) / span * 65535)
        corner["n"] = _bytes_of_directions(nor)
        corner["t"] = _bytes_of_directions(tan[:, :3])
        corner["w"] = np.where(tan[:, 3] < 0, -127, 127)
        corner["uv"] = np.round((t - ulo) / uspan * 65535)
        corner["c"] = np.round(np.clip(col, 0, 1) * 255)
        # corners that came out the same become one, numbered in the order they are used
        _, where, back = np.unique(corner.view(np.dtype((np.void, STRIDE))), return_index=True, return_inverse=True)
        idx = back.ravel()[idx]
        flat = (idx[:, 0] == idx[:, 1]) | (idx[:, 1] == idx[:, 2]) | (idx[:, 0] == idx[:, 2])
        idx = idx[~flat]
        used, seen = np.unique(idx.ravel(), return_index=True)
        order = used[np.argsort(seen)]
        place = np.zeros(len(where), np.int64)
        place[order] = np.arange(len(order))
        blocks.append(corner[where[order]])
        index.append((place[idx] + total).ravel())
        table.append({"material": p["material"], "first": first, "count": int(idx.size)})
        total, first = total + len(order), first + int(idx.size)
    head = {"count": total, "wide": total > 65535,
            "min": [round(float(x), 6) for x in lo], "max": [round(float(x), 6) for x in lo + span],
            "uvMin": [round(float(x), 6) for x in ulo], "uvMax": [round(float(x), 6) for x in ulo + uspan],
            "parts": table}
    return head, np.concatenate(blocks).tobytes(), \
        np.concatenate(index).astype("<u4" if head["wide"] else "<u2").tobytes()


def write(path, meshes, materials):
    """Saves the file and returns its header."""
    header, binary = {"meshes": {}, "materials": materials}, bytearray()
    for name, mesh in meshes.items():
        out = {"lods": []}
        for parts in mesh["lods"]:
            head, vertices, indices = _lod(parts)
            head = {"vertices": len(binary), **head}
            binary += vertices
            head["indices"] = len(binary)
            binary += indices + b"\0" * (-len(indices) % 4)
            out["lods"].append(head)
        if mesh.get("length") is not None:
            out["length"] = round(float(mesh["length"]), 4)
        if mesh.get("anchors"):
            out["anchors"] = {k: [round(float(x), 4) for x in v] for k, v in mesh["anchors"].items()}
        header["meshes"][name] = out
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    with open(path, "wb") as f:
        f.write(MAGIC + struct.pack("<I", len(text)) + text + bytes(binary))
    return header


# ---- reading (standard library only)

def read(path):
    """{"meshes": {name: {"lods": [lod], ...}}, "materials": {...}}. Each lod gets flat lists:
    "position" (3 per vertex), "normal" (3), "tangent" (4), "uv" (2), "color" (4, 0..1), and
    each of its parts "index" (3 per triangle)."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != MAGIC:
        raise ValueError("not a .tkm file")
    size = struct.unpack("<I", data[4:8])[0]
    header, start = json.loads(data[8:8 + size]), 8 + size
    for mesh in header["meshes"].values():
        for lod in mesh["lods"]:
            n, at = lod["count"], start + lod["vertices"]
            raw = data[at:at + n * STRIDE]
            if len(raw) != n * STRIDE:
                raise ValueError("the file ends too early")
            words, small = array("H", raw), array("b", raw)
            spans = [(lo, (hi - lo) / 65535) for lo, hi in zip(lod["min"], lod["max"])]
            uvs = [(lo, (hi - lo) / 65535) for lo, hi in zip(lod["uvMin"], lod["uvMax"])]
            lod["position"] = [spans[k][0] + words[i * 12 + k] * spans[k][1] for i in range(n) for k in range(3)]
            lod["normal"] = [small[i * STRIDE + 8 + k] / 127 for i in range(n) for k in range(3)]
            lod["tangent"] = [small[i * STRIDE + 12 + k] / 127 for i in range(n) for k in range(4)]
            lod["uv"] = [uvs[k][0] + words[i * 12 + 8 + k] * uvs[k][1] for i in range(n) for k in range(2)]
            lod["color"] = [raw[i * STRIDE + 20 + k] / 255 for i in range(n) for k in range(4)]
            wide = 4 if lod["wide"] else 2
            for part in lod["parts"]:
                at = start + lod["indices"] + part["first"] * wide
                idx = array("I" if wide == 4 else "H")
                idx.frombytes(data[at:at + part["count"] * wide])
                part["index"] = list(idx)
    return header


# ---- to and from Blender (x = bx, y = bz, z = -by)

def from_objects(objects, uv=None, color=None):
    """The objects as the modifiers leave them, as parts. A part's material is the Blender
    material's name. uv and color name the layers to use; otherwise the active ones."""
    import bpy
    import numpy as np
    graph = bpy.context.evaluated_depsgraph_get()
    found = {}
    for ob in objects:
        seen = ob.evaluated_get(graph)
        mesh = seen.to_mesh()
        mesh.calc_loop_triangles()
        tris, loops, corners = mesh.loop_triangles, len(mesh.loops), len(mesh.loop_triangles) * 3
        if not corners:
            seen.to_mesh_clear()
            continue
        loop = np.zeros(corners, np.int32); tris.foreach_get("loops", loop)
        slot = np.zeros(len(tris), np.int32); tris.foreach_get("material_index", slot)
        vert = np.zeros(loops, np.int32); mesh.loops.foreach_get("vertex_index", vert)
        pos = np.zeros(len(mesh.vertices) * 3); mesh.vertices.foreach_get("co", pos)
        nor = np.zeros(loops * 3); mesh.corner_normals.foreach_get("vector", nor)
        turn = np.array(seen.matrix_world)
        p = pos.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
        n = nor.reshape(-1, 3) @ np.linalg.inv(turn[:3, :3])
        layer = mesh.uv_layers.get(uv) if uv else mesh.uv_layers.active
        t = None
        if layer:
            t = np.zeros(loops * 2); layer.uv.foreach_get("vector", t)
            t = t.reshape(-1, 2) * [1, -1] + [0, 1]              # Blender's v = 0 is the bottom
        look = mesh.color_attributes.get(color) if color else mesh.color_attributes.active_color
        c = None
        if look:
            c = np.zeros(len(look.data) * 4); look.data.foreach_get("color_srgb", c)
            c = c.reshape(-1, 4)
            c = c[vert] if look.domain == "POINT" else c
        order = np.arange(3)[::-1] if np.linalg.det(turn[:3, :3]) < 0 else np.arange(3)
        for k in np.unique(slot):
            use = loop.reshape(-1, 3)[slot == k][:, order].ravel()
            name = mesh.materials[k].name if k < len(mesh.materials) and mesh.materials[k] else "plain"
            part = found.setdefault(name, {"position": [], "normal": [], "uv": [], "color": [], "index": [], "n": 0})
            part["position"].append(p[vert[use]][:, [0, 2, 1]] * [1, 1, -1])
            part["normal"].append(n[use][:, [0, 2, 1]] * [1, 1, -1])
            part["uv"].append(t[use] if t is not None else np.zeros((len(use), 2)))
            part["color"].append(c[use] if c is not None else np.ones((len(use), 4)))
            part["index"].append(np.arange(len(use)).reshape(-1, 3) + part["n"])
            part["n"] += len(use)
        seen.to_mesh_clear()
    return [{"material": name, **{k: np.concatenate(v) for k, v in part.items() if k != "n"}}
            for name, part in sorted(found.items())]


def to_blender(path, lod=0, only=None, team=None):
    """Adds the file's meshes to the scene as objects, with materials close to the page's, and
    returns them by name. team: three sRGB colours for the paint (main, second, accent)."""
    import bpy
    import numpy as np
    import os
    model, made, looks = read(path), {}, {}
    for name, mesh in model["meshes"].items():
        if only and name not in only:
            continue
        level = mesh["lods"][min(lod, len(mesh["lods"]) - 1)]
        pos = np.array(level["position"]).reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]
        nor = np.array(level["normal"]).reshape(-1, 3)[:, [0, 2, 1]] * [1, -1, 1]
        tris = np.concatenate([part["index"] for part in level["parts"]]).reshape(-1, 3)
        me = bpy.data.meshes.new(name)
        me.from_pydata(pos.tolist(), [], tris.tolist())
        slot = np.concatenate([np.full(part["count"] // 3, k) for k, part in enumerate(level["parts"])])
        me.polygons.foreach_set("material_index", slot.astype(np.int32))
        me.polygons.foreach_set("use_smooth", np.ones(len(tris), bool))
        corner = tris.ravel()
        uv = np.array(level["uv"]).reshape(-1, 2) * [1, -1] + [0, 1]
        me.uv_layers.new(name="uv").uv.foreach_set("vector", uv[corner].ravel())
        paint = me.color_attributes.new("tint", "BYTE_COLOR", "POINT")
        paint.data.foreach_set("color_srgb", np.array(level["color"]).ravel())
        for part in level["parts"]:
            key = part["material"]
            if key not in looks:
                looks[key] = _material(key, model["materials"].get(key, {"kind": "solid"}),
                                       os.path.dirname(os.path.abspath(path)), team)
            me.materials.append(looks[key])
        nor /= np.maximum(np.linalg.norm(nor, axis=1, keepdims=True), 1e-9)
        me.normals_split_custom_set_from_vertices(nor.tolist())
        me.update()
        made[name] = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(made[name])
    return made


def _linear(c):
    return [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]


def _material(name, look, folder, team):
    """A Blender material for one of the file's, for pictures of the model."""
    import bpy
    import os
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out, skin = nodes.new("ShaderNodeOutputMaterial"), nodes.new("ShaderNodeBsdfPrincipled")
    links.new(skin.outputs[0], out.inputs[0])
    kind = look.get("kind", "solid")

    def picture(key, data):
        file = look.get(key)
        if not file or not os.path.exists(os.path.join(folder, file)):
            return None
        node = nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(os.path.join(folder, file), check_existing=True)
        if data:
            node.image.colorspace_settings.name = "Non-Color"
        if look.get("repeat"):
            place, size = nodes.new("ShaderNodeUVMap"), nodes.new("ShaderNodeMapping")
            # v runs down in the file and up in Blender, so keep the top edge where it was
            size.inputs["Scale"].default_value = (*look["repeat"], 1)
            size.inputs["Location"].default_value = (0, 1 - look["repeat"][1], 0)
            links.new(place.outputs[0], size.inputs[0])
            links.new(size.outputs[0], node.inputs[0])
        return node

    def mix(blend, fac, a, b):
        node = nodes.new("ShaderNodeMix")
        node.data_type, node.blend_type = "RGBA", blend
        for socket, value in ((node.inputs[0], fac), (node.inputs[6], a), (node.inputs[7], b)):
            if hasattr(value, "links"):
                links.new(value, socket)
            else:
                socket.default_value = value
        return node.outputs[2]

    color = (*_linear(look.get("color", [1, 1, 1])), 1)
    if kind == "decal":
        color = (0.9, 0.9, 0.9, 1)
    tint = nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "tint"
    albedo, mask = picture("albedo", False), picture("mask", True)
    base = mix("MULTIPLY", 1.0, color, albedo.outputs[0]) if albedo else color
    rough, coat = look.get("rough", 0.5), look.get("coat", 0.0)
    if kind == "paint":
        main, second, accent = [(*_linear(c), 1) for c in team or ([0.85, 0.1, 0.1], [0.05, 0.05, 0.07], [0.95, 0.95, 0.95])]
        base = main
        if mask:
            split = nodes.new("ShaderNodeSeparateColor")
            links.new(mask.outputs[0], split.inputs[0])
            bare = mix("MIX", split.outputs[0], (*_linear(look.get("color", [0.05, 0.05, 0.055])), 1), main)
            base = mix("MIX", split.outputs[2], mix("MIX", split.outputs[1], bare, second), accent)
    base = mix("MULTIPLY", 1.0, base, tint.outputs[0])
    open_sky = nodes.new("ShaderNodeMath")          # the baked shade, on all light
    open_sky.operation = "MULTIPLY"
    links.new(tint.outputs[1], open_sky.inputs[0])
    open_sky.inputs[1].default_value = 1.0
    orm = picture("orm", True)
    metal = look.get("metal", 0.0)
    if orm:
        parts = nodes.new("ShaderNodeSeparateColor")
        links.new(orm.outputs[0], parts.inputs[0])
        links.new(parts.outputs[0], open_sky.inputs[1])
        rough, metal = parts.outputs[1], parts.outputs[2]
    grey = nodes.new("ShaderNodeCombineColor")
    for k in range(3):
        links.new(open_sky.outputs[0], grey.inputs[k])
    base = mix("MULTIPLY", 1.0, base, grey.outputs[0])
    for socket, value in (("Base Color", base), ("Roughness", rough), ("Metallic", metal), ("Coat Weight", coat)):
        if hasattr(value, "links"):
            links.new(value, skin.inputs[socket])
        else:
            skin.inputs[socket].default_value = value
    skin.inputs["Coat Roughness"].default_value = 0.05
    links.new(open_sky.outputs[0], skin.inputs["Specular IOR Level"])
    bumps = picture("normal", True)
    if bumps:
        turn = nodes.new("ShaderNodeNormalMap")
        turn.uv_map = "uv"
        links.new(bumps.outputs[0], turn.inputs["Color"])
        links.new(turn.outputs[0], skin.inputs["Normal"])
    if kind == "light" or look.get("glow"):
        links.new(base, skin.inputs["Emission Color"])
        skin.inputs["Emission Strength"].default_value = look.get("glow", 1.0)
    if kind == "cutout" and albedo:
        cut = nodes.new("ShaderNodeMath")
        cut.operation = "GREATER_THAN"
        cut.inputs[1].default_value = 0.5
        links.new(albedo.outputs[1], cut.inputs[0])
        links.new(cut.outputs[0], skin.inputs["Alpha"])
    mat.use_backface_culling = not look.get("doubleSided", False)
    return mat
