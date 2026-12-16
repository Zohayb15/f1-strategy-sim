"""Takes pictures of kits for the cut-out sheet: people, leaves, whole trees. No page files here."""

import os
import tempfile

import bpy
import numpy as np

import world_kit

_folder = tempfile.mkdtemp(prefix="world_shot")
_count = [0]


def _material(name, image):
    key = f"shot {name}"
    if key in bpy.data.materials:
        return bpy.data.materials[key]
    mat = bpy.data.materials.new(key)
    mat.use_nodes = True
    t = mat.node_tree
    skin, tint = t.nodes["Principled BSDF"], t.nodes.new("ShaderNodeVertexColor")
    tint.layer_name = "tint"
    skin.inputs["Roughness"].default_value = 1.0
    skin.inputs["Specular IOR Level"].default_value = 0.05
    color = tint.outputs[0]
    if image is not None:
        pic, mix = t.nodes.new("ShaderNodeTexImage"), t.nodes.new("ShaderNodeMix")
        pic.image = image
        mix.data_type, mix.blend_type = "RGBA", "MULTIPLY"
        mix.inputs[0].default_value = 1
        t.links.new(color, mix.inputs[6]); t.links.new(pic.outputs[0], mix.inputs[7])
        cut = t.nodes.new("ShaderNodeMath"); cut.operation = "GREATER_THAN"; cut.inputs[1].default_value = 0.5
        t.links.new(pic.outputs[1], cut.inputs[0]); t.links.new(cut.outputs[0], skin.inputs["Alpha"])
        color = mix.outputs[2]
        mat.surface_render_method = "DITHERED"
    t.links.new(color, skin.inputs["Base Color"])
    return mat


def image(rgba, name):
    """A picture (0..1, straight alpha) the materials can use."""
    h, w = rgba.shape[:2]
    im = bpy.data.images.get(name)
    if im is None or tuple(im.size) != (w, h):
        im = bpy.data.images.new(name, w, h, alpha=True)
    im.alpha_mode = "CHANNEL_PACKED"
    im.pixels.foreach_set(np.ascontiguousarray(rgba[::-1], np.float32).ravel())
    im.update()
    im.pack()
    return im


def show(kit, images=None, ao=True, reach=0.5):
    """Puts a kit into the scene, with its baked shade multiplied into the tints."""
    lod = kit.finish()
    if ao:
        world_kit.shade(lod, reach=reach, rays=24, skip=("leaf",))
    me = bpy.data.meshes.new("shot")
    P = lod["p"][:, [0, 2, 1]] * [1, -1, 1]
    F = np.concatenate([f for _, f in lod["parts"]])
    me.from_pydata(P.tolist(), [], F.tolist())
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
    me.polygons.foreach_set("material_index", np.concatenate([np.full(len(f), i, np.int32) for i, (_, f) in enumerate(lod["parts"])]))
    uv = me.uv_layers.new(name="uv")
    uv.uv.foreach_set("vector", (lod["uv"] * [1, -1] + [0, 1])[F.ravel()].astype(np.float32).ravel())
    c = me.color_attributes.new("tint", "BYTE_COLOR", "POINT")
    shade = 0.35 + 0.65 * lod["c"][:, 3:] if ao else 1.0
    col = np.hstack([world_kit.to_srgb(world_kit.to_linear(np.clip(lod["c"][:, :3], 0, 1)) * shade), np.ones((len(P), 1))])
    c.data.foreach_set("color_srgb", col.astype(np.float32).ravel())
    for name, _ in lod["parts"]:
        me.materials.append(_material(name, (images or {}).get(name)))
    me.update()
    me.normals_split_custom_set_from_vertices((lod["n"][:, [0, 2, 1]] * [1, -1, 1]).tolist())
    ob = bpy.data.objects.new("shot", me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def take(z0, z1, y0, y1, px, sun=(0.75, 0.75, 0.25), power=1.9, sky=0.75, samples=32, fine=2):
    """The scene seen from +x, flat (no perspective), as rgba 0..1 with straight alpha; px: (w, h).
    The left edge of the picture is at z1. Clears the scene afterwards."""
    from mathutils import Matrix, Vector
    s = bpy.context.scene
    world = s.world or bpy.data.worlds.new("shot")
    s.world = world
    world.use_nodes = True
    back = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    back.inputs[0].default_value, back.inputs[1].default_value = (0.92, 0.96, 1, 1), sky
    lamp = bpy.data.lights.new("shot", "SUN")
    lamp.energy, lamp.angle, lamp.color = power, 0.5, (1, 0.97, 0.92)
    lo = bpy.data.objects.new("shot sun", lamp)
    lo.rotation_euler = Vector((sun[0], -sun[2], sun[1])).to_track_quat("Z", "Y").to_euler()
    cam = bpy.data.cameras.new("shot")
    cam.type = "ORTHO"
    w, h = z1 - z0, y1 - y0
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = px[0] * fine, px[1] * fine, 100
    cam.sensor_fit = "HORIZONTAL"
    cam.ortho_scale = w
    s.render.pixel_aspect_x, s.render.pixel_aspect_y = 1.0, 1.0
    want = h / w / (px[1] / px[0])                         # picture dots that are not square
    if want > 1:
        s.render.pixel_aspect_y = want
    else:
        s.render.pixel_aspect_x = 1 / want
    cam.clip_start, cam.clip_end = 0.1, 400
    co = bpy.data.objects.new("shot cam", cam)
    co.matrix_world = Matrix.Translation((200, -(z0 + z1) / 2, (y0 + y1) / 2)) @ Vector((-1, 0, 0)).to_track_quat("-Z", "Y").to_matrix().to_4x4()
    for ob in (lo, co):
        s.collection.objects.link(ob)
    s.camera = co
    s.render.engine = "BLENDER_EEVEE"
    s.eevee.taa_render_samples = samples
    s.render.film_transparent = True
    s.view_settings.view_transform, s.view_settings.look, s.view_settings.exposure = "Standard", "None", 0
    s.render.image_settings.file_format, s.render.image_settings.color_mode = "PNG", "RGBA"
    _count[0] += 1
    path = os.path.join(_folder, f"{_count[0]}.png")
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
    from world_paint import load
    a = np.asarray(load(path), float)
    os.remove(path)                                        # its own picture, read back already
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    if fine > 1:                                           # thin out with the colours weighted by cover
        hh, ww = a.shape[0] // fine, a.shape[1] // fine
        q = a[:hh * fine, :ww * fine].reshape(hh, fine, ww, fine, 4)
        al = q[..., 3:].mean((1, 3))
        rgb = (q[..., :3] * q[..., 3:]).mean((1, 3)) / np.maximum(al, 1e-4)
        a = np.concatenate([rgb, al], -1)
    return a
