"""The 3D models the page shows: read back from the files in f1sim/assets, without Blender."""

import gzip
import importlib.util
import os
import struct
import unittest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ASSETS = os.path.join(ROOT, "f1sim", "assets")
KINDS = {"solid", "paint", "carbon", "rubber", "glass", "cutout", "light", "decal", "compound"}
DECALS = ["number_nose", "number_cover_l", "number_cover_r", "logo_nose", "logo_cover_l", "logo_cover_r", "logo_rearwing", "code_halo"]


def load_tkm():
    spec = importlib.util.spec_from_file_location("tkm", os.path.join(ROOT, "tools", "blender", "tkm.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def picture_size(path):
    """Width and height of a WebP file."""
    with open(path, "rb") as f:
        data = f.read(40)
    if data[:4] != b"RIFF" or data[8:12] != b"WEBP":
        raise ValueError("not a WebP file")
    if data[12:16] == b"VP8X":
        return 1 + int.from_bytes(data[24:27], "little"), 1 + int.from_bytes(data[27:30], "little")
    if data[12:16] == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return 1 + (bits & 0x3FFF), 1 + (bits >> 14 & 0x3FFF)
    wide, high = struct.unpack("<HH", data[26:30])
    return wide & 0x3FFF, high & 0x3FFF


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


class CarModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = os.path.join(ASSETS, "car.tkm")
        cls.car = load_tkm().read(cls.path)
        cls.meshes, cls.materials = cls.car["meshes"], cls.car["materials"]

    def lods(self):
        for name, mesh in self.meshes.items():
            for k, lod in enumerate(mesh["lods"]):
                yield name, k, lod

    def test_meshes_and_anchors(self):
        self.assertEqual({"body", "wheel_front", "wheel_rear", "upright_fl", "upright_fr", "steering", "forearm_l", "forearm_r"}, set(self.meshes))
        at = self.meshes["body"]["anchors"]
        self.assertEqual({"hub_fl", "hub_fr", "hub_rl", "hub_rr", "eye", "rain_light", "tcam", "steer", "steer_axis", "elbow_l", "elbow_r", "wrist_l", "wrist_r"}, set(at))
        self.assertAlmostEqual(1, dot(at["steer_axis"], at["steer_axis"]) ** 0.5, places=3)
        for name in ("upright_fl", "upright_fr", "steering", "forearm_l", "forearm_r"):       # the parts that move: one level, about their own origin
            lod = self.meshes[name]["lods"]
            self.assertEqual(1, len(lod))
            self.assertTrue(all(abs(v) < 0.5 for v in lod[0]["min"] + lod[0]["max"]), name)
        self.assertAlmostEqual(3.6, at["hub_fl"][2] - at["hub_rl"][2], places=3)
        for left, right in (("hub_fl", "hub_fr"), ("hub_rl", "hub_rr")):
            self.assertGreater(at[left][0], 0)                          # x is the car's left
            self.assertEqual([-at[left][0]] + at[left][1:], at[right])
        for name in ("wheel_front", "wheel_rear"):
            self.assertEqual(3, len(self.meshes[name]["lods"]))

    def test_size(self):
        body = self.meshes["body"]["lods"][0]
        self.assertLess(body["max"][0], 1.01)
        self.assertAlmostEqual(-body["min"][0], body["max"][0], places=3)
        self.assertGreater(body["min"][1], 0.0)
        self.assertLess(body["max"][1], 1.12)
        self.assertTrue(5.2 < body["max"][2] - body["min"][2] < 5.7)
        hub = self.meshes["body"]["anchors"]
        for name, key, wide in (("wheel_front", "hub_fl", 0.305), ("wheel_rear", "hub_rl", 0.405)):
            wheel = self.meshes[name]["lods"][0]
            self.assertAlmostEqual(0.36, wheel["max"][1], places=2)
            self.assertAlmostEqual(hub[key][1], wheel["max"][1], places=2)              # it stands on the ground
            self.assertAlmostEqual(wide, wheel["max"][0] - wheel["min"][0], places=1)
            self.assertLess(hub[key][0] + wheel["max"][0], 1.01)                        # 2 m wide over the tyres

    def test_numbers_are_in_range(self):
        for name, k, lod in self.lods():
            with self.subTest(mesh=name, lod=k):
                total = 0
                for part in lod["parts"]:
                    self.assertIn(part["material"], self.materials)
                    self.assertEqual(0, part["count"] % 3)
                    self.assertEqual(part["count"], len(part["index"]))
                    self.assertTrue(0 <= min(part["index"]) and max(part["index"]) < lod["count"])
                    total += part["count"]
                self.assertEqual(lod["count"], len({i for part in lod["parts"] for i in part["index"]}))
                long = [dot(lod["normal"][i:i + 3], lod["normal"][i:i + 3]) ** 0.5 for i in range(0, 3 * lod["count"], 3)]
                self.assertTrue(0.85 < min(long) and max(long) < 1.01)

    def test_triangles_face_outwards(self):
        for name, k, lod in self.lods():
            right, wrong = 0.0, 0.0
            for part in lod["parts"]:
                idx = part["index"]
                for i in range(0, len(idx), 3):
                    a, b, c = (lod["position"][3 * j:3 * j + 3] for j in idx[i:i + 3])
                    face = cross(sub(b, a), sub(c, a))
                    way = [sum(lod["normal"][3 * j + n] for j in idx[i:i + 3]) for n in range(3)]
                    if dot(face, way) >= 0:
                        right += dot(face, face) ** 0.5
                    else:
                        wrong += dot(face, face) ** 0.5
            with self.subTest(mesh=name, lod=k):
                self.assertLess(wrong / (right + wrong), 0.002 if k == 0 else 0.03)

    def test_prints_read_the_right_way(self):
        lod = self.meshes["body"]["lods"][0]
        found = {part["material"]: part for part in lod["parts"] if part["material"].startswith("decal:")}
        self.assertEqual({"decal:" + name for name in DECALS}, set(found))
        for name, part in found.items():
            with self.subTest(place=name):
                idx = part["index"]
                us, vs = ([lod["uv"][2 * j + n] for j in idx] for n in (0, 1))
                for edge in (min(us), min(vs)):
                    self.assertAlmostEqual(0, edge, places=2)
                for edge in (max(us), max(vs)):
                    self.assertAlmostEqual(1, edge, places=2)
                for i in range(0, len(idx), 3):
                    p = [lod["position"][3 * j:3 * j + 3] for j in idx[i:i + 3]]
                    t = [lod["uv"][2 * j:2 * j + 2] for j in idx[i:i + 3]]
                    turn = (t[1][0] - t[0][0]) * (t[2][1] - t[0][1]) - (t[2][0] - t[0][0]) * (t[1][1] - t[0][1])
                    way = [sum(lod["normal"][3 * j + n] for j in idx[i:i + 3]) for n in range(3)]
                    self.assertGreater(0, turn * dot(cross(sub(p[1], p[0]), sub(p[2], p[0])), way))     # v runs down

    def test_materials_and_pictures(self):
        pictures = set()
        for name, look in self.materials.items():
            self.assertIn(look["kind"], KINDS, name)
            pictures |= {look[key] for key in ("albedo", "normal", "orm", "mask") if key in look}
        size = 0
        for name in pictures:
            path = os.path.join(ASSETS, name)
            self.assertTrue(os.path.exists(path), name)
            self.assertTrue(name.startswith("car_"), name)
            size += os.path.getsize(path)
            for side in picture_size(path):
                self.assertTrue(side <= 2048 and side & (side - 1) == 0, f"{name} {side}")
        self.assertLess(size, 800_000)

    def test_budgets(self):
        with open(self.path, "rb") as f:
            self.assertLess(len(gzip.compress(f.read(), 6)), 1_600_000)
        # a whole car (body and four wheels) at each level of detail; each level well under the one before
        triangles = [sum(part["count"] * times for mesh, times in (("body", 1), ("wheel_front", 2), ("wheel_rear", 2))
                         for part in self.meshes[mesh]["lods"][k]["parts"]) // 3 for k in range(3)]
        self.assertLess(triangles[0], 80_000)
        self.assertLess(triangles[1], triangles[0] * 0.4)
        self.assertLess(triangles[2], triangles[1] * 0.4)


if __name__ == "__main__":
    unittest.main()
