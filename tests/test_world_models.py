"""The city's and the desert's models in world.tkm (tools/blender/FORMAT.md), read back without Blender."""

import gzip
import os
import unittest

from tests.test_models import ASSETS, KINDS, cross, dot, load_tkm, picture_size, sub

BUILDINGS = ["old_a", "old_b", "old_c", "flat_a", "flat_b", "flat_c", "glass_a", "glass_b", "glass_c", "low_a", "low_b"]
OTHERS = ["palm_a", "palm_b", "palm_c", "floodmast", "streetlamp", "rock", "scrub", "raintree"]
RESORTS = ["resort_a", "resort_b", "resort_c"]
MARKS = ["sphere", "lattice_tower", "bigwheel", "ferris", "three_towers", "tunnel", "tunnel_end", "yacht_a", "yacht_b", "boat",
         "jetty", "casino", "oldwall", "oldwall_tower", "maiden_tower", "flame_tower", "marina_hotel"]
MODULES = {"tunnel": 10, "jetty": 20, "oldwall": 8, "oldwall_tower": 8}
FACADES = ["facade_old", "facade_stone", "facade_flat", "facade_glass", "facade_fins", "facade_shed", "wash"]


def triangles(lod):
    return sum(part["count"] for part in lod["parts"]) // 3


class CityAndDesert(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = os.path.join(ASSETS, "world.tkm")
        model = load_tkm().read(cls.path)
        cls.meshes, cls.materials = model["meshes"], model["materials"]

    def test_every_mesh_and_its_levels(self):
        for name in BUILDINGS + RESORTS + OTHERS:
            with self.subTest(mesh=name):
                lods = self.meshes[name]["lods"]
                self.assertGreaterEqual(len(lods), 2)
                counts = [triangles(lod) for lod in lods]
                self.assertLessEqual(counts[0], 4000)
                self.assertLess(counts[-1], 60)                          # hundreds of them in view
                self.assertEqual(counts, sorted(counts, reverse=True))

    def test_buildings_stand_on_the_street(self):
        for name in BUILDINGS:
            with self.subTest(mesh=name):
                mesh = self.meshes[name]
                lo, hi = mesh["lods"][0]["min"], mesh["lods"][0]["max"]
                self.assertAlmostEqual(-2.0, lo[1], places=2)            # 2 m into the ground
                self.assertTrue(0 <= hi[0] <= 1.85, hi[0])                 # the front at x = 0, with what stands out of it
                self.assertTrue(16 <= mesh["length"] <= 40, mesh["length"])
                self.assertLessEqual(hi[2] - lo[2], mesh["length"] + 1.5)
                for lod in mesh["lods"]:
                    self.assertTrue(any(part["material"].startswith("facade_") for part in lod["parts"]))

    def test_landmarks(self):
        for name in MARKS:
            with self.subTest(mesh=name):
                mesh = self.meshes[name]
                counts = [triangles(lod) for lod in mesh["lods"]]
                self.assertEqual(3, len(counts))
                self.assertEqual(counts, sorted(counts, reverse=True))
                self.assertLessEqual(counts[0], 4000 if name in MODULES else 15000)
                self.assertLessEqual(counts[-1], 300)
                if name in MODULES:
                    self.assertEqual(MODULES[name], mesh["length"])
                    lo, hi = mesh["lods"][0]["min"], mesh["lods"][0]["max"]
                    self.assertLessEqual(hi[2] - lo[2], MODULES[name] + 0.01 + (3.5 if name == "oldwall_tower" else 0))
        for name in ("bigwheel", "ferris"):
            self.assertIn("hub", self.meshes[name]["anchors"])
        self.assertTrue(self.materials["sphere_skin"]["sphere"])
        self.assertEqual("light", self.materials["sphere_skin"]["kind"])
        self.assertTrue(self.materials["flame_skin"]["led"])
        self.assertTrue(self.materials["facade_hotel"]["warm"])
        self.assertTrue(self.materials["gridshell"]["glows"])
        self.assertEqual(3, len(self.materials["lattice"]["floodlit"]))
        top = self.meshes["sphere"]["lods"][0]["max"][1]
        self.assertAlmostEqual(112, top, delta=1)

    def test_resorts(self):
        self.assertTrue(self.materials["wash"]["wash"])
        self.assertEqual("light", self.materials["band"]["kind"])
        for name in RESORTS:
            with self.subTest(mesh=name):
                mesh = self.meshes[name]
                lo, hi = mesh["lods"][0]["min"], mesh["lods"][0]["max"]
                self.assertAlmostEqual(-2.0, lo[1], places=2)
                self.assertTrue(0 <= hi[0] <= 1.85, hi[0])
                self.assertLessEqual(hi[2] - lo[2], mesh["length"] + 1.5)
                self.assertTrue(95 <= mesh["anchors"]["top"][1] <= 145)
                self.assertGreaterEqual(hi[1], mesh["anchors"]["top"][1])
                for lod in mesh["lods"]:
                    self.assertTrue(any(part["material"] == "wash" for part in lod["parts"]))
                self.assertTrue(any(part["material"] == "band" for part in mesh["lods"][0]["parts"]))

    def test_facades(self):
        for name in FACADES:
            with self.subTest(material=name):
                look = self.materials[name]
                self.assertEqual("facade", look["kind"])
                self.assertEqual(2, len(look["cells"]))
                self.assertTrue(all(0.05 < r < 1 for r in look["repeat"]))        # uv in metres, tiles of 1 to 20 m
                self.assertTrue(os.path.exists(os.path.join(ASSETS, look["albedo"])))

    def test_materials_and_pictures(self):
        pictures, size = set(), 0
        for name, look in self.materials.items():
            self.assertIn(look["kind"], KINDS | {"facade"}, name)
            pictures |= {look[key] for key in ("albedo", "normal", "orm", "mask") if key in look}
        pictures.add("world_sand_n.webp")
        for name in pictures:
            path = os.path.join(ASSETS, name)
            self.assertTrue(name.startswith("world_"), name)
            size += os.path.getsize(path)
            for side in picture_size(path):
                self.assertTrue(side <= 2048 and side & (side - 1) == 0, f"{name} {side}")
        self.assertLess(size, 1_800_000)

    def test_size(self):
        with open(self.path, "rb") as f:
            self.assertLess(len(gzip.compress(f.read(), 9)), 1_950_000)

    def test_walls_face_out(self):
        for name in BUILDINGS + RESORTS:
            lod = self.meshes[name]["lods"][0]
            right = wrong = 0.0
            for part in lod["parts"]:
                if not (part["material"].startswith("facade_") or part["material"] == "wash"):
                    continue
                idx = part["index"]
                for i in range(0, len(idx), 3):
                    a, b, c = (lod["position"][3 * j:3 * j + 3] for j in idx[i:i + 3])
                    face = cross(sub(b, a), sub(c, a))
                    way = [sum(lod["normal"][3 * j + n] for j in idx[i:i + 3]) for n in range(3)]
                    area = dot(face, face) ** 0.5
                    if dot(face, way) >= 0:
                        right += area
                    else:
                        wrong += area
            with self.subTest(mesh=name):
                self.assertLess(wrong / (right + wrong), 0.002)

    def test_lamps(self):
        for name in ("floodmast", "streetlamp"):
            mesh = self.meshes[name]
            self.assertIn("lamp", mesh["anchors"])
            self.assertGreater(mesh["anchors"]["lamp"][0], 1.5)                  # over the road
            self.assertTrue(all(any(p["material"] == "lamp" for p in lod["parts"]) for lod in mesh["lods"]))
        aim = self.meshes["floodmast"]["anchors"]["aim"]
        self.assertAlmostEqual(1, dot(aim, aim) ** 0.5, places=2)
        self.assertLess(aim[1], 0)


if __name__ == "__main__":
    unittest.main()
