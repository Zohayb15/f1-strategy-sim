"""The table of where each circuit lies (f1sim.web_setting)."""

import unittest

from f1sim.web_setting import COUNTRY, SETTINGS, setting_for


class Settings(unittest.TestCase):
    def test_every_field_is_there_and_makes_sense(self):
        for name in [*SETTINGS, "Monza", ""]:
            with self.subTest(circuit=name):
                s = setting_for(name)
                self.assertEqual(set(s), set(COUNTRY))
                self.assertIn(s["around"], ("country", "desert", "city"))
                self.assertIn(s["light"], ("day", "dusk", "night"))
                self.assertIn(s["style"], ("old", "modern", "glass", "low"))
                for share in ("walls", "tall", "palms", "raintrees", "town"):
                    self.assertTrue(0 <= s[share] <= 1)
                self.assertTrue(0 <= s["open"] <= 60)
                self.assertIn(s["sea"], (True, False))
                self.assertIn(s["resorts"], (True, False))
                self.assertTrue(0 <= s["skyline"] <= 40 and s["skyline"] == int(s["skyline"]))
                self.assertIn(s["glow"], ("white", "colour", "warm", ""))
                self.assertIn(s["stone"], ("limestone", ""))
                for share in ("overcast", "trees"):
                    self.assertTrue(0 <= s[share] <= 1)
                self.assertTrue(0 <= s["woods"] <= 35 and 1 <= s["stands"] <= 3 and 0 <= s["blocks"] <= 2)
                self.assertTrue(s["skylineAt"] is None or 0 <= s["skylineAt"] < 360)
                self.assertTrue(all(0 <= a < b <= 1 for a, b in s["wallsAt"]))
                self.assertIn(s["banks"], (True, False))

    def test_the_glow_of_each_night(self):
        want = {"Singapore": "white", "Las Vegas": "colour", "Jeddah": "warm", "Sakhir": "warm", "Lusail": "warm",
                "Yas Marina Circuit": "warm", "Monte Carlo": "", "Baku": "", "Miami": "", "Monza": ""}
        self.assertEqual({k: setting_for(k)["glow"] for k in want}, want)

    def test_the_wet_races_are_grey(self):
        for name in ("Montreal", "Silverstone", "Interlagos"):
            self.assertGreater(setting_for(name)["overcast"], 0.5, name)
        self.assertEqual(setting_for("Monza")["overcast"], 0)

    def test_a_circuit_not_in_the_table_is_country_by_day(self):
        self.assertEqual(setting_for("Nowhere"), COUNTRY)

    def test_the_table_is_not_changed_by_its_users(self):
        setting_for("Sakhir")["light"] = "day"
        self.assertEqual(setting_for("Sakhir")["light"], "night")


if __name__ == "__main__":
    unittest.main()
