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
                for share in ("walls", "tall", "palms"):
                    self.assertTrue(0 <= s[share] <= 1)
                self.assertTrue(0 <= s["open"] <= 60)
                self.assertIn(s["sea"], (True, False))
                self.assertIn(s["resorts"], (True, False))
                self.assertTrue(0 <= s["skyline"] <= 40 and s["skyline"] == int(s["skyline"]))

    def test_a_circuit_not_in_the_table_is_country_by_day(self):
        self.assertEqual(setting_for("Nowhere"), COUNTRY)

    def test_the_table_is_not_changed_by_its_users(self):
        setting_for("Sakhir")["light"] = "day"
        self.assertEqual(setting_for("Sakhir")["light"], "night")


if __name__ == "__main__":
    unittest.main()
