"""Offline tests for f1sim.data. A fake fetcher stands in for OpenF1."""

import json
import tempfile
import unittest
import urllib.parse

from f1sim.data import OpenF1Client, OpenF1Error, find_race, load_race

SESSIONS = [
    {"session_key": 9515, "location": "Imola", "country_name": "Italy",
     "circuit_short_name": "Imola", "year": 2024, "is_cancelled": False},
    {"session_key": 9590, "location": "Monza", "country_name": "Italy",
     "circuit_short_name": "Monza", "year": 2024, "is_cancelled": False},
    {"session_key": 9636, "location": "São Paulo", "country_name": "Brazil",
     "circuit_short_name": "Interlagos", "year": 2024, "is_cancelled": False},
]


class FakeOpenF1:
    """Answers like OpenF1 and records every URL it is asked for."""

    def __init__(self, responses=None):
        self.urls = []
        self.responses = list(responses or [])  # forced (status, body) replies

    def __call__(self, url):
        self.urls.append(url)
        if self.responses:
            return self.responses.pop(0)
        parsed = urllib.parse.urlparse(url)
        endpoint = parsed.path.rsplit("/", 1)[-1]
        if endpoint == "sessions":
            return 200, json.dumps(SESSIONS).encode()
        if endpoint == "race_control":
            return 404, b'{"detail":"No results found."}'
        if endpoint == "session_result":
            rows = [{"position": 1, "driver_number": 16, "number_of_laps": 53}]
            return 200, json.dumps(rows).encode()
        return 200, json.dumps([{"endpoint": endpoint, "driver_number": 16,
                                 "lap_number": 1, "stint_number": 1}]).encode()


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class DataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clock = FakeClock()

    def client(self, fake):
        return OpenF1Client(cache_dir=self.tmp.name, fetch=fake,
                            sleep=self.clock.sleep, clock=self.clock.time)

    def test_load_race_gets_every_endpoint(self):
        fake = FakeOpenF1()
        race = load_race(2024, "monza", self.client(fake))
        self.assertEqual(race.session["session_key"], 9590)
        self.assertEqual(race.name, "Monza 2024")
        self.assertEqual(race.total_laps, 53)
        self.assertEqual(race.race_control, [])  # 404 means no rows
        self.assertEqual(len(fake.urls), 8)      # sessions + 7 race endpoints
        self.assertTrue(all("session_key=9590" in u for u in fake.urls[1:]))

    def test_second_load_uses_cache(self):
        load_race(2024, "Monza", self.client(FakeOpenF1()))
        fake = FakeOpenF1()
        load_race(2024, "Monza", self.client(fake))
        self.assertEqual(fake.urls, [])

    def test_refresh_ignores_cache(self):
        client = self.client(FakeOpenF1())
        client.get("drivers", session_key=9590)
        client.get("drivers", session_key=9590, refresh=True)
        self.assertEqual(client.network_calls, 2)

    def test_waits_between_requests(self):
        client = self.client(FakeOpenF1())
        client.get("drivers", session_key=1)
        client.get("drivers", session_key=2)
        client.get("drivers", session_key=3)
        self.assertEqual(len(self.clock.sleeps), 2)
        for wait in self.clock.sleeps:
            self.assertAlmostEqual(wait, 2.1)

    def test_retries_after_rate_limit(self):
        fake = FakeOpenF1(responses=[(429, b"slow down"), (503, b"busy")])
        client = self.client(fake)
        rows = client.get("drivers", session_key=9590)
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(fake.urls), 3)

    def test_gives_up_after_max_retries(self):
        fake = FakeOpenF1(responses=[(429, b"slow down")] * 10)
        client = OpenF1Client(cache_dir=self.tmp.name, fetch=fake, max_retries=2,
                              sleep=self.clock.sleep, clock=self.clock.time)
        with self.assertRaises(OpenF1Error):
            client.get("drivers", session_key=9590)
        self.assertEqual(len(fake.urls), 3)

    def test_other_errors_are_not_retried(self):
        fake = FakeOpenF1(responses=[(400, b"bad request")])
        with self.assertRaises(OpenF1Error):
            self.client(fake).get("drivers", session_key=9590)
        self.assertEqual(len(fake.urls), 1)

    def test_find_race_by_country_needs_one_match(self):
        client = self.client(FakeOpenF1())
        with self.assertRaises(LookupError) as error:
            find_race(2024, "Italy", client)
        self.assertIn("Imola", str(error.exception))
        self.assertEqual(find_race(2024, "imola", client)["session_key"], 9515)

    def test_find_race_ignores_accents(self):
        client = self.client(FakeOpenF1())
        self.assertEqual(find_race(2024, "Sao Paulo", client)["session_key"], 9636)
        self.assertEqual(find_race(2024, "são paulo", client)["session_key"], 9636)

    def test_place_name_beats_country_name(self):
        # "Spa" is inside "Spain"; the race at Spa is the one meant.
        sessions = [
            {"session_key": 1, "location": "Barcelona", "country_name": "Spain",
             "circuit_short_name": "Catalunya", "is_cancelled": False},
            {"session_key": 2, "location": "Spa-Francorchamps",
             "country_name": "Belgium",
             "circuit_short_name": "Spa-Francorchamps", "is_cancelled": False},
        ]
        fake = FakeOpenF1([(200, json.dumps(sessions).encode())])
        self.assertEqual(find_race(2025, "Spa", self.client(fake))["session_key"], 2)

    def test_unknown_place_lists_races(self):
        with self.assertRaises(LookupError) as error:
            find_race(2024, "Narnia", self.client(FakeOpenF1()))
        self.assertIn("Monza", str(error.exception))


if __name__ == "__main__":
    unittest.main()
